// =========================================================================
// RasterFeature.cpp — 遥感影像几何特征提取（Harris 角点与 Canny-Hough 直线）实现
// -------------------------------------------------------------------------
// 模块职责：
//   实现单波段遥感影像的 Harris 角点检测、作为前置边缘提取器的 Canny 算子，
//   以及基于法线式参数空间投票的标准 Hough 直线检测，并在可分离高斯平滑、
//   Sobel 梯度、Harris 结构张量响应与 Hough 累加器投票中支持 OpenMP 并行加速。
//
// 执行路线：
//   - Harris 角点：
//     1. 校验参数与防覆盖条件，分块只读读取目标波段（附有效权重掩膜）；
//     2. 可分离高斯平滑 → 3×3 Sobel 梯度 (Gx, Gy)；
//     3. 3×3 高斯加权累加结构张量 S，计算响应 R = det(S) - k·trace(S)²；
//     4. 相对阈值筛选候选点 → 方形邻域非极大值抑制 → 降序截断 Top-N；
//     5. 经临时文件提交 Float32 响应图（NoData=NaN），再写出 .corners.csv。
//   - Hough 直线（含 Canny 前端）：
//     1. 校验参数与防覆盖条件，只读读取目标波段；
//     2. Canny 提取二值边缘（高斯平滑 → Sobel → 四方向 NMS → 双阈值 8 连通滞后）；
//     3. 对边缘像元按 ρ = x·cosθ + y·sinθ 在 (θ, ρ) 累加器中投票；
//     4. 贪心迭代取最大票数峰值并将邻域清零，得到至多 maxLines 条直线；
//     5. 绘制 Byte 掩膜（255=直线，128=其余边缘，0=背景）提交并写出 .lines.csv。
// =========================================================================

#include "RasterFeature.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QTextStream>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、常量与内部数据结构
// =========================================================================

constexpr double kPi = 3.14159265358979323846;

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct Failure : std::runtime_error {
    explicit Failure(const QString& message)
        : std::runtime_error(message.toUtf8().constData()) {}
};

struct OutputGuard {
    QString path;

    ~OutputGuard() {
        if (!path.isEmpty()) {
            QFile::remove(path);
            QFile::remove(path + ".aux.xml");
            QFile::remove(path + ".msk");
        }
    }
};

struct Field {
    int width = 0;
    int height = 0;
    std::vector<double> value;
    std::vector<double> weight;

    bool validAt(int x, int y) const {
        return weight[static_cast<std::size_t>(y) * width + x] > 0.0;
    }

    double at(int x, int y) const {
        return value[static_cast<std::size_t>(y) * width + x];
    }
};

struct EdgeResult {
    std::vector<GByte> edge;
    double magnitudeMaximum = 0;
    double thresholdHigh = 0;
    double thresholdLow = 0;
    qint64 count = 0;
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护）
// =========================================================================

void ensureGdalRegistered() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        GDALAllRegister();
    });
}

void require(bool condition, const QString& message) {
    if (!condition) {
        throw Failure(message);
    }
}

QString lastError(const QString& context) {
    const QString detail = QString::fromUtf8(CPLGetLastErrorMsg());
    return detail.isEmpty() ? context : context + QStringLiteral(": ") + detail;
}

Dataset openRaster(const QString& path) {
    auto* rawDataset = static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr,
        nullptr,
        nullptr));
    return Dataset(rawDataset, GDALClose);
}

void checkProgress(const std::function<bool(double)>& callback, double fraction) {
    require(!callback || callback(std::clamp(fraction, 0.0, 1.0)),
            QStringLiteral("处理已取消，未保留半成品。"));
}

Field readField(GDALRasterBand* band,
                const std::function<bool(double)>& progress,
                double from,
                double to) {
    Field field;
    field.width = band->GetXSize();
    field.height = band->GetYSize();
    require(field.width > 0 && field.height > 0, QStringLiteral("波段没有有效尺寸。"));
    require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
            QStringLiteral("暂不支持复数波段。"));

    const qint64 total = static_cast<qint64>(field.width) * field.height;
    require(total <= 200LL * 1000 * 1000,
            QStringLiteral("影像过大，特征检测最多支持 2 亿像元。"));
    field.value.assign(static_cast<std::size_t>(total), 0.0);
    field.weight.assign(static_cast<std::size_t>(total), 0.0);

    int found = FALSE;
    const double noData = band->GetNoDataValue(&found);
    const bool hasNoData = found != FALSE;
    GDALRasterBand* maskBand =
        (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();

    const int chunkRows = progress ? 64 : std::min(field.height, 256);
    std::vector<double> chunkValues(static_cast<std::size_t>(field.width) * chunkRows);
    std::vector<GByte> chunkMask(static_cast<std::size_t>(field.width) * chunkRows, 255);

    for (int y0 = 0; y0 < field.height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, field.height - y0);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * field.width;
        require(band->RasterIO(GF_Read, 0, y0, field.width, rows, chunkValues.data(),
                               field.width, rows, GDT_Float64, 0, 0) == CE_None,
                lastError(QStringLiteral("读取像元失败")));
        if (maskBand) {
            std::fill_n(chunkMask.data(), static_cast<std::size_t>(count), GByte{255});
            require(maskBand->RasterIO(GF_Read, 0, y0, field.width, rows, chunkMask.data(),
                                       field.width, rows, GDT_Byte, 0, 0) == CE_None,
                    lastError(QStringLiteral("读取有效掩膜失败")));
        }
        const std::size_t baseOffset = static_cast<std::size_t>(y0) * field.width;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double pixelValue = chunkValues[idx];
            const bool usable = std::isfinite(pixelValue) &&
                                (!hasNoData || pixelValue != noData) &&
                                (!maskBand || chunkMask[idx] != 0);
            if (usable) {
                field.value[baseOffset + idx] = pixelValue;
                field.weight[baseOffset + idx] = 1.0;
            }
        }
        checkProgress(progress, from + (to - from) * double(y0 + rows) / field.height);
    }
    return field;
}

bool writeTextFile(const QString& path, const QString& text, QString* error) {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (error) {
            *error = QStringLiteral("无法写入 %1。").arg(path);
        }
        return false;
    }
    QTextStream stream(&file);
    stream.setEncoding(QStringConverter::Utf8);
    stream << text;
    file.close();
    return true;
}

void writeHeaderDataset(GDALDataset* target,
                        GDALDataset* source,
                        const QFileInfo& sourceInfo,
                        const char* processing) {
    double geoTransform[6]{};
    const bool hasAffine = source->GetGeoTransform(geoTransform) == CE_None;
    if (hasAffine) {
        require(target->SetGeoTransform(geoTransform) == CE_None,
                QStringLiteral("写入仿射参数失败。"));
    }
    if (source->GetSpatialRef()) {
        require(target->SetSpatialRef(source->GetSpatialRef()) == CE_None,
                QStringLiteral("写入投影失败。"));
    }
    if (!hasAffine && source->GetGCPCount() > 0) {
        require(target->SetGCPs(source->GetGCPCount(),
                                source->GetGCPs(),
                                source->GetGCPSpatialRef()) == CE_None,
                QStringLiteral("写入地面控制点地理参考失败。"));
    }
    if (const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT")) {
        target->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }
    target->SetMetadataItem("SOURCE_DATASET", sourceInfo.absoluteFilePath().toUtf8().constData());
    target->SetMetadataItem("PROCESSING_METHOD", processing);
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

std::vector<double> gaussianKernel(double sigma, int* radius) {
    const int r = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * r + 1));
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) {
        const double weight = std::exp(-(static_cast<double>(i) * i) / (2.0 * sigma * sigma));
        kernel[static_cast<std::size_t>(i + r)] = weight;
        sum += weight;
    }
    for (double& weight : kernel) {
        weight /= sum;
    }
    if (radius) {
        *radius = r;
    }
    return kernel;
}

Field blurField(const Field& inputField, double sigma) {
    int radius = 0;
    const std::vector<double> kernel = gaussianKernel(sigma, &radius);

    Field horizontal;
    horizontal.width = inputField.width;
    horizontal.height = inputField.height;
    horizontal.value.assign(inputField.value.size(), 0.0);
    horizontal.weight.assign(inputField.weight.size(), 0.0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(inputField.width) * inputField.height >= 4096)
#endif
    for (int y = 0; y < inputField.height; ++y) {
        for (int x = 0; x < inputField.width; ++x) {
            double sum = 0.0;
            double weightSum = 0.0;
            for (int i = -radius; i <= radius; ++i) {
                const int sampleX = x + i;
                if (sampleX < 0 || sampleX >= inputField.width) {
                    continue;
                }
                if (!inputField.validAt(sampleX, y)) {
                    continue;
                }
                const double w = kernel[static_cast<std::size_t>(i + radius)];
                sum += w * inputField.at(sampleX, y);
                weightSum += w;
            }
            const std::size_t index = static_cast<std::size_t>(y) * inputField.width + x;
            if (weightSum > 0.0) {
                horizontal.value[index] = sum / weightSum;
                horizontal.weight[index] = 1.0;
            }
        }
    }

    Field outputField;
    outputField.width = inputField.width;
    outputField.height = inputField.height;
    outputField.value.assign(inputField.value.size(), 0.0);
    outputField.weight.assign(inputField.weight.size(), 0.0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(inputField.width) * inputField.height >= 4096)
#endif
    for (int y = 0; y < inputField.height; ++y) {
        for (int x = 0; x < inputField.width; ++x) {
            double sum = 0.0;
            double weightSum = 0.0;
            for (int j = -radius; j <= radius; ++j) {
                const int sampleY = y + j;
                if (sampleY < 0 || sampleY >= inputField.height) {
                    continue;
                }
                const std::size_t sampleIndex =
                    static_cast<std::size_t>(sampleY) * inputField.width + x;
                if (horizontal.weight[sampleIndex] <= 0.0) {
                    continue;
                }
                const double w = kernel[static_cast<std::size_t>(j + radius)];
                sum += w * horizontal.value[sampleIndex];
                weightSum += w;
            }
            const std::size_t index = static_cast<std::size_t>(y) * inputField.width + x;
            if (weightSum > 0.0) {
                outputField.value[index] = sum / weightSum;
                outputField.weight[index] = 1.0;
            }
        }
    }
    return outputField;
}

void sobelGradient(const Field& inputField,
                   std::vector<double>* gx,
                   std::vector<double>* gy,
                   std::vector<GByte>* valid) {
    const std::size_t total = inputField.value.size();
    gx->assign(total, 0.0);
    gy->assign(total, 0.0);
    valid->assign(total, 0);

    const int width = inputField.width;
    const int height = inputField.height;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(width) * height >= 4096)
#endif
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const bool neighborhoodValid =
                inputField.validAt(x, y) &&
                inputField.validAt(x - 1, y) && inputField.validAt(x + 1, y) &&
                inputField.validAt(x, y - 1) && inputField.validAt(x, y + 1) &&
                inputField.validAt(x - 1, y - 1) && inputField.validAt(x + 1, y - 1) &&
                inputField.validAt(x - 1, y + 1) && inputField.validAt(x + 1, y + 1);
            if (!neighborhoodValid) {
                continue;
            }
            const std::size_t center = static_cast<std::size_t>(y) * width + x;
            const double gradX =
                -inputField.at(x - 1, y - 1) + inputField.at(x + 1, y - 1) -
                2.0 * inputField.at(x - 1, y) + 2.0 * inputField.at(x + 1, y) -
                inputField.at(x - 1, y + 1) + inputField.at(x + 1, y + 1);
            const double gradY =
                -inputField.at(x - 1, y - 1) - 2.0 * inputField.at(x, y - 1) -
                inputField.at(x + 1, y - 1) +
                inputField.at(x - 1, y + 1) + 2.0 * inputField.at(x, y + 1) +
                inputField.at(x + 1, y + 1);
            (*gx)[center] = gradX;
            (*gy)[center] = gradY;
            (*valid)[center] = 1;
        }
    }
}

// --- Harris 角点检测 ---

double computeHarrisResponse(const std::vector<double>& gx,
                             const std::vector<double>& gy,
                             const std::vector<GByte>& gradientValid,
                             int width,
                             int height,
                             double k,
                             std::vector<double>* response,
                             std::vector<GByte>* responseValid,
                             const std::function<bool(double)>& progress) {
    const std::size_t total = static_cast<std::size_t>(width) * height;
    const double window[3][3] = {
        {1.0, 2.0, 1.0},
        {2.0, 4.0, 2.0},
        {1.0, 2.0, 1.0}
    };
    response->assign(total, std::numeric_limits<double>::quiet_NaN());
    responseValid->assign(total, 0);

    double maximum = 0.0;
    const int chunkRows = progress ? 64 : std::max(1, height - 2);
    for (int y0 = 1; y0 < height - 1; y0 += chunkRows) {
        const int yEnd = std::min(height - 1, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel if (static_cast<std::ptrdiff_t>(yEnd - y0) * width >= 4096)
        {
            double localMax = 0.0;
#pragma omp for schedule(static)
            for (int y = y0; y < yEnd; ++y) {
                for (int x = 1; x < width - 1; ++x) {
                    double sxx = 0.0;
                    double syy = 0.0;
                    double sxy = 0.0;
                    double weightSum = 0.0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t neighbor =
                                static_cast<std::size_t>(y + dy) * width + (x + dx);
                            if (!gradientValid[neighbor]) {
                                continue;
                            }
                            const double w = window[dy + 1][dx + 1];
                            sxx += w * gx[neighbor] * gx[neighbor];
                            syy += w * gy[neighbor] * gy[neighbor];
                            sxy += w * gx[neighbor] * gy[neighbor];
                            weightSum += w;
                        }
                    }
                    if (weightSum < 8.0) {
                        continue;
                    }
                    const double det = sxx * syy - sxy * sxy;
                    const double trace = sxx + syy;
                    const double r = det - k * trace * trace;
                    const std::size_t center = static_cast<std::size_t>(y) * width + x;
                    (*response)[center] = r;
                    (*responseValid)[center] = 1;
                    localMax = std::max(localMax, r);
                }
            }
#pragma omp critical
            {
                maximum = std::max(maximum, localMax);
            }
        }
#else
        for (int y = y0; y < yEnd; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                double sxx = 0.0;
                double syy = 0.0;
                double sxy = 0.0;
                double weightSum = 0.0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const std::size_t neighbor =
                            static_cast<std::size_t>(y + dy) * width + (x + dx);
                        if (!gradientValid[neighbor]) {
                            continue;
                        }
                        const double w = window[dy + 1][dx + 1];
                        sxx += w * gx[neighbor] * gx[neighbor];
                        syy += w * gy[neighbor] * gy[neighbor];
                        sxy += w * gx[neighbor] * gy[neighbor];
                        weightSum += w;
                    }
                }
                if (weightSum < 8.0) {
                    continue;
                }
                const double det = sxx * syy - sxy * sxy;
                const double trace = sxx + syy;
                const double r = det - k * trace * trace;
                const std::size_t center = static_cast<std::size_t>(y) * width + x;
                (*response)[center] = r;
                (*responseValid)[center] = 1;
                maximum = std::max(maximum, r);
            }
        }
#endif
        checkProgress(progress, 0.4 + 0.2 * double(yEnd) / height);
    }
    return maximum;
}

std::vector<CornerPoint> selectHarrisCorners(const std::vector<double>& response,
                                             const std::vector<GByte>& responseValid,
                                             int width,
                                             int height,
                                             double threshold,
                                             int radius,
                                             int maxCorners,
                                             qint64* candidatePixels) {
    const std::size_t total = response.size();
    std::vector<std::size_t> candidates;
    qint64 candidateCount = 0;
    for (std::size_t i = 0; i < total; ++i) {
        if (!responseValid[i]) {
            continue;
        }
        if (response[i] > threshold) {
            candidates.push_back(i);
            ++candidateCount;
        }
    }
    if (candidatePixels) {
        *candidatePixels = candidateCount;
    }

    std::vector<CornerPoint> kept;
    kept.reserve(candidates.size());
    for (std::size_t index : candidates) {
        const int cx = static_cast<int>(index % width);
        const int cy = static_cast<int>(index / width);
        bool isMaximum = true;
        for (int dy = -radius; dy <= radius && isMaximum; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = cx + dx;
                const int ny = cy + dy;
                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }
                const std::size_t neighbor = static_cast<std::size_t>(ny) * width + nx;
                if (responseValid[neighbor] && response[neighbor] > response[index]) {
                    isMaximum = false;
                    break;
                }
            }
        }
        if (isMaximum) {
            kept.push_back(CornerPoint{cx, cy, response[index]});
        }
    }

    std::sort(kept.begin(), kept.end(), [](const CornerPoint& a, const CornerPoint& b) {
        return a.response > b.response;
    });
    if (static_cast<int>(kept.size()) > maxCorners) {
        kept.resize(static_cast<std::size_t>(maxCorners));
    }
    return kept;
}

// --- Canny 边缘检测 ---

EdgeResult cannyEdges(const Field& field,
                      const HoughOptions& options,
                      const std::function<bool(double)>& progress,
                      double from,
                      double to) {
    const Field smooth = blurField(field, options.sigma);

    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<GByte> valid;
    sobelGradient(smooth, &gx, &gy, &valid);

    const std::size_t total = field.value.size();
    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(total);
    std::vector<double> magnitude(total, 0.0);
    std::vector<double> angle(total, 0.0);
    EdgeResult result;
    result.edge.assign(total, 0);

#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        double localMax = 0.0;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!valid[idx]) {
                continue;
            }
            const double mag = std::hypot(gx[idx], gy[idx]);
            magnitude[idx] = mag;
            double degrees = std::atan2(gy[idx], gx[idx]) * 180.0 / kPi;
            if (degrees < 0.0) {
                degrees += 180.0;
            }
            if (degrees >= 180.0) {
                degrees -= 180.0;
            }
            angle[idx] = degrees;
            localMax = std::max(localMax, mag);
        }
#pragma omp critical
        {
            result.magnitudeMaximum = std::max(result.magnitudeMaximum, localMax);
        }
    }
#else
    for (std::size_t i = 0; i < total; ++i) {
        if (!valid[i]) {
            continue;
        }
        magnitude[i] = std::hypot(gx[i], gy[i]);
        double degrees = std::atan2(gy[i], gx[i]) * 180.0 / kPi;
        if (degrees < 0.0) {
            degrees += 180.0;
        }
        if (degrees >= 180.0) {
            degrees -= 180.0;
        }
        angle[i] = degrees;
        result.magnitudeMaximum = std::max(result.magnitudeMaximum, magnitude[i]);
    }
#endif
    checkProgress(progress, from + (to - from) * 0.4);

    require(result.magnitudeMaximum > 0.0, QStringLiteral("影像梯度全为 0，无法检测边缘。"));
    result.thresholdHigh = options.highThresholdRatio * result.magnitudeMaximum;
    result.thresholdLow = options.lowThresholdRatio * result.thresholdHigh;
    require(result.thresholdHigh > 0.0 && result.thresholdLow > 0.0,
            QStringLiteral("边缘阈值必须大于 0，请调整高阈值比例。"));

    const int width = field.width;
    const int height = field.height;
    std::vector<GByte> suppressed(total, 0);
    const int chunkRows = progress ? 64 : std::max(1, height - 2);
    for (int y0 = 1; y0 < height - 1; y0 += chunkRows) {
        const int yEnd = std::min(height - 1, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * width >= 4096)
#endif
        for (int y = y0; y < yEnd; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                const std::size_t center = static_cast<std::size_t>(y) * width + x;
                if (!valid[center]) {
                    continue;
                }
                const double deg = angle[center];
                int dx = 0;
                int dy = 0;
                if (deg < 22.5 || deg >= 157.5) {
                    dx = 1;
                    dy = 0;
                } else if (deg < 67.5) {
                    dx = 1;
                    dy = -1;
                } else if (deg < 112.5) {
                    dx = 0;
                    dy = 1;
                } else {
                    dx = 1;
                    dy = 1;
                }
                const std::size_t prevIndex = static_cast<std::size_t>(y - dy) * width + (x - dx);
                const std::size_t nextIndex = static_cast<std::size_t>(y + dy) * width + (x + dx);
                if (magnitude[center] >= magnitude[prevIndex] &&
                    magnitude[center] >= magnitude[nextIndex]) {
                    suppressed[center] = 1;
                }
            }
        }
        checkProgress(progress, from + (to - from) * (0.4 + 0.3 * double(yEnd) / height));
    }

    std::vector<GByte> strong(total, 0);
    std::vector<std::size_t> stack;
    for (std::size_t i = 0; i < total; ++i) {
        if (!suppressed[i]) {
            continue;
        }
        if (magnitude[i] >= result.thresholdHigh) {
            strong[i] = 1;
            stack.push_back(i);
        }
    }
    while (!stack.empty()) {
        const std::size_t center = stack.back();
        stack.pop_back();
        const int cx = static_cast<int>(center % width);
        const int cy = static_cast<int>(center / width);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = cx + dx;
                const int ny = cy + dy;
                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }
                const std::size_t neighbor = static_cast<std::size_t>(ny) * width + nx;
                if (strong[neighbor] || !suppressed[neighbor]) {
                    continue;
                }
                if (magnitude[neighbor] < result.thresholdLow) {
                    continue;
                }
                strong[neighbor] = 1;
                stack.push_back(neighbor);
            }
        }
    }

    result.edge.swap(strong);
    for (std::size_t i = 0; i < total; ++i) {
        if (result.edge[i]) {
            ++result.count;
        }
    }
    checkProgress(progress, from + (to - from) * 0.75);
    return result;
}

// --- Hough 直线检测 ---

std::vector<int> voteHoughAccumulator(const std::vector<GByte>& edgeMask,
                                      int width,
                                      int height,
                                      double thetaStep,
                                      double rhoStep,
                                      int thetaBins,
                                      int rhoBins,
                                      double rhoMaximum,
                                      const std::function<bool(double)>& progress) {
    const qint64 accSize64 = static_cast<qint64>(thetaBins) * rhoBins;
    require(accSize64 <= 200LL * 1000 * 1000,
            QStringLiteral("累加器过大，请增大角度或距离步长。"));

    const std::size_t accSize = static_cast<std::size_t>(accSize64);
    std::vector<int> accumulator(accSize, 0);
    std::vector<double> cosTable(static_cast<std::size_t>(thetaBins));
    std::vector<double> sinTable(static_cast<std::size_t>(thetaBins));
    for (int t = 0; t < thetaBins; ++t) {
        const double theta = t * thetaStep * kPi / 180.0;
        cosTable[static_cast<std::size_t>(t)] = std::cos(theta);
        sinTable[static_cast<std::size_t>(t)] = std::sin(theta);
    }

    const int chunkRows = progress ? 32 : std::max(1, height);
    for (int y0 = 0; y0 < height; y0 += chunkRows) {
        const int yEnd = std::min(height, y0 + chunkRows);
#ifdef _OPENMP
        if (accSize <= 2ULL * 1024 * 1024 &&
            static_cast<std::ptrdiff_t>(yEnd - y0) * width >= 4096) {
#pragma omp parallel
            {
                std::vector<int> localAcc(accSize, 0);
#pragma omp for schedule(dynamic, 4)
                for (int y = y0; y < yEnd; ++y) {
                    for (int x = 0; x < width; ++x) {
                        if (!edgeMask[static_cast<std::size_t>(y) * width + x]) {
                            continue;
                        }
                        for (int t = 0; t < thetaBins; ++t) {
                            const double rho = x * cosTable[static_cast<std::size_t>(t)] +
                                               y * sinTable[static_cast<std::size_t>(t)];
                            int rhoIndex =
                                static_cast<int>(std::lround((rho + rhoMaximum) / rhoStep));
                            rhoIndex = std::clamp(rhoIndex, 0, rhoBins - 1);
                            ++localAcc[static_cast<std::size_t>(t) * rhoBins + rhoIndex];
                        }
                    }
                }
#pragma omp critical
                {
                    for (std::size_t idx = 0; idx < accSize; ++idx) {
                        accumulator[idx] += localAcc[idx];
                    }
                }
            }
        } else
#endif
        {
            for (int y = y0; y < yEnd; ++y) {
                for (int x = 0; x < width; ++x) {
                    if (!edgeMask[static_cast<std::size_t>(y) * width + x]) {
                        continue;
                    }
                    for (int t = 0; t < thetaBins; ++t) {
                        const double rho = x * cosTable[static_cast<std::size_t>(t)] +
                                           y * sinTable[static_cast<std::size_t>(t)];
                        int rhoIndex = static_cast<int>(std::lround((rho + rhoMaximum) / rhoStep));
                        rhoIndex = std::clamp(rhoIndex, 0, rhoBins - 1);
                        ++accumulator[static_cast<std::size_t>(t) * rhoBins + rhoIndex];
                    }
                }
            }
        }
        checkProgress(progress, 0.6 + 0.2 * double(yEnd) / height);
    }
    return accumulator;
}

std::vector<HoughLine> extractHoughPeaks(std::vector<int>* accumulator,
                                         int thetaBins,
                                         int rhoBins,
                                         double thetaStep,
                                         double rhoStep,
                                         double rhoMaximum,
                                         double peakThreshold,
                                         int neighborSuppress,
                                         int maxLines) {
    std::vector<HoughLine> detectedLines;
    for (int iteration = 0; iteration < maxLines; ++iteration) {
        int bestVotes = 0;
        int bestT = -1;
        int bestR = -1;
        for (int t = 0; t < thetaBins; ++t) {
            const std::size_t rowOffset = static_cast<std::size_t>(t) * rhoBins;
            for (int r = 0; r < rhoBins; ++r) {
                const int votes = (*accumulator)[rowOffset + r];
                if (votes > bestVotes) {
                    bestVotes = votes;
                    bestT = t;
                    bestR = r;
                }
            }
        }
        if (bestT < 0 || bestVotes < peakThreshold) {
            break;
        }
        HoughLine line;
        line.votes = bestVotes;
        line.thetaDegrees = bestT * thetaStep;
        line.rho = bestR * rhoStep - rhoMaximum;
        detectedLines.push_back(line);

        const int tBegin = std::max(0, bestT - neighborSuppress);
        const int tEnd = std::min(thetaBins - 1, bestT + neighborSuppress);
        const int rBegin = std::max(0, bestR - neighborSuppress);
        const int rEnd = std::min(rhoBins - 1, bestR + neighborSuppress);
        for (int t = tBegin; t <= tEnd; ++t) {
            const std::size_t rowOffset = static_cast<std::size_t>(t) * rhoBins;
            for (int r = rBegin; r <= rEnd; ++r) {
                (*accumulator)[rowOffset + r] = 0;
            }
        }
    }
    return detectedLines;
}

std::vector<GByte> renderHoughMask(const std::vector<GByte>& edgeMask,
                                   const std::vector<HoughLine>& detectedLines,
                                   int width,
                                   int height) {
    const std::size_t total = edgeMask.size();
    std::vector<GByte> mask(total, 0);
    for (std::size_t i = 0; i < total; ++i) {
        if (edgeMask[i]) {
            mask[i] = 128;
        }
    }
    for (const HoughLine& line : detectedLines) {
        const double theta = line.thetaDegrees * kPi / 180.0;
        const double cosTheta = std::cos(theta);
        const double sinTheta = std::sin(theta);
        if (std::abs(sinTheta) >= std::abs(cosTheta)) {
            for (int x = 0; x < width; ++x) {
                const double y = (line.rho - x * cosTheta) / sinTheta;
                const int iy = static_cast<int>(std::lround(y));
                if (iy < 0 || iy >= height) {
                    continue;
                }
                mask[static_cast<std::size_t>(iy) * width + x] = 255;
            }
        } else {
            for (int y = 0; y < height; ++y) {
                const double x = (line.rho - y * sinTheta) / cosTheta;
                const int ix = static_cast<int>(std::lround(x));
                if (ix < 0 || ix >= width) {
                    continue;
                }
                mask[static_cast<std::size_t>(y) * width + ix] = 255;
            }
        }
    }
    return mask;
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

QString featureMethodName(FeatureMethod method) {
    return method == FeatureMethod::Harris ? QStringLiteral("Harris 角点检测")
                                           : QStringLiteral("Hough 直线检测");
}

QString HarrisReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

QString HoughReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool detectHarrisCorners(const QString& input,
                         const QString& output,
                         const HarrisOptions& options,
                         HarrisReport* report,
                         QString* error,
                         std::function<bool(double)> progress) {
    if (error) {
        error->clear();
    }
    OutputGuard temporary;
    QStringList created;
    try {
        ensureGdalRegistered();
        require(!input.isEmpty() && !output.isEmpty(),
                QStringLiteral("请选择输入影像和输出文件。"));
        require(std::isfinite(options.sigma) && options.sigma > 0.0 && options.sigma <= 10.0,
                QStringLiteral("高斯标准差须在 (0,10] 之间。"));
        require(std::isfinite(options.k) && options.k > 0.0 && options.k < 0.25,
                QStringLiteral("响应系数 k 须在 (0,0.25) 之间，常用 0.04～0.06。"));
        require(std::isfinite(options.thresholdRatio) && options.thresholdRatio > 0.0 &&
                    options.thresholdRatio <= 1.0,
                QStringLiteral("角点阈值比例须在 (0,1] 之间。"));
        require(options.nonMaxRadius >= 1 && options.nonMaxRadius <= 10,
                QStringLiteral("非极大值抑制半径须在 1～10 之间。"));
        require(options.maxCorners >= 1 && options.maxCorners <= 100000,
                QStringLiteral("角点数量上限须在 1～100000 之间。"));

        const QFileInfo sourceInfo(input);
        const QFileInfo outputInfo(output);
        require(sourceInfo.absoluteFilePath().compare(
                    outputInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
                QStringLiteral("输出不能覆盖输入影像。"));
        const QString csvPath = output + QStringLiteral(".corners.csv");
        require(!outputInfo.exists() &&
                    !QFileInfo::exists(output + ".aux.xml") &&
                    !QFileInfo::exists(output + ".msk") &&
                    !QFileInfo::exists(csvPath),
                QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
        require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
        checkProgress(progress, 0);

        CPLErrorReset();
        auto source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int bandCount = source->GetRasterCount();
        require(bandCount > 0, QStringLiteral("影像没有可用波段。"));
        require(options.band >= 1 && options.band <= bandCount,
                QStringLiteral("选择的波段 %1 超出 1～%2 的范围。")
                    .arg(options.band)
                    .arg(bandCount));

        const Field field = readField(source->GetRasterBand(options.band), progress, 0.0, 0.2);
        const Field smooth = blurField(field, options.sigma);
        std::vector<double> gx;
        std::vector<double> gy;
        std::vector<GByte> gradientValid;
        sobelGradient(smooth, &gx, &gy, &gradientValid);
        checkProgress(progress, 0.4);

        const int width = field.width;
        const int height = field.height;
        const std::size_t total = field.value.size();
        std::vector<double> response;
        std::vector<GByte> responseValid;
        const double maximum = computeHarrisResponse(
            gx, gy, gradientValid, width, height, options.k,
            &response, &responseValid, progress);
        checkProgress(progress, 0.6);

        HarrisReport data;
        data.responseMaximum = maximum;
        data.threshold = options.thresholdRatio * maximum;
        const int radius = options.nonMaxRadius;
        const std::vector<CornerPoint> kept = selectHarrisCorners(
            response, responseValid, width, height,
            data.threshold, radius, options.maxCorners, &data.candidatePixels);
        checkProgress(progress, 0.7);

        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        temporary.path = outputInfo.absoluteFilePath() + ".harris-" +
                         QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif";
        char** creationOptions = nullptr;
        creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
        creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
        creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
        Dataset target(
            driver->Create(temporary.path.toUtf8().constData(),
                           width, height, 1, GDT_Float32, creationOptions),
            GDALClose);
        CSLDestroy(creationOptions);
        require(target != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

        writeHeaderDataset(target.get(), source.get(), sourceInfo, "HARRIS_CORNER_RESPONSE");
        target->SetMetadataItem("HARRIS_K", QByteArray::number(options.k, 'g', 8).constData());
        target->SetMetadataItem("HARRIS_SIGMA",
                                QByteArray::number(options.sigma, 'g', 8).constData());
        target->SetMetadataItem("HARRIS_THRESHOLD",
                                QByteArray::number(data.threshold, 'g', 17).constData());
        auto* outBand = target->GetRasterBand(1);
        require(outBand != nullptr, QStringLiteral("输出波段创建失败。"));
        outBand->SetDescription("HARRIS_RESPONSE");
        require(outBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) == CE_None,
                QStringLiteral("设置输出 NoData 失败。"));

        std::vector<float> buffer(total, std::numeric_limits<float>::quiet_NaN());
        for (std::size_t i = 0; i < total; ++i) {
            if (responseValid[i]) {
                buffer[i] = static_cast<float>(response[i]);
            }
        }
        require(outBand->RasterIO(GF_Write, 0, 0, width, height, buffer.data(),
                                  width, height, GDT_Float32, 0, 0) == CE_None,
                lastError(QStringLiteral("写入响应图失败")));
        checkProgress(progress, 0.85);
        require(target->FlushCache() == CE_None, lastError(QStringLiteral("保存输出失败")));
        target.reset();
        require(QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
                QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
        temporary.path.clear();
        created << outputInfo.absoluteFilePath();

        QString csvText = QStringLiteral("x,y,response\n");
        for (const CornerPoint& corner : kept) {
            csvText += QStringLiteral("%1,%2,%3\n")
                           .arg(corner.x)
                           .arg(corner.y)
                           .arg(corner.response, 0, 'g', 10);
        }
        QString csvError;
        require(writeTextFile(csvPath, csvText, &csvError), csvError);
        created << csvPath;
        checkProgress(progress, 1.0);

        data.corners = kept;
        data.csvPath = csvPath;
        data.lines << QStringLiteral("方法：Harris；输入波段 %1；影像 %2×%3。")
                          .arg(options.band)
                          .arg(width)
                          .arg(height);
        data.lines << QStringLiteral("高斯标准差 %1，响应系数 k=%2，抑制半径 %3，上限 %4 个角点。")
                          .arg(options.sigma, 0, 'g', 4)
                          .arg(options.k, 0, 'g', 4)
                          .arg(radius)
                          .arg(options.maxCorners);
        data.lines << QStringLiteral("最大响应 %1，阈值 %2，候选 %3 像元。")
                          .arg(maximum, 0, 'g', 8)
                          .arg(data.threshold, 0, 'g', 8)
                          .arg(data.candidatePixels);
        data.lines << QStringLiteral("非极大值抑制后保留 %1 个角点，坐标表 %2。")
                          .arg(kept.size())
                          .arg(csvPath);
        for (std::size_t i = 0; i < kept.size() && i < 5; ++i) {
            data.lines << QStringLiteral("  #%1 (%2,%3) R=%4")
                              .arg(i + 1)
                              .arg(kept[i].x)
                              .arg(kept[i].y)
                              .arg(kept[i].response, 0, 'g', 8);
        }
        if (report) {
            *report = data;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QString::fromUtf8(exception.what());
        }
        for (const QString& path : created) {
            QFile::remove(path);
        }
        return false;
    }
}

bool detectHoughLines(const QString& input,
                      const QString& output,
                      const HoughOptions& options,
                      HoughReport* report,
                      QString* error,
                      std::function<bool(double)> progress) {
    if (error) {
        error->clear();
    }
    OutputGuard temporary;
    QStringList created;
    try {
        ensureGdalRegistered();
        require(!input.isEmpty() && !output.isEmpty(),
                QStringLiteral("请选择输入影像和输出文件。"));
        require(std::isfinite(options.sigma) && options.sigma > 0.0 && options.sigma <= 10.0,
                QStringLiteral("高斯标准差须在 (0,10] 之间。"));
        require(std::isfinite(options.highThresholdRatio) && options.highThresholdRatio > 0.0 &&
                    options.highThresholdRatio <= 1.0,
                QStringLiteral("高阈值比例须在 (0,1] 之间。"));
        require(std::isfinite(options.lowThresholdRatio) && options.lowThresholdRatio > 0.0 &&
                    options.lowThresholdRatio < 1.0,
                QStringLiteral("低阈值比例须在 (0,1) 之间。"));
        require(std::isfinite(options.thetaStep) && options.thetaStep >= 0.1 &&
                    options.thetaStep <= 10.0,
                QStringLiteral("角度步长须在 0.1～10 度之间。"));
        require(std::isfinite(options.rhoStep) && options.rhoStep >= 0.1 &&
                    options.rhoStep <= 10.0,
                QStringLiteral("距离步长须在 0.1～10 像元之间。"));
        require(std::isfinite(options.voteRatio) && options.voteRatio > 0.0 &&
                    options.voteRatio <= 1.0,
                QStringLiteral("峰值比例须在 (0,1] 之间。"));
        require(options.neighborSuppress >= 1 && options.neighborSuppress <= 30,
                QStringLiteral("峰值抑制半径须在 1～30 格之间。"));
        require(options.maxLines >= 1 && options.maxLines <= 200,
                QStringLiteral("直线数量上限须在 1～200 之间。"));

        const QFileInfo sourceInfo(input);
        const QFileInfo outputInfo(output);
        require(sourceInfo.absoluteFilePath().compare(
                    outputInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
                QStringLiteral("输出不能覆盖输入影像。"));
        const QString csvPath = output + QStringLiteral(".lines.csv");
        require(!outputInfo.exists() &&
                    !QFileInfo::exists(output + ".aux.xml") &&
                    !QFileInfo::exists(output + ".msk") &&
                    !QFileInfo::exists(csvPath),
                QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
        require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
        checkProgress(progress, 0);

        CPLErrorReset();
        auto source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int bandCount = source->GetRasterCount();
        require(bandCount > 0, QStringLiteral("影像没有可用波段。"));
        require(options.band >= 1 && options.band <= bandCount,
                QStringLiteral("选择的波段 %1 超出 1～%2 的范围。")
                    .arg(options.band)
                    .arg(bandCount));

        const Field field = readField(source->GetRasterBand(options.band), progress, 0.0, 0.15);
        const EdgeResult edges = cannyEdges(field, options, progress, 0.15, 0.55);
        const int width = field.width;
        const int height = field.height;
        checkProgress(progress, 0.6);

        const int thetaBins =
            std::max(2, static_cast<int>(std::lround(180.0 / options.thetaStep)));
        const double rhoMaximum =
            std::hypot(static_cast<double>(width), static_cast<double>(height));
        const int rhoBins =
            std::max(2, static_cast<int>(std::ceil(2.0 * rhoMaximum / options.rhoStep)) + 1);
        std::vector<int> accumulator = voteHoughAccumulator(
            edges.edge, width, height, options.thetaStep, options.rhoStep,
            thetaBins, rhoBins, rhoMaximum, progress);
        checkProgress(progress, 0.8);

        int maximumVotes = 0;
        for (int votes : accumulator) {
            maximumVotes = std::max(maximumVotes, votes);
        }
        require(maximumVotes > 0, QStringLiteral("边缘像元过少，没有形成有效投票。"));
        const double peakThreshold = options.voteRatio * maximumVotes;

        HoughReport data;
        data.detectedLines = extractHoughPeaks(
            &accumulator, thetaBins, rhoBins, options.thetaStep, options.rhoStep,
            rhoMaximum, peakThreshold, options.neighborSuppress, options.maxLines);
        checkProgress(progress, 0.85);

        const std::vector<GByte> mask =
            renderHoughMask(edges.edge, data.detectedLines, width, height);
        checkProgress(progress, 0.9);

        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        temporary.path = outputInfo.absoluteFilePath() + ".hough-" +
                         QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif";
        char** creationOptions = nullptr;
        creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
        creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
        creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
        Dataset target(
            driver->Create(temporary.path.toUtf8().constData(),
                           width, height, 1, GDT_Byte, creationOptions),
            GDALClose);
        CSLDestroy(creationOptions);
        require(target != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

        writeHeaderDataset(target.get(), source.get(), sourceInfo, "HOUGH_LINE_MASK");
        target->SetMetadataItem("HOUGH_THETA_STEP",
                                QByteArray::number(options.thetaStep, 'g', 8).constData());
        target->SetMetadataItem("HOUGH_RHO_STEP",
                                QByteArray::number(options.rhoStep, 'g', 8).constData());
        target->SetMetadataItem("CLASS_MEANING",
                                "255=detected line; 128=other Canny edge; 0=background");
        auto* outBand = target->GetRasterBand(1);
        require(outBand != nullptr, QStringLiteral("输出波段创建失败。"));
        outBand->SetDescription("HOUGH_LINE_MASK");
        require(outBand->RasterIO(GF_Write, 0, 0, width, height,
                                  const_cast<GByte*>(mask.data()),
                                  width, height, GDT_Byte, 0, 0) == CE_None,
                lastError(QStringLiteral("写入直线掩膜失败")));
        require(target->FlushCache() == CE_None, lastError(QStringLiteral("保存输出失败")));
        target.reset();
        require(QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
                QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
        temporary.path.clear();
        created << outputInfo.absoluteFilePath();

        QString csvText = QStringLiteral("rho,theta_degrees,votes\n");
        for (const HoughLine& line : data.detectedLines) {
            csvText += QStringLiteral("%1,%2,%3\n")
                           .arg(line.rho, 0, 'g', 10)
                           .arg(line.thetaDegrees, 0, 'g', 10)
                           .arg(line.votes);
        }
        QString csvError;
        require(writeTextFile(csvPath, csvText, &csvError), csvError);
        created << csvPath;
        checkProgress(progress, 1.0);

        data.edgePixels = edges.count;
        data.gradientMaximum = edges.magnitudeMaximum;
        data.thresholdHigh = edges.thresholdHigh;
        data.thresholdLow = edges.thresholdLow;
        data.csvPath = csvPath;
        data.lines << QStringLiteral("方法：Hough；输入波段 %1；影像 %2×%3。")
                          .arg(options.band)
                          .arg(width)
                          .arg(height);
        data.lines << QStringLiteral("Canny 边缘 %1 像元；最大梯度 %2；高阈值 %3，低阈值 %4。")
                          .arg(edges.count)
                          .arg(edges.magnitudeMaximum, 0, 'g', 8)
                          .arg(edges.thresholdHigh, 0, 'g', 8)
                          .arg(edges.thresholdLow, 0, 'g', 8);
        data.lines << QStringLiteral("累加器 %1×%2，峰值阈值 %3 票，共检出 %4 条直线，参数表 %5。")
                          .arg(thetaBins)
                          .arg(rhoBins)
                          .arg(peakThreshold, 0, 'g', 6)
                          .arg(data.detectedLines.size())
                          .arg(csvPath);
        for (const HoughLine& line : data.detectedLines) {
            data.lines << QStringLiteral("  ρ=%1 θ=%2° 票数=%3")
                              .arg(line.rho, 0, 'g', 6)
                              .arg(line.thetaDegrees, 0, 'g', 6)
                              .arg(line.votes);
        }
        if (report) {
            *report = data;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QString::fromUtf8(exception.what());
        }
        for (const QString& path : created) {
            QFile::remove(path);
        }
        return false;
    }
}

// =========================================================================
// 五、内置合成数据自检
// =========================================================================

bool featureSelfTest(QString* report) {
    QStringList results;
    QTemporaryDir temp;
    auto fail = [&](const QString& message) {
        results << QStringLiteral("FAIL: %1").arg(message);
        if (report) {
            *report = results.join(QLatin1Char('\n'));
        }
        return false;
    };
    if (!temp.isValid()) {
        return fail(QStringLiteral("无法创建临时目录。"));
    }

    try {
        ensureGdalRegistered();
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        const int size = 128;
        double geoTransform[6]{0.0, 1.0, 0.0, static_cast<double>(size), 0.0, -1.0};

        const QString squarePath = temp.filePath(QStringLiteral("square.tif"));
        {
            Dataset image(
                driver->Create(squarePath.toUtf8().constData(), size, size, 1, GDT_Byte, nullptr),
                GDALClose);
            require(image != nullptr, QStringLiteral("无法创建自检影像。"));
            require(image->SetGeoTransform(geoTransform) == CE_None,
                    QStringLiteral("自检写入仿射失败。"));
            std::vector<GByte> pixels(static_cast<std::size_t>(size) * size, 0);
            for (int y = 32; y < 96; ++y) {
                for (int x = 32; x < 96; ++x) {
                    pixels[static_cast<std::size_t>(y) * size + x] = 200;
                }
            }
            require(image->GetRasterBand(1)->RasterIO(GF_Write, 0, 0, size, size, pixels.data(),
                                                      size, size, GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("自检写入像元失败。"));
        }

        HarrisOptions harris;
        harris.thresholdRatio = 0.05;
        harris.maxCorners = 50;
        HarrisReport harrisReport;
        QString error;
        const QString squareRespPath = temp.filePath(QStringLiteral("square_resp.tif"));
        require(detectHarrisCorners(squarePath, squareRespPath, harris, &harrisReport, &error),
                QStringLiteral("Harris 自检失败：%1").arg(error));

        const int expectX[4] = {32, 95, 32, 95};
        const int expectY[4] = {32, 32, 95, 95};
        for (int k = 0; k < 4; ++k) {
            bool matched = false;
            for (const CornerPoint& corner : harrisReport.corners) {
                if (std::abs(corner.x - expectX[k]) <= 2 &&
                    std::abs(corner.y - expectY[k]) <= 2) {
                    matched = true;
                    break;
                }
            }
            require(matched, QStringLiteral("Harris 未在 (%1,%2) 附近检出角点。")
                                 .arg(expectX[k])
                                 .arg(expectY[k]));
        }
        results << QStringLiteral("PASS Harris: square corners found, %1 corners total, T=%2")
                       .arg(harrisReport.corners.size())
                       .arg(harrisReport.threshold, 0, 'f', 3);

        const QString linePath = temp.filePath(QStringLiteral("diagonal.tif"));
        {
            Dataset image(
                driver->Create(linePath.toUtf8().constData(), size, size, 1, GDT_Byte, nullptr),
                GDALClose);
            require(image != nullptr, QStringLiteral("无法创建斜线影像。"));
            require(image->SetGeoTransform(geoTransform) == CE_None,
                    QStringLiteral("斜线影像写入仿射失败。"));
            std::vector<GByte> pixels(static_cast<std::size_t>(size) * size, 0);
            for (int k = 16; k < 112; ++k) {
                for (int t = -1; t <= 1; ++t) {
                    const int x = k + t;
                    if (x < 0 || x >= size) {
                        continue;
                    }
                    pixels[static_cast<std::size_t>(k) * size + x] = 255;
                }
            }
            require(image->GetRasterBand(1)->RasterIO(GF_Write, 0, 0, size, size, pixels.data(),
                                                      size, size, GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("斜线影像写入失败。"));
        }

        HoughOptions hough;
        hough.voteRatio = 0.3;
        hough.neighborSuppress = 3;
        hough.maxLines = 5;
        HoughReport houghReport;
        require(detectHoughLines(linePath, temp.filePath(QStringLiteral("diagonal_lines.tif")),
                                 hough, &houghReport, &error),
                QStringLiteral("Hough 自检失败：%1").arg(error));
        require(!houghReport.detectedLines.empty(), QStringLiteral("Hough 未检出任何直线。"));

        const HoughLine& best = houghReport.detectedLines.front();
        const bool angleOk = std::abs(best.thetaDegrees - 135.0) <= 3.0 ||
                             std::abs(best.thetaDegrees - 45.0) <= 3.0;
        const auto formatTopLines = [&houghReport] {
            QStringList items;
            for (std::size_t i = 0; i < houghReport.detectedLines.size() && i < 3; ++i) {
                const HoughLine& line = houghReport.detectedLines[i];
                items << QStringLiteral("θ=%1°/ρ=%2/v=%3")
                             .arg(line.thetaDegrees, 0, 'f', 1)
                             .arg(line.rho, 0, 'f', 2)
                             .arg(line.votes);
            }
            return items.join(QStringLiteral(", "));
        };
        require(angleOk,
                QStringLiteral("Hough 极角 %1° 与对角线不符（边缘 %2 个，前三条：%3）。")
                    .arg(best.thetaDegrees, 0, 'g', 6)
                    .arg(houghReport.edgePixels)
                    .arg(formatTopLines()));
        require(std::abs(best.rho) <= 5.0,
                QStringLiteral("Hough 极径 %1 偏离对角线过远。").arg(best.rho, 0, 'g', 6));
        results << QStringLiteral("PASS Hough: theta=%1 deg, rho=%2, votes=%3, edges=%4")
                       .arg(best.thetaDegrees, 0, 'f', 2)
                       .arg(best.rho, 0, 'f', 2)
                       .arg(best.votes)
                       .arg(houghReport.edgePixels);

        require(!detectHarrisCorners(squarePath, squareRespPath, harris, &harrisReport, &error),
                QStringLiteral("已存在的响应图未被拒绝。"));
        results << QStringLiteral("PASS overwrite guard: existing response raster rejected");
        if (report) {
            *report = results.join(QLatin1Char('\n'));
        }
        return true;
    } catch (const std::exception& exception) {
        return fail(QString::fromUtf8(exception.what()));
    }
}
