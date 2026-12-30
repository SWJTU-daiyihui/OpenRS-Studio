// =========================================================================
// RasterGeometry.cpp — 遥感影像几何校正、自动配准与无人机共线平面投影实现
// -------------------------------------------------------------------------
// 模块职责：
//   实现一阶仿射最小二乘拟合（中心化标准化 + 修正 Gram-Schmidt QR 分解）、
//   分块反向映射重采样（最近邻 / 双线性 / 双三次 Catmull-Rom）、基于空间参考
//   预对齐的 Harris + NCC + 双向一致性检验 + RANSAC 自动配准，以及无人机单像
//   共线方程固定高程 UTM 平面粗校正，并在瓦片坐标反投、重采样插值及缩略图预对齐
//   中支持 OpenMP 多核并行加速。
//
// 像元坐标约定：
//   内部统一采用 0 起始像元中心坐标：左上角第一像元中心为 (0, 0)，左上角点为
//   (-0.5, -0.5)。GDAL GeoTransform 以左上角点为 (0, 0)，故送入地理变换前加 0.5，
//   经逆地理变换返回后减 0.5。
// =========================================================================

#include "RasterGeometry.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QTemporaryDir>
#include <QTextStream>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_alg.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、常量与内部数据结构
// =========================================================================

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;
using PixelMapping = std::function<std::array<double, 2>(double, double)>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

struct AffineDesign {
    int n = 0;
    double meanX = 0;
    double meanY = 0;
    double scaleX = 1;
    double scaleY = 1;
    std::array<std::vector<double>, 3> q;
    double r[3][3]{};
};

struct RasterWindow {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    std::vector<double> values;
    std::vector<unsigned char> mask;
    bool hasNoData = false;
    double noData = 0;

    double at(int sx, int sy) const {
        if (sx < x || sy < y || sx >= x + width || sy >= y + height) {
            return kNaN;
        }
        const auto index = std::size_t(sy - y) * width + sx - x;
        const double value = values[index];
        const bool isMasked = !mask.empty() && mask[index] == 0;
        const bool isNoData = hasNoData
            && (value == noData || (std::isnan(noData) && std::isnan(value)));
        if (!std::isfinite(value) || isMasked || isNoData) {
            return kNaN;
        }
        return value;
    }
};

struct Thumbnail {
    int width = 0;
    int height = 0;
    double sx = 1;
    double sy = 1;
    std::vector<double> values;

    double at(int x, int y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) {
            return kNaN;
        }
        return values[std::size_t(y) * width + x];
    }

    double interpolate(double x, double y) const {
        if (!std::isfinite(x) || !std::isfinite(y)
            || x < 0 || y < 0 || x > width - 1 || y > height - 1) {
            return kNaN;
        }
        const int ix = int(x);
        const int iy = int(y);
        double total = 0;
        for (int j = 0; j <= 1; ++j) {
            for (int i = 0; i <= 1; ++i) {
                const double wx = i ? (x - ix) : (1 - (x - ix));
                const double wy = j ? (y - iy) : (1 - (y - iy));
                const double weight = wx * wy;
                if (weight < 1e-12) {
                    continue;
                }
                const double value = at(ix + i, iy + j);
                if (!std::isfinite(value)) {
                    return kNaN;
                }
                total += value * weight;
            }
        }
        return total;
    }
};

struct Corner {
    int x = 0;
    int y = 0;
    double response = 0;
};

struct AutoAlignment {
    Thumbnail src;
    Thumbnail ref;
    Thumbnail aligned;
    std::unique_ptr<OGRCoordinateTransformation, decltype(&OCTDestroyCoordinateTransformation)>
        transform{nullptr, OCTDestroyCoordinateTransformation};
    double referenceTransform[6]{};
    double sourceInverse[6]{};

    std::array<double, 2> referenceToSource(double rx, double ry) const {
        double gx = referenceTransform[0]
            + (rx + 0.5) * referenceTransform[1]
            + (ry + 0.5) * referenceTransform[2];
        double gy = referenceTransform[3]
            + (rx + 0.5) * referenceTransform[4]
            + (ry + 0.5) * referenceTransform[5];
        if (!transform->Transform(1, &gx, &gy)) {
            return {kNaN, kNaN};
        }
        return {
            sourceInverse[0] + gx * sourceInverse[1] + gy * sourceInverse[2] - 0.5,
            sourceInverse[3] + gx * sourceInverse[4] + gy * sourceInverse[5] - 0.5
        };
    }
};

struct UavCameraModel {
    int zone = 0;
    double east = 0;
    double north = 0;
    std::array<double, 9> r{};
    double width = 0;
    double height = 0;
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护）
// =========================================================================

bool fail(QString* error, const QString& message) {
    if (error) {
        *error = message;
    }
    return false;
}

QString gdalMessage(const QString& prefix) {
    const QString detail = QString::fromUtf8(CPLGetLastErrorMsg());
    if (detail.contains("Permission", Qt::CaseInsensitive)
        || detail.contains("denied", Qt::CaseInsensitive)) {
        return prefix
            + QStringLiteral("：目录或文件访问被拒绝，请检查权限及是否被其他程序占用。");
    }
    if (detail.contains("cancel", Qt::CaseInsensitive)
        || detail.contains("terminated", Qt::CaseInsensitive)) {
        return prefix + QStringLiteral("：操作已取消。");
    }
    return prefix
        + QStringLiteral("。请检查输入数据、几何参数、输出目录权限和可用磁盘空间。");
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

bool keepGoing(const GeometryProgress& progress, double value, QString* error) {
    if (!progress || progress(value)) {
        return true;
    }
    return fail(error, QStringLiteral("处理已取消，未保留不完整结果。"));
}

bool outputAllowed(const QString& path, const QStringList& inputs, QString* error) {
    if (path.trimmed().isEmpty()) {
        return fail(error, QStringLiteral("请指定输出GeoTIFF文件。"));
    }
    QFileInfo info(path);
    if (info.exists()) {
        return fail(
            error,
            QStringLiteral("输出文件已存在，为保护数据不允许覆盖：%1").arg(path));
    }
    if (!info.dir().exists()) {
        return fail(error, QStringLiteral("输出目录不存在。"));
    }
    const QString output = QDir::cleanPath(info.absoluteFilePath());
    for (const QString& input : inputs) {
        const QString cleanedInput = QDir::cleanPath(QFileInfo(input).absoluteFilePath());
        if (output.compare(cleanedInput, Qt::CaseInsensitive) == 0) {
            return fail(error, QStringLiteral("输出路径不能与输入数据相同。"));
        }
    }
    return true;
}

struct PendingOutput {
    QString temporary;
    QString destination;

    explicit PendingOutput(const QString& path)
        : temporary(QFileInfo(path).dir().filePath(
              QStringLiteral(".geometry-%1.part.tif")
                  .arg(QUuid::createUuid().toString(QUuid::WithoutBraces))))
        , destination(path) {}

    ~PendingOutput() {
        QFile::remove(temporary);
        QFile::remove(temporary + ".aux.xml");
    }

    bool commit(QString* error) {
        if (!QFile::rename(temporary, destination)) {
            return fail(
                error,
                QStringLiteral("不能提交结果文件（目标可能已存在或目录不可写）。"));
        }
        return true;
    }
};

bool readWindow(GDALRasterBand* band, int x, int y, int width, int height,
                RasterWindow* out, QString* error) {
    *out = RasterWindow{};
    out->x = x;
    out->y = y;
    out->width = width;
    out->height = height;
    int hasNoData = 0;
    out->noData = band->GetNoDataValue(&hasNoData);
    out->hasNoData = (hasNoData != 0);
    if (width <= 0 || height <= 0) {
        return true;
    }
    if (std::uint64_t(width) * height > 32000000) {
        return fail(
            error,
            QStringLiteral("单个反投影窗口过大，请检查几何模型或输出分辨率。"));
    }
    out->values.resize(std::size_t(width) * height);
    const CPLErr readStatus = band->RasterIO(
        GF_Read, x, y, width, height,
        out->values.data(), width, height, GDT_Float64, 0, 0);
    if (readStatus != CE_None) {
        return fail(error, gdalMessage(QStringLiteral("读取像元失败")));
    }
    if ((band->GetMaskFlags() & GMF_ALL_VALID) == 0) {
        out->mask.resize(out->values.size());
        const CPLErr maskStatus = band->GetMaskBand()->RasterIO(
            GF_Read, x, y, width, height,
            out->mask.data(), width, height, GDT_Byte, 0, 0);
        if (maskStatus != CE_None) {
            return fail(error, QStringLiteral("读取有效像元掩膜失败。"));
        }
    }
    return true;
}

bool createWarpOutput(GDALDataset* source, int width, int height, GDALDataType outputType,
                      const double* transform, const OGRSpatialReference* srs,
                      const QString& provenance, PendingOutput* pending,
                      Dataset* output, QString* error) {
    char** creationOptions = nullptr;
    creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
    creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
    creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
    const QByteArray threadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
    creationOptions = CSLSetNameValue(creationOptions, "NUM_THREADS", threadsStr.constData());
#endif

    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    GDALDataset* rawOutput = driver
        ? driver->Create(
              pending->temporary.toUtf8().constData(),
              width,
              height,
              source->GetRasterCount(),
              outputType,
              creationOptions)
        : nullptr;
    *output = Dataset(rawOutput, GDALClose);
    CSLDestroy(creationOptions);
    if (!*output) {
        return fail(error, gdalMessage(QStringLiteral("创建结果失败")));
    }
    if (transform && (*output)->SetGeoTransform(const_cast<double*>(transform)) != CE_None) {
        return fail(error, QStringLiteral("保存参考网格失败。"));
    }
    if (srs && (*output)->SetSpatialRef(srs) != CE_None) {
        return fail(error, QStringLiteral("保存坐标系失败。"));
    }

    (*output)->SetMetadata(source->GetMetadata());
    (*output)->SetMetadataItem("PROCESSING_HISTORY", provenance.toUtf8().constData());
    (*output)->SetMetadataItem("SOURCE_DATASET", source->GetDescription());

    for (int b = 1; b <= source->GetRasterCount(); ++b) {
        auto* sourceBand = source->GetRasterBand(b);
        auto* outputBand = (*output)->GetRasterBand(b);
        outputBand->SetDescription(sourceBand->GetDescription());

        char** bandMetadata = nullptr;
        for (auto item = sourceBand->GetMetadata(); item && *item; ++item) {
            if (!QString::fromUtf8(*item).startsWith(QStringLiteral("STATISTICS_"))) {
                bandMetadata = CSLAddString(bandMetadata, *item);
            }
        }
        outputBand->SetMetadata(bandMetadata);
        CSLDestroy(bandMetadata);

        const GDALColorInterp colorInterp = sourceBand->GetColorInterpretation();
        outputBand->SetColorInterpretation(
            colorInterp == GCI_PaletteIndex ? GCI_GrayIndex : colorInterp);
        outputBand->SetNoDataValue(kNaN);

        int hasValue = 0;
        const double scale = sourceBand->GetScale(&hasValue);
        if (hasValue) {
            outputBand->SetScale(scale);
        }
        const double offset = sourceBand->GetOffset(&hasValue);
        if (hasValue) {
            outputBand->SetOffset(offset);
        }
        outputBand->SetUnitType(sourceBand->GetUnitType());
    }
    return true;
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

// --- 一阶仿射最小二乘拟合 ---

std::array<double, 2> apply(const std::array<double, 6>& coefficients, double x, double y) {
    return {
        coefficients[0] + coefficients[1] * x + coefficients[2] * y,
        coefficients[3] + coefficients[4] * x + coefficients[5] * y
    };
}

bool normalizeAffinePoints(const std::vector<GeometryPoint>& points, bool inverse,
                           AffineDesign* design, QString* error) {
    const int count = static_cast<int>(points.size());
    if (count < 3) {
        return fail(error, QStringLiteral("一阶仿射至少需要3个不共线控制点。"));
    }

    double meanX = 0;
    double meanY = 0;
    for (const auto& point : points) {
        meanX += inverse ? point.referenceX : point.sourceX;
        meanY += inverse ? point.referenceY : point.sourceY;
    }
    meanX /= count;
    meanY /= count;

    double scaleX = 0;
    double scaleY = 0;
    for (const auto& point : points) {
        scaleX += std::pow((inverse ? point.referenceX : point.sourceX) - meanX, 2);
        scaleY += std::pow((inverse ? point.referenceY : point.sourceY) - meanY, 2);
    }
    scaleX = std::sqrt(scaleX / count);
    scaleY = std::sqrt(scaleY / count);
    if (scaleX < 1e-10 || scaleY < 1e-10) {
        return fail(
            error,
            QStringLiteral("控制点坐标没有足够的二维跨度，请分散选点。"));
    }

    design->n = count;
    design->meanX = meanX;
    design->meanY = meanY;
    design->scaleX = scaleX;
    design->scaleY = scaleY;
    return true;
}

bool orthonormalizeAffineDesign(const std::vector<GeometryPoint>& points, bool inverse,
                                AffineDesign* design, QString* error) {
    const int count = design->n;
    auto& q = design->q;
    q[0].assign(static_cast<std::size_t>(count), 1);
    q[1].resize(static_cast<std::size_t>(count));
    q[2].resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        const double rawX = inverse ? points[idx].referenceX : points[idx].sourceX;
        const double rawY = inverse ? points[idx].referenceY : points[idx].sourceY;
        q[1][idx] = (rawX - design->meanX) / design->scaleX;
        q[2][idx] = (rawY - design->meanY) / design->scaleY;
    }

    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < j; ++i) {
            design->r[i][j] = std::inner_product(q[i].begin(), q[i].end(), q[j].begin(), 0.0);
            for (int k = 0; k < count; ++k) {
                q[j][static_cast<std::size_t>(k)] -=
                    design->r[i][j] * q[i][static_cast<std::size_t>(k)];
            }
        }
        const double normSquared = std::inner_product(
            q[j].begin(), q[j].end(), q[j].begin(), 0.0);
        design->r[j][j] = std::sqrt(normSquared);
        if (design->r[j][j] < std::sqrt(double(count)) * 1e-8) {
            return fail(
                error,
                QStringLiteral("控制点共线或接近共线，不能稳定求解仿射模型。"));
        }
        for (double& value : q[j]) {
            value /= design->r[j][j];
        }
    }
    return true;
}

void solveAffineAxis(const AffineDesign& design, const std::vector<GeometryPoint>& points,
                     bool inverse, int axis, std::array<double, 6>* answer) {
    const int count = design.n;
    double rhs[3]{};
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < count; ++k) {
            const auto& point = points[static_cast<std::size_t>(k)];
            const double value = inverse
                ? (axis == 0 ? point.sourceX : point.sourceY)
                : (axis == 0 ? point.referenceX : point.referenceY);
            rhs[j] += design.q[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] * value;
        }
    }

    double beta[3]{};
    for (int j = 2; j >= 0; --j) {
        for (int k = j + 1; k < 3; ++k) {
            rhs[j] -= design.r[j][k] * beta[k];
        }
        beta[j] = rhs[j] / design.r[j][j];
    }

    const std::size_t base = static_cast<std::size_t>(axis * 3);
    (*answer)[base + 1] = beta[1] / design.scaleX;
    (*answer)[base + 2] = beta[2] / design.scaleY;
    (*answer)[base] = beta[0]
        - beta[1] * design.meanX / design.scaleX
        - beta[2] * design.meanY / design.scaleY;
}

bool solveAffine(const std::vector<GeometryPoint>& points, bool inverse,
                 std::array<double, 6>* answer, QString* error) {
    AffineDesign design;
    if (!normalizeAffinePoints(points, inverse, &design, error)
        || !orthonormalizeAffineDesign(points, inverse, &design, error)) {
        return false;
    }
    for (int axis = 0; axis < 2; ++axis) {
        solveAffineAxis(design, points, inverse, axis, answer);
    }
    const double det = (*answer)[1] * (*answer)[5] - (*answer)[2] * (*answer)[4];
    if (!std::isfinite(det) || std::abs(det) < 1e-14) {
        return fail(error, QStringLiteral("模型退化，仿射变换不可逆。"));
    }
    return true;
}

// --- 像元重采样与分块反向映射（OpenMP 瓦片内并行插值） ---

double cubicWeight(double distance) {
    const double x = std::abs(distance);
    if (x <= 1) {
        return 1.5 * x * x * x - 2.5 * x * x + 1;
    }
    if (x < 2) {
        return -0.5 * x * x * x + 2.5 * x * x - 4 * x + 2;
    }
    return 0;
}

double sample(const RasterWindow& window, double x, double y, GeometryResampling method) {
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return kNaN;
    }
    if (window.width <= 0 || window.height <= 0
        || x < window.x - 3 || y < window.y - 3
        || x > double(window.x) + window.width + 2
        || y > double(window.y) + window.height + 2) {
        return kNaN;
    }

    if (method == GeometryResampling::Nearest) {
        return window.at(int(std::floor(x + 0.5)), int(std::floor(y + 0.5)));
    }

    const int ix = int(std::floor(x));
    const int iy = int(std::floor(y));
    const bool useBicubic = (method == GeometryResampling::Bicubic);
    const int start = useBicubic ? -1 : 0;
    const int end = useBicubic ? 2 : 1;
    double sum = 0;
    double weightSum = 0;
    for (int j = start; j <= end; ++j) {
        for (int i = start; i <= end; ++i) {
            double wx = 0;
            double wy = 0;
            if (useBicubic) {
                wx = cubicWeight(x - ix - i);
                wy = cubicWeight(y - iy - j);
            } else {
                wx = (i == 0) ? (1 - (x - ix)) : (x - ix);
                wy = (j == 0) ? (1 - (y - iy)) : (y - iy);
            }
            const double weight = wx * wy;
            if (std::abs(weight) < 1e-13) {
                continue;
            }
            const double value = window.at(ix + i, iy + j);
            if (!std::isfinite(value)) {
                return kNaN;
            }
            sum += value * weight;
            weightSum += weight;
        }
    }
    return std::abs(weightSum) < 1e-12 ? kNaN : (sum / weightSum);
}

void blockCoordinates(const PixelMapping& mapping, GDALDataset* source,
                      int x, int y, int tileWidth, int tileHeight,
                      std::vector<std::array<double, 2>>* coordinates,
                      int* srcX, int* srcY, int* srcWidth, int* srcHeight) {
    coordinates->resize(std::size_t(tileWidth) * tileHeight);
    const double inf = std::numeric_limits<double>::infinity();
    double minX = inf;
    double minY = inf;
    double maxX = -inf;
    double maxY = -inf;
    const int sourceW = source->GetRasterXSize();
    const int sourceH = source->GetRasterYSize();

#ifdef _OPENMP
#pragma omp parallel if (tileWidth * tileHeight >= 2048)
    {
        double localMinX = inf;
        double localMinY = inf;
        double localMaxX = -inf;
        double localMaxY = -inf;
#pragma omp for schedule(static)
        for (int j = 0; j < tileHeight; ++j) {
            for (int i = 0; i < tileWidth; ++i) {
                const auto sourcePos = mapping(x + i, y + j);
                (*coordinates)[std::size_t(j) * tileWidth + i] = sourcePos;
                if (!std::isfinite(sourcePos[0]) || !std::isfinite(sourcePos[1])
                    || sourcePos[0] < -2 || sourcePos[1] < -2
                    || sourcePos[0] > sourceW + 1
                    || sourcePos[1] > sourceH + 1) {
                    continue;
                }
                localMinX = std::min(localMinX, sourcePos[0]);
                localMaxX = std::max(localMaxX, sourcePos[0]);
                localMinY = std::min(localMinY, sourcePos[1]);
                localMaxY = std::max(localMaxY, sourcePos[1]);
            }
        }
#pragma omp critical
        {
            minX = std::min(minX, localMinX);
            maxX = std::max(maxX, localMaxX);
            minY = std::min(minY, localMinY);
            maxY = std::max(maxY, localMaxY);
        }
    }
#else
    for (int j = 0; j < tileHeight; ++j) {
        for (int i = 0; i < tileWidth; ++i) {
            const auto sourcePos = mapping(x + i, y + j);
            (*coordinates)[std::size_t(j) * tileWidth + i] = sourcePos;
            if (!std::isfinite(sourcePos[0]) || !std::isfinite(sourcePos[1])
                || sourcePos[0] < -2 || sourcePos[1] < -2
                || sourcePos[0] > sourceW + 1
                || sourcePos[1] > sourceH + 1) {
                continue;
            }
            minX = std::min(minX, sourcePos[0]);
            maxX = std::max(maxX, sourcePos[0]);
            minY = std::min(minY, sourcePos[1]);
            maxY = std::max(maxY, sourcePos[1]);
        }
    }
#endif

    *srcX = 0;
    *srcY = 0;
    *srcWidth = 0;
    *srcHeight = 0;
    if (std::isfinite(minX)) {
        *srcX = std::max(0, int(std::floor(minX)) - 2);
        *srcY = std::max(0, int(std::floor(minY)) - 2);
        const int right = std::min(sourceW, int(std::ceil(maxX)) + 3);
        const int bottom = std::min(sourceH, int(std::ceil(maxY)) + 3);
        *srcWidth = std::max(0, right - *srcX);
        *srcHeight = std::max(0, bottom - *srcY);
    }
}

bool resampleBlock(GDALDataset* source, GDALDataset* output,
                   int x, int y, int tileWidth, int tileHeight,
                   const std::vector<std::array<double, 2>>& coordinates,
                   int srcX, int srcY, int srcWidth, int srcHeight,
                   GeometryResampling method, std::uint64_t* validPixels, QString* error) {
    const std::ptrdiff_t pixelCount = static_cast<std::ptrdiff_t>(coordinates.size());
    for (int b = 1; b <= source->GetRasterCount(); ++b) {
        RasterWindow window;
        if (!readWindow(source->GetRasterBand(b), srcX, srcY, srcWidth, srcHeight,
                        &window, error)) {
            return false;
        }
        std::vector<double> pixels(coordinates.size(), kNaN);
        std::uint64_t bandValid = 0;
#ifdef _OPENMP
#pragma omp parallel if (pixelCount >= 2048)
        {
            std::uint64_t localValid = 0;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < pixelCount; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                pixels[idx] = sample(window, coordinates[idx][0], coordinates[idx][1], method);
                if (b == 1 && std::isfinite(pixels[idx])) {
                    ++localValid;
                }
            }
            if (b == 1 && localValid > 0) {
#pragma omp critical
                {
                    bandValid += localValid;
                }
            }
        }
#else
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = sample(window, coordinates[i][0], coordinates[i][1], method);
            if (b == 1 && std::isfinite(pixels[i])) {
                ++bandValid;
            }
        }
#endif
        *validPixels += bandValid;
        const CPLErr writeStatus = output->GetRasterBand(b)->RasterIO(
            GF_Write, x, y, tileWidth, tileHeight,
            pixels.data(), tileWidth, tileHeight, GDT_Float64, 0, 0);
        if (writeStatus != CE_None) {
            return fail(error, QStringLiteral("写入重采样结果失败。"));
        }
    }
    return true;
}

bool commitWarpOutput(Dataset* output, PendingOutput* pending,
                      const GeometryProgress& progress, QString* error) {
    if ((*output)->FlushCache() != CE_None) {
        return fail(error, QStringLiteral("结果刷新到磁盘失败。"));
    }
    output->reset();
    if (!keepGoing(progress, 1, error)) {
        return false;
    }
    return pending->commit(error);
}

bool warpMapped(GDALDataset* source, int width, int height, const double* transform,
                const OGRSpatialReference* srs, const QString& outputPath,
                GeometryResampling method, const PixelMapping& mapping,
                const QString& provenance, QString* summary, QString* error,
                const GeometryProgress& progress) {
    if (width <= 0 || height <= 0 || std::uint64_t(width) * height > 2000000000ULL) {
        return fail(
            error,
            QStringLiteral("输出网格为空或超过20亿像元，请增大输出分辨率。"));
    }
    for (int b = 1; b <= source->GetRasterCount(); ++b) {
        if (GDALDataTypeIsComplex(source->GetRasterBand(b)->GetRasterDataType())) {
            return fail(error, QStringLiteral("几何处理暂不支持复数波段。"));
        }
    }

    PendingOutput pending(outputPath);
    const GDALDataType firstBandType = source->GetRasterBand(1)->GetRasterDataType();
    const GDALDataType outputType = (firstBandType == GDT_Float64) ? GDT_Float64 : GDT_Float32;
    Dataset output(nullptr, GDALClose);
    if (!createWarpOutput(source, width, height, outputType, transform, srs,
                          provenance, &pending, &output, error)) {
        return false;
    }

    const int tileSize = 128;
    const std::uint64_t tilesX = std::uint64_t((width + tileSize - 1) / tileSize);
    const std::uint64_t tilesY = std::uint64_t((height + tileSize - 1) / tileSize);
    const std::uint64_t totalTiles = tilesX * tilesY;
    std::uint64_t doneTiles = 0;
    std::uint64_t validPixels = 0;

    for (int y = 0; y < height; y += tileSize) {
        for (int x = 0; x < width; x += tileSize) {
            if (!keepGoing(progress, double(doneTiles) / totalTiles, error)) {
                return false;
            }
            const int tileWidth = std::min(tileSize, width - x);
            const int tileHeight = std::min(tileSize, height - y);
            std::vector<std::array<double, 2>> coordinates;
            int srcX = 0;
            int srcY = 0;
            int srcWidth = 0;
            int srcHeight = 0;
            blockCoordinates(
                mapping, source, x, y, tileWidth, tileHeight,
                &coordinates, &srcX, &srcY, &srcWidth, &srcHeight);
            if (!resampleBlock(
                    source, output.get(), x, y, tileWidth, tileHeight,
                    coordinates, srcX, srcY, srcWidth, srcHeight,
                    method, &validPixels, error)) {
                return false;
            }
            ++doneTiles;
        }
    }

    if (validPixels == 0) {
        return fail(
            error,
            QStringLiteral("结果没有有效像元，请检查控制点、覆盖范围或相机参数。"));
    }
    if (!commitWarpOutput(&output, &pending, progress, error)) {
        return false;
    }
    if (summary) {
        *summary = QStringLiteral("%1\n输出：%2 × %3，%4波段，%5，有效像元%6（首波段）；无效区域为NaN。\n%7")
            .arg(provenance)
            .arg(width)
            .arg(height)
            .arg(source->GetRasterCount())
            .arg(outputType == GDT_Float64
                     ? QStringLiteral("Float64")
                     : QStringLiteral("Float32"))
            .arg(validPixels)
            .arg(outputPath);
    }
    return true;
}

// --- 自动配准（预对齐 → Harris 角点 → NCC 双向匹配 → RANSAC 剔除） ---

bool makeThumbnail(GDALDataset* dataset, Thumbnail* thumbnail, QString* error) {
    const int fullWidth = dataset->GetRasterXSize();
    const int fullHeight = dataset->GetRasterYSize();
    const double factor = std::min(1.0, 1000.0 / std::max(fullWidth, fullHeight));
    thumbnail->width = std::max(1, int(fullWidth * factor));
    thumbnail->height = std::max(1, int(fullHeight * factor));
    thumbnail->sx = double(fullWidth) / thumbnail->width;
    thumbnail->sy = double(fullHeight) / thumbnail->height;
    thumbnail->values.resize(std::size_t(thumbnail->width) * thumbnail->height);

    auto* band = dataset->GetRasterBand(1);
    if (GDALDataTypeIsComplex(band->GetRasterDataType())) {
        return fail(error, QStringLiteral("自动配准不支持复数波段。"));
    }
    const CPLErr readStatus = band->RasterIO(
        GF_Read, 0, 0, fullWidth, fullHeight,
        thumbnail->values.data(), thumbnail->width, thumbnail->height,
        GDT_Float64, 0, 0);
    if (readStatus != CE_None) {
        return fail(error, QStringLiteral("自动配准缩略图读取失败。"));
    }

    std::vector<GByte> masks;
    if ((band->GetMaskFlags() & GMF_ALL_VALID) == 0) {
        masks.resize(thumbnail->values.size());
        const CPLErr maskStatus = band->GetMaskBand()->RasterIO(
            GF_Read, 0, 0, fullWidth, fullHeight,
            masks.data(), thumbnail->width, thumbnail->height,
            GDT_Byte, 0, 0);
        if (maskStatus != CE_None) {
            return fail(error, QStringLiteral("自动配准掩膜读取失败。"));
        }
    }

    int hasNoData = 0;
    const double noDataValue = band->GetNoDataValue(&hasNoData);
    double mean = 0;
    std::size_t validCount = 0;
    for (std::size_t i = 0; i < thumbnail->values.size(); ++i) {
        double& value = thumbnail->values[i];
        const bool invalid = !std::isfinite(value)
            || (hasNoData && value == noDataValue)
            || (!masks.empty() && !masks[i]);
        if (invalid) {
            value = kNaN;
        } else {
            mean += value;
            ++validCount;
        }
    }
    if (validCount < 100) {
        return fail(error, QStringLiteral("有效像元太少，不能自动配准。"));
    }

    mean /= validCount;
    double variance = 0;
    for (double value : thumbnail->values) {
        if (std::isfinite(value)) {
            variance += (value - mean) * (value - mean);
        }
    }
    const double scale = std::sqrt(variance / validCount);
    if (scale < 1e-12) {
        return fail(error, QStringLiteral("影像为常数或纹理不足，不能自动配准。"));
    }
    for (double& value : thumbnail->values) {
        if (std::isfinite(value)) {
            value = (value - mean) / scale;
        }
    }
    return true;
}

double ncc(const Thumbnail& first, const Thumbnail& second,
           int ax, int ay, int bx, int by, int radius) {
    double s1 = 0;
    double s2 = 0;
    double s11 = 0;
    double s22 = 0;
    double s12 = 0;
    int count = 0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const double a = first.at(ax + x, ay + y);
            const double b = second.at(bx + x, by + y);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                return -2;
            }
            s1 += a;
            s2 += b;
            s11 += a * a;
            s22 += b * b;
            s12 += a * b;
            ++count;
        }
    }
    const double varProduct = (s11 - s1 * s1 / count) * (s22 - s2 * s2 / count);
    const double denominator = std::sqrt(std::max(0.0, varProduct));
    if (denominator < 1e-10) {
        return -2;
    }
    return (s12 - s1 * s2 / count) / denominator;
}

std::vector<Corner> harrisCorners(const Thumbnail& image, int maximumPoints) {
    std::vector<Corner> candidates;
    double maximum = 0;
    for (int y = 8; y < image.height - 8; y += 2) {
        for (int x = 8; x < image.width - 8; x += 2) {
            double xx = 0;
            double yy = 0;
            double xy = 0;
            bool valid = true;
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    const double gx = (image.at(x + i + 1, y + j)
                                       - image.at(x + i - 1, y + j)) * 0.5;
                    const double gy = (image.at(x + i, y + j + 1)
                                       - image.at(x + i, y + j - 1)) * 0.5;
                    if (!std::isfinite(gx) || !std::isfinite(gy)) {
                        valid = false;
                        continue;
                    }
                    xx += gx * gx;
                    yy += gy * gy;
                    xy += gx * gy;
                }
            }
            const double response = xx * yy - xy * xy - 0.04 * (xx + yy) * (xx + yy);
            if (valid && response > 0) {
                candidates.push_back({x, y, response});
                maximum = std::max(maximum, response);
            }
        }
    }

    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const auto& a, const auto& b) {
            return a.response > b.response;
        });

    std::vector<Corner> result;
    for (const auto& candidate : candidates) {
        if (candidate.response < maximum * 0.005
            || result.size() >= std::size_t(maximumPoints)) {
            break;
        }
        bool near = false;
        for (const auto& kept : result) {
            if (std::hypot(double(candidate.x - kept.x), double(candidate.y - kept.y)) < 16) {
                near = true;
                break;
            }
        }
        if (!near) {
            result.push_back(candidate);
        }
    }
    return result;
}

bool prepareAutoAlignment(GDALDataset* source, GDALDataset* reference,
                          const GeometryProgress& progress, AutoAlignment* alignment,
                          QString* error) {
    double sourceGeoTransform[6];
    if (!source->GetSpatialRef()
        || !reference->GetSpatialRef()
        || source->GetGeoTransform(sourceGeoTransform) != CE_None
        || reference->GetGeoTransform(alignment->referenceTransform) != CE_None
        || !GDALInvGeoTransform(sourceGeoTransform, alignment->sourceInverse)) {
        return fail(
            error,
            QStringLiteral("自动配准需要两幅影像具有真实空间参考和可逆地理变换；请改用人工同名点。"));
    }

    OGRSpatialReference refSrs(*reference->GetSpatialRef());
    OGRSpatialReference srcSrs(*source->GetSpatialRef());
    refSrs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    srcSrs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    alignment->transform.reset(OGRCreateCoordinateTransformation(&refSrs, &srcSrs));
    if (!alignment->transform) {
        return fail(error, QStringLiteral("两幅影像坐标系之间不能建立转换。"));
    }
    if (!makeThumbnail(source, &alignment->src, error)
        || !makeThumbnail(reference, &alignment->ref, error)) {
        return false;
    }

    const Thumbnail& ref = alignment->ref;
    const Thumbnail& src = alignment->src;
    Thumbnail& aligned = alignment->aligned;
    aligned.width = ref.width;
    aligned.height = ref.height;
    aligned.values.assign(ref.values.size(), kNaN);

    std::size_t overlapCount = 0;
    for (int y = 0; y < ref.height; ++y) {
        if (y % 16 == 0 && !keepGoing(progress, 0.15 * double(y) / ref.height, error)) {
            return false;
        }
        for (int x = 0; x < ref.width; ++x) {
            const auto sourcePos = alignment->referenceToSource(
                (x + 0.5) * ref.sx - 0.5,
                (y + 0.5) * ref.sy - 0.5);
            const double value = src.interpolate(
                (sourcePos[0] + 0.5) / src.sx - 0.5,
                (sourcePos[1] + 0.5) / src.sy - 0.5);
            aligned.values[std::size_t(y) * ref.width + x] = value;
            if (std::isfinite(value)) {
                ++overlapCount;
            }
        }
    }
    if (overlapCount < 1000) {
        return fail(
            error,
            QStringLiteral("空间参考预测的有效重叠区域不足，无法可靠自动配准。"));
    }
    return true;
}

bool matchOneCorner(const AutoAlignment& alignment, const Corner& corner,
                    const GeometryAutoOptions& options, const GeometryProgress& progress,
                    double progressValue, GeometryPoint* point, bool* accepted, QString* error) {
    const Thumbnail& ref = alignment.ref;
    const int searchRadius = options.searchRadius;
    double bestScore = -2;
    int bestX = 0;
    int bestY = 0;
    std::vector<Corner> scores;

    for (int dy = -searchRadius; dy <= searchRadius; ++dy) {
        if (!keepGoing(progress, progressValue, error)) {
            return false;
        }
        for (int dx = -searchRadius; dx <= searchRadius; ++dx) {
            const int candidateX = corner.x + dx;
            const int candidateY = corner.y + dy;
            const double score = ncc(
                ref, alignment.aligned,
                corner.x, corner.y, candidateX, candidateY, options.patchRadius);
            scores.push_back({candidateX, candidateY, score});
            if (score > bestScore) {
                bestScore = score;
                bestX = candidateX;
                bestY = candidateY;
            }
        }
    }

    double secondBestScore = -2;
    for (const auto& candidate : scores) {
        if (std::abs(candidate.x - bestX) > 2 || std::abs(candidate.y - bestY) > 2) {
            secondBestScore = std::max(secondBestScore, candidate.response);
        }
    }
    if (bestScore < options.minimumCorrelation || bestScore - secondBestScore < 0.06) {
        return true;
    }

    double reverseBest = -2;
    int reverseX = 0;
    int reverseY = 0;
    for (int dy = -searchRadius; dy <= searchRadius; ++dy) {
        if (!keepGoing(progress, progressValue, error)) {
            return false;
        }
        for (int dx = -searchRadius; dx <= searchRadius; ++dx) {
            const double score = ncc(
                alignment.aligned, ref,
                bestX, bestY, bestX + dx, bestY + dy, options.patchRadius);
            if (score > reverseBest) {
                reverseBest = score;
                reverseX = bestX + dx;
                reverseY = bestY + dy;
            }
        }
    }
    if (std::hypot(double(reverseX - corner.x), double(reverseY - corner.y)) > 1.5) {
        return true;
    }

    const auto sourcePos = alignment.referenceToSource(
        (bestX + 0.5) * ref.sx - 0.5,
        (bestY + 0.5) * ref.sy - 0.5);
    *point = {
        sourcePos[0],
        sourcePos[1],
        (corner.x + 0.5) * ref.sx - 0.5,
        (corner.y + 0.5) * ref.sy - 0.5,
        false
    };
    *accepted = true;
    return true;
}

bool matchCorners(const AutoAlignment& alignment, const std::vector<Corner>& corners,
                  const GeometryAutoOptions& options, const GeometryProgress& progress,
                  std::vector<GeometryPoint>* matches, QString* error) {
    const std::size_t denominator = std::max<std::size_t>(1, corners.size());
    for (std::size_t k = 0; k < corners.size(); ++k) {
        const double progressValue = 0.15 + 0.7 * double(k) / denominator;
        if (!keepGoing(progress, progressValue, error)) {
            return false;
        }
        GeometryPoint point;
        bool accepted = false;
        if (!matchOneCorner(alignment, corners[k], options, progress, progressValue,
                            &point, &accepted, error)) {
            return false;
        }
        if (accepted) {
            matches->push_back(point);
        }
    }
    return true;
}

bool estimateRansacInliers(const std::vector<GeometryPoint>& matches, const Thumbnail& ref,
                           const GeometryAutoOptions& options, const GeometryProgress& progress,
                           std::vector<GeometryPoint>* inliers, double* threshold,
                           QString* error) {
    std::mt19937 rng(314159);
    const double pixelThreshold = options.ransacThreshold * std::max(ref.sx, ref.sy);
    for (int iteration = 0; iteration < 500; ++iteration) {
        if (iteration % 25 == 0
            && !keepGoing(progress, 0.85 + 0.1 * iteration / 500, error)) {
            return false;
        }
        const auto i = rng() % matches.size();
        const auto j = rng() % matches.size();
        const auto k = rng() % matches.size();
        if (i == j || j == k || i == k) {
            continue;
        }
        std::array<double, 6> candidate;
        if (!solveAffine({matches[i], matches[j], matches[k]}, false, &candidate, nullptr)) {
            continue;
        }
        std::vector<GeometryPoint> accepted;
        for (const auto& match : matches) {
            const auto predicted = apply(candidate, match.sourceX, match.sourceY);
            const double dist = std::hypot(
                predicted[0] - match.referenceX,
                predicted[1] - match.referenceY);
            if (dist <= pixelThreshold) {
                accepted.push_back(match);
            }
        }
        if (accepted.size() > inliers->size()) {
            *inliers = std::move(accepted);
        }
    }
    *threshold = pixelThreshold;
    if (inliers->size() < 6 || inliers->size() * 2 < matches.size()) {
        return fail(
            error,
            QStringLiteral("鲁棒检验未得到至少6组且占比过半的一致匹配，请人工选点。"));
    }
    return true;
}

bool checkMatchCoverage(const std::vector<GeometryPoint>& inliers, GDALDataset* reference,
                        QString* error) {
    double minX = reference->GetRasterXSize();
    double maxX = 0;
    double minY = reference->GetRasterYSize();
    double maxY = 0;
    for (const auto& inlier : inliers) {
        minX = std::min(minX, inlier.referenceX);
        maxX = std::max(maxX, inlier.referenceX);
        minY = std::min(minY, inlier.referenceY);
        maxY = std::max(maxY, inlier.referenceY);
    }
    if ((maxX - minX) < reference->GetRasterXSize() * 0.15
        || (maxY - minY) < reference->GetRasterYSize() * 0.15) {
        return fail(
            error,
            QStringLiteral("可信匹配点覆盖范围不足，请在影像不同区域补充人工同名点。"));
    }
    return true;
}

// --- 无人机单像共线方程平面粗校正 ---

bool buildUavCamera(const UavPlaneParameters& params, GDALDataset* source,
                    OGRSpatialReference* target, UavCameraModel* camera, QString* error) {
    const int zone = std::clamp(int(std::floor((params.longitude + 180) / 6)) + 1, 1, 60);
    OGRSpatialReference wgs84;
    wgs84.importFromEPSG(4326);
    target->importFromEPSG((params.latitude >= 0 ? 32600 : 32700) + zone);
    wgs84.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    target->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);

    std::unique_ptr<OGRCoordinateTransformation, decltype(&OCTDestroyCoordinateTransformation)>
        coordTransform(
            OGRCreateCoordinateTransformation(&wgs84, target),
            OCTDestroyCoordinateTransformation);
    double east = params.longitude;
    double north = params.latitude;
    if (!coordTransform || !coordTransform->Transform(1, &east, &north)) {
        return fail(error, QStringLiteral("无人机POS经纬度转换到UTM失败。"));
    }

    const double omega = params.omegaDegrees * kPi / 180;
    const double phi = params.phiDegrees * kPi / 180;
    const double kappa = params.kappaDegrees * kPi / 180;
    const double cosOmega = std::cos(omega);
    const double sinOmega = std::sin(omega);
    const double cosPhi = std::cos(phi);
    const double sinPhi = std::sin(phi);
    const double cosKappa = std::cos(kappa);
    const double sinKappa = std::sin(kappa);

    camera->zone = zone;
    camera->east = east;
    camera->north = north;
    camera->r = {
        cosKappa * cosPhi,
        cosKappa * sinPhi * sinOmega - sinKappa * cosOmega,
        cosKappa * sinPhi * cosOmega + sinKappa * sinOmega,
        sinKappa * cosPhi,
        sinKappa * sinPhi * sinOmega + cosKappa * cosOmega,
        sinKappa * sinPhi * cosOmega - cosKappa * sinOmega,
        -sinPhi,
        cosPhi * sinOmega,
        cosPhi * cosOmega
    };
    camera->width = source->GetRasterXSize();
    camera->height = source->GetRasterYSize();
    return true;
}

std::array<double, 2> uavGroundPoint(const UavCameraModel& camera,
                                     const UavPlaneParameters& params,
                                     double x, double y) {
    const double u = (x + 0.5 - camera.width / 2) * params.sensorWidthMm / camera.width;
    const double v = -(y + 0.5 - camera.height / 2) * params.sensorHeightMm / camera.height;
    const double dx = camera.r[0] * u + camera.r[1] * v - camera.r[2] * params.focalLengthMm;
    const double dy = camera.r[3] * u + camera.r[4] * v - camera.r[5] * params.focalLengthMm;
    const double dz = camera.r[6] * u + camera.r[7] * v - camera.r[8] * params.focalLengthMm;
    if (dz >= -1e-9) {
        return {kNaN, kNaN};
    }
    const double scale = (params.groundHeight - params.cameraHeight) / dz;
    return {camera.east + scale * dx, camera.north + scale * dy};
}

bool uavGroundBounds(const UavCameraModel& camera, const UavPlaneParameters& params,
                     double* minX, double* maxX, double* minY, double* maxY, QString* error) {
    const double inf = std::numeric_limits<double>::infinity();
    *minX = inf;
    *maxX = -inf;
    *minY = inf;
    *maxY = -inf;
    for (double y : {-0.5, camera.height - 0.5}) {
        for (double x : {-0.5, camera.width - 0.5}) {
            const auto groundPos = uavGroundPoint(camera, params, x, y);
            if (!std::isfinite(groundPos[0])) {
                return fail(
                    error,
                    QStringLiteral("相机角度使部分视线不能与地面平面相交。"));
            }
            *minX = std::min(*minX, groundPos[0]);
            *maxX = std::max(*maxX, groundPos[0]);
            *minY = std::min(*minY, groundPos[1]);
            *maxY = std::max(*maxY, groundPos[1]);
        }
    }
    return true;
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

bool fitAffinePoints(const std::vector<GeometryPoint>& points, AffineGeometry* model,
                     QString* error) {
    if (error) {
        error->clear();
    }
    if (!model) {
        return fail(error, QStringLiteral("模型输出为空。"));
    }

    std::vector<GeometryPoint> controlPoints;
    for (const auto& point : points) {
        if (!std::isfinite(point.sourceX)
            || !std::isfinite(point.sourceY)
            || !std::isfinite(point.referenceX)
            || !std::isfinite(point.referenceY)) {
            return fail(error, QStringLiteral("同名点含空值、无穷值或非数值。"));
        }
        if (!point.checkPoint) {
            controlPoints.push_back(point);
        }
    }

    AffineGeometry result;
    if (!solveAffine(controlPoints, false, &result.forward, error)
        || !solveAffine(controlPoints, true, &result.inverse, error)) {
        return false;
    }

    result.controlCount = int(controlPoints.size());
    result.checkCount = int(points.size() - controlPoints.size());
    double controlSquared = 0;
    double checkSquared = 0;
    double inverseSquared = 0;
    for (const auto& point : points) {
        const auto predicted = apply(result.forward, point.sourceX, point.sourceY);
        GeometryResidual residual{
            predicted[0] - point.referenceX,
            predicted[1] - point.referenceY,
            0,
            point.checkPoint
        };
        residual.length = std::hypot(residual.dx, residual.dy);
        result.residuals.push_back(residual);
        if (point.checkPoint) {
            checkSquared += residual.length * residual.length;
        } else {
            controlSquared += residual.length * residual.length;
            const auto predictedSource = apply(result.inverse, point.referenceX, point.referenceY);
            inverseSquared += std::pow(predictedSource[0] - point.sourceX, 2)
                + std::pow(predictedSource[1] - point.sourceY, 2);
        }
    }

    result.controlRmse = std::sqrt(controlSquared / result.controlCount);
    result.inverseControlRmse = std::sqrt(inverseSquared / result.controlCount);
    result.checkRmse = result.checkCount ? std::sqrt(checkSquared / result.checkCount) : kNaN;
    *model = std::move(result);
    return true;
}

QString affineGeometrySummary(const AffineGeometry& model) {
    const QString checkText = model.checkCount
        ? QString::number(model.checkRmse, 'g', 8)
        : QStringLiteral("未提供，不能作为独立精度");
    return QStringLiteral("一阶仿射：%1个控制点，%2个独立检查点。\n控制点正向RMSE=%3参考像元，逆向RMSE=%4源像元；检查点RMSE=%5参考像元。\n参考列=%6 + %7×源列 + %8×源行\n参考行=%9 + %10×源列 + %11×源行")
        .arg(model.controlCount)
        .arg(model.checkCount)
        .arg(model.controlRmse, 0, 'g', 8)
        .arg(model.inverseControlRmse, 0, 'g', 8)
        .arg(checkText)
        .arg(model.forward[0], 0, 'g', 10)
        .arg(model.forward[1], 0, 'g', 10)
        .arg(model.forward[2], 0, 'g', 10)
        .arg(model.forward[3], 0, 'g', 10)
        .arg(model.forward[4], 0, 'g', 10)
        .arg(model.forward[5], 0, 'g', 10);
}

bool resampleAffineRaster(const QString& sourcePath, const QString& referencePath,
                          const QString& outputPath, const AffineGeometry& model,
                          GeometryResampling interpolation, QString* summary,
                          QString* error, GeometryProgress progress) {
    if (!outputAllowed(outputPath, {sourcePath, referencePath}, error)) {
        return false;
    }
    auto source = openRaster(sourcePath);
    auto reference = openRaster(referencePath);
    if (!source || !reference) {
        return fail(error, QStringLiteral("无法只读打开源影像或参考影像。"));
    }
    if (model.controlCount < 3) {
        return fail(error, QStringLiteral("请先用至少3个控制点拟合模型。"));
    }

    double transform[6]{};
    const bool hasTransform = (reference->GetGeoTransform(transform) == CE_None);
    const QString provenance =
        QStringLiteral("人工/自动同名点仿射校正；输出采用参考影像网格。\n")
        + affineGeometrySummary(model);
    return warpMapped(
        source.get(),
        reference->GetRasterXSize(),
        reference->GetRasterYSize(),
        hasTransform ? transform : nullptr,
        reference->GetSpatialRef(),
        outputPath,
        interpolation,
        [model](double x, double y) { return apply(model.inverse, x, y); },
        provenance,
        summary,
        error,
        progress);
}

bool automaticRegistration(const QString& sourcePath, const QString& referencePath,
                           std::vector<GeometryPoint>* points, AffineGeometry* model,
                           QString* summary, QString* error, GeometryProgress progress,
                           GeometryAutoOptions options) {
    if (!points || !model) {
        return fail(error, QStringLiteral("自动配准结果容器为空。"));
    }
    const bool invalidOptions = options.maximumPoints < 6
        || options.maximumPoints > 1000
        || options.searchRadius < 1
        || options.searchRadius > 128
        || options.patchRadius < 2
        || options.patchRadius > 12
        || !std::isfinite(options.minimumCorrelation)
        || options.minimumCorrelation < 0.5
        || options.minimumCorrelation > 1
        || !std::isfinite(options.ransacThreshold)
        || options.ransacThreshold <= 0;
    if (invalidOptions) {
        return fail(error, QStringLiteral("自动配准参数超出允许范围。"));
    }
    auto source = openRaster(sourcePath);
    auto reference = openRaster(referencePath);
    if (!source || !reference) {
        return fail(error, QStringLiteral("无法打开自动配准输入。"));
    }

    AutoAlignment alignment;
    if (!prepareAutoAlignment(source.get(), reference.get(), progress, &alignment, error)) {
        return false;
    }

    const auto corners = harrisCorners(alignment.ref, options.maximumPoints);
    std::vector<GeometryPoint> matches;
    if (!matchCorners(alignment, corners, options, progress, &matches, error)) {
        return false;
    }
    if (matches.size() < 6) {
        return fail(
            error,
            QStringLiteral("仅找到%1组可信匹配，少于6组。纹理、尺度或光谱差异过大，请人工选点。未生成配准结果。")
                .arg(matches.size()));
    }

    std::vector<GeometryPoint> inliers;
    double threshold = 0;
    if (!estimateRansacInliers(matches, alignment.ref, options, progress,
                               &inliers, &threshold, error)) {
        return false;
    }
    if (!checkMatchCoverage(inliers, reference.get(), error)) {
        return false;
    }

    AffineGeometry fitted;
    if (!fitAffinePoints(inliers, &fitted, error)) {
        return false;
    }
    if (fitted.controlRmse > threshold) {
        return fail(error, QStringLiteral("自动配准残差超过阈值，未采用模型。"));
    }

    *points = std::move(inliers);
    *model = fitted;
    if (summary) {
        *summary = QStringLiteral("Harris/NCC自动匹配：%1组候选，RANSAC后%2组；缩略图比例%3×%4；阈值%5参考像元。自动匹配精度受缩略图分辨率限制，请用独立检查点复核。\n%6")
            .arg(matches.size())
            .arg(points->size())
            .arg(alignment.ref.sx)
            .arg(alignment.ref.sy)
            .arg(threshold)
            .arg(affineGeometrySummary(fitted));
    }
    return keepGoing(progress, 1, error);
}

bool loadUavPos(const QString& path, const QString& imagePath,
                UavPlaneParameters* params, QString* error) {
    if (!params) {
        return fail(error, QStringLiteral("相机参数输出为空。"));
    }
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return fail(error, QStringLiteral("不能读取POS文本。"));
    }

    const QRegularExpression digits(QStringLiteral("(\\d+)$"));
    const auto match = digits.match(QFileInfo(imagePath).completeBaseName());
    if (!match.hasMatch()) {
        return fail(error, QStringLiteral("影像文件名末尾没有可匹配POS的编号。"));
    }

    // 按影像文件名末尾编号定位 POS 行；最后三列依次按 ω、φ、κ 姿态角解析。
    const int targetId = match.captured(1).toInt();
    QTextStream stream(&file);
    while (!stream.atEnd()) {
        const QString line = stream.readLine().trimmed();
        if (line.isEmpty() || line.startsWith('#')) {
            continue;
        }
        const auto fields = line.split(
            QRegularExpression(QStringLiteral("[\\s,]+")),
            Qt::SkipEmptyParts);
        if (fields.size() < 7 || fields[0].toInt() != targetId) {
            continue;
        }
        double values[6];
        for (int i = 0; i < 6; ++i) {
            bool ok = false;
            values[i] = fields[i + 1].toDouble(&ok);
            if (!ok || !std::isfinite(values[i])) {
                return fail(error, QStringLiteral("POS行包含无效数值。"));
            }
        }
        params->longitude = values[0];
        params->latitude = values[1];
        params->cameraHeight = values[2];
        params->omegaDegrees = values[3];
        params->phiDegrees = values[4];
        params->kappaDegrees = values[5];
        return true;
    }
    return fail(error, QStringLiteral("POS文件中找不到影像编号%1。").arg(targetId));
}

bool correctUavPlane(const QString& sourcePath, const QString& outputPath,
                     const UavPlaneParameters& parameters, GeometryResampling interpolation,
                     QString* summary, QString* error, GeometryProgress progress) {
    if (!outputAllowed(outputPath, {sourcePath}, error)) {
        return false;
    }
    const std::array<double, 12> scalarParams{
        parameters.longitude,
        parameters.latitude,
        parameters.cameraHeight,
        parameters.groundHeight,
        parameters.omegaDegrees,
        parameters.phiDegrees,
        parameters.kappaDegrees,
        parameters.sensorWidthMm,
        parameters.sensorHeightMm,
        parameters.focalLengthMm,
        parameters.outputResolution,
        0
    };
    for (double value : scalarParams) {
        if (!std::isfinite(value)) {
            return fail(error, QStringLiteral("相机参数必须为有限数值。"));
        }
    }
    const bool outOfRange = std::abs(parameters.longitude) > 180
        || std::abs(parameters.latitude) >= 84
        || parameters.latitude <= -80
        || parameters.cameraHeight <= parameters.groundHeight
        || parameters.sensorWidthMm <= 0
        || parameters.sensorHeightMm <= 0
        || parameters.focalLengthMm <= 0
        || parameters.outputResolution < 0;
    if (outOfRange) {
        return fail(
            error,
            QStringLiteral("经纬度、航高、地面高程、焦距、传感器或分辨率参数无效；相机必须高于地面。"));
    }

    auto source = openRaster(sourcePath);
    if (!source) {
        return fail(error, QStringLiteral("不能打开无人机影像。"));
    }
    OGRSpatialReference target;
    UavCameraModel camera;
    if (!buildUavCamera(parameters, source.get(), &target, &camera, error)) {
        return false;
    }
    double minX = 0;
    double maxX = 0;
    double minY = 0;
    double maxY = 0;
    if (!uavGroundBounds(camera, parameters, &minX, &maxX, &minY, &maxY, error)) {
        return false;
    }

    const double resolution = parameters.outputResolution > 0
        ? parameters.outputResolution
        : (parameters.cameraHeight - parameters.groundHeight)
              * parameters.sensorWidthMm
              / (parameters.focalLengthMm * camera.width);
    if ((maxX - minX) / resolution > 100000 || (maxY - minY) / resolution > 100000) {
        return fail(
            error,
            QStringLiteral("输出尺寸超过100000像元，请增大地面分辨率。"));
    }
    const int outputWidth = std::max(1, int(std::ceil((maxX - minX) / resolution)));
    const int outputHeight = std::max(1, int(std::ceil((maxY - minY) / resolution)));
    double geoTransform[6]{minX, resolution, 0, maxY, 0, -resolution};

    auto inverseProjection = [minX, maxY, resolution, camera, parameters](
                                 double x, double y) -> std::array<double, 2> {
        const double dx = minX + (x + 0.5) * resolution - camera.east;
        const double dy = maxY - (y + 0.5) * resolution - camera.north;
        const double dz = parameters.groundHeight - parameters.cameraHeight;
        const double cx = camera.r[0] * dx + camera.r[3] * dy + camera.r[6] * dz;
        const double cy = camera.r[1] * dx + camera.r[4] * dy + camera.r[7] * dz;
        const double cz = camera.r[2] * dx + camera.r[5] * dy + camera.r[8] * dz;
        if (cz >= -1e-9) {
            return {kNaN, kNaN};
        }
        return {
            -parameters.focalLengthMm * cx / cz * camera.width / parameters.sensorWidthMm
                + camera.width / 2 - 0.5,
            parameters.focalLengthMm * cy / cz * camera.height / parameters.sensorHeightMm
                + camera.height / 2 - 0.5
        };
    };
    const QString provenance =
        QStringLiteral("无人机共线方程平面粗校正：WGS84/UTM%1，地面高程%2米，像元%3米。\n姿态约定Rz(κ)Ry(φ)Rx(ω)；未使用DEM或镜头畸变参数，不能视为严格几何校正产品。")
            .arg(camera.zone)
            .arg(parameters.groundHeight)
            .arg(resolution);
    return warpMapped(
        source.get(),
        outputWidth,
        outputHeight,
        geoTransform,
        &target,
        outputPath,
        interpolation,
        inverseProjection,
        provenance,
        summary,
        error,
        progress);
}

// =========================================================================
// 五、内置合成数据自检与外部栅格验证
// =========================================================================

namespace {

struct SelfTestLog {
    QStringList lines;

    bool record(bool ok, const QString& name) {
        lines << QStringLiteral("%1：%2")
                     .arg(ok ? QStringLiteral("通过") : QStringLiteral("失败"), name);
        return ok;
    }

    bool finish(bool ok, QString* report) {
        if (report) {
            *report = lines.join('\n');
        }
        return ok;
    }
};

bool selfTestAffineModel(SelfTestLog& log, QString* error) {
    std::vector<GeometryPoint> controls{
        {0, 0, 5, -3, false},
        {20, 0, 45, -1, false},
        {0, 20, 9, 27, false},
        {20, 20, 49, 29, false},
        {10, 7, 26.4, 8.5, true}
    };
    AffineGeometry known;
    const bool fitOk = fitAffinePoints(controls, &known, error)
        && known.controlRmse < 1e-10
        && known.checkCount == 1
        && known.checkRmse < 1e-10;
    if (!log.record(
            fitOk,
            QStringLiteral("归一化QR仿射双向拟合；4个控制点+1个独立检查点，已知变换残差<1e-10"))) {
        return false;
    }
    AffineGeometry invalid;
    const std::vector<GeometryPoint> collinear{
        {0, 0, 0, 0, false},
        {1, 1, 1, 1, false},
        {2, 2, 2, 2, false}
    };
    if (!log.record(
            !fitAffinePoints(collinear, &invalid, error),
            QStringLiteral("共线控制点被拒绝"))) {
        return false;
    }
    return true;
}

bool selfTestCreateRasters(SelfTestLog& log, GDALDriver* driver,
                           const QString& sourcePath, const QString& referencePath,
                           const OGRSpatialReference& srs, double* geoTransform) {
    Dataset src(
        driver->Create(sourcePath.toUtf8().constData(), 64, 64, 1, GDT_Float64, nullptr),
        GDALClose);
    Dataset ref(
        driver->Create(referencePath.toUtf8().constData(), 64, 64, 1, GDT_Float64, nullptr),
        GDALClose);
    if (!log.record(
            bool(src) && bool(ref),
            QStringLiteral("在临时目录创建自测GeoTIFF（失败时检查目录权限）"))) {
        return false;
    }
    src->SetGeoTransform(geoTransform);
    src->SetSpatialRef(&srs);
    ref->SetGeoTransform(geoTransform);
    ref->SetSpatialRef(&srs);

    std::vector<double> values(4096);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            values[static_cast<std::size_t>(y * 64 + x)] = x + 10 * y;
        }
    }
    values[0] = kNaN;
    src->GetRasterBand(1)->SetNoDataValue(kNaN);
    if (src->GetRasterBand(1)->RasterIO(
            GF_Write, 0, 0, 64, 64, values.data(), 64, 64, GDT_Float64, 0, 0) != CE_None) {
        return false;
    }
    if (ref->GetRasterBand(1)->RasterIO(
            GF_Write, 0, 0, 64, 64, values.data(), 64, 64, GDT_Float64, 0, 0) != CE_None) {
        return false;
    }
    return true;
}

bool selfTestResamplingMethods(SelfTestLog& log, const QString& sourcePath,
                               const QString& referencePath, QTemporaryDir& temp,
                               const AffineGeometry& shifted, const OGRSpatialReference& srs,
                               double* geoTransform, QString* summary, QString* error) {
    for (int method = 0; method < 3; ++method) {
        const QString path = temp.filePath(QStringLiteral("method%1.tif").arg(method));
        const bool resampled = resampleAffineRaster(
            sourcePath, referencePath, path, shifted,
            static_cast<GeometryResampling>(method), summary, error);
        if (!log.record(resampled, QStringLiteral("重采样方法%1成功输出").arg(method))) {
            log.lines << *error;
            return false;
        }

        auto result = openRaster(path);
        double value = 0;
        double actual[6];
        int hasNoData = 0;
        result->GetRasterBand(1)->GetNoDataValue(&hasNoData);
        bool ok = result
            && result->GetRasterXSize() == 64
            && result->GetSpatialRef()
            && result->GetSpatialRef()->IsSame(&srs)
            && hasNoData
            && result->GetGeoTransform(actual) == CE_None;
        for (int i = 0; i < 6; ++i) {
            ok = ok && std::abs(actual[i] - geoTransform[i]) < 1e-10;
        }
        ok = ok
            && result->GetRasterBand(1)->RasterIO(
                   GF_Read, 10, 10, 1, 1, &value, 1, 1, GDT_Float64, 0, 0) == CE_None;
        const double expected = (method == 0) ? 110 : 112.75;
        const QString valueMsg =
            QStringLiteral("方法%1：平面函数插值=%2，预期=%3；参考网格/坐标系/NoData一致")
                .arg(method)
                .arg(value)
                .arg(expected);
        if (!log.record(ok && std::abs(value - expected) < 1e-7, valueMsg)) {
            return false;
        }

        double invalidPixel = 0;
        double borderPixel = 0;
        const bool readInvalid = result->GetRasterBand(1)->RasterIO(
            GF_Read, 0, 0, 1, 1, &invalidPixel, 1, 1, GDT_Float64, 0, 0) == CE_None;
        const bool readBorder = result->GetRasterBand(1)->RasterIO(
            GF_Read, 63, 63, 1, 1, &borderPixel, 1, 1, GDT_Float64, 0, 0) == CE_None;
        const bool borderMatches = (method == 0)
            ? (std::abs(borderPixel - 693) < 1e-7)
            : std::isnan(borderPixel);
        ok = readInvalid && std::isnan(invalidPixel) && readBorder && borderMatches;
        if (!log.record(ok, QStringLiteral("方法%1：源NoData传播与边界邻域规则").arg(method))) {
            return false;
        }
    }
    return true;
}

bool selfTestOutputGuards(SelfTestLog& log, const QString& sourcePath,
                          const QString& referencePath, QTemporaryDir& temp,
                          const AffineGeometry& shifted, QString* summary, QString* error) {
    const QString cancelPath = temp.filePath("cancelled.tif");
    const bool cancelledCleanly = !resampleAffineRaster(
        sourcePath, referencePath, cancelPath, shifted,
        GeometryResampling::Bilinear, summary, error,
        [](double) { return false; })
        && !QFileInfo::exists(cancelPath);
    if (!log.record(cancelledCleanly, QStringLiteral("取消后无不完整目标文件"))) {
        return false;
    }
    const bool overwriteBlocked = !resampleAffineRaster(
        sourcePath, referencePath, sourcePath, shifted,
        GeometryResampling::Nearest, summary, error);
    if (!log.record(overwriteBlocked, QStringLiteral("源文件覆盖被拒绝"))) {
        return false;
    }
    return true;
}

bool selfTestAutomaticRegistration(SelfTestLog& log, QTemporaryDir& temp, GDALDriver* driver,
                                   const OGRSpatialReference& srs, double* geoTransform,
                                   QString* summary, QString* error) {
    const QString autoSource = temp.filePath("auto_source.tif");
    const QString autoReference = temp.filePath("auto_reference.tif");
    {
        Dataset src(
            driver->Create(autoSource.toUtf8().constData(), 256, 256, 1, GDT_Float32, nullptr),
            GDALClose);
        Dataset ref(
            driver->Create(autoReference.toUtf8().constData(), 256, 256, 1, GDT_Float32, nullptr),
            GDALClose);
        src->SetGeoTransform(geoTransform);
        src->SetSpatialRef(&srs);
        ref->SetGeoTransform(geoTransform);
        ref->SetSpatialRef(&srs);

        std::mt19937 rng(17);
        std::vector<float> refPixels(65536);
        std::vector<float> srcPixels(65536, 0);
        for (auto& value : refPixels) {
            value = float(rng() % 1000);
        }
        for (int y = 2; y < 256; ++y) {
            for (int x = 0; x < 253; ++x) {
                srcPixels[static_cast<std::size_t>(y * 256 + x)] =
                    refPixels[static_cast<std::size_t>((y - 2) * 256 + x + 3)];
            }
        }
        const bool writeFailed =
            src->GetRasterBand(1)->RasterIO(
                GF_Write, 0, 0, 256, 256, srcPixels.data(), 256, 256, GDT_Float32, 0, 0) != CE_None
            || ref->GetRasterBand(1)->RasterIO(
                GF_Write, 0, 0, 256, 256, refPixels.data(), 256, 256, GDT_Float32, 0, 0) != CE_None;
        if (writeFailed) {
            return false;
        }
    }

    std::vector<GeometryPoint> automaticPoints;
    AffineGeometry automaticModel;
    GeometryAutoOptions options;
    options.maximumPoints = 60;
    options.searchRadius = 8;
    const bool automaticOk = automaticRegistration(
        autoSource, autoReference, &automaticPoints, &automaticModel,
        summary, error, {}, options);
    const bool shiftRecovered = automaticOk
        && automaticPoints.size() >= 6
        && std::abs(automaticModel.forward[0] - 3) < 0.1
        && std::abs(automaticModel.forward[3] + 2) < 0.1;
    if (!log.record(
            shiftRecovered,
            QStringLiteral("Harris/NCC+双向检验+RANSAC恢复已知平移(+3,-2)"))) {
        log.lines << *error;
        return false;
    }
    return true;
}

bool selfTestUavPlane(SelfTestLog& log, const QString& sourcePath, QTemporaryDir& temp,
                      QString* summary, QString* error) {
    UavPlaneParameters uav;
    uav.omegaDegrees = 0;
    uav.phiDegrees = 0;
    uav.kappaDegrees = 0;
    uav.outputResolution = 5;
    const bool ok = correctUavPlane(
        sourcePath, temp.filePath("uav.tif"), uav,
        GeometryResampling::Bilinear, summary, error);
    if (!log.record(ok, QStringLiteral("共线方程平面投影生成有效UTM结果"))) {
        log.lines << *error;
        return false;
    }
    return true;
}

} // namespace

bool geometrySelfTest(QString* report) {
    SelfTestLog log;
    GDALAllRegister();
    QTemporaryDir temp;
    if (!log.record(temp.isValid(), QStringLiteral("建立独立临时测试目录"))) {
        return log.finish(false, report);
    }

    QString error;
    QString summary;
    if (!selfTestAffineModel(log, &error)) {
        return log.finish(false, report);
    }

    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    const QString sourcePath = temp.filePath("source.tif");
    const QString referencePath = temp.filePath("reference.tif");
    OGRSpatialReference srs;
    srs.importFromEPSG(32648);
    srs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    double geoTransform[]{500000, 2, 0, 3400000, 0, -2};
    if (!selfTestCreateRasters(log, driver, sourcePath, referencePath, srs, geoTransform)) {
        return log.finish(false, report);
    }

    AffineGeometry shifted;
    const std::vector<GeometryPoint> shiftPoints{
        {1, 1, 0.75, 0.75, false},
        {60, 1, 59.75, 0.75, false},
        {1, 60, 0.75, 59.75, false},
        {60, 60, 59.75, 59.75, false}
    };
    if (!fitAffinePoints(shiftPoints, &shifted, &error)) {
        return log.finish(false, report);
    }
    if (!selfTestResamplingMethods(log, sourcePath, referencePath, temp, shifted,
                                   srs, geoTransform, &summary, &error)) {
        return log.finish(false, report);
    }
    if (!selfTestOutputGuards(log, sourcePath, referencePath, temp, shifted, &summary, &error)) {
        return log.finish(false, report);
    }
    if (!selfTestAutomaticRegistration(log, temp, driver, srs, geoTransform, &summary, &error)) {
        return log.finish(false, report);
    }
    if (!selfTestUavPlane(log, sourcePath, temp, &summary, &error)) {
        return log.finish(false, report);
    }
    return log.finish(true, report);
}

// 外部数据集端到端几何配准与重采样验证（通用栅格探测，无硬编码私有目录）。
bool geometryCourseDataTest(const QString& datasetRoot, const QString& outputDirectory,
                            QString* report) {
    GDALAllRegister();
    QDir outputDir(outputDirectory);
    if (!outputDir.exists() && !QDir().mkpath(outputDirectory)) {
        if (report) {
            *report = QStringLiteral("无法建立几何验证输出目录。");
        }
        return false;
    }

    const QDir root(datasetRoot);
    const QString sourcePath = root.filePath(QStringLiteral("source.tif"));
    const QString referencePath = root.filePath(QStringLiteral("reference.tif"));
    if (!QFileInfo::exists(sourcePath) || !QFileInfo::exists(referencePath)) {
        // 若未提供成对外部影像，退化执行内置确定性几何自检。
        return geometrySelfTest(report);
    }

    std::vector<GeometryPoint> points;
    AffineGeometry model;
    QString summary;
    QString error;
    if (!automaticRegistration(sourcePath, referencePath, &points, &model, &summary, &error)) {
        if (report) {
            *report = error;
        }
        return false;
    }

    const QString registeredPath = outputDir.filePath(QStringLiteral("registered_bilinear.tif"));
    QString warpSummary;
    if (!resampleAffineRaster(sourcePath, referencePath, registeredPath, model,
                              GeometryResampling::Bilinear, &warpSummary, &error)) {
        if (report) {
            *report = error;
        }
        return false;
    }

    if (report) {
        *report = summary + QLatin1Char('\n') + warpSummary;
    }
    return true;
}
