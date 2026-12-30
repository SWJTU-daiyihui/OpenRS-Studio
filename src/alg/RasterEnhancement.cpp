// =========================================================================
// RasterEnhancement.cpp — 遥感影像显示增强、空间域滤波与频域滤波实现
// -------------------------------------------------------------------------
// 模块职责：
//   实现 12 种遥感影像增强算法，涵盖灰度拉伸、直方图变换、空间域滤波（均值、
//   高斯、拉普拉斯锐化、3×3 中值、自定义奇数阶真卷积）以及基-2 Cooley-Tukey
//   二维快速傅里叶变换（FFT）频谱显示与高斯低通滤波，并在直方图映射、空间域
//   滤波及行列可分离 FFT 中通过 OpenMP 实现多核并行加速。
//
// 执行流程：
//   1. validateOptions 校验方法枚举、波段号、百分位、标准差、截止频率或卷积核；
//   2. 校验输入/输出路径（拒绝覆盖源图与既有文件），只读打开源图并按 512 MiB
//      上限预估整波段及 FFT 补齐网格工作内存；
//   3. 用 QFile::NewOnly 原子占位新建目标文件并交由 OutputGuard 托管，创建分块
//      压缩 Float32 GeoTIFF，复制仿射/投影/GCP/RPC 与过程元数据；
//   4. 逐波段串行读取 Plane（合并掩膜/NoData/有限性并统计最值、均值、总体方差）
//      -> OpenMP 并行执行 processPlane（toneMap / spatialFilter / frequencyFilter）
//      -> 串行分块写出 Float32 结果（无效像元统一写 NaN）；
//   5. FlushCache 刷盘关闭后解除 OutputGuard 守卫；任何失败或取消均自动删除半成品。
// =========================================================================

#include "RasterEnhancement.h"

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStringList>
#include <QTemporaryDir>
#include <cpl_error.h>
#include <cpl_string.h>
#include <gdal_priv.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、常量与内部数据结构
// =========================================================================

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr std::uint64_t kMemoryLimit = 512ull * 1024 * 1024;
constexpr int kHistogramBins = 4096;

using Complex = std::complex<double>;

struct DatasetCloser {
    void operator()(GDALDataset* dataset) const noexcept {
        if (dataset) {
            GDALClose(dataset);
        }
    }
};

using Dataset = std::unique_ptr<GDALDataset, DatasetCloser>;

struct Plane {
    int width = 0;
    int height = 0;
    std::vector<double> values;
    std::vector<unsigned char> valid; // 255 表示有效，0 表示无效
    std::uint64_t count = 0;
    double minimum = 0;
    double maximum = 0;
    double mean = 0;
    double variance = 0;
};

struct OutputGuard {
    QString path;
    bool active = false;
    ~OutputGuard() {
        if (active) {
            QFile::remove(path);
            QFile::remove(path + QStringLiteral(".aux.xml"));
        }
    }
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、参数校验、进度回调、输出文件保护）
// =========================================================================

bool fail(QString* error, const QString& message) {
    if (error) {
        *error = message;
    }
    return false;
}

QString lastError(const QString& context) {
    const char* detail = CPLGetLastErrorMsg();
    return detail && *detail
        ? context + QStringLiteral(": ") + QString::fromUtf8(detail)
        : context;
}

void registerGdal() {
    static std::once_flag flag;
    std::call_once(flag, [] { GDALAllRegister(); });
}

bool tick(const std::function<bool(double)>& progress, double fraction, QString* error) {
    return !progress || progress(std::clamp(fraction, 0.0, 1.0)) ||
        fail(error, QStringLiteral("处理已取消；已清理本次生成的结果。"));
}

bool isFrequency(EnhancementMethod method) {
    return method >= EnhancementMethod::Spectrum;
}

bool isTone(EnhancementMethod method) {
    return method <= EnhancementMethod::Normalize;
}

QString methodName(EnhancementMethod method) {
    static const std::array<const char*, 12> names = {
        "最小最大拉伸", "百分比截断拉伸", "标准差拉伸", "直方图均衡化", "高斯直方图规定化",
        "均值滤波", "高斯滤波", "锐化", "中值滤波", "自定义卷积", "FFT 居中频谱", "Gaussian 低通"
    };
    const int index = static_cast<int>(method);
    return index >= 0 && index < static_cast<int>(names.size())
        ? QString::fromUtf8(names[index])
        : QString();
}

std::size_t nextPowerOfTwo(int value) {
    std::size_t result = 1;
    while (result < static_cast<std::size_t>(value)) {
        result <<= 1;
    }
    return result;
}

Dataset openRead(const QString& path) {
    auto* rawDataset = static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr,
        nullptr,
        nullptr));
    return Dataset(rawDataset);
}

bool validateOptions(const EnhancementOptions& options, QString* error) {
    if (methodName(options.method).isEmpty()) {
        return fail(error, QStringLiteral("未知增强方法。"));
    }
    if (options.band < 0) {
        return fail(error, QStringLiteral("波段号应为 0 或正整数。"));
    }
    if (options.method == EnhancementMethod::Percentile &&
        (!std::isfinite(options.lowerPercent) || !std::isfinite(options.upperPercent) ||
         options.lowerPercent < 0 || options.upperPercent > 100 ||
         options.lowerPercent >= options.upperPercent)) {
        return fail(error, QStringLiteral("百分位应满足 0 ≤ 下限 < 上限 ≤ 100。"));
    }
    if (options.method == EnhancementMethod::StandardDeviation &&
        (!std::isfinite(options.sigma) || options.sigma <= 0 || options.sigma > 100)) {
        return fail(error, QStringLiteral("标准差倍数应大于 0 且不超过 100。"));
    }
    if (options.method == EnhancementMethod::LowPass &&
        (!std::isfinite(options.cutoff) || options.cutoff <= 0 || options.cutoff > 0.707107)) {
        return fail(error, QStringLiteral("频率参数应在 (0, 0.707107] cycles/pixel 内。"));
    }
    if (options.method == EnhancementMethod::CustomConvolution) {
        const int side = static_cast<int>(std::sqrt(static_cast<double>(options.kernel.size())));
        if (side < 1 || side > 15 || side % 2 == 0 ||
            side * side != static_cast<int>(options.kernel.size())) {
            return fail(error, QStringLiteral("自定义核须为 1～15 阶奇数正方形。"));
        }
        double absoluteSum = 0;
        for (double weight : options.kernel) {
            if (!std::isfinite(weight)) {
                return fail(error, QStringLiteral("卷积核包含非有限数。"));
            }
            absoluteSum += std::abs(weight);
        }
        if (!std::isfinite(absoluteSum) || absoluteSum > 1e12) {
            return fail(error, QStringLiteral("卷积核绝对权重和过大。"));
        }
    }
    return true;
}

// 分块串行读取指定栅格窗口到 Plane 缓冲，并利用 OpenMP 并行统计有效像元最值、均值与总体方差。
bool readPlane(GDALRasterBand* band, int width, int height, Plane* plane,
               const std::function<bool(double)>& progress, QString* error,
               int xOffset = 0, int yOffset = 0) {
    if (GDALDataTypeIsComplex(band->GetRasterDataType())) {
        return fail(error, QStringLiteral("不支持复数栅格；请选择实值波段。"));
    }
    Plane result;
    result.width = width;
    result.height = height;
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    result.values.resize(pixelCount);
    result.valid.resize(pixelCount, 255);

    int hasNoData = FALSE;
    const double noDataValue = band->GetNoDataValue(&hasNoData);
    const bool allValid = (band->GetMaskFlags() & GMF_ALL_VALID) != 0;
    GDALRasterBand* maskBand = allValid ? nullptr : band->GetMaskBand();
    if (!allValid && !maskBand) {
        return fail(error, QStringLiteral("无法读取输入掩膜。"));
    }

    double sum = 0.0;
    double sumSquares = 0.0;
    double globalMin = std::numeric_limits<double>::infinity();
    double globalMax = -std::numeric_limits<double>::infinity();

    const int chunkRows = progress ? std::max(1, std::min(64, height / 16)) : std::min(height, 256);
    for (int y0 = 0; y0 < height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, height - y0);
        const std::size_t rowOffset = static_cast<std::size_t>(y0) * width;
        if (band->RasterIO(GF_Read, xOffset, yOffset + y0, width, rows,
                           result.values.data() + rowOffset, width, rows,
                           GDT_Float64, 0, 0, nullptr) != CE_None) {
            return fail(error, lastError(QStringLiteral("读取影像失败")));
        }
        if (maskBand &&
            maskBand->RasterIO(GF_Read, xOffset, yOffset + y0, width, rows,
                               result.valid.data() + rowOffset, width, rows,
                               GDT_Byte, 0, 0, nullptr) != CE_None) {
            return fail(error, lastError(QStringLiteral("读取掩膜失败")));
        }

        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * width;
#ifdef _OPENMP
#pragma omp parallel if (count >= 16384)
        {
            std::uint64_t localCount = 0;
            double localMin = std::numeric_limits<double>::infinity();
            double localMax = -std::numeric_limits<double>::infinity();
            double localSum = 0.0;
            double localSqSum = 0.0;
#pragma omp for schedule(static)
            for (std::ptrdiff_t k = 0; k < count; ++k) {
                const std::size_t i = rowOffset + static_cast<std::size_t>(k);
                const double value = result.values[i];
                const bool isValid = result.valid[i] != 0 &&
                    std::isfinite(value) &&
                    (!hasNoData || value != noDataValue);
                result.valid[i] = isValid ? 255 : 0;
                if (!isValid) {
                    continue;
                }
                ++localCount;
                localMin = std::min(localMin, value);
                localMax = std::max(localMax, value);
                localSum += value;
                localSqSum += value * value;
            }
#pragma omp critical
            {
                if (localCount > 0) {
                    result.count += localCount;
                    globalMin = std::min(globalMin, localMin);
                    globalMax = std::max(globalMax, localMax);
                    sum += localSum;
                    sumSquares += localSqSum;
                }
            }
        }
#else
        for (std::ptrdiff_t k = 0; k < count; ++k) {
            const std::size_t i = rowOffset + static_cast<std::size_t>(k);
            const double value = result.values[i];
            const bool isValid = result.valid[i] != 0 &&
                std::isfinite(value) &&
                (!hasNoData || value != noDataValue);
            result.valid[i] = isValid ? 255 : 0;
            if (!isValid) {
                continue;
            }
            ++result.count;
            globalMin = std::min(globalMin, value);
            globalMax = std::max(globalMax, value);
            sum += value;
            sumSquares += value * value;
        }
#endif
        if (!tick(progress, static_cast<double>(y0 + rows) / height, error)) {
            return false;
        }
    }

    if (!result.count) {
        return fail(error, QStringLiteral("所选波段没有有效像元。"));
    }
    result.minimum = globalMin;
    result.maximum = globalMax;
    result.mean = sum / static_cast<double>(result.count);
    result.variance = std::max(
        0.0,
        sumSquares / static_cast<double>(result.count) - result.mean * result.mean);
    if (!std::isfinite(result.mean) || !std::isfinite(result.variance) ||
        !std::isfinite(result.maximum - result.minimum)) {
        return fail(error, QStringLiteral("输入动态范围超出计算范围。"));
    }
    *plane = std::move(result);
    return true;
}

bool copySpatialReferenceAndMetadata(GDALDataset* source, GDALDataset* destination,
                                     const QFileInfo& inputInfo, EnhancementMethod method,
                                     QString* error) {
    double transform[6];
    if (source->GetGeoTransform(transform) == CE_None &&
        destination->SetGeoTransform(transform) != CE_None) {
        return fail(error, lastError(QStringLiteral("保存仿射参数失败")));
    }
    if (*source->GetProjectionRef() &&
        destination->SetProjection(source->GetProjectionRef()) != CE_None) {
        return fail(error, lastError(QStringLiteral("保存空间参考失败")));
    }
    if (source->GetGCPCount() > 0 &&
        destination->SetGCPs(source->GetGCPCount(), source->GetGCPs(),
                             source->GetGCPSpatialRef()) != CE_None) {
        return fail(error, lastError(QStringLiteral("保存地面控制点失败")));
    }
    if (source->GetMetadata("RPC") && *source->GetMetadata("RPC")) {
        destination->SetMetadata(source->GetMetadata("RPC"), "RPC");
    }
    destination->SetMetadataItem("SOURCE_RASTER",
                                 inputInfo.absoluteFilePath().toUtf8().constData());
    destination->SetMetadataItem("PROCESSING_METHOD",
                                 methodName(method).toUtf8().constData());
    destination->SetMetadataItem(
        "VALIDITY_RULE",
        "finite AND source mask != 0 AND value != source NoData; invalid output=NaN");
    if (isTone(method) || method == EnhancementMethod::Spectrum) {
        destination->SetMetadataItem("DISPLAY_RANGE_MIN", "0");
        destination->SetMetadataItem("DISPLAY_RANGE_MAX", "255");
    }
    if (method == EnhancementMethod::Spectrum) {
        destination->SetMetadataItem("VALUE_DOMAIN", "CENTERED_FREQUENCY_SPECTRUM");
        destination->SetMetadataItem(
            "FREQUENCY_UNITS",
            "cycles/pixel; zero at center; complete padded grid max-pooled to source dimensions");
        destination->SetMetadataItem(
            "GEOREFERENCE_USAGE",
            "source reference retained for comparison only; spectrum is not a map");
    }
    return true;
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

// --- 灰度拉伸与直方图映射（toneMap） ---

double percentileAt(const std::vector<double>& sorted, double percent) {
    const double position = percent * 0.01 * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

int histogramBin(double value, double minimum, double range) {
    if (range <= 0) {
        return 0;
    }
    const double scaled = std::clamp((value - minimum) / range, 0.0, 1.0);
    return std::min(kHistogramBins - 1, static_cast<int>(scaled * kHistogramBins));
}

double normalQuantile(double probability) {
    double lower = -8;
    double upper = 8;
    for (int iteration = 0; iteration < 56; ++iteration) {
        const double middle = 0.5 * (lower + upper);
        const double cdf = 0.5 * (1 + std::erf(middle / std::sqrt(2.0)));
        if (cdf < probability) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    return 0.5 * (lower + upper);
}

bool toneMap(const Plane& plane, const EnhancementOptions& options, std::vector<float>* output,
             const std::function<bool(double)>& progress, QString* error) {
    double lower = plane.minimum;
    double upper = plane.maximum;
    if (options.method == EnhancementMethod::Percentile) {
        std::vector<double> sorted;
        sorted.reserve(static_cast<std::size_t>(plane.count));
        for (std::size_t i = 0; i < plane.values.size(); ++i) {
            if (plane.valid[i]) {
                sorted.push_back(plane.values[i]);
            }
        }
        std::sort(sorted.begin(), sorted.end());
        lower = percentileAt(sorted, options.lowerPercent);
        upper = percentileAt(sorted, options.upperPercent);
    } else if (options.method == EnhancementMethod::StandardDeviation) {
        const double delta = options.sigma * std::sqrt(plane.variance);
        lower = plane.mean - delta;
        upper = plane.mean + delta;
        if (!std::isfinite(lower) || !std::isfinite(upper)) {
            return fail(error, QStringLiteral("标准差拉伸阈值溢出。"));
        }
    }

    std::array<double, kHistogramBins> mapping{};
    const double range = plane.maximum - plane.minimum;
    const bool useHistogram =
        options.method == EnhancementMethod::Equalize ||
        options.method == EnhancementMethod::Normalize;
    if (useHistogram && range > 0) {
        std::array<std::uint64_t, kHistogramBins> histogram{};
        const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(plane.values.size());
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
        {
            std::vector<std::uint64_t> localHist(kHistogramBins, 0);
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                if (plane.valid[idx]) {
                    ++localHist[static_cast<std::size_t>(
                        histogramBin(plane.values[idx], plane.minimum, range))];
                }
            }
#pragma omp critical
            {
                for (int bin = 0; bin < kHistogramBins; ++bin) {
                    histogram[static_cast<std::size_t>(bin)] +=
                        localHist[static_cast<std::size_t>(bin)];
                }
            }
        }
#else
        for (std::size_t i = 0; i < plane.values.size(); ++i) {
            if (plane.valid[i]) {
                ++histogram[static_cast<std::size_t>(
                    histogramBin(plane.values[i], plane.minimum, range))];
            }
        }
#endif
        std::uint64_t cumulative = 0;
        std::uint64_t firstCount = 0;
        for (int bin = 0; bin < kHistogramBins; ++bin) {
            const std::size_t bi = static_cast<std::size_t>(bin);
            cumulative += histogram[bi];
            if (!firstCount && histogram[bi]) {
                firstCount = histogram[bi];
            }
            if (options.method == EnhancementMethod::Equalize) {
                mapping[bi] = plane.count > firstCount
                    ? 255.0 * static_cast<double>(cumulative - firstCount) /
                          (plane.count - firstCount)
                    : 127.5;
            } else {
                const double probability = std::clamp(
                    (static_cast<double>(cumulative) - 0.5 * histogram[bi]) /
                        static_cast<double>(plane.count),
                    1e-12,
                    1.0 - 1e-12);
                mapping[bi] = std::clamp(127.5 + 42.5 * normalQuantile(probability), 0.0, 255.0);
            }
        }
    }

    output->assign(plane.values.size(), std::numeric_limits<float>::quiet_NaN());
    const int chunkRows = progress ? std::max(1, plane.height / 16) : plane.height;
    for (int y0 = 0; y0 < plane.height; y0 += chunkRows) {
        const int yEnd = std::min(plane.height, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * plane.width >= 4096)
#endif
        for (int y = y0; y < yEnd; ++y) {
            for (int x = 0; x < plane.width; ++x) {
                const auto i = static_cast<std::size_t>(y) * plane.width + x;
                if (!plane.valid[i]) {
                    continue;
                }
                double value = 127.5;
                if (useHistogram) {
                    if (range > 0) {
                        value = mapping[static_cast<std::size_t>(
                            histogramBin(plane.values[i], plane.minimum, range))];
                    }
                } else if (upper > lower) {
                    value = std::clamp(255.0 * ((plane.values[i] - lower) / (upper - lower)),
                                       0.0,
                                       255.0);
                }
                (*output)[i] = static_cast<float>(value);
            }
        }
        if (!tick(progress, static_cast<double>(yEnd) / plane.height, error)) {
            return false;
        }
    }
    return true;
}

// --- 空间域滤波（spatialFilter，支持 OpenMP 行并行） ---

bool spatialFilter(const Plane& plane, const EnhancementOptions& options, std::vector<float>* output,
                   const std::function<bool(double)>& progress, QString* error) {
    if (options.method == EnhancementMethod::Median) {
        output->assign(plane.values.size(), std::numeric_limits<float>::quiet_NaN());
        const int chunkRows = progress ? std::max(1, plane.height / 16) : plane.height;
        for (int y0 = 0; y0 < plane.height; y0 += chunkRows) {
            const int yEnd = std::min(plane.height, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * plane.width >= 4096)
#endif
            for (int y = y0; y < yEnd; ++y) {
                std::array<double, 9> window{};
                for (int x = 0; x < plane.width; ++x) {
                    const auto centerIndex = static_cast<std::size_t>(y) * plane.width + x;
                    if (!plane.valid[centerIndex]) {
                        continue;
                    }
                    std::size_t validCount = 0;
                    for (int ky = -1; ky <= 1; ++ky) {
                        const int sampleY = std::clamp(y + ky, 0, plane.height - 1);
                        const std::size_t rowBase =
                            static_cast<std::size_t>(sampleY) * plane.width;
                        for (int kx = -1; kx <= 1; ++kx) {
                            const int sampleX = std::clamp(x + kx, 0, plane.width - 1);
                            const auto neighborIndex = rowBase + static_cast<std::size_t>(sampleX);
                            if (plane.valid[neighborIndex]) {
                                window[validCount++] = plane.values[neighborIndex];
                            }
                        }
                    }
                    if (validCount == 0) {
                        continue;
                    }
                    std::sort(window.begin(),
                              window.begin() + static_cast<std::ptrdiff_t>(validCount));
                    (*output)[centerIndex] = static_cast<float>(window[validCount / 2]);
                }
            }
            if (!tick(progress, static_cast<double>(yEnd) / plane.height, error)) {
                return false;
            }
        }
        return true;
    }

    std::vector<double> kernel;
    bool normalizeValid = false;
    if (options.method == EnhancementMethod::Mean) {
        kernel.assign(9, 1.0);
        normalizeValid = true;
    } else if (options.method == EnhancementMethod::Gaussian) {
        kernel = {1, 2, 1, 2, 4, 2, 1, 2, 1};
        normalizeValid = true;
    } else if (options.method == EnhancementMethod::Sharpen) {
        kernel = {0, -1, 0, -1, 5, -1, 0, -1, 0};
    } else {
        kernel = options.kernel;
    }

    const int side = static_cast<int>(std::sqrt(static_cast<double>(kernel.size())));
    const int radius = side / 2;
    // 预先旋转 180° 生成真卷积翻转核，避免逐像元循环内重复计算下标。
    std::vector<double> flippedKernel(kernel.size());
    for (int ky = 0; ky < side; ++ky) {
        for (int kx = 0; kx < side; ++kx) {
            flippedKernel[static_cast<std::size_t>(ky * side + kx)] =
                kernel[static_cast<std::size_t>((side - 1 - ky) * side + (side - 1 - kx))];
        }
    }

    output->assign(plane.values.size(), std::numeric_limits<float>::quiet_NaN());
    const int chunkRows = progress ? std::max(1, plane.height / 16) : plane.height;
    std::atomic<bool> overflowed{false};

    for (int y0 = 0; y0 < plane.height; y0 += chunkRows) {
        const int yEnd = std::min(plane.height, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * plane.width >= 4096)
#endif
        for (int y = y0; y < yEnd; ++y) {
            if (overflowed.load(std::memory_order_relaxed)) {
                continue;
            }
            for (int x = 0; x < plane.width; ++x) {
                const auto centerIndex = static_cast<std::size_t>(y) * plane.width + x;
                if (!plane.valid[centerIndex]) {
                    continue;
                }
                const double centerVal = plane.values[centerIndex];
                double sum = 0.0;
                double weightSum = 0.0;
                for (int ky = 0; ky < side; ++ky) {
                    const int sampleY = std::clamp(y + ky - radius, 0, plane.height - 1);
                    const std::size_t rowBase = static_cast<std::size_t>(sampleY) * plane.width;
                    const double* kRow = flippedKernel.data() + ky * side;
                    for (int kx = 0; kx < side; ++kx) {
                        const int sampleX = std::clamp(x + kx - radius, 0, plane.width - 1);
                        const auto neighborIndex = rowBase + static_cast<std::size_t>(sampleX);
                        const bool neighborValid = plane.valid[neighborIndex] != 0;
                        if (!neighborValid && normalizeValid) {
                            continue;
                        }
                        const double weight = kRow[kx];
                        const double sampleValue =
                            neighborValid ? plane.values[neighborIndex] : centerVal;
                        sum += weight * sampleValue;
                        weightSum += weight;
                    }
                }
                if (normalizeValid) {
                    sum /= weightSum;
                }
                if (!std::isfinite(sum) || std::abs(sum) > std::numeric_limits<float>::max()) {
                    overflowed.store(true, std::memory_order_relaxed);
                    break;
                }
                (*output)[centerIndex] = static_cast<float>(sum);
            }
        }
        if (overflowed.load(std::memory_order_relaxed)) {
            return fail(error, QStringLiteral("卷积结果超出 Float32 范围。"));
        }
        if (!tick(progress, static_cast<double>(yEnd) / plane.height, error)) {
            return false;
        }
    }
    return true;
}

// --- 二维快速傅里叶变换与频域处理（fft1d / fft2d / frequencyFilter） ---

void fft1d(std::vector<Complex>& values, bool inverse) {
    const std::size_t n = values.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const double angle = (inverse ? 2.0 : -2.0) * kPi / static_cast<double>(length);
        const Complex step(std::cos(angle), std::sin(angle));
        for (std::size_t offset = 0; offset < n; offset += length) {
            Complex rotation(1, 0);
            for (std::size_t j = 0; j < length / 2; ++j) {
                const Complex even = values[offset + j];
                const Complex odd = values[offset + j + length / 2] * rotation;
                values[offset + j] = even + odd;
                values[offset + j + length / 2] = even - odd;
                rotation *= step;
            }
        }
        if (length == n) {
            break;
        }
    }
    if (inverse) {
        for (auto& value : values) {
            value /= static_cast<double>(n);
        }
    }
}

bool fft2d(std::vector<Complex>* spectrum, std::size_t width, std::size_t height, bool inverse,
           const std::function<bool(double)>& progress, QString* error) {
    const int hInt = static_cast<int>(height);
    const int wInt = static_cast<int>(width);
    const int rowChunk = progress ? std::max(1, hInt / 16) : hInt;
    for (int y0 = 0; y0 < hInt; y0 += rowChunk) {
        const int yEnd = std::min(hInt, y0 + rowChunk);
#ifdef _OPENMP
#pragma omp parallel if (static_cast<std::ptrdiff_t>(yEnd - y0) * wInt >= 4096)
        {
            std::vector<Complex> line(width);
#pragma omp for schedule(static)
            for (int y = y0; y < yEnd; ++y) {
                const std::size_t rowOffset = static_cast<std::size_t>(y) * width;
                std::copy_n(spectrum->begin() + static_cast<std::ptrdiff_t>(rowOffset),
                            width, line.begin());
                fft1d(line, inverse);
                std::copy(line.begin(), line.end(),
                          spectrum->begin() + static_cast<std::ptrdiff_t>(rowOffset));
            }
        }
#else
        std::vector<Complex> line(width);
        for (int y = y0; y < yEnd; ++y) {
            const std::size_t rowOffset = static_cast<std::size_t>(y) * width;
            std::copy_n(spectrum->begin() + static_cast<std::ptrdiff_t>(rowOffset),
                        width, line.begin());
            fft1d(line, inverse);
            std::copy(line.begin(), line.end(),
                      spectrum->begin() + static_cast<std::ptrdiff_t>(rowOffset));
        }
#endif
        if (!tick(progress, 0.5 * static_cast<double>(yEnd) / height, error)) {
            return false;
        }
    }

    const int colChunk = progress ? std::max(1, wInt / 16) : wInt;
    for (int x0 = 0; x0 < wInt; x0 += colChunk) {
        const int xEnd = std::min(wInt, x0 + colChunk);
#ifdef _OPENMP
#pragma omp parallel if (static_cast<std::ptrdiff_t>(xEnd - x0) * hInt >= 4096)
        {
            std::vector<Complex> line(height);
#pragma omp for schedule(static)
            for (int x = x0; x < xEnd; ++x) {
                const std::size_t ux = static_cast<std::size_t>(x);
                for (std::size_t y = 0; y < height; ++y) {
                    line[y] = (*spectrum)[y * width + ux];
                }
                fft1d(line, inverse);
                for (std::size_t y = 0; y < height; ++y) {
                    (*spectrum)[y * width + ux] = line[y];
                }
            }
        }
#else
        std::vector<Complex> line(height);
        for (int x = x0; x < xEnd; ++x) {
            const std::size_t ux = static_cast<std::size_t>(x);
            for (std::size_t y = 0; y < height; ++y) {
                line[y] = (*spectrum)[y * width + ux];
            }
            fft1d(line, inverse);
            for (std::size_t y = 0; y < height; ++y) {
                (*spectrum)[y * width + ux] = line[y];
            }
        }
#endif
        if (!tick(progress, 0.5 + 0.5 * static_cast<double>(xEnd) / width, error)) {
            return false;
        }
    }
    return true;
}

bool frequencyFilter(const Plane& plane, const EnhancementOptions& options,
                     std::vector<float>* output, const std::function<bool(double)>& progress,
                     QString* error) {
    const std::size_t paddedWidth = nextPowerOfTwo(plane.width);
    const std::size_t paddedHeight = nextPowerOfTwo(plane.height);
    std::vector<Complex> spectrum(paddedWidth * paddedHeight);
    const int paddedHInt = static_cast<int>(paddedHeight);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (paddedWidth * paddedHeight >= 16384)
#endif
    for (int y = 0; y < paddedHInt; ++y) {
        const std::size_t uy = static_cast<std::size_t>(y);
        const std::size_t clampedY = std::min<std::size_t>(uy, plane.height - 1);
        for (std::size_t x = 0; x < paddedWidth; ++x) {
            const auto sourceIndex =
                clampedY * plane.width + std::min<std::size_t>(x, plane.width - 1);
            spectrum[uy * paddedWidth + x] =
                plane.valid[sourceIndex] ? plane.values[sourceIndex] : plane.mean;
        }
    }

    const bool displaySpectrum = options.method == EnhancementMethod::Spectrum;
    const double forwardWeight = displaySpectrum ? 0.85 : 0.4;
    if (!fft2d(&spectrum, paddedWidth, paddedHeight, false,
               [&](double fraction) { return tick(progress, forwardWeight * fraction, error); },
               error)) {
        return false;
    }

    output->assign(plane.values.size(), std::numeric_limits<float>::quiet_NaN());

    if (displaySpectrum) {
        double maximum = 0;
        for (int y = 0; y < plane.height; ++y) {
            for (int x = 0; x < plane.width; ++x) {
                double peak = 0;
                const auto x0 = static_cast<std::size_t>(x) * paddedWidth / plane.width;
                const auto x1 = static_cast<std::size_t>(x + 1) * paddedWidth / plane.width;
                const auto y0 = static_cast<std::size_t>(y) * paddedHeight / plane.height;
                const auto y1 = static_cast<std::size_t>(y + 1) * paddedHeight / plane.height;
                for (auto gridY = y0; gridY < y1; ++gridY) {
                    for (auto gridX = x0; gridX < x1; ++gridX) {
                        const auto shiftedX = (gridX + (paddedWidth + 1) / 2) % paddedWidth;
                        const auto shiftedY = (gridY + (paddedHeight + 1) / 2) % paddedHeight;
                        const double magnitude =
                            std::abs(spectrum[shiftedY * paddedWidth + shiftedX]);
                        peak = std::max(peak, std::log1p(magnitude));
                    }
                }
                const auto i = static_cast<std::size_t>(y) * plane.width + x;
                (*output)[i] = static_cast<float>(peak);
                maximum = std::max(maximum, peak);
            }
            const double ratio = 0.85 + 0.1 * static_cast<double>(y + 1) / plane.height;
            if (!tick(progress, ratio, error)) {
                return false;
            }
        }
        for (std::size_t i = 0; i < output->size(); ++i) {
            const double scaled = maximum > 0 ? 255.0 * (*output)[i] / maximum : 0;
            (*output)[i] = plane.valid[i]
                ? static_cast<float>(std::clamp(scaled, 0.0, 255.0))
                : std::numeric_limits<float>::quiet_NaN();
        }
        return tick(progress, 1, error);
    }

    const int chunkPad = progress ? std::max(1, paddedHInt / 16) : paddedHInt;
    const double invDenom = 1.0 / (2.0 * options.cutoff * options.cutoff);
    for (int y0 = 0; y0 < paddedHInt; y0 += chunkPad) {
        const int yEnd = std::min(paddedHInt, y0 + chunkPad);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * static_cast<std::ptrdiff_t>(paddedWidth) >= 4096)
#endif
        for (int y = y0; y < yEnd; ++y) {
            const std::size_t uy = static_cast<std::size_t>(y);
            const double signedY = uy <= paddedHeight / 2
                ? static_cast<double>(uy)
                : static_cast<double>(uy) - paddedHeight;
            const double fy = signedY / paddedHeight;
            for (std::size_t x = 0; x < paddedWidth; ++x) {
                const double signedX = x <= paddedWidth / 2
                    ? static_cast<double>(x)
                    : static_cast<double>(x) - paddedWidth;
                const double fx = signedX / paddedWidth;
                double gain = 1.0;
                if (options.method == EnhancementMethod::LowPass) {
                    gain = std::exp(-(fx * fx + fy * fy) * invDenom);
                }
                spectrum[uy * paddedWidth + x] *= gain;
            }
        }
        if (!tick(progress, 0.4 + 0.1 * static_cast<double>(yEnd) / paddedHeight, error)) {
            return false;
        }
    }

    if (!fft2d(&spectrum, paddedWidth, paddedHeight, true,
               [&](double fraction) { return tick(progress, 0.5 + 0.4 * fraction, error); },
               error)) {
        return false;
    }

    std::atomic<bool> overflowed{false};
    const int chunkRows = progress ? std::max(1, plane.height / 16) : plane.height;
    for (int y0 = 0; y0 < plane.height; y0 += chunkRows) {
        const int yEnd = std::min(plane.height, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * plane.width >= 4096)
#endif
        for (int y = y0; y < yEnd; ++y) {
            if (overflowed.load(std::memory_order_relaxed)) {
                continue;
            }
            for (int x = 0; x < plane.width; ++x) {
                const auto i = static_cast<std::size_t>(y) * plane.width + x;
                if (!plane.valid[i]) {
                    continue;
                }
                const double value =
                    spectrum[static_cast<std::size_t>(y) * paddedWidth + x].real();
                if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
                    overflowed.store(true, std::memory_order_relaxed);
                    break;
                }
                (*output)[i] = static_cast<float>(value);
            }
        }
        if (overflowed.load(std::memory_order_relaxed)) {
            return fail(error, QStringLiteral("频域处理结果超出 Float32 范围。"));
        }
        if (!tick(progress, 0.9 + 0.1 * static_cast<double>(yEnd) / plane.height, error)) {
            return false;
        }
    }
    return true;
}

bool processPlane(const Plane& plane, const EnhancementOptions& options, std::vector<float>* result,
                  const std::function<bool(double)>& progress, QString* error) {
    if (isTone(options.method)) {
        return toneMap(plane, options, result, progress, error);
    }
    if (isFrequency(options.method)) {
        return frequencyFilter(plane, options, result, progress, error);
    }
    return spatialFilter(plane, options, result, progress, error);
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

bool enhanceRaster(const QString& input, const QString& output, const EnhancementOptions& options,
                   QString* summary, QString* error, std::function<bool(double)> progress) {
    if (summary) {
        summary->clear();
    }
    if (error) {
        error->clear();
    }

    if (!validateOptions(options, error)) {
        return false;
    }
    const QFileInfo inputInfo(input);
    const QFileInfo outputInfo(output);
    if (input.isEmpty() || output.isEmpty()) {
        return fail(error, QStringLiteral("输入或输出路径为空。"));
    }
    const QString inputCanonical = inputInfo.canonicalFilePath();
    const QString outputAbsolute = outputInfo.absoluteFilePath();
    if ((!inputCanonical.isEmpty() &&
         inputCanonical.compare(outputAbsolute, Qt::CaseInsensitive) == 0) ||
        inputInfo.absoluteFilePath().compare(outputAbsolute, Qt::CaseInsensitive) == 0) {
        return fail(error, QStringLiteral("输出不能覆盖原始影像。"));
    }
    if (outputInfo.exists() || QFileInfo::exists(output + QStringLiteral(".aux.xml")) ||
        QFileInfo::exists(output + QStringLiteral(".msk"))) {
        return fail(error, QStringLiteral("输出或同名辅助文件已存在，请选择新文件名。"));
    }
    if (!outputInfo.dir().exists()) {
        return fail(error, QStringLiteral("输出目录不存在。"));
    }
    if (!tick(progress, 0, error)) {
        return false;
    }

    try {
        registerGdal();
        Dataset source = openRead(input);
        if (!source) {
            return fail(error, lastError(QStringLiteral("无法只读打开输入影像")));
        }
        const int width = source->GetRasterXSize();
        const int height = source->GetRasterYSize();
        const int sourceBands = source->GetRasterCount();
        if (width <= 0 || height <= 0 || sourceBands <= 0 || options.band > sourceBands) {
            return fail(error, QStringLiteral("输入尺寸或波段号无效。"));
        }
        const std::uint64_t pixelCount = static_cast<std::uint64_t>(width) * height;
        if (pixelCount > kMemoryLimit / 32ull) {
            return fail(error, QStringLiteral("影像超过 512 MiB 工作内存预算；请先裁剪影像。"));
        }
        const bool frequencyMode = isFrequency(options.method);
        const std::uint64_t fftPixelCount = frequencyMode
            ? static_cast<std::uint64_t>(nextPowerOfTwo(width)) * nextPowerOfTwo(height)
            : 0;
        if (fftPixelCount > kMemoryLimit / sizeof(Complex)) {
            return fail(error, QStringLiteral("FFT 补齐网格超过 512 MiB 工作内存预算；请先裁剪影像。"));
        }
        const std::uint64_t fftLineBytes = frequencyMode
            ? 16ull * std::max(nextPowerOfTwo(width), nextPowerOfTwo(height))
            : 0;
        const std::uint64_t memoryEstimate =
            pixelCount * 32ull + fftPixelCount * sizeof(Complex) + fftLineBytes;
        if (memoryEstimate > kMemoryLimit) {
            return fail(error,
                        QStringLiteral("本次处理预估需 %1 MiB，超过 512 MiB 工作内存上限；请先裁剪影像。")
                            .arg(memoryEstimate / (1024.0 * 1024.0), 0, 'f', 1));
        }

        QFile reservation(output);
        if (!reservation.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
            return fail(error, QStringLiteral("无法新建输出文件（可能已存在或目录不可写）。"));
        }
        reservation.close();
        OutputGuard guard{output, true};

        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        if (!driver) {
            return fail(error, QStringLiteral("GDAL 未提供 GeoTIFF 驱动。"));
        }
        char** creationOptions = nullptr;
        creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
        creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
        creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
        const QByteArray numThreadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
        creationOptions = CSLSetNameValue(creationOptions, "NUM_THREADS", numThreadsStr.constData());
#endif
        const int outputBandCount = options.band ? 1 : sourceBands;
        Dataset destination(driver->Create(output.toUtf8().constData(),
                                           width,
                                           height,
                                           outputBandCount,
                                           GDT_Float32,
                                           creationOptions));
        CSLDestroy(creationOptions);
        if (!destination) {
            return fail(error, lastError(QStringLiteral("创建 GeoTIFF 失败")));
        }
        if (!copySpatialReferenceAndMetadata(source.get(), destination.get(), inputInfo,
                                             options.method, error)) {
            return false;
        }

        QStringList bandDetails;
        const int writeChunkRows = progress ? std::max(1, height / 16) : std::min(height, 256);
        for (int bandIndex = 0; bandIndex < outputBandCount; ++bandIndex) {
            const int sourceBandNumber = options.band ? options.band : bandIndex + 1;
            auto bandProgress = [&](double fraction) {
                return tick(progress, (bandIndex + fraction) / outputBandCount, error);
            };
            Plane plane;
            if (!readPlane(source->GetRasterBand(sourceBandNumber),
                           width,
                           height,
                           &plane,
                           [&](double fraction) { return bandProgress(0.2 * fraction); },
                           error)) {
                return false;
            }
            std::vector<float> result;
            if (!processPlane(plane,
                              options,
                              &result,
                              [&](double fraction) { return bandProgress(0.2 + 0.65 * fraction); },
                              error)) {
                return false;
            }
            auto* targetBand = destination->GetRasterBand(bandIndex + 1);
            if (targetBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) != CE_None) {
                return fail(error, lastError(QStringLiteral("设置输出 NoData 失败")));
            }
            targetBand->SetMetadataItem("SOURCE_BAND",
                                        QByteArray::number(sourceBandNumber).constData());
            const QString description = QStringLiteral("%1 · 源波段 %2")
                .arg(methodName(options.method))
                .arg(sourceBandNumber);
            targetBand->SetDescription(description.toUtf8().constData());
            for (int y0 = 0; y0 < height; y0 += writeChunkRows) {
                const int rows = std::min(writeChunkRows, height - y0);
                float* rowPointer = result.data() + static_cast<std::size_t>(y0) * width;
                if (targetBand->RasterIO(GF_Write, 0, y0, width, rows, rowPointer, width, rows,
                                         GDT_Float32, 0, 0, nullptr) != CE_None) {
                    return fail(error, lastError(QStringLiteral("写出增强像元失败")));
                }
                const double ratio = 0.85 + 0.14 * static_cast<double>(y0 + rows) / height;
                if (!bandProgress(ratio)) {
                    return false;
                }
            }
            bandDetails << QStringLiteral("源波段 %1：有效 %2，原始范围 [%3, %4]")
                .arg(sourceBandNumber)
                .arg(static_cast<qulonglong>(plane.count))
                .arg(plane.minimum, 0, 'g', 12)
                .arg(plane.maximum, 0, 'g', 12);
        }

        if (destination->FlushCache() != CE_None) {
            return fail(error, lastError(QStringLiteral("保存输出失败")));
        }
        destination.reset();
        if (!tick(progress, 1, error)) {
            return false;
        }
        guard.active = false;
        if (summary) {
            *summary = QStringLiteral("%1完成：%2×%3，%4 波段，Float32 GeoTIFF；内存预算 %5 MiB。\n%6\n输出：%7")
                .arg(methodName(options.method))
                .arg(width)
                .arg(height)
                .arg(outputBandCount)
                .arg(memoryEstimate / (1024.0 * 1024.0), 0, 'f', 1)
                .arg(bandDetails.join('\n'))
                .arg(outputAbsolute);
        }
        return true;
    } catch (const std::bad_alloc&) {
        return fail(error, QStringLiteral("内存不足，未保留半成品。请裁剪影像后重试。"));
    } catch (const std::exception& exception) {
        return fail(error, QStringLiteral("增强处理失败：%1")
                        .arg(QString::fromUtf8(exception.what())));
    }
}

// =========================================================================
// 五、内置合成数据与外部栅格自测
// =========================================================================

bool enhancementSelfTest(QString* report, const QString& datasetRoot) {
    registerGdal();
    QStringList log;
    bool allPassed = true;
    int totalChecks = 0;
    int passedChecks = 0;
    auto check = [&](bool passed, const QString& message) {
        log << (passed ? QStringLiteral("PASS ") : QStringLiteral("FAIL ")) + message;
        ++totalChecks;
        if (passed) {
            ++passedChecks;
        }
        allPassed &= passed;
    };
    auto synthetic = [](int width, int height, const std::function<double(int, int)>& generator) {
        Plane plane;
        plane.width = width;
        plane.height = height;
        plane.values.resize(static_cast<std::size_t>(width) * height);
        plane.valid.assign(plane.values.size(), 255);
        double sum = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto i = static_cast<std::size_t>(y) * width + x;
                plane.values[i] = generator(x, y);
                sum += plane.values[i];
            }
        }
        plane.count = plane.values.size();
        plane.mean = sum / plane.count;
        const auto limits = std::minmax_element(plane.values.begin(), plane.values.end());
        plane.minimum = *limits.first;
        plane.maximum = *limits.second;
        for (double value : plane.values) {
            plane.variance += (value - plane.mean) * (value - plane.mean) / plane.count;
        }
        return plane;
    };

    QString error;
    std::vector<float> result;
    EnhancementOptions options;

    const Plane ramp = synthetic(4, 4, [](int x, int y) { return x + 4.0 * y; });
    for (int methodIndex = 0; methodIndex <= 4; ++methodIndex) {
        options.method = static_cast<EnhancementMethod>(methodIndex);
        const bool ok = processPlane(ramp, options, &result, {}, &error);
        bool monotonic = ok && result.size() == 16;
        for (std::size_t i = 1; monotonic && i < result.size(); ++i) {
            monotonic = result[i] >= result[i - 1] &&
                std::isfinite(result[i]) &&
                result[i] >= 0 &&
                result[i] <= 255;
        }
        check(monotonic,
              QStringLiteral("%1：递增 ramp 输出有限、单调、范围 0..255")
                  .arg(methodName(options.method)));
        if (methodIndex == 0 || methodIndex == 1 || methodIndex == 3) {
            check(ok && std::abs(result.front()) < 1e-5 && std::abs(result.back() - 255) < 1e-5,
                  QStringLiteral("%1：端点映射 0、255").arg(methodName(options.method)));
        }
        if (methodIndex == 2) {
            const double expected =
                255 * (0 - (7.5 - 2 * std::sqrt(21.25))) / (4 * std::sqrt(21.25));
            check(ok && std::abs(result.front() - expected) < 1e-4,
                  QStringLiteral("标准差拉伸：总体方差 21.25，首像元=%1")
                      .arg(result.front(), 0, 'g', 10));
        }
    }

    const Plane constant = synthetic(8, 8, [](int, int) { return 17.0; });
    for (int methodIndex = 0; methodIndex <= 9; ++methodIndex) {
        options.method = static_cast<EnhancementMethod>(methodIndex);
        options.kernel = {0, 0, 0, 0, 1, 0, 0, 0, 0};
        const bool ok = processPlane(constant, options, &result, {}, &error);
        const double expected = methodIndex <= 4 ? 127.5 : 17.0;
        const bool allMatch = std::all_of(result.begin(), result.end(), [&](float value) {
            return std::abs(value - expected) < 1e-5;
        });
        check(ok && allMatch,
              QStringLiteral("%1：常数边界=%2").arg(methodName(options.method)).arg(expected));
    }

    options.method = EnhancementMethod::CustomConvolution;
    options.kernel = {0, 0, 0, 1, 0, 0, 0, 0, 0};
    bool ok = processPlane(ramp, options, &result, {}, &error);
    check(ok && result[5] == 6,
          QStringLiteral("非对称卷积核翻转验证：中心 (1,1) 输出右邻值 6"));

    options.method = EnhancementMethod::Mean;
    Plane masked = constant;
    masked.valid[0] = 0;
    masked.values[0] = -9999;
    ok = processPlane(masked, options, &result, {}, &error);
    check(ok && std::isnan(result[0]) && std::abs(result[1] - 17) < 1e-6,
          QStringLiteral("均值滤波忽略无效邻居，中心掩膜不扩张"));

    const Plane impulse = synthetic(5, 5, [](int x, int y) {
        return x == 2 && y == 2 ? 9.0 : 0.0;
    });
    const auto linearFilters = {
        EnhancementMethod::Mean,
        EnhancementMethod::Gaussian,
        EnhancementMethod::Sharpen
    };
    for (auto method : linearFilters) {
        options.method = method;
        ok = processPlane(impulse, options, &result, {}, &error);
        const double expected = method == EnhancementMethod::Mean
            ? 1.0
            : (method == EnhancementMethod::Gaussian ? 2.25 : 45.0);
        check(ok && std::abs(result[12] - expected) < 1e-6,
              QStringLiteral("%1：5×5 中心幅值 9 的脉冲，中心输出=%2，解析预期=%3")
                  .arg(methodName(method))
                  .arg(result[12], 0, 'g', 12)
                  .arg(expected));
    }

    options.method = EnhancementMethod::Median;
    ok = processPlane(impulse, options, &result, {}, &error);
    check(ok && std::abs(result[12]) < 1e-6,
          QStringLiteral("中值滤波：5×5 中心幅值 9 的孤立亮点被剔除，中心输出=%1（预期 0）")
              .arg(result[12], 0, 'g', 12));
    Plane outlier = synthetic(5, 5, [](int x, int y) { return x + 5.0 * y; });
    outlier.values[12] = 999.0;
    ok = processPlane(outlier, options, &result, {}, &error);
    check(ok && std::abs(result[12] - 13.0) < 1e-6,
          QStringLiteral("中值滤波：3×3 窗口内单个野值 999 被排序剔除，中心输出=%1")
              .arg(result[12], 0, 'g', 12));

    std::vector<Complex> fft(64);
    for (std::size_t i = 0; i < fft.size(); ++i) {
        fft[i] = std::sin(i * 0.37) + 0.2 * i;
    }
    const auto original = fft;
    ok = fft2d(&fft, 8, 8, false, {}, &error) && fft2d(&fft, 8, 8, true, {}, &error);
    double fftError = 0;
    for (std::size_t i = 0; i < fft.size(); ++i) {
        fftError = std::max(fftError, std::abs(fft[i] - original[i]));
    }
    check(ok && fftError < 1e-10,
          QStringLiteral("FFT 二维往返最大绝对误差=%1").arg(fftError, 0, 'g', 12));

    options.method = EnhancementMethod::Spectrum;
    ok = processPlane(constant, options, &result, {}, &error);
    check(ok && result[4 * 8 + 4] == 255 && std::abs(result[0]) < 1e-5,
          QStringLiteral("常数影像 FFT：DC 位于居中像元 (4,4)，值 255"));

    options.method = EnhancementMethod::LowPass;
    ok = processPlane(constant, options, &result, {}, &error);
    {
        double deviation = 0;
        for (float value : result) {
            deviation = std::max(deviation, std::abs(static_cast<double>(value) - 17.0));
        }
        check(ok && deviation < 1e-5,
              QStringLiteral("Gaussian 低通：常数/DC 验证最大偏差=%1").arg(deviation, 0, 'g', 12));
    }

    const Plane stripes = synthetic(32, 32, [](int x, int) {
        return 100 + 20 * std::cos(2 * kPi * 0.25 * x);
    });
    options.method = EnhancementMethod::LowPass;
    options.cutoff = 0.1;
    ok = processPlane(stripes, options, &result, {}, &error);
    {
        const double lowGain = std::exp(-0.25 * 0.25 / (2 * 0.1 * 0.1));
        double deviation = 0;
        for (std::size_t i = 0; i < result.size(); ++i) {
            const double wave = 20 * std::cos(2 * kPi * 0.25 * static_cast<double>(i % 32));
            const double expected = 100 + wave * lowGain;
            deviation = std::max(deviation, std::abs(result[i] - expected));
        }
        check(ok && deviation < 1e-4,
              QStringLiteral("Gaussian 低通：f=0.25 正弦解析频率响应，最大绝对误差=%1")
                  .arg(deviation, 0, 'g', 12));
    }

    QTemporaryDir temporary;
    if (!temporary.isValid()) {
        check(false, QStringLiteral("临时测试目录创建失败"));
    } else {
        const QString input = temporary.filePath(QStringLiteral("source.tif"));
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        Dataset source(driver
            ? driver->Create(input.toUtf8().constData(), 4, 4, 2, GDT_Float32, nullptr)
            : nullptr);
        bool fixtureOk = static_cast<bool>(source);
        if (source) {
            double transform[6] = {100, 2, 0, 200, 0, -2};
            fixtureOk &= source->SetGeoTransform(transform) == CE_None;
            fixtureOk &=
                source->SetProjection("LOCAL_CS[\"test local grid\",UNIT[\"metre\",1]]") == CE_None;
            std::vector<float> fixture(ramp.values.begin(), ramp.values.end());
            fixture[0] = -9999;
            fixtureOk &= source->GetRasterBand(1)->SetNoDataValue(-9999) == CE_None;
            fixtureOk &= source->GetRasterBand(1)->RasterIO(
                             GF_Write, 0, 0, 4, 4, fixture.data(), 4, 4,
                             GDT_Float32, 0, 0, nullptr) == CE_None;
            for (std::size_t i = 0; i < fixture.size(); ++i) {
                fixture[i] = static_cast<float>(100 + ramp.values[i]);
            }
            fixture[3] = -9999;
            fixtureOk &= source->GetRasterBand(2)->SetNoDataValue(-9999) == CE_None;
            fixtureOk &= source->GetRasterBand(2)->RasterIO(
                             GF_Write, 0, 0, 4, 4, fixture.data(), 4, 4,
                             GDT_Float32, 0, 0, nullptr) == CE_None;
            fixtureOk &= source->CreateMaskBand(GMF_PER_DATASET) == CE_None;
            std::vector<GByte> fixtureMask(16, 255);
            fixtureMask[2] = 0;
            fixtureOk &= source->GetRasterBand(1)->GetMaskBand()->RasterIO(
                             GF_Write, 0, 0, 4, 4, fixtureMask.data(), 4, 4,
                             GDT_Byte, 0, 0, nullptr) == CE_None;
            source.reset();
        }
        const QString output = temporary.filePath(QStringLiteral("enhanced.tif"));
        options = EnhancementOptions{};
        QString summary;
        ok = fixtureOk && enhanceRaster(input, output, options, &summary, &error);
        Dataset written = ok ? openRead(output) : Dataset();
        double transform[6]{};
        std::vector<float> pixels(16);
        std::vector<GByte> mask(16);
        bool correct = written &&
            written->GetRasterCount() == 2 &&
            written->GetRasterXSize() == 4 &&
            written->GetRasterYSize() == 4;
        if (correct) {
            auto* band1 = written->GetRasterBand(1);
            correct &= band1->GetRasterDataType() == GDT_Float32;
            correct &= written->GetGeoTransform(transform) == CE_None &&
                transform[0] == 100 && transform[5] == -2;
            correct &= *written->GetProjectionRef() != '\0';
            correct &= band1->RasterIO(GF_Read, 0, 0, 4, 4, pixels.data(), 4, 4,
                                       GDT_Float32, 0, 0, nullptr) == CE_None;
            correct &= band1->GetMaskBand()->RasterIO(GF_Read, 0, 0, 4, 4, mask.data(), 4, 4,
                                                      GDT_Byte, 0, 0, nullptr) == CE_None;
            correct &= std::isnan(pixels[0]) && std::isnan(pixels[2]) &&
                mask[0] == 0 && mask[2] == 0 && mask[1] != 0 &&
                std::abs(pixels[1]) < 1e-5 && pixels[15] == 255;

            auto* band2 = written->GetRasterBand(2);
            correct &= band2->RasterIO(GF_Read, 0, 0, 4, 4, pixels.data(), 4, 4,
                                       GDT_Float32, 0, 0, nullptr) == CE_None;
            correct &= band2->GetMaskBand()->RasterIO(GF_Read, 0, 0, 4, 4, mask.data(), 4, 4,
                                                      GDT_Byte, 0, 0, nullptr) == CE_None;
            correct &= mask[0] != 0 && mask[2] == 0 && mask[3] == 0 &&
                pixels[0] == 0 && pixels[15] == 255;
            const char* displayRangeMax = written->GetMetadataItem("DISPLAY_RANGE_MAX");
            correct &= displayRangeMax && QByteArray(displayRangeMax) == "255";
        }
        check(correct,
              QStringLiteral("GeoTIFF 实际读写：Float32、4×4×2、仿射/投影、NoData 与显式 mask 求交、逐波段派生 mask、0/255 端点与显示范围"));

        written.reset();
        const QString selected = temporary.filePath(QStringLiteral("band2.tif"));
        options.band = 2;
        const bool selectedOk = enhanceRaster(input, selected, options, &summary, &error);
        Dataset selectedData = selectedOk ? openRead(selected) : Dataset();
        const char* selectedSource = selectedData
            ? selectedData->GetRasterBand(1)->GetMetadataItem("SOURCE_BAND")
            : nullptr;
        check(selectedData && selectedData->GetRasterCount() == 1 &&
                  selectedSource && QByteArray(selectedSource) == "2",
              QStringLiteral("选取源第 2 波段输出单波段，并记录 SOURCE_BAND=2"));

        selectedData.reset();
        options.band = 0;
        check(!enhanceRaster(input, output, options, &summary, &error) && QFileInfo::exists(output),
              QStringLiteral("拒绝已存在输出且保留旧结果"));
        check(!enhanceRaster(input, input, options, &summary, &error) && QFileInfo::exists(input),
              QStringLiteral("拒绝源路径覆盖"));
        const QString canceled = temporary.filePath(QStringLiteral("canceled.tif"));
        check(!enhanceRaster(input, canceled, options, &summary, &error,
                             [](double fraction) { return fraction < 0.3; }) &&
                  !QFileInfo::exists(canceled),
              QStringLiteral("进度取消：不留下本次半成品"));
        options.method = EnhancementMethod::CustomConvolution;
        options.kernel = {1, 1, 1, 1};
        check(!enhanceRaster(input, canceled, options, &summary, &error) &&
                  !QFileInfo::exists(canceled),
              QStringLiteral("拒绝偶数阶自定义核"));
    }

    if (!datasetRoot.isEmpty() && QFileInfo(datasetRoot).isFile()) {
        Dataset external = openRead(datasetRoot);
        if (!external) {
            check(false, QStringLiteral("无法读取外部栅格：%1").arg(datasetRoot));
        } else {
            Plane patch;
            const int width = std::min(128, external->GetRasterXSize());
            const int height = std::min(128, external->GetRasterYSize());
            ok = width > 0 && height > 0 && external->GetRasterCount() > 0 &&
                readPlane(external->GetRasterBand(1), width, height, &patch, {}, &error);
            check(ok, QStringLiteral("外部窗口读取：%1 (%2×%3)").arg(datasetRoot).arg(width).arg(height));
            if (ok) {
                for (int methodIndex = 0; methodIndex <= 11; ++methodIndex) {
                    options = EnhancementOptions{};
                    options.method = static_cast<EnhancementMethod>(methodIndex);
                    options.kernel = {0, -1, 0, -1, 5, -1, 0, -1, 0};
                    bool passed = processPlane(patch, options, &result, {}, &error);
                    std::uint64_t finiteCount = 0;
                    for (std::size_t i = 0; i < result.size(); ++i) {
                        if (patch.valid[i]) {
                            passed &= std::isfinite(result[i]);
                            if (std::isfinite(result[i])) {
                                ++finiteCount;
                            }
                        } else {
                            passed &= std::isnan(result[i]);
                        }
                    }
                    check(passed && finiteCount == patch.count,
                          QStringLiteral("外部栅格 %1：有效=%2")
                              .arg(methodName(options.method))
                              .arg(static_cast<qulonglong>(finiteCount)));
                }
            }
        }
    }

    if (report) {
        log << QStringLiteral("增强自测：共 %1 项，%2 项通过，%3 项失败。")
                   .arg(totalChecks)
                   .arg(passedChecks)
                   .arg(totalChecks - passedChecks);
        *report = log.join('\n');
    }
    return allPassed;
}
