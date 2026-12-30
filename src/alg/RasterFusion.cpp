// ============================================================================
// RasterFusion.cpp — 多源遥感影像像素级融合（Pansharpening）与定量质量评价实现
// ----------------------------------------------------------------------------
// 模块职责：
//   实现 6 种像素级多光谱/全色融合算法（Weighted 加权、Brovey 色彩标准化、
//   IHS 三角模型、PCA 主成分变换、Gram-Schmidt 正交化、NNDiffuse 最近邻扩散）
//   以及 12 项融合质量定量评价指标（单景评价 evaluateFusion 与统一量化区间多方法
//   对比导出 CSV compareFusion）。
//   在多光谱双线性/双三次上采样、分量直方图匹配、Gram 矩阵归约、六种融合变换核
//   以及全分辨率/Wald 降分辨率评价统计中全面集成 OpenMP 多核并行加速（GDAL 数据集
//   读写严格保持单线程分块串行，确保线程安全与数值确定性）。
// ============================================================================

#include "RasterFusion.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QTemporaryDir>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// =========================================================================
// 一、常量与基础工具（GDAL 只读打开、错误处理、进度回调、临时文件保护）
// =========================================================================

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1e-6;
constexpr int kHistogramBins = 256;
constexpr int kJointLevels = 16;
constexpr int kBlockRows = 64;
constexpr int kMaxDiffusionRadius = 8;
constexpr int kCsvPrecision = 6;

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct Failure : std::runtime_error {
    explicit Failure(const QString& message) : std::runtime_error(message.toUtf8().constData()) {}
};

void require(bool condition, const QString& message) {
    if (!condition) {
        throw Failure(message);
    }
}

QString lastError(const QString& context) {
    const QString detail = QString::fromUtf8(CPLGetLastErrorMsg());
    return detail.isEmpty() ? context : context + QStringLiteral(": ") + detail;
}

void registerGdal() {
    static std::once_flag initialized;
    std::call_once(initialized, [] { GDALAllRegister(); });
}

Dataset openRaster(const QString& path) {
    return Dataset(static_cast<GDALDataset*>(GDALOpenEx(path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)), GDALClose);
}

struct OutputGuard {
    QStringList paths;
    void watch(const QString& path) {
        if (!path.isEmpty()) {
            paths << path;
        }
    }
    void release() { paths.clear(); }
    ~OutputGuard() {
        for (const QString& path : paths) {
            QFile::remove(path);
            QFile::remove(path + QStringLiteral(".aux.xml"));
            QFile::remove(path + QStringLiteral(".msk"));
        }
    }
};

void reportProgress(const std::function<bool(double)>& callback, double fraction) {
    require(!callback || callback(std::clamp(fraction, 0.0, 1.0)),
            QStringLiteral("处理已取消，未保留半成品。"));
}

struct ProgressState {
    std::function<bool(double)> callback;
    double done = 0.0;
    double total = 1.0;

    void advance(double rows) {
        done += rows;
        reportProgress(callback, total > 0.0 ? done / total : 1.0);
    }
};

// =========================================================================
// 二、影像读取、重采样、低通退化、直方图匹配与分块写盘
// =========================================================================

double cubicWeight(double distance) {
    const double x = std::abs(distance);
    if (x <= 1.0) {
        return 1.5 * x * x * x - 2.5 * x * x + 1.0;
    }
    if (x < 2.0) {
        return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
    }
    return 0.0;
}

struct MultispectralSource {
    int width = 0;
    int height = 0;
    int bands = 0;
    FusionResampling resampling = FusionResampling::Bilinear;
    std::vector<float> values;  // values[band * width * height + y * width + x]
    std::vector<GByte> valid;   // 0 表示 NaN/NoData

    size_t planeSize() const { return static_cast<size_t>(width) * static_cast<size_t>(height); }
    size_t offset(int band, int x, int y) const {
        return static_cast<size_t>(band) * planeSize() + static_cast<size_t>(y) * width + x;
    }
    bool validAt(int band, int x, int y) const { return valid[offset(band, x, y)] != 0; }
    double at(int band, int x, int y) const {
        return validAt(band, x, y) ? static_cast<double>(values[offset(band, x, y)])
                                   : std::numeric_limits<double>::quiet_NaN();
    }
};

// 支持单行与多行块读取（GDAL I/O 串行执行，掩膜与有限性检查支持 OpenMP 并行）。
struct BandCursor {
    GDALRasterBand* band = nullptr;
    GDALRasterBand* mask = nullptr;
    bool hasNoData = false;
    double noData = 0.0;
    int width = 0;

    explicit BandCursor(GDALRasterBand* source) : band(source) {
        require(band != nullptr, QStringLiteral("无法读取波段。"));
        require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
                QStringLiteral("暂不支持复数波段。"));
        width = band->GetXSize();
        int found = FALSE;
        noData = band->GetNoDataValue(&found);
        hasNoData = found != FALSE;
        if (!(band->GetMaskFlags() & GMF_ALL_VALID)) mask = band->GetMaskBand();
    }

    void readRows(int y0, int rows, double* values, GByte* valid) const {
        if (rows <= 0) return;
        const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
        require(band->RasterIO(GF_Read, 0, y0, width, rows, values, width, rows,
                               GDT_Float64, 0, 0) == CE_None,
                lastError(QStringLiteral("读取像元失败")));
        std::fill(valid, valid + total, GByte{255});
        if (mask) {
            require(mask->RasterIO(GF_Read, 0, y0, width, rows, valid, width, rows,
                                   GDT_Byte, 0, 0) == CE_None,
                    lastError(QStringLiteral("读取有效掩膜失败")));
        }
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(total);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!std::isfinite(values[idx]) || (hasNoData && values[idx] == noData)) {
                valid[idx] = 0;
            }
        }
    }

    void read(int y, double* values, GByte* valid) const {
        readRows(y, 1, values, valid);
    }
};

void loadMultispectral(GDALDataset* dataset, MultispectralSource* source, ProgressState* progress) {
    source->width = dataset->GetRasterXSize();
    source->height = dataset->GetRasterYSize();
    source->bands = dataset->GetRasterCount();
    require(source->width > 2 && source->height > 2,
            QStringLiteral("多光谱影像至少需要 3×3 像元。"));
    const std::size_t plane = source->planeSize();
    source->values.assign(plane * static_cast<std::size_t>(source->bands),
                          std::numeric_limits<float>::quiet_NaN());
    source->valid.assign(plane * static_cast<std::size_t>(source->bands), 0);
    std::vector<double> planeBuf(plane);
    std::vector<GByte> planeValid(plane);
    const std::ptrdiff_t planeCount = static_cast<std::ptrdiff_t>(plane);
    for (int band = 0; band < source->bands; ++band) {
        const BandCursor cursor(dataset->GetRasterBand(band + 1));
        require(cursor.width == source->width,
                QStringLiteral("多光谱影像各波段宽度不一致。"));
        cursor.readRows(0, source->height, planeBuf.data(), planeValid.data());
        const std::size_t base = static_cast<std::size_t>(band) * plane;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (planeCount >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < planeCount; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!planeValid[idx]) continue;
            source->values[base + idx] = static_cast<float>(planeBuf[idx]);
            source->valid[base + idx] = 255;
        }
        progress->advance(source->height);
    }
}

struct PanSource {
    BandCursor cursor;
    int width = 0;
    int height = 0;

    explicit PanSource(GDALDataset* dataset)
        : cursor(dataset->GetRasterBand(1)), width(dataset->GetRasterXSize()),
          height(dataset->GetRasterYSize()) {
        require(dataset->GetRasterCount() == 1, QStringLiteral("全色影像必须为单波段。"));
        require(width > 2 && height > 2, QStringLiteral("全色影像至少需要 3×3 像元。"));
    }

    void readBlock(int y0, int rows, std::vector<double>* values,
                   std::vector<GByte>* valid) const {
        const size_t planeSize = static_cast<size_t>(rows) * width;
        values->resize(planeSize);
        valid->resize(planeSize);
        cursor.readRows(y0, rows, values->data(), valid->data());
    }
};

// --- 数值直方图与分量匹配 ---

struct ValueHistogram {
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    std::array<double, kHistogramBins> counts{};
    double total = 0.0;
    std::array<double, kHistogramBins + 1> cumulative{};

    void addToRange(double value) {
        if (!std::isfinite(value)) return;
        low = std::min(low, value);
        high = std::max(high, value);
    }

    bool empty() const { return !(high >= low) || total <= 0.0; }

    int binIndex(double value) const {
        if (!(high > low)) return 0;
        const double scaled = (value - low) / (high - low) * kHistogramBins;
        const int index = static_cast<int>(scaled);
        return std::clamp(index, 0, kHistogramBins - 1);
    }

    void addCount(double value) {
        if (!std::isfinite(value)) return;
        counts[static_cast<size_t>(binIndex(value))] += 1.0;
        total += 1.0;
    }

    void buildCumulative() {
        cumulative[0] = 0.0;
        double running = 0.0;
        for (int i = 0; i < kHistogramBins; ++i) {
            running += counts[static_cast<size_t>(i)];
            cumulative[static_cast<size_t>(i) + 1] = total > 0.0 ? running / total : 0.0;
        }
    }

    double probability(double value) const {
        if (empty()) return 0.0;
        const int index = binIndex(value);
        const double width = (high - low) / kHistogramBins;
        double fraction = 0.0;
        if (width > 0.0) {
            fraction = std::clamp((value - (low + index * width)) / width, 0.0, 1.0);
        }
        return cumulative[static_cast<size_t>(index)] +
               fraction * (cumulative[static_cast<size_t>(index) + 1] -
                           cumulative[static_cast<size_t>(index)]);
    }

    double valueAt(double probability) const {
        if (empty()) return low;
        const double target = std::clamp(probability, 0.0, 1.0);
        const auto first = cumulative.begin() + 1;
        const auto found = std::lower_bound(first, cumulative.end(), target);
        const int index = std::clamp(static_cast<int>(found - cumulative.begin()), 1,
                                     kHistogramBins);
        const double below = cumulative[static_cast<size_t>(index) - 1];
        const double above = cumulative[static_cast<size_t>(index)];
        const double width = (high - low) / kHistogramBins;
        double fraction = 0.0;
        if (above > below) {
            fraction = std::clamp((target - below) / (above - below), 0.0, 1.0);
        }
        return low + (index - 1 + fraction) * width;
    }
};

struct ComponentMatch {
    bool histogram = true;
    ValueHistogram source;
    ValueHistogram target;
    double sourceMean = 0.0;
    double sourceDeviation = 0.0;
    double targetMean = 0.0;
    double targetDeviation = 0.0;

    double apply(double value) const {
        if (!std::isfinite(value)) return std::numeric_limits<double>::quiet_NaN();
        if (histogram) {
            if (source.empty() || target.empty()) return value;
            return target.valueAt(source.probability(value));
        }
        if (!(sourceDeviation > 0.0)) return targetMean;
        return targetMean + (value - sourceMean) * (targetDeviation / sourceDeviation);
    }
};

using ComponentBlockFn = std::function<void(int y0, int rows, std::vector<double>& values)>;

ComponentMatch buildComponentMatch(const PanSource& pan, const ComponentBlockFn& component,
                                   bool histogram, ProgressState* progress) {
    ComponentMatch match;
    match.histogram = histogram;
    std::vector<double> panValues;
    std::vector<GByte> panValid;
    std::vector<double> componentValues;
    double panSum = 0.0;
    double panSumSquared = 0.0;
    double componentSum = 0.0;
    double componentSumSquared = 0.0;
    double panCount = 0.0;
    double componentCount = 0.0;

    for (int y0 = 0; y0 < pan.height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, pan.height - y0);
        pan.readBlock(y0, rows, &panValues, &panValid);
        component(y0, rows, componentValues);
        const size_t planeSize = static_cast<size_t>(rows) * pan.width;
        require(componentValues.size() == planeSize,
                QStringLiteral("分量统计的内部缓冲区尺寸不一致。"));
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
#ifdef _OPENMP
#pragma omp parallel if (count >= 8192)
        {
            double lPanMin = std::numeric_limits<double>::infinity();
            double lPanMax = -std::numeric_limits<double>::infinity();
            double lPanSum = 0.0;
            double lPanSq = 0.0;
            double lPanCnt = 0.0;
            double lCmpMin = std::numeric_limits<double>::infinity();
            double lCmpMax = -std::numeric_limits<double>::infinity();
            double lCmpSum = 0.0;
            double lCmpSq = 0.0;
            double lCmpCnt = 0.0;

#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (panValid[idx]) {
                    const double pv = panValues[idx];
                    lPanMin = std::min(lPanMin, pv);
                    lPanMax = std::max(lPanMax, pv);
                    lPanSum += pv;
                    lPanSq += pv * pv;
                    lPanCnt += 1.0;
                }
                const double cv = componentValues[idx];
                if (std::isfinite(cv)) {
                    lCmpMin = std::min(lCmpMin, cv);
                    lCmpMax = std::max(lCmpMax, cv);
                    lCmpSum += cv;
                    lCmpSq += cv * cv;
                    lCmpCnt += 1.0;
                }
            }

#pragma omp critical
            {
                if (lPanCnt > 0.0) {
                    match.source.low = std::min(match.source.low, lPanMin);
                    match.source.high = std::max(match.source.high, lPanMax);
                    panSum += lPanSum;
                    panSumSquared += lPanSq;
                    panCount += lPanCnt;
                }
                if (lCmpCnt > 0.0) {
                    match.target.low = std::min(match.target.low, lCmpMin);
                    match.target.high = std::max(match.target.high, lCmpMax);
                    componentSum += lCmpSum;
                    componentSumSquared += lCmpSq;
                    componentCount += lCmpCnt;
                }
            }
        }
#else
        for (size_t i = 0; i < planeSize; ++i) {
            if (panValid[i]) {
                const double value = panValues[i];
                match.source.addToRange(value);
                panSum += value;
                panSumSquared += value * value;
                panCount += 1.0;
            }
            const double value = componentValues[i];
            if (std::isfinite(value)) {
                match.target.addToRange(value);
                componentSum += value;
                componentSumSquared += value * value;
                componentCount += 1.0;
            }
        }
#endif
        progress->advance(rows);
    }
    require(panCount > 0.0, QStringLiteral("全色影像没有有效像元，无法做分量匹配。"));
    require(componentCount > 0.0, QStringLiteral("目标分量没有有效像元，无法做分量匹配。"));
    match.sourceMean = panSum / panCount;
    match.sourceDeviation = std::sqrt(std::max(0.0, panSumSquared / panCount -
                                                        match.sourceMean * match.sourceMean));
    match.targetMean = componentSum / componentCount;
    match.targetDeviation = std::sqrt(std::max(0.0, componentSumSquared / componentCount -
                                                         match.targetMean * match.targetMean));
    if (!histogram) {
        return match;
    }

    for (int y0 = 0; y0 < pan.height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, pan.height - y0);
        pan.readBlock(y0, rows, &panValues, &panValid);
        component(y0, rows, componentValues);
        const size_t planeSize = static_cast<size_t>(rows) * pan.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
#ifdef _OPENMP
#pragma omp parallel if (count >= 8192)
        {
            std::array<double, kHistogramBins> localSrc{};
            std::array<double, kHistogramBins> localDst{};
            double localSrcTot = 0.0;
            double localDstTot = 0.0;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (panValid[idx] && std::isfinite(panValues[idx])) {
                    localSrc[static_cast<size_t>(match.source.binIndex(panValues[idx]))] += 1.0;
                    localSrcTot += 1.0;
                }
                if (std::isfinite(componentValues[idx])) {
                    localDst[static_cast<size_t>(match.target.binIndex(componentValues[idx]))] += 1.0;
                    localDstTot += 1.0;
                }
            }
#pragma omp critical
            {
                for (int b = 0; b < kHistogramBins; ++b) {
                    match.source.counts[static_cast<size_t>(b)] += localSrc[static_cast<size_t>(b)];
                    match.target.counts[static_cast<size_t>(b)] += localDst[static_cast<size_t>(b)];
                }
                match.source.total += localSrcTot;
                match.target.total += localDstTot;
            }
        }
#else
        for (size_t i = 0; i < planeSize; ++i) {
            if (panValid[i]) {
                match.source.addCount(panValues[i]);
            }
            match.target.addCount(componentValues[i]);
        }
#endif
        progress->advance(rows);
    }
    match.source.buildCumulative();
    match.target.buildCumulative();
    return match;
}

// --- 多光谱上采样与全色块平均低通退化（OpenMP 行并行） ---

double sampleBand(const MultispectralSource& source, int band, double sourceX, double sourceY,
                  bool* ok) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    *ok = false;
    const int lastX = source.width - 1;
    const int lastY = source.height - 1;
    if (source.resampling == FusionResampling::Nearest) {
        const int x = std::clamp(static_cast<int>(std::floor(sourceX + 0.5)), 0, lastX);
        const int y = std::clamp(static_cast<int>(std::floor(sourceY + 0.5)), 0, lastY);
        if (!source.validAt(band, x, y)) return nan;
        *ok = true;
        return source.at(band, x, y);
    }
    const int taps = source.resampling == FusionResampling::Bilinear ? 2 : 4;
    const int origin = taps == 2 ? 0 : -1;
    const int x0 = static_cast<int>(std::floor(sourceX));
    const int y0 = static_cast<int>(std::floor(sourceY));
    double sum = 0.0;
    double weightSum = 0.0;
    for (int i = 0; i < taps; ++i) {
        const int rawX = x0 + origin + i;
        const int x = std::clamp(rawX, 0, lastX);
        const double offsetX = sourceX - rawX;
        const double weightX = taps == 2 ? (i == 0 ? 1.0 - sourceX + x0 : sourceX - x0)
                                         : cubicWeight(offsetX);
        if (weightX == 0.0) continue;
        for (int j = 0; j < taps; ++j) {
            const int rawY = y0 + origin + j;
            const int y = std::clamp(rawY, 0, lastY);
            const double offsetY = sourceY - rawY;
            const double weightY = taps == 2 ? (j == 0 ? 1.0 - sourceY + y0 : sourceY - y0)
                                             : cubicWeight(offsetY);
            const double weight = weightX * weightY;
            if (weight == 0.0) continue;
            if (!source.validAt(band, x, y)) return nan;
            sum += weight * source.at(band, x, y);
            weightSum += weight;
        }
    }
    if (!(std::abs(weightSum) > 1e-9)) return nan;
    *ok = true;
    return sum / weightSum;
}

void upsampleBlock(const MultispectralSource& source, double ratio, int y0, int rows, int width,
                   std::vector<double>* values, std::vector<GByte>* mask) {
    const size_t planeSize = static_cast<size_t>(rows) * width;
    values->assign(planeSize * static_cast<size_t>(source.bands),
                   std::numeric_limits<double>::quiet_NaN());
    mask->assign(planeSize, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(rows) * width >= 2048)
#endif
    for (int r = 0; r < rows; ++r) {
        const double sourceY = (y0 + r + 0.5) / ratio - 0.5;
        for (int x = 0; x < width; ++x) {
            const double sourceX = (x + 0.5) / ratio - 0.5;
            const size_t index = static_cast<size_t>(r) * width + x;
            bool allValid = true;
            for (int band = 0; band < source.bands; ++band) {
                bool ok = false;
                const double value = sampleBand(source, band, sourceX, sourceY, &ok);
                (*values)[static_cast<size_t>(band) * planeSize + index] = value;
                allValid = allValid && ok;
            }
            (*mask)[index] = allValid ? 255 : 0;
            if (!allValid) {
                for (int band = 0; band < source.bands; ++band) {
                    (*values)[static_cast<size_t>(band) * planeSize + index] =
                        std::numeric_limits<double>::quiet_NaN();
                }
            }
        }
    }
}

void buildPanLow(const PanSource& pan, int ratio, int msWidth, int msHeight,
                 std::vector<double>* values, std::vector<GByte>* valid, ProgressState* progress) {
    values->assign(static_cast<size_t>(msWidth) * msHeight,
                   std::numeric_limits<double>::quiet_NaN());
    valid->assign(static_cast<size_t>(msWidth) * msHeight, 0);
    std::vector<double> block;
    std::vector<GByte> blockValid;
    const int lowBatch = std::max(1, kBlockRows / std::max(1, ratio));
    for (int lowY0 = 0; lowY0 < msHeight; lowY0 += lowBatch) {
        const int lowRows = std::min(lowBatch, msHeight - lowY0);
        pan.readBlock(lowY0 * ratio, lowRows * ratio, &block, &blockValid);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(lowRows) * msWidth >= 1024)
#endif
        for (int dr = 0; dr < lowRows; ++dr) {
            const int lowY = lowY0 + dr;
            for (int lowX = 0; lowX < msWidth; ++lowX) {
                double sum = 0.0;
                int count = 0;
                for (int r = 0; r < ratio; ++r) {
                    const size_t panRowBase =
                        static_cast<size_t>(dr * ratio + r) * static_cast<size_t>(pan.width);
                    for (int c = 0; c < ratio; ++c) {
                        const size_t index = panRowBase + static_cast<size_t>(lowX * ratio + c);
                        if (!blockValid[index]) continue;
                        sum += block[index];
                        count += 1;
                    }
                }
                const size_t target = static_cast<size_t>(lowY) * msWidth + lowX;
                if (count == 0) continue;
                (*values)[target] = sum / count;
                (*valid)[target] = 255;
            }
        }
        progress->advance(static_cast<double>(lowRows));
    }
}

// --- 融合上下文与分块写盘 ---

struct FusionContext {
    const MultispectralSource* multispectral = nullptr;
    const PanSource* pan = nullptr;
    const FusionOptions* options = nullptr;
    std::vector<double> panLow;
    std::vector<GByte> panLowValid;
    int ratio = 1;
    int width = 0;
    int height = 0;
    int bands = 0;

    bool panLowValidAt(int x, int y) const {
        return panLowValid[static_cast<size_t>(y) * multispectral->width + x] != 0;
    }
    double panLowAt(int x, int y) const {
        return panLow[static_cast<size_t>(y) * multispectral->width + x];
    }
};

using BlockFn = std::function<void(int y0, int rows, std::vector<double>& values)>;

struct WriteSummary {
    double maskPixels = 0.0;
    std::vector<std::pair<double, double>> stretchRange;
};

void writeBlock(GDALDataset* output, const std::vector<double>& values, int width, int y0,
                int rows, int bands, WriteSummary* summary) {
    const size_t planeSize = static_cast<size_t>(rows) * width;
    for (int band = 0; band < bands; ++band) {
        double* buffer = const_cast<double*>(values.data()) + static_cast<size_t>(band) * planeSize;
        require(output->GetRasterBand(band + 1)
                        ->RasterIO(GF_Write, 0, y0, width, rows, buffer, width, rows, GDT_Float64, 0,
                                   0) == CE_None,
                lastError(QStringLiteral("写入融合结果失败")));
    }
    for (size_t i = 0; i < planeSize; ++i) {
        if (!std::isfinite(values[i])) {
            summary->maskPixels += 1.0;
        }
    }
}

double histogramPercentile(const std::vector<double>& histogram, double total, double fraction,
                           double low, double high) {
    if (!(high > low) || total <= 0.0) return low;
    const double target = std::clamp(fraction, 0.0, 1.0) * total;
    const int bins = static_cast<int>(histogram.size());
    const double binWidth = (high - low) / bins;
    double running = 0.0;
    for (int i = 0; i < bins; ++i) {
        const double count = histogram[static_cast<size_t>(i)];
        if (running + count >= target && count > 0.0) {
            const double inside = std::clamp((target - running) / count, 0.0, 1.0);
            return low + (i + inside) * binWidth;
        }
        running += count;
    }
    return high;
}

void writeFusedRaster(GDALDataset* output, const BlockFn& block, int width, int height, int bands,
                      bool stretch, ProgressState* progress, WriteSummary* summary) {
    std::vector<double> values;
    if (!stretch) {
        for (int y0 = 0; y0 < height; y0 += kBlockRows) {
            const int rows = std::min(kBlockRows, height - y0);
            block(y0, rows, values);
            require(values.size() == static_cast<size_t>(bands) * rows * width,
                    QStringLiteral("融合分块结果尺寸不一致。"));
            writeBlock(output, values, width, y0, rows, bands, summary);
            progress->advance(rows);
        }
        return;
    }

    std::vector<double> low(static_cast<size_t>(bands),
                            std::numeric_limits<double>::infinity());
    std::vector<double> high(static_cast<size_t>(bands),
                             -std::numeric_limits<double>::infinity());
    for (int y0 = 0; y0 < height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, height - y0);
        block(y0, rows, values);
        const size_t planeSize = static_cast<size_t>(rows) * width;
        for (int band = 0; band < bands; ++band) {
            for (size_t i = 0; i < planeSize; ++i) {
                const double value = values[static_cast<size_t>(band) * planeSize + i];
                if (!std::isfinite(value)) continue;
                low[static_cast<size_t>(band)] = std::min(low[static_cast<size_t>(band)], value);
                high[static_cast<size_t>(band)] = std::max(high[static_cast<size_t>(band)], value);
            }
        }
        progress->advance(rows);
    }

    constexpr int kStretchBins = 4096;
    std::vector<double> histograms(static_cast<size_t>(bands) * kStretchBins, 0.0);
    std::vector<double> totals(static_cast<size_t>(bands), 0.0);
    for (int y0 = 0; y0 < height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, height - y0);
        block(y0, rows, values);
        const size_t planeSize = static_cast<size_t>(rows) * width;
        for (int band = 0; band < bands; ++band) {
            const double span = high[static_cast<size_t>(band)] - low[static_cast<size_t>(band)];
            for (size_t i = 0; i < planeSize; ++i) {
                const double value = values[static_cast<size_t>(band) * planeSize + i];
                if (!std::isfinite(value)) continue;
                int bin = 0;
                if (span > 0.0) {
                    bin = static_cast<int>((value - low[static_cast<size_t>(band)]) / span *
                                           kStretchBins);
                    bin = std::clamp(bin, 0, kStretchBins - 1);
                }
                histograms[static_cast<size_t>(band) * kStretchBins + bin] += 1.0;
                totals[static_cast<size_t>(band)] += 1.0;
            }
        }
        progress->advance(rows);
    }

    summary->stretchRange.resize(static_cast<size_t>(bands));
    std::vector<double> stretchLow(static_cast<size_t>(bands), 0.0);
    std::vector<double> stretchHigh(static_cast<size_t>(bands), 255.0);
    for (int band = 0; band < bands; ++band) {
        const std::vector<double> histogram(
            histograms.begin() + static_cast<std::ptrdiff_t>(band) * kStretchBins,
            histograms.begin() + static_cast<std::ptrdiff_t>(band + 1) * kStretchBins);
        const double lowValue = histogramPercentile(
            histogram, totals[static_cast<size_t>(band)], 0.02, low[static_cast<size_t>(band)],
            high[static_cast<size_t>(band)]);
        const double highValue = histogramPercentile(
            histogram, totals[static_cast<size_t>(band)], 0.98, low[static_cast<size_t>(band)],
            high[static_cast<size_t>(band)]);
        stretchLow[static_cast<size_t>(band)] = lowValue;
        stretchHigh[static_cast<size_t>(band)] = highValue;
        summary->stretchRange[static_cast<size_t>(band)] = {lowValue, highValue};
    }

    for (int y0 = 0; y0 < height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, height - y0);
        block(y0, rows, values);
        const size_t planeSize = static_cast<size_t>(rows) * width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        for (int band = 0; band < bands; ++band) {
            const double span = stretchHigh[static_cast<size_t>(band)] -
                                stretchLow[static_cast<size_t>(band)];
            const double lowVal = stretchLow[static_cast<size_t>(band)];
            double* plane = values.data() + static_cast<size_t>(band) * planeSize;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (!std::isfinite(plane[idx])) continue;
                if (!(span > 0.0)) {
                    plane[idx] = 0.0;
                    continue;
                }
                const double scaled = (plane[idx] - lowVal) / span * 255.0;
                plane[idx] = std::clamp(scaled, 0.0, 255.0);
            }
        }
        writeBlock(output, values, width, y0, rows, bands, summary);
        progress->advance(rows);
    }
}

struct FusionBlock {
    std::vector<double> ms0;
    std::vector<double> pan;
    std::vector<GByte> panValid;
    std::vector<GByte> mask;
};

void readFusionBlock(const FusionContext& context, int y0, int rows, FusionBlock* block) {
    upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &block->ms0,
                  &block->mask);
    context.pan->readBlock(y0, rows, &block->pan, &block->panValid);
    const size_t planeSize = static_cast<size_t>(rows) * context.width;
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!block->panValid[idx] || !std::isfinite(block->pan[idx])) {
            block->mask[idx] = 0;
        }
    }
}

void applyFusionMask(std::vector<double>* values, const std::vector<GByte>& mask, int rows,
                     int width, int bands) {
    const size_t planeSize = static_cast<size_t>(rows) * width;
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
    const double nan = std::numeric_limits<double>::quiet_NaN();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (mask[idx]) {
            continue;
        }
        for (int band = 0; band < bands; ++band) {
            (*values)[static_cast<size_t>(band) * planeSize + idx] = nan;
        }
    }
}

std::array<int, 3> requireColorBands(const FusionOptions& options, int bands) {
    const std::array<int, 3> numbers = {options.redBand, options.greenBand, options.blueBand};
    for (int number : numbers) {
        require(number >= 1 && number <= bands,
                QStringLiteral("指定的彩色波段号 %1 超出影像波段范围 1..%2。")
                    .arg(number)
                    .arg(bands));
    }
    require(numbers[0] != numbers[1] && numbers[1] != numbers[2] && numbers[0] != numbers[2],
            QStringLiteral("红、绿、蓝波段号必须互不相同。"));
    return {numbers[0] - 1, numbers[1] - 1, numbers[2] - 1};
}

// =========================================================================
// 三、六种像素级融合核心算法与 fuseImages 入口
// =========================================================================

// --- 算法 1：加权融合（Weighted） ---

struct CorrelationAccumulator {
    double count = 0.0;
    double sumX = 0.0;
    double sumY = 0.0;
    double sumXX = 0.0;
    double sumYY = 0.0;
    double sumXY = 0.0;

    void add(double x, double y) {
        count += 1.0;
        sumX += x;
        sumY += y;
        sumXX += x * x;
        sumYY += y * y;
        sumXY += x * y;
    }

    double correlation() const {
        if (count < 2.0) return 0.0;
        const double meanX = sumX / count;
        const double meanY = sumY / count;
        const double varianceX = sumXX / count - meanX * meanX;
        const double varianceY = sumYY / count - meanY * meanY;
        if (!(varianceX > 0.0) || !(varianceY > 0.0)) return 0.0;
        const double covariance = sumXY / count - meanX * meanY;
        return std::clamp(covariance / std::sqrt(varianceX * varianceY), -1.0, 1.0);
    }
};

struct WeightedModel {
    std::vector<double> panWeights;
    std::vector<double> multispectralWeights;
    std::vector<double> correlations;
};

WeightedModel buildWeightedModel(const FusionContext& context, ProgressState* progress) {
    const MultispectralSource& ms = *context.multispectral;
    const FusionOptions& options = *context.options;
    std::vector<CorrelationAccumulator> accumulators(static_cast<size_t>(ms.bands));
    for (int y = 0; y < ms.height; ++y) {
        for (int x = 0; x < ms.width; ++x) {
            if (!context.panLowValidAt(x, y)) continue;
            const double pan = context.panLowAt(x, y);
            for (int band = 0; band < ms.bands; ++band) {
                if (!ms.validAt(band, x, y)) continue;
                accumulators[static_cast<size_t>(band)].add(pan, ms.at(band, x, y));
            }
        }
        progress->advance(1.0);
    }
    const int manualCount = static_cast<int>(options.bandWeights.size());
    WeightedModel model;
    model.panWeights.assign(static_cast<size_t>(ms.bands), 0.0);
    model.multispectralWeights.assign(static_cast<size_t>(ms.bands), 0.0);
    model.correlations.assign(static_cast<size_t>(ms.bands), 0.0);
    for (int band = 0; band < ms.bands; ++band) {
        const double correlation = accumulators[static_cast<size_t>(band)].correlation();
        model.correlations[static_cast<size_t>(band)] = correlation;
        double panWeight = 0.0;
        if (!options.autoWeights && band < manualCount) {
            panWeight = std::clamp(options.bandWeights.at(band), 0.0, 1.0);
        } else {
            const double clamped = std::clamp(correlation, -1.0 + kEps, 1.0);
            panWeight = clamped / (1.0 + clamped);
        }
        model.panWeights[static_cast<size_t>(band)] = panWeight;
        model.multispectralWeights[static_cast<size_t>(band)] = 1.0 - panWeight;
    }
    return model;
}

BlockFn weightedBlock(const FusionContext& context, WeightedModel model,
                      std::vector<ComponentMatch> matches) {
    return [&context, model, matches](int y0, int rows, std::vector<double>& values) {
        const bool matched = !matches.empty();
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize * static_cast<size_t>(context.bands),
                      std::numeric_limits<double>::quiet_NaN());
        for (int band = 0; band < context.bands; ++band) {
            const double panWeight = model.panWeights[static_cast<size_t>(band)];
            const double msWeight = model.multispectralWeights[static_cast<size_t>(band)];
            const double* ms0 = block.ms0.data() + static_cast<size_t>(band) * planeSize;
            double* target = values.data() + static_cast<size_t>(band) * planeSize;
            const ComponentMatch* match =
                matched ? &matches[static_cast<size_t>(band)] : nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const double pan = match ? match->apply(block.pan[idx]) : block.pan[idx];
                target[idx] = panWeight * pan + msWeight * ms0[idx];
            }
        }
        applyFusionMask(&values, block.mask, rows, context.width, context.bands);
    };
}

// --- 算法 2：Brovey 变换融合 ---

BlockFn broveyBlock(const FusionContext& context, std::array<int, 3> color, ComponentMatch match,
                    bool matched) {
    return [&context, color, match, matched](int y0, int rows, std::vector<double>& values) {
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        const double* red = block.ms0.data() + static_cast<size_t>(color[0]) * planeSize;
        const double* green = block.ms0.data() + static_cast<size_t>(color[1]) * planeSize;
        const double* blue = block.ms0.data() + static_cast<size_t>(color[2]) * planeSize;
        std::vector<double> sum(planeSize, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            sum[idx] = (red[idx] + green[idx] + blue[idx]) / 3.0;
        }
        values.assign(planeSize * static_cast<size_t>(context.bands),
                      std::numeric_limits<double>::quiet_NaN());
        for (int band = 0; band < context.bands; ++band) {
            const double* ms0 = block.ms0.data() + static_cast<size_t>(band) * planeSize;
            double* target = values.data() + static_cast<size_t>(band) * planeSize;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const double pan = matched ? match.apply(block.pan[idx]) : block.pan[idx];
                target[idx] = ms0[idx] * pan / std::max(sum[idx], kEps);
            }
        }
        applyFusionMask(&values, block.mask, rows, context.width, context.bands);
    };
}

// --- 算法 3：IHS 变换融合（三角模型） ---

void ihsForward(double red, double green, double blue, double* intensity, double* saturation,
                double* hue) {
    const double sum = red + green + blue;
    *intensity = sum / 3.0;
    if (!(std::abs(sum) > 1e-12)) {
        *saturation = 0.0;
        *hue = 0.0;
        return;
    }
    *saturation = 1.0 - 3.0 * std::min({red, green, blue}) / sum;
    const double numerator = (red - green) + (red - blue);
    const double denominator =
        2.0 * std::sqrt((red - green) * (red - green) + (red - blue) * (green - blue));
    if (!(denominator > 1e-12) || !(std::abs(*saturation) > 1e-12)) {
        *hue = 0.0;
        return;
    }
    double angle = std::acos(std::clamp(numerator / denominator, -1.0, 1.0));
    if (blue > green) {
        angle = 2.0 * kPi - angle;
    }
    *hue = angle / (2.0 * kPi);
}

void ihsInverse(double intensity, double saturation, double hue, double* red, double* green,
                double* blue) {
    const double angle = hue * 2.0 * kPi;
    if (angle < 2.0 * kPi / 3.0) {
        *blue = intensity * (1.0 - saturation);
        *red = intensity * (1.0 + saturation * std::cos(angle) / std::cos(kPi / 3.0 - angle));
        *green = 3.0 * intensity - (*red + *blue);
    } else if (angle < 4.0 * kPi / 3.0) {
        *red = intensity * (1.0 - saturation);
        *green = intensity * (1.0 + saturation * std::cos(angle - 2.0 * kPi / 3.0) /
                                        std::cos(kPi - angle));
        *blue = 3.0 * intensity - (*red + *green);
    } else {
        *green = intensity * (1.0 - saturation);
        *blue = intensity * (1.0 + saturation * std::cos(angle - 4.0 * kPi / 3.0) /
                                       std::cos(5.0 * kPi / 3.0 - angle));
        *red = 3.0 * intensity - (*green + *blue);
    }
}

ComponentBlockFn multispectralBandComponent(const FusionContext& context, int band) {
    return [&context, band](int y0, int rows, std::vector<double>& values) {
        std::vector<double> ms0;
        std::vector<GByte> mask;
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &ms0, &mask);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize, std::numeric_limits<double>::quiet_NaN());
        const double* plane = ms0.data() + static_cast<size_t>(band) * planeSize;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (mask[idx]) values[idx] = plane[idx];
        }
    };
}

ComponentBlockFn broveySumComponent(const FusionContext& context,
                                    const std::array<int, 3>& color) {
    return [&context, color](int y0, int rows, std::vector<double>& values) {
        std::vector<double> ms0;
        std::vector<GByte> mask;
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &ms0, &mask);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize, std::numeric_limits<double>::quiet_NaN());
        const double* red = ms0.data() + static_cast<size_t>(color[0]) * planeSize;
        const double* green = ms0.data() + static_cast<size_t>(color[1]) * planeSize;
        const double* blue = ms0.data() + static_cast<size_t>(color[2]) * planeSize;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (mask[idx]) values[idx] = (red[idx] + green[idx] + blue[idx]) / 3.0;
        }
    };
}

ComponentBlockFn intensityComponent(const FusionContext& context, const std::array<int, 3>& color) {
    return [&context, color](int y0, int rows, std::vector<double>& values) {
        std::vector<double> ms0;
        std::vector<GByte> mask;
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &ms0, &mask);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize, std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!mask[idx]) {
                continue;
            }
            double intensity = 0.0;
            double saturation = 0.0;
            double hue = 0.0;
            ihsForward(ms0[static_cast<size_t>(color[0]) * planeSize + idx],
                       ms0[static_cast<size_t>(color[1]) * planeSize + idx],
                       ms0[static_cast<size_t>(color[2]) * planeSize + idx], &intensity, &saturation,
                       &hue);
            values[idx] = intensity;
        }
    };
}

BlockFn ihsBlock(const FusionContext& context, std::array<int, 3> color, ComponentMatch match) {
    return [&context, color, match](int y0, int rows, std::vector<double>& values) {
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        const double* red = block.ms0.data() + static_cast<size_t>(color[0]) * planeSize;
        const double* green = block.ms0.data() + static_cast<size_t>(color[1]) * planeSize;
        const double* blue = block.ms0.data() + static_cast<size_t>(color[2]) * planeSize;
        values.assign(planeSize * static_cast<size_t>(context.bands),
                      std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            double intensity = 0.0;
            double saturation = 0.0;
            double hue = 0.0;
            ihsForward(red[idx], green[idx], blue[idx], &intensity, &saturation, &hue);
            const double replacement = match.apply(block.pan[idx]);
            double newRed = 0.0;
            double newGreen = 0.0;
            double newBlue = 0.0;
            ihsInverse(replacement, saturation, hue, &newRed, &newGreen, &newBlue);
            values[static_cast<size_t>(color[0]) * planeSize + idx] = newRed;
            values[static_cast<size_t>(color[1]) * planeSize + idx] = newGreen;
            values[static_cast<size_t>(color[2]) * planeSize + idx] = newBlue;
            const double ratio = replacement / std::max(intensity, kEps);
            for (int band = 0; band < context.bands; ++band) {
                if (band == color[0] || band == color[1] || band == color[2]) continue;
                values[static_cast<size_t>(band) * planeSize + idx] =
                    block.ms0[static_cast<size_t>(band) * planeSize + idx] * ratio;
            }
        }
        applyFusionMask(&values, block.mask, rows, context.width, context.bands);
    };
}

// --- 算法 4：主成分（PCA）变换融合 ---

void jacobiEigen(const std::vector<double>& matrix, int size, std::vector<double>* values,
                 std::vector<double>* vectors) {
    std::vector<double> work = matrix;
    vectors->assign(static_cast<size_t>(size) * size, 0.0);
    for (int i = 0; i < size; ++i) {
        (*vectors)[static_cast<size_t>(i) * size + i] = 1.0;
    }
    double scale = 0.0;
    for (double value : work) {
        scale = std::max(scale, std::abs(value));
    }
    const double threshold = 1e-30 * scale * scale;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double offDiagonal = 0.0;
        for (int p = 0; p < size; ++p) {
            for (int q = p + 1; q < size; ++q) {
                const double value = work[static_cast<size_t>(p) * size + q];
                offDiagonal += value * value;
            }
        }
        if (!(offDiagonal > threshold)) break;
        for (int p = 0; p < size; ++p) {
            for (int q = p + 1; q < size; ++q) {
                const double apq = work[static_cast<size_t>(p) * size + q];
                if (!(std::abs(apq) > 1e-300)) continue;
                const double theta = (work[static_cast<size_t>(q) * size + q] -
                                      work[static_cast<size_t>(p) * size + p]) /
                                     (2.0 * apq);
                const double sign = theta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double cosine = 1.0 / std::sqrt(t * t + 1.0);
                const double sine = t * cosine;
                for (int k = 0; k < size; ++k) {
                    const double left = work[static_cast<size_t>(k) * size + p];
                    const double right = work[static_cast<size_t>(k) * size + q];
                    work[static_cast<size_t>(k) * size + p] = cosine * left - sine * right;
                    work[static_cast<size_t>(k) * size + q] = sine * left + cosine * right;
                }
                for (int k = 0; k < size; ++k) {
                    const double top = work[static_cast<size_t>(p) * size + k];
                    const double bottom = work[static_cast<size_t>(q) * size + k];
                    work[static_cast<size_t>(p) * size + k] = cosine * top - sine * bottom;
                    work[static_cast<size_t>(q) * size + k] = sine * top + cosine * bottom;
                }
                for (int k = 0; k < size; ++k) {
                    const double left = (*vectors)[static_cast<size_t>(k) * size + p];
                    const double right = (*vectors)[static_cast<size_t>(k) * size + q];
                    (*vectors)[static_cast<size_t>(k) * size + p] = cosine * left - sine * right;
                    (*vectors)[static_cast<size_t>(k) * size + q] = sine * left + cosine * right;
                }
            }
        }
    }
    values->assign(static_cast<size_t>(size), 0.0);
    for (int i = 0; i < size; ++i) {
        (*values)[static_cast<size_t>(i)] = work[static_cast<size_t>(i) * size + i];
    }
}

struct PcaModel {
    std::vector<double> mean;
    std::vector<double> values;
    std::vector<double> vectors;
    std::vector<double> contributions;
};

PcaModel buildPcaModel(const FusionContext& context, ProgressState* progress) {
    const MultispectralSource& ms = *context.multispectral;
    const int bands = ms.bands;
    const size_t size = static_cast<size_t>(bands);
    PcaModel model;
    model.mean.assign(size, 0.0);
    std::vector<double> moments(size * size, 0.0);
    double count = 0.0;
    std::vector<double> sample(size, 0.0);
    for (int y = 0; y < ms.height; ++y) {
        for (int x = 0; x < ms.width; ++x) {
            bool valid = true;
            for (int band = 0; band < bands; ++band) {
                sample[static_cast<size_t>(band)] = ms.at(band, x, y);
                valid = valid && std::isfinite(sample[static_cast<size_t>(band)]);
            }
            if (!valid) {
                continue;
            }
            count += 1.0;
            for (size_t j = 0; j < size; ++j) {
                model.mean[j] += sample[j];
                for (size_t l = j; l < size; ++l) {
                    moments[j * size + l] += sample[j] * sample[l];
                }
            }
        }
        progress->advance(1.0);
    }
    require(count > 0.0, QStringLiteral("多光谱影像没有有效像元，无法估计主成分统计量。"));
    for (double& value : model.mean) {
        value /= count;
    }
    std::vector<double> covariance(size * size, 0.0);
    for (size_t j = 0; j < size; ++j) {
        for (size_t l = j; l < size; ++l) {
            const double value = moments[j * size + l] / count - model.mean[j] * model.mean[l];
            covariance[j * size + l] = value;
            covariance[l * size + j] = value;
        }
    }
    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;
    jacobiEigen(covariance, bands, &eigenvalues, &eigenvectors);
    std::vector<int> order(size, 0);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&eigenvalues](int left, int right) {
        return eigenvalues[static_cast<size_t>(left)] > eigenvalues[static_cast<size_t>(right)];
    });
    model.values.assign(size, 0.0);
    model.vectors.assign(size * size, 0.0);
    double total = 0.0;
    for (size_t column = 0; column < size; ++column) {
        const size_t source = static_cast<size_t>(order[column]);
        model.values[column] = eigenvalues[source];
        total += std::max(eigenvalues[source], 0.0);
        for (size_t row = 0; row < size; ++row) {
            model.vectors[column * size + row] = eigenvectors[row * size + source];
        }
    }
    model.contributions.assign(size, 0.0);
    double running = 0.0;
    for (size_t column = 0; column < size; ++column) {
        running += std::max(model.values[column], 0.0);
        model.contributions[column] = total > 0.0 ? running / total : 0.0;
    }
    return model;
}

ComponentBlockFn pcaFirstComponent(const FusionContext& context, const PcaModel& model) {
    return [&context, &model](int y0, int rows, std::vector<double>& values) {
        std::vector<double> ms0;
        std::vector<GByte> mask;
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &ms0, &mask);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const size_t bands = static_cast<size_t>(context.bands);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize, std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!mask[idx]) continue;
            double sum = 0.0;
            for (size_t row = 0; row < bands; ++row) {
                sum += model.vectors[row] * (ms0[row * planeSize + idx] - model.mean[row]);
            }
            values[idx] = sum;
        }
    };
}

BlockFn pcaBlock(const FusionContext& context, PcaModel model, ComponentMatch match) {
    return [&context, model, match](int y0, int rows, std::vector<double>& values) {
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const size_t bands = static_cast<size_t>(context.bands);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize * bands, std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel if (count >= 4096)
        {
            std::vector<double> components(bands, 0.0);
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                for (size_t column = 0; column < bands; ++column) {
                    double sum = 0.0;
                    for (size_t row = 0; row < bands; ++row) {
                        sum += model.vectors[column * bands + row] *
                               (block.ms0[row * planeSize + idx] - model.mean[row]);
                    }
                    components[column] = sum;
                }
                const double replacement = match.apply(block.pan[idx]);
                for (size_t row = 0; row < bands; ++row) {
                    double sum = model.mean[row];
                    for (size_t column = 0; column < bands; ++column) {
                        const double component = column == 0 ? replacement : components[column];
                        sum += model.vectors[column * bands + row] * component;
                    }
                    values[row * planeSize + idx] = sum;
                }
            }
        }
#else
        std::vector<double> components(bands, 0.0);
        for (size_t i = 0; i < planeSize; ++i) {
            for (size_t column = 0; column < bands; ++column) {
                double sum = 0.0;
                for (size_t row = 0; row < bands; ++row) {
                    sum += model.vectors[column * bands + row] *
                           (block.ms0[row * planeSize + i] - model.mean[row]);
                }
                components[column] = sum;
            }
            const double replacement = match.apply(block.pan[i]);
            for (size_t row = 0; row < bands; ++row) {
                double sum = model.mean[row];
                for (size_t column = 0; column < bands; ++column) {
                    const double component = column == 0 ? replacement : components[column];
                    sum += model.vectors[column * bands + row] * component;
                }
                values[row * planeSize + i] = sum;
            }
        }
#endif
        applyFusionMask(&values, block.mask, rows, context.width, context.bands);
    };
}

// --- 算法 5：Gram-Schmidt（GS）变换融合 ---

struct AffineModel {
    double offset = 0.0;
    std::vector<double> weights;
};

double evaluateAffine(const AffineModel& model, const std::vector<double>& block, size_t planeSize,
                      size_t index, int bands) {
    double value = model.offset;
    for (int band = 0; band < bands; ++band) {
        value += model.weights[static_cast<size_t>(band)] *
                 block[static_cast<size_t>(band) * planeSize + index];
    }
    return value;
}

bool solveLinearSystem(int size, std::vector<double> matrix, const std::vector<double>& rhs,
                       std::vector<double>* solution) {
    std::vector<double> vector = rhs;
    for (int column = 0; column < size; ++column) {
        int pivot = column;
        for (int row = column + 1; row < size; ++row) {
            if (std::abs(matrix[static_cast<size_t>(row) * size + column]) >
                std::abs(matrix[static_cast<size_t>(pivot) * size + column])) {
                pivot = row;
            }
        }
        if (!(std::abs(matrix[static_cast<size_t>(pivot) * size + column]) > 1e-14)) return false;
        if (pivot != column) {
            for (int k = 0; k < size; ++k) {
                std::swap(matrix[static_cast<size_t>(column) * size + k],
                          matrix[static_cast<size_t>(pivot) * size + k]);
            }
            std::swap(vector[static_cast<size_t>(column)], vector[static_cast<size_t>(pivot)]);
        }
        for (int row = column + 1; row < size; ++row) {
            const double factor = matrix[static_cast<size_t>(row) * size + column] /
                                  matrix[static_cast<size_t>(column) * size + column];
            if (factor == 0.0) {
                continue;
            }
            for (int k = column; k < size; ++k) {
                matrix[static_cast<size_t>(row) * size + k] -=
                    factor * matrix[static_cast<size_t>(column) * size + k];
            }
            vector[static_cast<size_t>(row)] -= factor * vector[static_cast<size_t>(column)];
        }
    }
    solution->assign(static_cast<size_t>(size), 0.0);
    for (int row = size - 1; row >= 0; --row) {
        double sum = vector[static_cast<size_t>(row)];
        for (int k = row + 1; k < size; ++k) {
            sum -= matrix[static_cast<size_t>(row) * size + k] * (*solution)[static_cast<size_t>(k)];
        }
        (*solution)[static_cast<size_t>(row)] = sum / matrix[static_cast<size_t>(row) * size + row];
    }
    return true;
}

AffineModel fitAffineModel(const FusionContext& context, ProgressState* progress) {
    const MultispectralSource& ms = *context.multispectral;
    const int bands = ms.bands;
    const int size = bands + 1;
    std::vector<double> normal(static_cast<size_t>(size) * size, 0.0);
    std::vector<double> rhs(static_cast<size_t>(size), 0.0);
    std::vector<double> design(static_cast<size_t>(size), 0.0);
    design[0] = 1.0;
    for (int y = 0; y < ms.height; ++y) {
        for (int x = 0; x < ms.width; ++x) {
            if (!context.panLowValidAt(x, y)) continue;
            bool valid = true;
            for (int band = 0; band < bands; ++band) {
                design[static_cast<size_t>(band) + 1] = ms.at(band, x, y);
                valid = valid && std::isfinite(design[static_cast<size_t>(band) + 1]);
            }
            if (!valid) continue;
            const double pan = context.panLowAt(x, y);
            for (int j = 0; j < size; ++j) {
                for (int l = j; l < size; ++l) {
                    normal[static_cast<size_t>(j) * size + l] +=
                        design[static_cast<size_t>(j)] * design[static_cast<size_t>(l)];
                }
                rhs[static_cast<size_t>(j)] += design[static_cast<size_t>(j)] * pan;
            }
        }
        progress->advance(1.0);
    }
    for (int j = 0; j < size; ++j) {
        for (int l = 0; l < j; ++l) {
            normal[static_cast<size_t>(j) * size + l] =
                normal[static_cast<size_t>(l) * size + j];
        }
    }
    std::vector<double> solution;
    require(solveLinearSystem(size, normal, rhs, &solution),
            QStringLiteral("模拟全色的最小二乘方程退化，无法求解。"));
    AffineModel model;
    model.offset = solution[0];
    model.weights.assign(static_cast<size_t>(bands), 0.0);
    for (int band = 0; band < bands; ++band)
        model.weights[static_cast<size_t>(band)] = solution[static_cast<size_t>(band) + 1];
    return model;
}

void accumulateGram(const FusionContext& context, const AffineModel& model,
                    std::vector<double>* gram, ProgressState* progress) {
    const int bands = context.bands;
    const int size = bands + 1;
    std::vector<double> matrix(static_cast<size_t>(size) * size, 0.0);
    std::vector<double> values;
    std::vector<double> pan;
    std::vector<GByte> mask;
    std::vector<GByte> panValid;
    for (int y0 = 0; y0 < context.height; y0 += kBlockRows) {
        const int rows = std::min(kBlockRows, context.height - y0);
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &values, &mask);
        context.pan->readBlock(y0, rows, &pan, &panValid);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
#ifdef _OPENMP
#pragma omp parallel if (count >= 4096)
        {
            std::vector<double> localMat(static_cast<size_t>(size) * size, 0.0);
            std::vector<double> localSample(static_cast<size_t>(size), 0.0);
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (!mask[idx] || !panValid[idx]) continue;
                localSample[0] = evaluateAffine(model, values, planeSize, idx, bands);
                for (int band = 0; band < bands; ++band) {
                    localSample[static_cast<size_t>(band) + 1] =
                        values[static_cast<size_t>(band) * planeSize + idx];
                }
                for (int j = 0; j < size; ++j) {
                    for (int l = j; l < size; ++l) {
                        localMat[static_cast<size_t>(j) * size + l] +=
                            localSample[static_cast<size_t>(j)] *
                            localSample[static_cast<size_t>(l)];
                    }
                }
            }
#pragma omp critical
            {
                for (int j = 0; j < size; ++j) {
                    for (int l = j; l < size; ++l) {
                        matrix[static_cast<size_t>(j) * size + l] +=
                            localMat[static_cast<size_t>(j) * size + l];
                    }
                }
            }
        }
#else
        std::vector<double> sample(static_cast<size_t>(size), 0.0);
        for (size_t i = 0; i < planeSize; ++i) {
            if (!mask[i] || !panValid[i]) continue;
            sample[0] = evaluateAffine(model, values, planeSize, i, bands);
            for (int band = 0; band < bands; ++band) {
                sample[static_cast<size_t>(band) + 1] =
                    values[static_cast<size_t>(band) * planeSize + i];
            }
            for (int j = 0; j < size; ++j) {
                for (int l = j; l < size; ++l) {
                    matrix[static_cast<size_t>(j) * size + l] +=
                        sample[static_cast<size_t>(j)] * sample[static_cast<size_t>(l)];
                }
            }
        }
#endif
        progress->advance(rows);
    }
    for (int j = 0; j < size; ++j) {
        for (int l = 0; l < j; ++l) {
            matrix[static_cast<size_t>(j) * size + l] =
                matrix[static_cast<size_t>(l) * size + j];
        }
    }
    *gram = std::move(matrix);
}

bool buildGramSchmidt(int bands, const std::vector<double>& gram, std::vector<double>* basis,
                      std::vector<double>* coefficients) {
    const int size = bands + 1;
    basis->assign(static_cast<size_t>(size) * size, 0.0);
    coefficients->assign(static_cast<size_t>(size) * size, 0.0);
    const auto gramAt = [&gram, size](int row, int column) {
        return gram[static_cast<size_t>(row) * size + column];
    };
    (*basis)[0] = 1.0;
    for (int k = 1; k <= bands; ++k) {
        (*basis)[static_cast<size_t>(k) * size + k] = 1.0;
        for (int i = 1; i <= k; ++i) {
            const int row = i - 1;
            double denominator = 0.0;
            for (int p = 0; p < size; ++p) {
                const double left = (*basis)[static_cast<size_t>(row) * size + p];
                if (left == 0.0) continue;
                for (int q = 0; q < size; ++q) {
                    denominator +=
                        left * (*basis)[static_cast<size_t>(row) * size + q] * gramAt(p, q);
                }
            }
            if (!(std::abs(denominator) > 1e-14)) {
                return false;
            }
            double numerator = 0.0;
            for (int q = 0; q < size; ++q) {
                numerator += (*basis)[static_cast<size_t>(row) * size + q] * gramAt(k, q);
            }
            const double coefficient = numerator / denominator;
            (*coefficients)[static_cast<size_t>(k) * size + i] = coefficient;
            for (int q = 0; q < size; ++q) {
                (*basis)[static_cast<size_t>(k) * size + q] -=
                    coefficient * (*basis)[static_cast<size_t>(row) * size + q];
            }
        }
    }
    return true;
}

ComponentBlockFn simulatedPanComponent(const FusionContext& context, AffineModel model) {
    return [&context, model](int y0, int rows, std::vector<double>& values) {
        std::vector<double> ms0;
        std::vector<GByte> mask;
        upsampleBlock(*context.multispectral, context.ratio, y0, rows, context.width, &ms0, &mask);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize, std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!mask[idx]) continue;
            values[idx] = evaluateAffine(model, ms0, planeSize, idx, context.bands);
        }
    };
}

BlockFn gramSchmidtBlock(const FusionContext& context, AffineModel model, std::vector<double> basis,
                         std::vector<double> coefficients, ComponentMatch match) {
    const int bands = context.bands;
    const int size = bands + 1;
    return [&context, model, basis = std::move(basis), coefficients = std::move(coefficients),
            match = std::move(match), bands, size](int y0, int rows,
                                                   std::vector<double>& values) {
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
        values.assign(planeSize * static_cast<size_t>(bands),
                      std::numeric_limits<double>::quiet_NaN());
#ifdef _OPENMP
#pragma omp parallel if (count >= 4096)
        {
            std::vector<double> sample(static_cast<size_t>(size), 0.0);
            std::vector<double> orthogonal(static_cast<size_t>(size), 0.0);
            std::vector<double> replaced(static_cast<size_t>(size), 0.0);
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                sample[0] = evaluateAffine(model, block.ms0, planeSize, idx, bands);
                for (int band = 0; band < bands; ++band) {
                    sample[static_cast<size_t>(band) + 1] =
                        block.ms0[static_cast<size_t>(band) * planeSize + idx];
                }
                for (int row = 0; row < size; ++row) {
                    double sum = 0.0;
                    for (int j = 0; j < size; ++j) {
                        sum += basis[static_cast<size_t>(row) * size + j] *
                               sample[static_cast<size_t>(j)];
                    }
                    orthogonal[static_cast<size_t>(row)] = sum;
                }
                replaced[0] = match.apply(block.pan[idx]);
                for (int row = 1; row < size; ++row) {
                    replaced[static_cast<size_t>(row)] = orthogonal[static_cast<size_t>(row)];
                }
                for (int band = 0; band < bands; ++band) {
                    const int k = band + 1;
                    double sum = orthogonal[static_cast<size_t>(k)];
                    for (int i2 = 1; i2 <= k; ++i2) {
                        sum += coefficients[static_cast<size_t>(k) * size + i2] *
                               replaced[static_cast<size_t>(i2) - 1];
                    }
                    values[static_cast<size_t>(band) * planeSize + idx] = sum;
                }
            }
        }
#else
        std::vector<double> sample(static_cast<size_t>(size), 0.0);
        std::vector<double> orthogonal(static_cast<size_t>(size), 0.0);
        std::vector<double> replaced(static_cast<size_t>(size), 0.0);
        for (size_t i = 0; i < planeSize; ++i) {
            sample[0] = evaluateAffine(model, block.ms0, planeSize, i, bands);
            for (int band = 0; band < bands; ++band) {
                sample[static_cast<size_t>(band) + 1] =
                    block.ms0[static_cast<size_t>(band) * planeSize + i];
            }
            for (int row = 0; row < size; ++row) {
                double sum = 0.0;
                for (int j = 0; j < size; ++j) {
                    sum += basis[static_cast<size_t>(row) * size + j] *
                           sample[static_cast<size_t>(j)];
                }
                orthogonal[static_cast<size_t>(row)] = sum;
            }
            replaced[0] = match.apply(block.pan[i]);
            for (int row = 1; row < size; ++row) {
                replaced[static_cast<size_t>(row)] = orthogonal[static_cast<size_t>(row)];
            }
            for (int band = 0; band < bands; ++band) {
                const int k = band + 1;
                double sum = orthogonal[static_cast<size_t>(k)];
                for (int i2 = 1; i2 <= k; ++i2) {
                    sum += coefficients[static_cast<size_t>(k) * size + i2] *
                           replaced[static_cast<size_t>(i2) - 1];
                }
                values[static_cast<size_t>(band) * planeSize + i] = sum;
            }
        }
#endif
        applyFusionMask(&values, block.mask, rows, context.width, bands);
    };
}

// --- 算法 6：NNDiffuse 最近邻扩散融合（OpenMP 行并行 + 线程私有窗口缓存） ---

BlockFn nnDiffuseBlock(const FusionContext& context) {
    const MultispectralSource& ms = *context.multispectral;
    const int bands = context.bands;
    const int ratio = context.ratio;
    const int radius = std::clamp(context.options->diffusionRadius, 1, kMaxDiffusionRadius);
    const double fixedSigma = context.options->diffusionSigma;
    return [&, radius, fixedSigma](int y0, int rows, std::vector<double>& values) {
        FusionBlock block;
        readFusionBlock(context, y0, rows, &block);
        const size_t planeSize = static_cast<size_t>(rows) * context.width;
        values.assign(planeSize * static_cast<size_t>(bands),
                      std::numeric_limits<double>::quiet_NaN());
        struct Neighbor {
            int x;
            int y;
            double pan;
        };
#ifdef _OPENMP
#pragma omp parallel if (static_cast<std::ptrdiff_t>(rows) * context.width >= 2048)
#endif
        {
            std::vector<Neighbor> neighbors;
            std::vector<double> weights;
            std::vector<double> sigmas;
            int cachedCentreX = -1;
            int cachedCentreY = -1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int r = 0; r < rows; ++r) {
                const int y = y0 + r;
                const int centreY = std::clamp(y / ratio, 0, ms.height - 1);
                for (int x = 0; x < context.width; ++x) {
                    const int centreX = std::clamp(x / ratio, 0, ms.width - 1);
                    const size_t index = static_cast<size_t>(r) * context.width + x;
                    if (centreX != cachedCentreX || centreY != cachedCentreY) {
                        cachedCentreX = centreX;
                        cachedCentreY = centreY;
                        neighbors.clear();
                        double panSum = 0.0;
                        for (int dy = -radius; dy <= radius; ++dy) {
                            const int neighbourY = centreY + dy;
                            if (neighbourY < 0 || neighbourY >= ms.height) continue;
                            for (int dx = -radius; dx <= radius; ++dx) {
                                const int neighbourX = centreX + dx;
                                if (neighbourX < 0 || neighbourX >= ms.width) continue;
                                if (!context.panLowValidAt(neighbourX, neighbourY)) continue;
                                bool valid = true;
                                for (int band = 0; band < bands; ++band)
                                    valid = valid && ms.validAt(band, neighbourX, neighbourY);
                                if (!valid) continue;
                                const double pan = context.panLowAt(neighbourX, neighbourY);
                                neighbors.push_back({neighbourX, neighbourY, pan});
                                panSum += pan;
                            }
                        }
                        if (!neighbors.empty()) {
                            const double count = static_cast<double>(neighbors.size());
                            const double panMean = panSum / count;
                            double sigma = fixedSigma;
                            if (!(sigma > 0.0)) {
                                double variance = 0.0;
                                for (const Neighbor& neighbor : neighbors) {
                                    const double delta = neighbor.pan - panMean;
                                    variance += delta * delta;
                                }
                                sigma = std::sqrt(variance / count) + kEps;
                            }
                            sigmas.assign(neighbors.size(), sigma);
                            weights.assign(neighbors.size(), 0.0);
                        }
                    }
                    if (neighbors.empty()) {
                        block.mask[index] = 0;
                        continue;
                    }
                    const double pan = block.pan[index];
                    double weightSum = 0.0;
                    for (size_t n = 0; n < neighbors.size(); ++n) {
                        const double sigma = sigmas[n];
                        const double delta = pan - neighbors[n].pan;
                        const double weight = std::exp(-(delta * delta) / (2.0 * sigma * sigma));
                        weights[n] = weight;
                        weightSum += weight;
                    }
                    if (!(weightSum > 0.0)) {
                        size_t best = 0;
                        double bestDelta = std::numeric_limits<double>::infinity();
                        for (size_t n = 0; n < neighbors.size(); ++n) {
                            const double delta = std::abs(pan - neighbors[n].pan);
                            if (delta < bestDelta) {
                                bestDelta = delta;
                                best = n;
                            }
                        }
                        weights.assign(neighbors.size(), 0.0);
                        weights[best] = 1.0;
                        weightSum = 1.0;
                    }
                    double diffusedPan = 0.0;
                    const double invWeightSum = 1.0 / weightSum;
                    for (size_t n = 0; n < neighbors.size(); ++n) {
                        diffusedPan += (weights[n] * invWeightSum) * neighbors[n].pan;
                    }
                    const double gain = pan / std::max(diffusedPan, kEps);
                    for (int band = 0; band < bands; ++band) {
                        double spectrum = 0.0;
                        for (size_t n = 0; n < neighbors.size(); ++n) {
                            spectrum += (weights[n] * invWeightSum) *
                                        ms.at(band, neighbors[n].x, neighbors[n].y);
                        }
                        values[static_cast<size_t>(band) * planeSize + index] = spectrum * gain;
                    }
                }
            }
        }
        applyFusionMask(&values, block.mask, rows, context.width, bands);
    };
}

// --- 参数格式化与分块流水线装配 ---

QString formatValue(double value, int precision = 6) {
    return QString::number(value, 'f', precision);
}

QString fusionMethodKey(FusionMethod method) {
    switch (method) {
    case FusionMethod::Weighted: return QStringLiteral("weighted");
    case FusionMethod::Brovey: return QStringLiteral("brovey");
    case FusionMethod::Ihs: return QStringLiteral("ihs");
    case FusionMethod::Pca: return QStringLiteral("pca");
    case FusionMethod::GramSchmidt: return QStringLiteral("gs");
    case FusionMethod::NnDiffuse: return QStringLiteral("nndiffuse");
    }
    return QStringLiteral("unknown");
}

QString fusionResamplingKey(FusionResampling resampling) {
    switch (resampling) {
    case FusionResampling::Nearest: return QStringLiteral("nearest");
    case FusionResampling::Bilinear: return QStringLiteral("bilinear");
    case FusionResampling::Bicubic: return QStringLiteral("bicubic");
    }
    return QStringLiteral("bilinear");
}

FusionResampling resamplingFromKey(const QString& key) {
    if (key.compare(QStringLiteral("nearest"), Qt::CaseInsensitive) == 0)
        return FusionResampling::Nearest;
    if (key.compare(QStringLiteral("bicubic"), Qt::CaseInsensitive) == 0)
        return FusionResampling::Bicubic;
    return FusionResampling::Bilinear;
}

QString weightedParameters(const WeightedModel& model) {
    QStringList parts;
    for (size_t band = 0; band < model.panWeights.size(); ++band) {
        parts << QStringLiteral("ω_P%1=%2")
                     .arg(QString::number(static_cast<int>(band) + 1),
                          formatValue(model.panWeights[band], 4));
    }
    return parts.join(QStringLiteral(";"));
}

QString weightedDetail(const WeightedModel& model) {
    QStringList parts;
    for (size_t band = 0; band < model.panWeights.size(); ++band) {
        parts << QStringLiteral("波段%1：R=%2，ω_P=%3，ω_M=%4")
                     .arg(QString::number(static_cast<int>(band) + 1),
                          formatValue(model.correlations[band]),
                          formatValue(model.panWeights[band]),
                          formatValue(model.multispectralWeights[band]));
    }
    return QStringLiteral("加权系数：\n") + parts.join(QStringLiteral("\n"));
}

QString pcaDetail(const PcaModel& model) {
    QStringList values;
    QStringList contributions;
    for (size_t column = 0; column < model.values.size(); ++column) {
        values << formatValue(model.values[column], 4);
        contributions << formatValue(model.contributions[column] * 100.0, 2) +
                             QStringLiteral("%");
    }
    return QStringLiteral("主成分特征值：%1\n累计贡献率：%2")
        .arg(values.join(QStringLiteral(", ")), contributions.join(QStringLiteral(", ")));
}

QString affineParameters(const AffineModel& model) {
    QStringList parts;
    parts << QStringLiteral("b0=%1").arg(formatValue(model.offset, 4));
    for (size_t band = 0; band < model.weights.size(); ++band) {
        parts << QStringLiteral("w%1=%2")
                     .arg(QString::number(static_cast<int>(band) + 1),
                          formatValue(model.weights[band], 4));
    }
    return parts.join(QStringLiteral(";"));
}

QString matchDetail(const ComponentMatch& match, const QString& componentName) {
    QString mode = QStringLiteral("线性均值/方差匹配");
    if (match.histogram) {
        mode = match.source.empty() || match.target.empty()
                   ? QStringLiteral("直方图匹配（分布退化，保持原值）")
                   : QStringLiteral("累积直方图分位匹配");
    }
    return QStringLiteral("%1：全色均值=%2、标准差=%3；%4 均值=%5、标准差=%6")
        .arg(mode, formatValue(match.sourceMean), formatValue(match.sourceDeviation),
             componentName, formatValue(match.targetMean), formatValue(match.targetDeviation));
}

size_t estimateBlockWorkingSet(int width, int bands) {
    const double bytes = static_cast<double>(kBlockRows) * static_cast<double>(width) *
                         static_cast<double>(bands) * static_cast<double>(sizeof(double)) * 3.0;
    const double limit = static_cast<double>(std::numeric_limits<size_t>::max());
    return bytes >= limit ? std::numeric_limits<size_t>::max() : static_cast<size_t>(bytes);
}

constexpr size_t kWorkingSetLimit = static_cast<size_t>(1536) * 1024 * 1024;

QString histogramTargetName(const FusionOptions& options) {
    if (!options.matchHistogram) {
        switch (options.method) {
        case FusionMethod::Ihs:
        case FusionMethod::Pca:
        case FusionMethod::GramSchmidt:
            return QStringLiteral("linear");
        default:
            return QStringLiteral("none");
        }
    }
    switch (options.method) {
    case FusionMethod::Weighted:
        return QStringLiteral("MS0_k");
    case FusionMethod::Brovey:
        return QStringLiteral("S");
    case FusionMethod::Ihs:
        return QStringLiteral("I");
    case FusionMethod::Pca:
        return QStringLiteral("PC1");
    case FusionMethod::GramSchmidt:
        return QStringLiteral("GS1");
    case FusionMethod::NnDiffuse:
        return QStringLiteral("P_diff");
    }
    return QStringLiteral("none");
}

bool defaultMatchHistogram(FusionMethod method) {
    switch (method) {
    case FusionMethod::Weighted:
    case FusionMethod::Brovey:
        return false;
    case FusionMethod::Ihs:
    case FusionMethod::Pca:
    case FusionMethod::GramSchmidt:
    case FusionMethod::NnDiffuse:
        return true;
    }
    return true;
}

BlockFn buildFusionBlock(const FusionContext& context, ProgressState* progress, QString* detail,
                         QString* parameters) {
    const FusionOptions& options = *context.options;
    switch (options.method) {
    case FusionMethod::Weighted: {
        const WeightedModel model = buildWeightedModel(context, progress);
        std::vector<ComponentMatch> matches;
        QString matchText;
        if (options.matchHistogram) {
            matches.reserve(static_cast<size_t>(context.bands));
            for (int band = 0; band < context.bands; ++band) {
                matches.push_back(buildComponentMatch(*context.pan,
                                                      multispectralBandComponent(context, band),
                                                      true, progress));
            }
            matchText = QStringLiteral("全色按累积直方图逐波段匹配到 MS0_k 后再注入"
                                       "（输出与原始多光谱同 DN 尺度）。");
        } else {
            matchText = QStringLiteral("未做亮度匹配，全色按原始 DN 直接注入"
                                       "（F=ω_P·PAN+ω_M·MS0）。");
        }
        if (detail) *detail = weightedDetail(model) + QStringLiteral("\n") + matchText;
        if (parameters) {
            *parameters = weightedParameters(model) + QStringLiteral(";match=") +
                          (options.matchHistogram ? QStringLiteral("histogram")
                                                  : QStringLiteral("none"));
        }
        return weightedBlock(context, model, std::move(matches));
    }
    case FusionMethod::Brovey: {
        const std::array<int, 3> color = requireColorBands(options, context.bands);
        ComponentMatch match;
        bool matched = false;
        QString matchText;
        if (options.matchHistogram) {
            match = buildComponentMatch(*context.pan, broveySumComponent(context, color), true,
                                        progress);
            matched = true;
            matchText = QStringLiteral("全色按累积直方图匹配到 S 后再注入，输出亮度与多光谱一致。");
        } else {
            matchText = QStringLiteral("未做亮度匹配，全色按原始 DN 直接注入"
                                       "（F=MS0·PAN/S）。");
        }
        if (detail) {
            *detail = QStringLiteral("Brovey 三波段：R=%1、G=%2、B=%3；S 为三波段均值，"
                                     "全部波段共用同一个 S。\n%4")
                          .arg(color[0] + 1)
                          .arg(color[1] + 1)
                          .arg(color[2] + 1)
                          .arg(matched ? matchDetail(match, QStringLiteral("三波段均值 S"))
                                       : matchText);
        }
        if (parameters) {
            *parameters = QStringLiteral("R=%1;G=%2;B=%3;match=%4")
                              .arg(color[0] + 1)
                              .arg(color[1] + 1)
                              .arg(color[2] + 1)
                              .arg(options.matchHistogram ? QStringLiteral("histogram")
                                                          : QStringLiteral("none"));
        }
        return broveyBlock(context, color, match, matched);
    }
    case FusionMethod::Ihs: {
        const std::array<int, 3> color = requireColorBands(options, context.bands);
        const ComponentMatch match = buildComponentMatch(
            *context.pan, intensityComponent(context, color), options.matchHistogram, progress);
        if (detail) {
            *detail = QStringLiteral("IHS 三波段：R=%1、G=%2、B=%3；%4")
                          .arg(color[0] + 1)
                          .arg(color[1] + 1)
                          .arg(color[2] + 1)
                          .arg(matchDetail(match, QStringLiteral("亮度 I")));
        }
        if (parameters) {
            *parameters = QStringLiteral("R=%1;G=%2;B=%3;match=%4")
                              .arg(color[0] + 1)
                              .arg(color[1] + 1)
                              .arg(color[2] + 1)
                              .arg(options.matchHistogram ? QStringLiteral("histogram")
                                                          : QStringLiteral("linear"));
        }
        return ihsBlock(context, color, match);
    }
    case FusionMethod::Pca: {
        const PcaModel model = buildPcaModel(context, progress);
        const ComponentMatch match = buildComponentMatch(
            *context.pan, pcaFirstComponent(context, model), options.matchHistogram, progress);
        if (detail) {
            *detail = pcaDetail(model) + QStringLiteral("\n") +
                      matchDetail(match, QStringLiteral("第一主成分 PC1"));
        }
        if (parameters) {
            *parameters = QStringLiteral("match=%1")
                              .arg(options.matchHistogram ? QStringLiteral("histogram")
                                                          : QStringLiteral("linear"));
        }
        return pcaBlock(context, model, match);
    }
    case FusionMethod::GramSchmidt: {
        const AffineModel model = fitAffineModel(context, progress);
        std::vector<double> gram;
        accumulateGram(context, model, &gram, progress);
        std::vector<double> basis;
        std::vector<double> coefficients;
        require(buildGramSchmidt(context.bands, gram, &basis, &coefficients),
                QStringLiteral("Gram-Schmidt 正交化遇到退化基向量，无法继续。"));
        const ComponentMatch match = buildComponentMatch(
            *context.pan, simulatedPanComponent(context, model), options.matchHistogram, progress);
        if (detail) {
            *detail = QStringLiteral("模拟全色：%1\n%2")
                          .arg(affineParameters(model),
                               matchDetail(match, QStringLiteral("模拟全色 GS1")));
        }
        if (parameters) *parameters = affineParameters(model);
        return gramSchmidtBlock(context, model, std::move(basis), std::move(coefficients), match);
    }
    case FusionMethod::NnDiffuse: {
        const int radius = std::clamp(options.diffusionRadius, 1, kMaxDiffusionRadius);
        const int window = 2 * radius + 1;
        if (detail) {
            *detail = QStringLiteral("邻域半径 r=%1（低分辨率像元，%2×%2=%3 个近邻）；σ=%4")
                          .arg(radius)
                          .arg(window)
                          .arg(window * window)
                          .arg(options.diffusionSigma > 0.0
                                   ? formatValue(options.diffusionSigma, 4)
                                   : QStringLiteral("按窗口自适应"));
        }
        if (parameters) {
            *parameters = QStringLiteral("radius=%1;sigma=%2")
                              .arg(radius)
                              .arg(options.diffusionSigma > 0.0
                                       ? formatValue(options.diffusionSigma, 4)
                                       : QStringLiteral("auto"));
        }
        return nnDiffuseBlock(context);
    }
    }
    return BlockFn();
}

}  // namespace

// --- 对外入口：fuseImages ---

bool fuseImages(const QString& msPath, const QString& panPath, const QString& output,
                const FusionOptions& options, FusionReport* report, QString* error,
                std::function<bool(double)> progress) {
    if (report) {
        report->lines.clear();
        report->metrics.clear();
        report->methodName.clear();
        report->detail.clear();
    }
    if (error) {
        error->clear();
    }
    OutputGuard guard;
    try {
        registerGdal();
        CPLErrorReset();
        require(!msPath.isEmpty() && QFileInfo(msPath).isFile(),
                QStringLiteral("多光谱影像不存在或不可读。"));
        require(!panPath.isEmpty() && QFileInfo(panPath).isFile(),
                QStringLiteral("全色影像不存在或不可读。"));
        require(!output.isEmpty(), QStringLiteral("未指定输出文件。"));
        const QFileInfo msInfo(msPath);
        const QFileInfo panInfo(panPath);
        const QFileInfo outputInfo(output);
        require(msInfo.absoluteFilePath().compare(outputInfo.absoluteFilePath(),
                                                 Qt::CaseInsensitive) != 0 &&
                    panInfo.absoluteFilePath().compare(outputInfo.absoluteFilePath(),
                                                       Qt::CaseInsensitive) != 0,
                QStringLiteral("输出不能覆盖输入影像。"));
        require(!outputInfo.exists() && !QFileInfo::exists(output + QStringLiteral(".aux.xml")) &&
                    !QFileInfo::exists(output + QStringLiteral(".msk")),
                QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
        require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));

        Dataset ms = openRaster(msPath);
        require(ms != nullptr, lastError(QStringLiteral("无法打开多光谱影像")));
        Dataset pan = openRaster(panPath);
        require(pan != nullptr, lastError(QStringLiteral("无法打开全色影像")));
        require(ms->GetRasterCount() >= 3, QStringLiteral("多光谱影像至少需要 3 个波段。"));
        require(pan->GetRasterCount() == 1, QStringLiteral("全色影像必须为单波段。"));

        const int msWidth = ms->GetRasterXSize();
        const int msHeight = ms->GetRasterYSize();
        const int panWidth = pan->GetRasterXSize();
        const int panHeight = pan->GetRasterYSize();
        require(msWidth > 2 && msHeight > 2, QStringLiteral("多光谱影像至少需要 3×3 像元。"));
        require(panWidth > 2 && panHeight > 2, QStringLiteral("全色影像至少需要 3×3 像元。"));
        require(panWidth % msWidth == 0 && panHeight % msHeight == 0,
                QStringLiteral("全色影像的宽高必须能被多光谱影像整除（%1×%2 与 %3×%4）。")
                    .arg(panWidth)
                    .arg(panHeight)
                    .arg(msWidth)
                    .arg(msHeight));
        require(panWidth / msWidth == panHeight / msHeight,
                QStringLiteral("横向与纵向的分辨率比不一致（%1 与 %2）。")
                    .arg(panWidth / msWidth)
                    .arg(panHeight / msHeight));
        const int ratio = panWidth / msWidth;

        const size_t workingSet = estimateBlockWorkingSet(panWidth, ms->GetRasterCount());
        require(workingSet <= kWorkingSetLimit,
                QStringLiteral("融合缓冲区需求 %1 MB 超过上限 %2 MB，请先裁剪全色影像的宽度。")
                    .arg(static_cast<double>(workingSet) / (1024.0 * 1024.0), 0, 'f', 1)
                    .arg(static_cast<double>(kWorkingSetLimit) / (1024.0 * 1024.0), 0, 'f', 1));

        MultispectralSource multispectral;
        multispectral.resampling = options.resampling;
        const PanSource panSource(pan.get());

        FusionContext context;
        context.multispectral = &multispectral;
        context.pan = &panSource;
        context.options = &options;
        context.ratio = ratio;
        context.width = panWidth;
        context.height = panHeight;
        context.bands = ms->GetRasterCount();

        bool usesLowResolutionPass = options.method == FusionMethod::Weighted ||
                                     options.method == FusionMethod::Pca ||
                                     options.method == FusionMethod::GramSchmidt;
        const bool usesComponentMatch = options.method == FusionMethod::Ihs ||
                                        options.method == FusionMethod::Pca ||
                                        options.method == FusionMethod::GramSchmidt;
        double highResolutionPasses = 1.0;
        if (options.method == FusionMethod::GramSchmidt) highResolutionPasses += 1.0;
        if (usesComponentMatch) highResolutionPasses += options.matchHistogram ? 2.0 : 1.0;
        if (options.matchHistogram) {
            if (options.method == FusionMethod::Weighted) {
                highResolutionPasses += 2.0 * context.bands;
            } else if (options.method == FusionMethod::Brovey) {
                highResolutionPasses += 2.0;
            }
        }
        highResolutionPasses += options.stretchOutput ? 3.0 : 1.0;
        ProgressState state;
        state.callback = std::move(progress);
        state.total = static_cast<double>(msHeight) * context.bands +
                      static_cast<double>(msHeight) * (usesLowResolutionPass ? 2.0 : 1.0) +
                      highResolutionPasses * static_cast<double>(panHeight);

        loadMultispectral(ms.get(), &multispectral, &state);
        buildPanLow(panSource, ratio, msWidth, msHeight, &context.panLow, &context.panLowValid,
                    &state);

        QString detail;
        QString parameters;
        const BlockFn block = buildFusionBlock(context, &state, &detail, &parameters);

        const QString temporaryPath = outputInfo.absoluteFilePath() + QStringLiteral(".tmp");
        guard.watch(temporaryPath);
        QFile::remove(temporaryPath);
        GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("缺少 GeoTIFF 驱动，无法写出融合结果。"));
        char** creation = nullptr;
        creation = CSLSetNameValue(creation, "COMPRESS", "LZW");
        creation = CSLSetNameValue(creation, "TILED", "YES");
        creation = CSLSetNameValue(creation, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
        const QByteArray threadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
        creation = CSLSetNameValue(creation, "NUM_THREADS", threadsStr.constData());
#endif
        Dataset result(static_cast<GDALDataset*>(driver->Create(temporaryPath.toUtf8().constData(),
                                                               panWidth, panHeight,
                                                               context.bands, GDT_Float32,
                                                               creation)),
                       GDALClose);
        CSLDestroy(creation);
        require(result != nullptr, lastError(QStringLiteral("无法创建融合结果文件")));

        double geotransform[6] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        if (pan->GetGeoTransform(geotransform) != CE_None) {
            geotransform[0] = 0.0;
            geotransform[1] = 1.0;
            geotransform[2] = 0.0;
            geotransform[3] = 0.0;
            geotransform[4] = 0.0;
            geotransform[5] = 1.0;
        }
        require(result->SetGeoTransform(geotransform) == CE_None,
                lastError(QStringLiteral("写入地理变换失败")));
        if (const OGRSpatialReference* reference = pan->GetSpatialRef()) {
            require(result->SetSpatialRef(reference) == CE_None,
                    lastError(QStringLiteral("写入空间参考失败")));
        }
        for (int band = 0; band < context.bands; ++band) {
            require(result->GetRasterBand(band + 1)
                            ->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) == CE_None,
                    lastError(QStringLiteral("写入 NoData 值失败")));
        }

        WriteSummary summary;
        writeFusedRaster(result.get(), block, panWidth, panHeight, context.bands,
                         options.stretchOutput, &state, &summary);

        const QString methodKey = fusionMethodKey(options.method);
        const QByteArray methodBytes = methodKey.toUtf8();
        const QByteArray msBytes = msPath.toUtf8();
        const QByteArray panBytes = panPath.toUtf8();
        const QByteArray resamplingBytes = fusionResamplingKey(options.resampling).toUtf8();
        const QByteArray matchBytes =
            (options.matchHistogram ? QStringLiteral("true") : QStringLiteral("false")).toUtf8();
        const QByteArray matchTargetBytes = histogramTargetName(options).toUtf8();
        const QByteArray parameterBytes = parameters.toUtf8();
        const QByteArray maskBytes = QString::number(static_cast<qint64>(summary.maskPixels))
                                         .toUtf8();
        require(result->SetMetadataItem("FUSION_METHOD", methodBytes.constData()) == CE_None &&
                    result->SetMetadataItem("FUSION_INPUT_MS", msBytes.constData()) == CE_None &&
                    result->SetMetadataItem("FUSION_INPUT_PAN", panBytes.constData()) == CE_None &&
                    result->SetMetadataItem("FUSION_RATIO",
                                            QString::number(ratio).toUtf8().constData()) ==
                        CE_None &&
                    result->SetMetadataItem("FUSION_RESAMPLING", resamplingBytes.constData()) ==
                        CE_None &&
                    result->SetMetadataItem("FUSION_HISTMATCH", matchBytes.constData()) == CE_None &&
                    result->SetMetadataItem("FUSION_HISTMATCH_TARGET",
                                            matchTargetBytes.constData()) == CE_None &&
                    result->SetMetadataItem("FUSION_WEIGHTS", parameterBytes.constData()) ==
                        CE_None &&
                    result->SetMetadataItem("FUSION_MASK_PIXELS", maskBytes.constData()) == CE_None,
                lastError(QStringLiteral("写入融合 metadata 失败")));

        require(result->FlushCache() == CE_None, lastError(QStringLiteral("刷新输出文件失败")));
        result.reset();
        require(QFile::rename(temporaryPath, outputInfo.absoluteFilePath()),
                QStringLiteral("无法把临时文件重命名为输出文件：%1")
                    .arg(outputInfo.absoluteFilePath()));
        guard.release();

        if (report) {
            report->methodName = fusionMethodName(options.method);
            report->detail = detail;
            report->lines << QStringLiteral("融合方法：%1（%2）")
                                 .arg(fusionMethodName(options.method), methodKey);
            report->lines << QStringLiteral("多光谱影像：%1").arg(msPath);
            report->lines << QStringLiteral("全色影像：%1").arg(panPath);
            report->lines << QStringLiteral("输出影像：%1").arg(outputInfo.absoluteFilePath());
            report->lines << QStringLiteral("输出网格：%1×%2，%3 波段，分辨率比 %4")
                                 .arg(panWidth)
                                 .arg(panHeight)
                                 .arg(context.bands)
                                 .arg(ratio);
            report->lines << QStringLiteral("上采样：%1；直方图匹配：%2")
                                 .arg(fusionResamplingName(options.resampling),
                                      options.matchHistogram ? QStringLiteral("开")
                                                             : QStringLiteral("关"));
            report->lines << QStringLiteral("掩膜像元：%1")
                                 .arg(static_cast<qint64>(summary.maskPixels));
            if (options.stretchOutput) {
                QStringList ranges;
                for (size_t band = 0; band < summary.stretchRange.size(); ++band) {
                    ranges << QStringLiteral("[%1, %2]")
                                  .arg(formatValue(summary.stretchRange[band].first, 2),
                                       formatValue(summary.stretchRange[band].second, 2));
                }
                report->lines << QStringLiteral("输出拉伸（2%–98% 线性映射到 0..255）：%1")
                                     .arg(ranges.join(QStringLiteral("; ")));
            } else {
                report->lines << QStringLiteral("输出拉伸：关闭，保留可反算的像元值。");
            }
        }
        return true;
    } catch (const std::bad_alloc&) {
        if (error)
            *error = QStringLiteral("内存不足：融合过程中无法分配足够的工作缓冲，未保留半成品。");
        return false;
    } catch (const std::exception& exception) {
        if (error) *error = QString::fromUtf8(exception.what());
        return false;
    } catch (...) {
        if (error) *error = QStringLiteral("融合时发生未知异常；未保留半成品。");
        return false;
    }
}

// =========================================================================
// 四、定量评价指标与 evaluateFusion / compareFusion 入口（OpenMP 并行归约）
// =========================================================================

namespace {
QString entropyMetricName() { return QStringLiteral("信息熵"); }
QString jointEntropyMetricName() { return QStringLiteral("联合熵"); }
QString averageGradientMetricName() { return QStringLiteral("平均梯度"); }
QString deviationMetricName() { return QStringLiteral("偏差指数"); }
QString multispectralCorrelationMetricName() { return QStringLiteral("与多光谱相关系数"); }
QString panCorrelationMetricName() { return QStringLiteral("与全色相关系数"); }
QString samMetricName() { return QStringLiteral("光谱角"); }
QString ergasMetricName() { return QStringLiteral("相对整体误差"); }
QString uiqiMetricName() { return QStringLiteral("通用图像质量指数"); }
QString downRmseMetricName() { return QStringLiteral("降分辨率RMSE"); }
QString downSamMetricName() { return QStringLiteral("降分辨率光谱角"); }
QString downErgasMetricName() { return QStringLiteral("降分辨率相对整体误差"); }

struct QuantizationRange {
    std::vector<double> low;
    std::vector<double> high;

    size_t size() const { return low.size(); }
    void assign(int bands) {
        low.assign(static_cast<size_t>(bands), std::numeric_limits<double>::infinity());
        high.assign(static_cast<size_t>(bands), -std::numeric_limits<double>::infinity());
    }
    void expand(int band, double value) {
        if (!std::isfinite(value)) return;
        low[static_cast<size_t>(band)] = std::min(low[static_cast<size_t>(band)], value);
        high[static_cast<size_t>(band)] = std::max(high[static_cast<size_t>(band)], value);
    }
    bool mergable() const {
        for (size_t band = 0; band < size(); ++band) {
            if (high[band] >= low[band]) return true;
        }
        return false;
    }
};

int quantizeValue(double value, double low, double high) {
    if (!std::isfinite(value) || !(high > low)) return 0;
    const double scaled = (value - low) / (high - low) * (kHistogramBins - 1);
    const long rounded = std::lround(scaled);
    return static_cast<int>(std::clamp<long>(rounded, 0, kHistogramBins - 1));
}

int jointLevelOf(int quantized) {
    const int level = quantized * kJointLevels / kHistogramBins;
    return std::clamp(level, 0, kJointLevels - 1);
}

double entropyFromCounts(const std::vector<double>& counts) {
    double total = 0.0;
    for (double count : counts) {
        total += count;
    }
    if (!(total > 0.0)) return 0.0;
    double entropy = 0.0;
    for (double count : counts) {
        if (!(count > 0.0)) continue;
        const double probability = count / total;
        entropy -= probability * std::log2(probability);
    }
    return entropy;
}

struct PairAccumulator {
    double count = 0.0;
    double sumX = 0.0;
    double sumY = 0.0;
    double sumXX = 0.0;
    double sumYY = 0.0;
    double sumXY = 0.0;
    double sumDifferenceSquared = 0.0;

    void add(double x, double y) {
        count += 1.0;
        sumX += x;
        sumY += y;
        sumXX += x * x;
        sumYY += y * y;
        sumXY += x * y;
        const double difference = x - y;
        sumDifferenceSquared += difference * difference;
    }
    void merge(const PairAccumulator& other) {
        count += other.count;
        sumX += other.sumX;
        sumY += other.sumY;
        sumXX += other.sumXX;
        sumYY += other.sumYY;
        sumXY += other.sumXY;
        sumDifferenceSquared += other.sumDifferenceSquared;
    }
    double meanX() const { return count > 0.0 ? sumX / count : 0.0; }
    double meanY() const { return count > 0.0 ? sumY / count : 0.0; }
    double varianceX() const {
        if (!(count > 0.0)) return 0.0;
        const double mean = meanX();
        return std::max(0.0, sumXX / count - mean * mean);
    }
    double varianceY() const {
        if (!(count > 0.0)) return 0.0;
        const double mean = meanY();
        return std::max(0.0, sumYY / count - mean * mean);
    }
    double covariance() const {
        if (!(count > 0.0)) return 0.0;
        return sumXY / count - meanX() * meanY();
    }
    double correlation() const {
        const double deviationProduct =
            std::sqrt(varianceX()) * std::sqrt(varianceY());
        if (!(deviationProduct > 0.0)) return 0.0;
        return std::clamp(covariance() / deviationProduct, -1.0, 1.0);
    }
    double uiqI() const {
        const double meanProduct = meanX() * meanY();
        const double varianceSum = varianceX() + varianceY();
        const double meanSum = meanX() * meanX() + meanY() * meanY();
        const double denominator = varianceSum * meanSum;
        if (!(denominator > 0.0)) return 0.0;
        return std::clamp(4.0 * covariance() * meanProduct / denominator, -1.0, 1.0);
    }
    double rootMeanSquareError() const {
        if (!(count > 0.0)) return 0.0;
        return std::sqrt(sumDifferenceSquared / count);
    }
};

struct FusedBlock {
    std::vector<double> values;
    std::vector<GByte> valid;
    int paddedRows = 0;
};

void readFusedBlock(const std::vector<BandCursor>& cursors, int y0, int rows, int width, int bands,
                    int imageHeight, FusedBlock* block) {
    block->paddedRows = rows + (y0 + rows < imageHeight ? 1 : 0);
    const size_t planeSize = static_cast<size_t>(block->paddedRows) * width;
    block->values.assign(planeSize * static_cast<size_t>(bands),
                         std::numeric_limits<double>::quiet_NaN());
    block->valid.assign(planeSize, GByte{255});
    std::vector<GByte> bandValid(planeSize, GByte{255});
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(planeSize);
    for (int band = 0; band < bands; ++band) {
        double* plane = block->values.data() + static_cast<size_t>(band) * planeSize;
        cursors[static_cast<size_t>(band)].readRows(y0, block->paddedRows, plane, bandValid.data());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!bandValid[idx]) {
                block->valid[idx] = 0;
            }
        }
    }
}

std::vector<FusionMetric> assembleMetrics(
    int bands, int ratio, const std::vector<std::vector<double>>& histograms,
    const std::vector<double>& jointHistogram, int jointBands,
    const std::vector<double>& gradientSums, double gradientCount,
    const std::vector<double>& deviationSums, double pixelCount,
    const std::vector<PairAccumulator>& versusMultispectral,
    const std::vector<double>& multispectralMeans,
    const std::vector<PairAccumulator>& versusPan, double samSum, double samCount,
    const std::vector<double>& downRmseSums, const std::vector<double>& downMeanSums,
    double downCount, double downSamSum, double downSamCount, const QString& quantizationNote) {
    std::vector<FusionMetric> metrics;
    const QString maskedNote =
        pixelCount > 0.0 ? QString() : QStringLiteral("没有同时有效的像元，指标退化为 0。");

    FusionMetric entropy;
    entropy.name = entropyMetricName();
    entropy.unit = QStringLiteral("bit");
    for (int band = 0; band < bands; ++band) {
        entropy.perBand.append(entropyFromCounts(histograms[static_cast<size_t>(band)]));
    }
    entropy.overall = entropy.perBand.isEmpty()
                          ? 0.0
                          : std::accumulate(entropy.perBand.begin(), entropy.perBand.end(), 0.0) /
                                entropy.perBand.size();
    entropy.note = QStringLiteral("%1%2").arg(quantizationNote, maskedNote) +
                   QStringLiteral("逐波段 256 级直方图统计。");
    metrics.push_back(entropy);

    FusionMetric joint;
    joint.name = jointEntropyMetricName();
    joint.unit = QStringLiteral("bit");
    joint.overall = entropyFromCounts(jointHistogram);
    joint.note = QStringLiteral("每波段量化 16 级后统计 %1^%2 联合直方图；H_joint 随空间"
                                "与光谱分布变化。")
                     .arg(kJointLevels)
                     .arg(jointBands);
    if (jointBands < bands) {
        joint.note += QStringLiteral("波段数多于 4，联合熵只取前 %1 个波段。").arg(jointBands);
    }
    metrics.push_back(joint);

    FusionMetric gradient;
    gradient.name = averageGradientMetricName();
    gradient.unit = QStringLiteral("DN");
    for (int band = 0; band < bands; ++band) {
        gradient.perBand.append(gradientCount > 0.0
                                    ? gradientSums[static_cast<size_t>(band)] / gradientCount
                                    : 0.0);
    }
    gradient.overall = gradient.perBand.isEmpty()
                           ? 0.0
                           : std::accumulate(gradient.perBand.begin(), gradient.perBand.end(), 0.0) /
                                 gradient.perBand.size();
    gradient.note = QStringLiteral("AG = 平均 sqrt(((F(i,j)-F(i+1,j))²+(F(i,j)-F(i,j+1))²)/2)，"
                                   "在有效像元上取平均。");
    metrics.push_back(gradient);

    FusionMetric deviation;
    deviation.name = deviationMetricName();
    deviation.unit = QString();
    for (int band = 0; band < bands; ++band) {
        deviation.perBand.append(pixelCount > 0.0
                                     ? deviationSums[static_cast<size_t>(band)] / pixelCount
                                     : 0.0);
    }
    deviation.overall = deviation.perBand.isEmpty()
                            ? 0.0
                            : std::accumulate(deviation.perBand.begin(), deviation.perBand.end(),
                                              0.0) /
                                  deviation.perBand.size();
    deviation.note = QStringLiteral("D = 平均 |F - MS0| / max(|MS0|, ε)，相对上采样多光谱的偏差。");
    metrics.push_back(deviation);

    FusionMetric spectralCorrelation;
    spectralCorrelation.name = multispectralCorrelationMetricName();
    spectralCorrelation.unit = QString();
    for (int band = 0; band < bands; ++band) {
        spectralCorrelation.perBand.append(
            versusMultispectral[static_cast<size_t>(band)].correlation());
    }
    spectralCorrelation.overall =
        spectralCorrelation.perBand.isEmpty()
            ? 0.0
            : std::accumulate(spectralCorrelation.perBand.begin(),
                              spectralCorrelation.perBand.end(), 0.0) /
                  spectralCorrelation.perBand.size();
    spectralCorrelation.note = QStringLiteral("R_MS = 融合结果与上采样多光谱（MS0）的相关系数。");
    metrics.push_back(spectralCorrelation);

    FusionMetric panCorrelation;
    panCorrelation.name = panCorrelationMetricName();
    panCorrelation.unit = QString();
    for (int band = 0; band < bands; ++band) {
        panCorrelation.perBand.append(versusPan[static_cast<size_t>(band)].correlation());
    }
    panCorrelation.overall =
        panCorrelation.perBand.isEmpty()
            ? 0.0
            : std::accumulate(panCorrelation.perBand.begin(), panCorrelation.perBand.end(), 0.0) /
                  panCorrelation.perBand.size();
    panCorrelation.note = QStringLiteral("R_PAN = 融合结果与全色影像的相关系数，衡量空间细节注入。");
    metrics.push_back(panCorrelation);

    FusionMetric sam;
    sam.name = samMetricName();
    sam.unit = QStringLiteral("deg");
    sam.overall = samCount > 0.0 ? samSum / samCount : 0.0;
    sam.note = QStringLiteral("SAM = 平均 arccos(<F,MS0>/(‖F‖‖MS0‖))，单位度，全波段联合计算。");
    metrics.push_back(sam);

    FusionMetric ergas;
    ergas.name = ergasMetricName();
    ergas.unit = QString();
    double ergasSum = 0.0;
    int ergasBands = 0;
    for (int band = 0; band < bands; ++band) {
        const PairAccumulator& accumulator = versusMultispectral[static_cast<size_t>(band)];
        const double mean = multispectralMeans[static_cast<size_t>(band)];
        if (!(mean > 0.0) || !(accumulator.count > 0.0)) continue;
        const double relative = accumulator.rootMeanSquareError() / mean;
        ergasSum += relative * relative;
        ergasBands += 1;
    }
    ergas.overall = ergasBands > 0
                        ? 100.0 / static_cast<double>(ratio) * std::sqrt(ergasSum / ergasBands)
                        : 0.0;
    ergas.note =
        QStringLiteral("ERGAS = 100·(h/l)·sqrt(平均((RMSE_k/μ_k)²))，h/l = 1/ratio = 1/%1；"
                       "μ_k 取原始多光谱第 k 波段均值，RMSE 在原始浮点 DN 上计算。")
            .arg(ratio);
    metrics.push_back(ergas);

    FusionMetric uiqI;
    uiqI.name = uiqiMetricName();
    uiqI.unit = QString();
    for (int band = 0; band < bands; ++band) {
        uiqI.perBand.append(versusMultispectral[static_cast<size_t>(band)].uiqI());
    }
    uiqI.overall = uiqI.perBand.isEmpty()
                       ? 0.0
                       : std::accumulate(uiqI.perBand.begin(), uiqI.perBand.end(), 0.0) /
                             uiqI.perBand.size();
    uiqI.note = QStringLiteral("UIQI 综合相关性与亮度/对比度失真，越接近 1 越好。");
    metrics.push_back(uiqI);

    FusionMetric downRmse;
    downRmse.name = downRmseMetricName();
    downRmse.unit = QStringLiteral("DN");
    for (int band = 0; band < bands; ++band) {
        downRmse.perBand.append(downCount > 0.0
                                    ? std::sqrt(downRmseSums[static_cast<size_t>(band)] / downCount)
                                    : 0.0);
    }
    downRmse.overall = downRmse.perBand.isEmpty()
                           ? 0.0
                           : std::accumulate(downRmse.perBand.begin(), downRmse.perBand.end(), 0.0) /
                                 downRmse.perBand.size();
    downRmse.note = QStringLiteral("Wald 降分辨率：融合结果按分辨率比块平均回多光谱网格后，"
                                   "与原始多光谱逐波段比较的 RMSE。");
    metrics.push_back(downRmse);

    FusionMetric downSam;
    downSam.name = downSamMetricName();
    downSam.unit = QStringLiteral("deg");
    downSam.overall = downSamCount > 0.0 ? downSamSum / downSamCount : 0.0;
    downSam.note = QStringLiteral("Wald 降分辨率光谱角，与原始多光谱比较，单位度。");
    metrics.push_back(downSam);

    FusionMetric downErgas;
    downErgas.name = downErgasMetricName();
    downErgas.unit = QString();
    double downErgasSum = 0.0;
    int downErgasBands = 0;
    for (int band = 0; band < bands; ++band) {
        if (!(downCount > 0.0)) continue;
        const double mean = downMeanSums[static_cast<size_t>(band)] / downCount;
        if (!(mean > 0.0)) continue;
        const double rmse = std::sqrt(downRmseSums[static_cast<size_t>(band)] / downCount);
        const double relative = rmse / mean;
        downErgasSum += relative * relative;
        downErgasBands += 1;
    }
    downErgas.overall =
        downErgasBands > 0
            ? 100.0 / static_cast<double>(ratio) * std::sqrt(downErgasSum / downErgasBands)
            : 0.0;
    downErgas.note = QStringLiteral("Wald 降分辨率 ERGAS，沿用同一公式（因子 1/ratio = 1/%1）；"
                                    "μ_k 为原始多光谱波段均值，全程原始浮点 DN。")
                         .arg(ratio);
    metrics.push_back(downErgas);
    return metrics;
}

std::vector<FusionMetric> computeFusionMetrics(const QString& fusedPath, const QString& msPath,
                                               const QString& panPath,
                                               FusionResampling resampling,
                                               const QuantizationRange& range,
                                               const QString& quantizationNote) {
    Dataset fused = openRaster(fusedPath);
    require(fused != nullptr, lastError(QStringLiteral("无法打开融合结果")));
    Dataset ms = openRaster(msPath);
    require(ms != nullptr, lastError(QStringLiteral("无法打开多光谱影像")));
    Dataset pan = openRaster(panPath);
    require(pan != nullptr, lastError(QStringLiteral("无法打开全色影像")));

    const int msWidth = ms->GetRasterXSize();
    const int msHeight = ms->GetRasterYSize();
    const int bands = ms->GetRasterCount();
    const PanSource panSource(pan.get());
    require(fused->GetRasterXSize() == panSource.width && fused->GetRasterYSize() == panSource.height,
            QStringLiteral("融合结果尺寸（%1×%2）与全色影像（%3×%4）不一致。")
                .arg(fused->GetRasterXSize())
                .arg(fused->GetRasterYSize())
                .arg(panSource.width)
                .arg(panSource.height));
    require(fused->GetRasterCount() == bands,
            QStringLiteral("融合结果波段数（%1）与多光谱影像（%2）不一致。")
                .arg(fused->GetRasterCount())
                .arg(bands));
    require(panSource.width % msWidth == 0 && panSource.height % msHeight == 0,
            QStringLiteral("全色影像的宽高必须能被多光谱影像整除，无法评价。"));
    const int ratio = panSource.width / msWidth;
    require(ratio >= 1, QStringLiteral("分辨率比无效，无法评价。"));

    MultispectralSource multispectral;
    multispectral.resampling = resampling;
    ProgressState inactive;
    loadMultispectral(ms.get(), &multispectral, &inactive);

    std::vector<double> multispectralMeans(static_cast<size_t>(bands), 0.0);
    {
        const size_t plane = multispectral.planeSize();
        for (int band = 0; band < bands; ++band) {
            const float* values = multispectral.values.data() + static_cast<size_t>(band) * plane;
            const GByte* valid = multispectral.valid.data() + static_cast<size_t>(band) * plane;
            double sum = 0.0;
            double count = 0.0;
            for (size_t i = 0; i < plane; ++i) {
                if (!valid[i]) continue;
                sum += static_cast<double>(values[i]);
                count += 1.0;
            }
            multispectralMeans[static_cast<size_t>(band)] = count > 0.0 ? sum / count : 0.0;
        }
    }

    std::vector<BandCursor> cursors;
    cursors.reserve(static_cast<size_t>(bands));
    for (int band = 0; band < bands; ++band) {
        cursors.emplace_back(fused->GetRasterBand(band + 1));
        require(cursors.back().width == panSource.width,
                QStringLiteral("融合结果各波段宽度不一致。"));
    }

    std::vector<std::vector<double>> histograms(static_cast<size_t>(bands));
    for (auto& histogram : histograms) {
        histogram.assign(kHistogramBins, 0.0);
    }
    const int jointBands = std::min(bands, 4);
    size_t jointSize = 1;
    for (int band = 0; band < jointBands; ++band) {
        jointSize *= static_cast<size_t>(kJointLevels);
    }
    std::vector<double> jointHistogram(jointSize, 0.0);
    std::vector<double> gradientSums(static_cast<size_t>(bands), 0.0);
    std::vector<double> deviationSums(static_cast<size_t>(bands), 0.0);
    std::vector<PairAccumulator> versusMultispectral(static_cast<size_t>(bands));
    std::vector<PairAccumulator> versusPan(static_cast<size_t>(bands));
    std::vector<double> downRmseSums(static_cast<size_t>(bands), 0.0);
    std::vector<double> downMeanSums(static_cast<size_t>(bands), 0.0);
    double pixelCount = 0.0;
    double gradientCount = 0.0;
    double samSum = 0.0;
    double samCount = 0.0;
    double downCount = 0.0;
    double downSamSum = 0.0;
    double downSamCount = 0.0;

    // 评价无取消回调，使用 256 的 ratio 整数倍块高以摊薄线程私有联合直方图归约开销。
    const int blockRows = std::max(ratio, (256 / ratio) * ratio);
    FusedBlock block;
    std::vector<double> ms0;
    std::vector<GByte> ms0Valid;
    std::vector<double> panValues;
    std::vector<GByte> panValid;
    for (int y0 = 0; y0 < panSource.height; y0 += blockRows) {
        const int rows = std::min(blockRows, panSource.height - y0);
        readFusedBlock(cursors, y0, rows, panSource.width, bands, panSource.height, &block);
        const int paddedRows = block.paddedRows;
        upsampleBlock(multispectral, ratio, y0, paddedRows, panSource.width, &ms0, &ms0Valid);
        panSource.readBlock(y0, paddedRows, &panValues, &panValid);
        const size_t paddedPlane = static_cast<size_t>(paddedRows) * panSource.width;
        std::vector<GByte> valid(paddedPlane, 0);
        const std::ptrdiff_t paddedCount = static_cast<std::ptrdiff_t>(paddedPlane);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (paddedCount >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < paddedCount; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (block.valid[idx] && ms0Valid[idx] && panValid[idx] &&
                std::isfinite(panValues[idx])) {
                valid[idx] = 255;
            }
        }
        const size_t rowStride = static_cast<size_t>(panSource.width);
        const int lowRows = rows / ratio;

#ifdef _OPENMP
#pragma omp parallel if (static_cast<std::ptrdiff_t>(rows) * panSource.width >= 8192)
        {
            std::vector<std::vector<double>> localHist(
                static_cast<size_t>(bands), std::vector<double>(kHistogramBins, 0.0));
            std::vector<double> localJoint(jointSize, 0.0);
            std::vector<double> localGradSums(static_cast<size_t>(bands), 0.0);
            std::vector<double> localDevSums(static_cast<size_t>(bands), 0.0);
            std::vector<PairAccumulator> localVsMs(static_cast<size_t>(bands));
            std::vector<PairAccumulator> localVsPan(static_cast<size_t>(bands));
            std::vector<double> localDownRmse(static_cast<size_t>(bands), 0.0);
            std::vector<double> localDownMean(static_cast<size_t>(bands), 0.0);
            double localPixelCnt = 0.0;
            double localGradCnt = 0.0;
            double localSamSum = 0.0;
            double localSamCnt = 0.0;
            double localDownCnt = 0.0;
            double localDownSamSum = 0.0;
            double localDownSamCnt = 0.0;

#pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r) {
                const size_t rowOffset = static_cast<size_t>(r) * rowStride;
                for (int x = 0; x < panSource.width; ++x) {
                    const size_t index = rowOffset + static_cast<size_t>(x);
                    if (!valid[index]) continue;
                    const double panValue = panValues[index];
                    double dot = 0.0;
                    double fusedSquared = 0.0;
                    double multispectralSquared = 0.0;
                    int jointIndex = 0;
                    for (int band = 0; band < bands; ++band) {
                        const size_t bi = static_cast<size_t>(band);
                        const double fusedValue = block.values[bi * paddedPlane + index];
                        const double multispectralValue = ms0[bi * paddedPlane + index];
                        const int low = std::clamp(
                            quantizeValue(fusedValue, range.low[bi], range.high[bi]),
                            0, kHistogramBins - 1);
                        localHist[bi][static_cast<size_t>(low)] += 1.0;
                        if (band < jointBands) {
                            jointIndex = jointIndex * kJointLevels + jointLevelOf(low);
                        }
                        localDevSums[bi] +=
                            std::abs(fusedValue - multispectralValue) /
                            std::max(std::abs(multispectralValue), kEps);
                        localVsMs[bi].add(fusedValue, multispectralValue);
                        localVsPan[bi].add(fusedValue, panValue);
                        dot += fusedValue * multispectralValue;
                        fusedSquared += fusedValue * fusedValue;
                        multispectralSquared += multispectralValue * multispectralValue;
                    }
                    localJoint[static_cast<size_t>(jointIndex)] += 1.0;
                    localPixelCnt += 1.0;
                    const double denominator =
                        std::sqrt(fusedSquared) * std::sqrt(multispectralSquared);
                    if (denominator > 0.0) {
                        localSamSum +=
                            std::acos(std::clamp(dot / denominator, -1.0, 1.0)) * 180.0 / kPi;
                        localSamCnt += 1.0;
                    }
                }

                if (y0 + r + 1 < panSource.height) {
                    const size_t nextOffset = rowOffset + rowStride;
                    for (int x = 0; x + 1 < panSource.width; ++x) {
                        const size_t index = rowOffset + static_cast<size_t>(x);
                        if (!valid[index] || !valid[index + 1] ||
                            !valid[nextOffset + static_cast<size_t>(x)]) {
                            continue;
                        }
                        for (int band = 0; band < bands; ++band) {
                            const size_t bi = static_cast<size_t>(band);
                            const double* plane = block.values.data() + bi * paddedPlane;
                            const double current = plane[index];
                            const double differenceX = current - plane[index + 1];
                            const double differenceY =
                                current - plane[nextOffset + static_cast<size_t>(x)];
                            localGradSums[bi] += std::sqrt(
                                (differenceX * differenceX + differenceY * differenceY) * 0.5);
                        }
                        localGradCnt += 1.0;
                    }
                }
            }

            std::vector<double> cellSums(static_cast<size_t>(bands), 0.0);
            const double scale = 1.0 / (static_cast<double>(ratio) * ratio);
#pragma omp for schedule(static)
            for (int lowRow = 0; lowRow < lowRows; ++lowRow) {
                for (int lowColumn = 0; lowColumn < msWidth; ++lowColumn) {
                    bool cellValid = true;
                    for (int band = 0; band < bands; ++band) {
                        if (!multispectral.validAt(band, lowColumn, y0 / ratio + lowRow)) {
                            cellValid = false;
                            break;
                        }
                        cellSums[static_cast<size_t>(band)] = 0.0;
                    }
                    for (int dr = 0; dr < ratio && cellValid; ++dr) {
                        const int y = lowRow * ratio + dr;
                        for (int dc = 0; dc < ratio; ++dc) {
                            const int x = lowColumn * ratio + dc;
                            const size_t index = static_cast<size_t>(y) * rowStride + x;
                            if (!valid[index]) {
                                cellValid = false;
                                break;
                            }
                            for (int band = 0; band < bands; ++band) {
                                cellSums[static_cast<size_t>(band)] +=
                                    block.values[static_cast<size_t>(band) * paddedPlane + index];
                            }
                        }
                    }
                    if (!cellValid) continue;
                    double downDot = 0.0;
                    double downFusedSquared = 0.0;
                    double downMultispectralSquared = 0.0;
                    for (int band = 0; band < bands; ++band) {
                        const size_t bi = static_cast<size_t>(band);
                        const double downValue = cellSums[bi] * scale;
                        const double multispectralValue =
                            multispectral.at(band, lowColumn, y0 / ratio + lowRow);
                        const double difference = downValue - multispectralValue;
                        localDownRmse[bi] += difference * difference;
                        localDownMean[bi] += multispectralValue;
                        downDot += downValue * multispectralValue;
                        downFusedSquared += downValue * downValue;
                        downMultispectralSquared += multispectralValue * multispectralValue;
                    }
                    localDownCnt += 1.0;
                    const double downDenominator =
                        std::sqrt(downFusedSquared) * std::sqrt(downMultispectralSquared);
                    if (downDenominator > 0.0) {
                        localDownSamSum +=
                            std::acos(std::clamp(downDot / downDenominator, -1.0, 1.0)) *
                            180.0 / kPi;
                        localDownSamCnt += 1.0;
                    }
                }
            }

#pragma omp critical
            {
                for (int band = 0; band < bands; ++band) {
                    const size_t bi = static_cast<size_t>(band);
                    for (int b = 0; b < kHistogramBins; ++b) {
                        histograms[bi][static_cast<size_t>(b)] +=
                            localHist[bi][static_cast<size_t>(b)];
                    }
                    gradientSums[bi] += localGradSums[bi];
                    deviationSums[bi] += localDevSums[bi];
                    versusMultispectral[bi].merge(localVsMs[bi]);
                    versusPan[bi].merge(localVsPan[bi]);
                    downRmseSums[bi] += localDownRmse[bi];
                    downMeanSums[bi] += localDownMean[bi];
                }
                for (size_t j = 0; j < jointSize; ++j) {
                    jointHistogram[j] += localJoint[j];
                }
                pixelCount += localPixelCnt;
                gradientCount += localGradCnt;
                samSum += localSamSum;
                samCount += localSamCnt;
                downCount += localDownCnt;
                downSamSum += localDownSamSum;
                downSamCount += localDownSamCnt;
            }
        }
#else
        for (int r = 0; r < rows; ++r) {
            const size_t rowOffset = static_cast<size_t>(r) * rowStride;
            for (int x = 0; x < panSource.width; ++x) {
                const size_t index = rowOffset + static_cast<size_t>(x);
                if (!valid[index]) continue;
                const double panValue = panValues[index];
                double dot = 0.0;
                double fusedSquared = 0.0;
                double multispectralSquared = 0.0;
                int jointIndex = 0;
                for (int band = 0; band < bands; ++band) {
                    const double fusedValue =
                        block.values[static_cast<size_t>(band) * paddedPlane + index];
                    const double multispectralValue =
                        ms0[static_cast<size_t>(band) * paddedPlane + index];
                    const int low = std::clamp(
                        quantizeValue(fusedValue, range.low[static_cast<size_t>(band)],
                                      range.high[static_cast<size_t>(band)]),
                        0, kHistogramBins - 1);
                    histograms[static_cast<size_t>(band)][static_cast<size_t>(low)] += 1.0;
                    if (band < jointBands) {
                        jointIndex = jointIndex * kJointLevels + jointLevelOf(low);
                    }
                    deviationSums[static_cast<size_t>(band)] +=
                        std::abs(fusedValue - multispectralValue) /
                        std::max(std::abs(multispectralValue), kEps);
                    versusMultispectral[static_cast<size_t>(band)].add(fusedValue,
                                                                      multispectralValue);
                    versusPan[static_cast<size_t>(band)].add(fusedValue, panValue);
                    dot += fusedValue * multispectralValue;
                    fusedSquared += fusedValue * fusedValue;
                    multispectralSquared += multispectralValue * multispectralValue;
                }
                jointHistogram[static_cast<size_t>(jointIndex)] += 1.0;
                pixelCount += 1.0;
                const double denominator = std::sqrt(fusedSquared) * std::sqrt(multispectralSquared);
                if (denominator > 0.0) {
                    samSum += std::acos(std::clamp(dot / denominator, -1.0, 1.0)) * 180.0 / kPi;
                    samCount += 1.0;
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            if (y0 + r + 1 >= panSource.height) break;
            const size_t rowOffset = static_cast<size_t>(r) * rowStride;
            const size_t nextOffset = rowOffset + rowStride;
            for (int x = 0; x + 1 < panSource.width; ++x) {
                const size_t index = rowOffset + static_cast<size_t>(x);
                if (!valid[index] || !valid[index + 1] || !valid[nextOffset + static_cast<size_t>(x)])
                    continue;
                for (int band = 0; band < bands; ++band) {
                    const double* plane = block.values.data() +
                                          static_cast<size_t>(band) * paddedPlane;
                    const double current = plane[index];
                    const double differenceX = current - plane[index + 1];
                    const double differenceY = current - plane[nextOffset + static_cast<size_t>(x)];
                    gradientSums[static_cast<size_t>(band)] +=
                        std::sqrt((differenceX * differenceX + differenceY * differenceY) * 0.5);
                }
                gradientCount += 1.0;
            }
        }
        const size_t lowPlane = static_cast<size_t>(lowRows) * msWidth;
        std::vector<double> downSums(lowPlane * static_cast<size_t>(bands), 0.0);
        std::vector<GByte> downValid(lowPlane, 255);
        for (int lowRow = 0; lowRow < lowRows; ++lowRow) {
            for (int lowColumn = 0; lowColumn < msWidth; ++lowColumn) {
                const size_t target = static_cast<size_t>(lowRow) * msWidth + lowColumn;
                for (int dr = 0; dr < ratio && downValid[target]; ++dr) {
                    const int y = lowRow * ratio + dr;
                    for (int dc = 0; dc < ratio; ++dc) {
                        const int x = lowColumn * ratio + dc;
                        const size_t index = static_cast<size_t>(y) * rowStride + x;
                        if (!valid[index]) {
                            downValid[target] = 0;
                            break;
                        }
                        for (int band = 0; band < bands; ++band) {
                            downSums[static_cast<size_t>(band) * lowPlane + target] +=
                                block.values[static_cast<size_t>(band) * paddedPlane + index];
                        }
                    }
                }
                for (int band = 0; band < bands && downValid[target]; ++band) {
                    if (!multispectral.validAt(band, lowColumn, y0 / ratio + lowRow))
                        downValid[target] = 0;
                }
            }
        }
        for (int lowRow = 0; lowRow < lowRows; ++lowRow) {
            for (int lowColumn = 0; lowColumn < msWidth; ++lowColumn) {
                const size_t target = static_cast<size_t>(lowRow) * msWidth + lowColumn;
                if (!downValid[target]) continue;
                const double scale = 1.0 / (static_cast<double>(ratio) * ratio);
                double downDot = 0.0;
                double downFusedSquared = 0.0;
                double downMultispectralSquared = 0.0;
                for (int band = 0; band < bands; ++band) {
                    const double downValue =
                        downSums[static_cast<size_t>(band) * lowPlane + target] * scale;
                    const double multispectralValue = multispectral.at(
                        band, lowColumn, y0 / ratio + lowRow);
                    const double difference = downValue - multispectralValue;
                    downRmseSums[static_cast<size_t>(band)] += difference * difference;
                    downMeanSums[static_cast<size_t>(band)] += multispectralValue;
                    downDot += downValue * multispectralValue;
                    downFusedSquared += downValue * downValue;
                    downMultispectralSquared += multispectralValue * multispectralValue;
                }
                downCount += 1.0;
                const double downDenominator =
                    std::sqrt(downFusedSquared) * std::sqrt(downMultispectralSquared);
                if (downDenominator > 0.0) {
                    downSamSum +=
                        std::acos(std::clamp(downDot / downDenominator, -1.0, 1.0)) * 180.0 / kPi;
                    downSamCount += 1.0;
                }
            }
        }
#endif
    }

    return assembleMetrics(bands, ratio, histograms, jointHistogram, jointBands, gradientSums,
                           gradientCount, deviationSums, pixelCount, versusMultispectral,
                           multispectralMeans, versusPan, samSum, samCount, downRmseSums,
                           downMeanSums, downCount, downSamSum, downSamCount, quantizationNote);
}

QuantizationRange multispectralQuantizationRange(GDALDataset* ms) {
    const int bands = ms->GetRasterCount();
    const int width = ms->GetRasterXSize();
    const int height = ms->GetRasterYSize();
    const std::size_t plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    QuantizationRange range;
    range.assign(bands);
    std::vector<double> values(plane);
    std::vector<GByte> valid(plane);
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(plane);
    for (int band = 0; band < bands; ++band) {
        const BandCursor cursor(ms->GetRasterBand(band + 1));
        cursor.readRows(0, height, values.data(), valid.data());
        double lowVal = std::numeric_limits<double>::infinity();
        double highVal = -std::numeric_limits<double>::infinity();
#ifdef _OPENMP
#pragma omp parallel if (count >= 16384)
        {
            double lMin = std::numeric_limits<double>::infinity();
            double lMax = -std::numeric_limits<double>::infinity();
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (valid[idx] && std::isfinite(values[idx])) {
                    lMin = std::min(lMin, values[idx]);
                    lMax = std::max(lMax, values[idx]);
                }
            }
#pragma omp critical
            {
                lowVal = std::min(lowVal, lMin);
                highVal = std::max(highVal, lMax);
            }
        }
#else
        for (size_t i = 0; i < plane; ++i) {
            if (valid[i] && std::isfinite(values[i])) {
                lowVal = std::min(lowVal, values[i]);
                highVal = std::max(highVal, values[i]);
            }
        }
#endif
        if (highVal >= lowVal) {
            range.expand(band, lowVal);
            range.expand(band, highVal);
        }
    }
    return range;
}

void expandQuantizationRange(const QString& fusedPath, QuantizationRange* range) {
    Dataset fused = openRaster(fusedPath);
    require(fused != nullptr, lastError(QStringLiteral("无法打开融合结果 %1").arg(fusedPath)));
    const int bands = fused->GetRasterCount();
    require(static_cast<size_t>(bands) == range->size(),
            QStringLiteral("融合结果 %1 的波段数与多光谱影像不一致。").arg(fusedPath));
    const int width = fused->GetRasterXSize();
    const int height = fused->GetRasterYSize();
    const int chunkRows = std::min(height, 256);
    std::vector<double> values(static_cast<size_t>(width) * chunkRows);
    std::vector<GByte> valid(static_cast<size_t>(width) * chunkRows);
    for (int band = 0; band < bands; ++band) {
        const BandCursor cursor(fused->GetRasterBand(band + 1));
        for (int y0 = 0; y0 < height; y0 += chunkRows) {
            const int rows = std::min(chunkRows, height - y0);
            cursor.readRows(y0, rows, values.data(), valid.data());
            const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * width;
            double lowVal = std::numeric_limits<double>::infinity();
            double highVal = -std::numeric_limits<double>::infinity();
#ifdef _OPENMP
#pragma omp parallel if (count >= 16384)
            {
                double lMin = std::numeric_limits<double>::infinity();
                double lMax = -std::numeric_limits<double>::infinity();
#pragma omp for schedule(static)
                for (std::ptrdiff_t i = 0; i < count; ++i) {
                    const size_t idx = static_cast<size_t>(i);
                    if (valid[idx] && std::isfinite(values[idx])) {
                        lMin = std::min(lMin, values[idx]);
                        lMax = std::max(lMax, values[idx]);
                    }
                }
#pragma omp critical
                {
                    lowVal = std::min(lowVal, lMin);
                    highVal = std::max(highVal, lMax);
                }
            }
#else
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (valid[idx] && std::isfinite(values[idx])) {
                    lowVal = std::min(lowVal, values[idx]);
                    highVal = std::max(highVal, values[idx]);
                }
            }
#endif
            if (highVal >= lowVal) {
                range->expand(band, lowVal);
                range->expand(band, highVal);
            }
        }
    }
}

const FusionMetric* findMetric(const QVector<FusionMetric>& metrics, const QString& name) {
    for (const FusionMetric& metric : metrics) {
        if (metric.name == name) return &metric;
    }
    return nullptr;
}

double metricOverall(const QVector<FusionMetric>& metrics, const QString& name) {
    const FusionMetric* metric = findMetric(metrics, name);
    return metric ? metric->overall : 0.0;
}

QString csvNumber(double value) { return QString::number(value, 'f', kCsvPrecision); }

QString csvBandValue(const QVector<FusionMetric>& metrics, const QString& name, int index) {
    const FusionMetric* metric = findMetric(metrics, name);
    if (metric == nullptr || index < 0 || index >= metric->perBand.size()) return QString();
    return csvNumber(metric->perBand[index]);
}

QString fusionMethodKeyByName(const QString& name) {
    for (FusionMethod method : {FusionMethod::Weighted, FusionMethod::Brovey, FusionMethod::Ihs,
                                FusionMethod::Pca, FusionMethod::GramSchmidt,
                                FusionMethod::NnDiffuse}) {
        if (fusionMethodName(method) == name) return fusionMethodKey(method);
    }
    return name;
}
}  // namespace

QString fusionMethodName(FusionMethod method) {
    switch (method) {
    case FusionMethod::Weighted: return QStringLiteral("加权融合");
    case FusionMethod::Brovey: return QStringLiteral("Brovey 变换融合");
    case FusionMethod::Ihs: return QStringLiteral("IHS 变换融合");
    case FusionMethod::Pca: return QStringLiteral("主成分（PCA）变换融合");
    case FusionMethod::GramSchmidt: return QStringLiteral("Gram-Schmidt 变换融合");
    case FusionMethod::NnDiffuse: return QStringLiteral("NNDiffuse 最近邻扩散融合");
    }
    return QStringLiteral("未知融合方法");
}

QString fusionResamplingName(FusionResampling resampling) {
    switch (resampling) {
    case FusionResampling::Nearest: return QStringLiteral("最近邻");
    case FusionResampling::Bilinear: return QStringLiteral("双线性");
    case FusionResampling::Bicubic: return QStringLiteral("双三次");
    }
    return QStringLiteral("双线性");
}

QString FusionReport::metricsCsv() const {
    QStringList header;
    header << QStringLiteral("method") << QStringLiteral("H_1") << QStringLiteral("H_2")
           << QStringLiteral("H_3") << QStringLiteral("H_4") << QStringLiteral("H_joint")
           << QStringLiteral("AG_mean") << QStringLiteral("D_mean") << QStringLiteral("R_MS_mean")
           << QStringLiteral("R_PAN_mean") << QStringLiteral("SAM_deg") << QStringLiteral("ERGAS")
           << QStringLiteral("RMSE_down_mean") << QStringLiteral("SAM_down_deg")
           << QStringLiteral("ERGAS_down") << QStringLiteral("UIQI_mean");
    QStringList row;
    row << fusionMethodKeyByName(methodName);
    for (int band = 0; band < 4; ++band) row << csvBandValue(metrics, entropyMetricName(), band);
    row << csvNumber(metricOverall(metrics, jointEntropyMetricName()));
    row << csvNumber(metricOverall(metrics, averageGradientMetricName()));
    row << csvNumber(metricOverall(metrics, deviationMetricName()));
    row << csvNumber(metricOverall(metrics, multispectralCorrelationMetricName()));
    row << csvNumber(metricOverall(metrics, panCorrelationMetricName()));
    row << csvNumber(metricOverall(metrics, samMetricName()));
    row << csvNumber(metricOverall(metrics, ergasMetricName()));
    row << csvNumber(metricOverall(metrics, downRmseMetricName()));
    row << csvNumber(metricOverall(metrics, downSamMetricName()));
    row << csvNumber(metricOverall(metrics, downErgasMetricName()));
    row << csvNumber(metricOverall(metrics, uiqiMetricName()));
    return header.join(QLatin1Char(',')) + QLatin1Char('\n') + row.join(QLatin1Char(',')) +
           QLatin1Char('\n');
}

QString FusionReport::summaryText() const {
    QStringList text = lines;
    if (!detail.isEmpty()) {
        text << QStringLiteral("算法细节：");
        for (const QString& line : detail.split(QLatin1Char('\n'), Qt::SkipEmptyParts))
            text << QStringLiteral("  ") + line;
    }
    if (!metrics.isEmpty()) {
        text << QStringLiteral("质量指标：");
        for (const FusionMetric& metric : metrics) {
            QString bandText;
            if (!metric.perBand.isEmpty()) {
                QStringList bands;
                for (double value : metric.perBand) bands << formatValue(value, 4);
                bandText = QStringLiteral("（逐波段：%1）").arg(bands.join(QStringLiteral(", ")));
            }
            const QString unit =
                metric.unit.isEmpty() ? QString() : QStringLiteral(" %1").arg(metric.unit);
            text << QStringLiteral("  %1 = %2%3%4")
                        .arg(metric.name, formatValue(metric.overall, 4), unit, bandText);
        }
    }
    return text.join(QLatin1Char('\n'));
}

namespace {
FusionMethod methodFromKey(const QString& key) {
    if (key.compare(QStringLiteral("weighted"), Qt::CaseInsensitive) == 0)
        return FusionMethod::Weighted;
    if (key.compare(QStringLiteral("brovey"), Qt::CaseInsensitive) == 0) return FusionMethod::Brovey;
    if (key.compare(QStringLiteral("ihs"), Qt::CaseInsensitive) == 0) return FusionMethod::Ihs;
    if (key.compare(QStringLiteral("pca"), Qt::CaseInsensitive) == 0) return FusionMethod::Pca;
    if (key.compare(QStringLiteral("gs"), Qt::CaseInsensitive) == 0)
        return FusionMethod::GramSchmidt;
    if (key.compare(QStringLiteral("nndiffuse"), Qt::CaseInsensitive) == 0)
        return FusionMethod::NnDiffuse;
    return FusionMethod::Brovey;
}

FusionResampling resamplingOfRaster(GDALDataset* raster) {
    const char* key = raster->GetMetadataItem("FUSION_RESAMPLING");
    if (key == nullptr) return FusionResampling::Bilinear;
    return resamplingFromKey(QString::fromUtf8(key));
}

QString methodNameOfRaster(GDALDataset* raster) {
    const char* key = raster->GetMetadataItem("FUSION_METHOD");
    if (key == nullptr) return QStringLiteral("融合结果");
    return fusionMethodName(methodFromKey(QString::fromUtf8(key)));
}
}  // namespace

bool evaluateFusion(const QString& fusedPath, const QString& msPath, const QString& panPath,
                    FusionReport* report, QString* error) {
    if (report) {
        report->lines.clear();
        report->metrics.clear();
        report->methodName.clear();
        report->detail.clear();
    }
    if (error) error->clear();
    try {
        registerGdal();
        CPLErrorReset();
        require(!fusedPath.isEmpty() && QFileInfo(fusedPath).isFile(),
                QStringLiteral("融合结果不存在或不可读。"));
        require(!msPath.isEmpty() && QFileInfo(msPath).isFile(),
                QStringLiteral("多光谱影像不存在或不可读。"));
        require(!panPath.isEmpty() && QFileInfo(panPath).isFile(),
                QStringLiteral("全色影像不存在或不可读。"));

        FusionResampling resampling = FusionResampling::Bilinear;
        QString methodName = QStringLiteral("融合结果");
        {
            Dataset fused = openRaster(fusedPath);
            require(fused != nullptr, lastError(QStringLiteral("无法打开融合结果")));
            resampling = resamplingOfRaster(fused.get());
            methodName = methodNameOfRaster(fused.get());
        }
        Dataset ms = openRaster(msPath);
        require(ms != nullptr, lastError(QStringLiteral("无法打开多光谱影像")));

        const QuantizationRange range = multispectralQuantizationRange(ms.get());
        ms.reset();
        const QString note =
            QStringLiteral("信息熵量化口径：按原始多光谱逐波段 [min, max] 线性映射到 0..255。");
        const std::vector<FusionMetric> metrics =
            computeFusionMetrics(fusedPath, msPath, panPath, resampling, range, note);

        if (report) {
            report->methodName = methodName;
            report->metrics.reserve(static_cast<int>(metrics.size()));
            for (const FusionMetric& metric : metrics) report->metrics.append(metric);
            report->lines << QStringLiteral("融合结果：%1").arg(QFileInfo(fusedPath).absoluteFilePath());
            report->lines << QStringLiteral("融合方法：%1").arg(methodName);
            report->lines << QStringLiteral("多光谱影像：%1").arg(msPath);
            report->lines << QStringLiteral("全色影像：%1").arg(panPath);
            report->lines << QStringLiteral("上采样口径：%1").arg(fusionResamplingName(resampling));
            report->lines << note;
            for (const FusionMetric& metric : report->metrics) {
                report->lines << QStringLiteral("%1 = %2%3")
                                     .arg(metric.name, formatValue(metric.overall, 4),
                                          metric.unit.isEmpty()
                                              ? QString()
                                              : QStringLiteral(" %1").arg(metric.unit));
            }
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) *error = QString::fromUtf8(exception.what());
        return false;
    } catch (...) {
        if (error) *error = QStringLiteral("评价融合结果时发生未知异常。");
        return false;
    }
}

bool compareFusion(const QString& msPath, const QString& panPath, const QStringList& fusedPaths,
                   const QVector<FusionMethod>& methods, const QString& csvPath, QString* report,
                   QString* error) {
    if (report) report->clear();
    if (error) error->clear();
    try {
        registerGdal();
        CPLErrorReset();
        require(!msPath.isEmpty() && QFileInfo(msPath).isFile(),
                QStringLiteral("多光谱影像不存在或不可读。"));
        require(!panPath.isEmpty() && QFileInfo(panPath).isFile(),
                QStringLiteral("全色影像不存在或不可读。"));
        require(!fusedPaths.isEmpty(), QStringLiteral("至少需要一个融合结果才能比较。"));
        for (const QString& path : fusedPaths) {
            require(QFileInfo(path).isFile(),
                    QStringLiteral("融合结果不存在或不可读：%1").arg(path));
        }
        require(!csvPath.isEmpty(), QStringLiteral("未指定对比 CSV 输出文件。"));
        const QFileInfo csvInfo(csvPath);
        require(csvInfo.dir().exists(), QStringLiteral("对比 CSV 的输出目录不存在。"));

        Dataset ms = openRaster(msPath);
        require(ms != nullptr, lastError(QStringLiteral("无法打开多光谱影像")));
        QuantizationRange range = multispectralQuantizationRange(ms.get());
        const int bands = ms->GetRasterCount();
        ms.reset();
        for (const QString& path : fusedPaths) expandQuantizationRange(path, &range);
        require(range.mergable(), QStringLiteral("参与比较的影像没有有效像元，无法评价。"));
        const QString note = QStringLiteral(
            "信息熵量化口径：本次比较全部影像（原始多光谱 + %1 个融合结果）的共同 [min, max]，"
            "线性映射到 0..255；各方法共用同一区间，信息熵可横向比较。")
                                 .arg(fusedPaths.size());

        QStringList csvLines;
        QStringList tableLines;
        for (int index = 0; index < fusedPaths.size(); ++index) {
            const QString& path = fusedPaths[index];
            FusionResampling resampling = FusionResampling::Bilinear;
            QString methodName;
            {
                Dataset fused = openRaster(path);
                require(fused != nullptr,
                        lastError(QStringLiteral("无法打开融合结果 %1").arg(path)));
                resampling = resamplingOfRaster(fused.get());
                methodName = fused->GetMetadataItem("FUSION_METHOD") != nullptr
                                 ? methodNameOfRaster(fused.get())
                                 : (index < methods.size() ? fusionMethodName(methods[index])
                                                           : QStringLiteral("融合结果 %1").arg(index + 1));
            }
            const std::vector<FusionMetric> metrics =
                computeFusionMetrics(path, msPath, panPath, resampling, range, note);

            FusionReport row;
            row.methodName = methodName;
            row.metrics.reserve(static_cast<int>(metrics.size()));
            for (const FusionMetric& metric : metrics) row.metrics.append(metric);
            const QStringList csvParts =
                row.metricsCsv().split(QLatin1Char('\n'), Qt::SkipEmptyParts);
            if (csvLines.isEmpty() && !csvParts.isEmpty()) csvLines << csvParts.first();
            if (csvParts.size() > 1) csvLines << csvParts.at(1);

            tableLines << QStringLiteral("%1：H_joint=%2，AG_mean=%3，D_mean=%4，R_MS_mean=%5，"
                                         "R_PAN_mean=%6，SAM=%7°，ERGAS=%8，UIQI_mean=%9，"
                                         "RMSE_down=%10")
                              .arg(methodName,
                                   csvNumber(metricOverall(row.metrics, jointEntropyMetricName())),
                                   csvNumber(metricOverall(row.metrics, averageGradientMetricName())),
                                   csvNumber(metricOverall(row.metrics, deviationMetricName())),
                                   csvNumber(metricOverall(row.metrics, multispectralCorrelationMetricName())),
                                   csvNumber(metricOverall(row.metrics, panCorrelationMetricName())),
                                   csvNumber(metricOverall(row.metrics, samMetricName())),
                                   csvNumber(metricOverall(row.metrics, ergasMetricName())),
                                   csvNumber(metricOverall(row.metrics, uiqiMetricName())),
                                   csvNumber(metricOverall(row.metrics, downRmseMetricName())));
        }

        QSaveFile file(csvInfo.absoluteFilePath());
        require(file.open(QIODevice::WriteOnly),
                QStringLiteral("无法写入对比 CSV：%1").arg(csvInfo.absoluteFilePath()));
        const QByteArray bytes = (csvLines.join(QLatin1Char('\n')) + QLatin1Char('\n')).toUtf8();
        require(file.write(bytes) == bytes.size(),
                QStringLiteral("写入对比 CSV 失败：%1").arg(csvInfo.absoluteFilePath()));
        require(file.commit(), QStringLiteral("提交对比 CSV 失败：%1").arg(csvInfo.absoluteFilePath()));

        if (report) {
            QStringList text;
            text << QStringLiteral("融合结果对比（%1 个方法，%2 波段）")
                        .arg(fusedPaths.size())
                        .arg(bands);
            text << note;
            for (const QString& line : tableLines) text << line;
            text << QStringLiteral("对比 CSV：%1").arg(csvInfo.absoluteFilePath());
            *report = text.join(QLatin1Char('\n'));
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) *error = QString::fromUtf8(exception.what());
        return false;
    } catch (...) {
        if (error) *error = QStringLiteral("比较融合结果时发生未知异常。");
        return false;
    }
}

// =========================================================================
// 五、内置合成自检与外部多源数据验证
// =========================================================================

namespace {

void writeSyntheticRaster(const QString& path, int width, int height, int bands,
                          const std::function<double(int, int, int)>& value) {
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    require(driver != nullptr, QStringLiteral("缺少 GeoTIFF 驱动，无法生成自检影像。"));
    Dataset dataset(static_cast<GDALDataset*>(driver->Create(path.toUtf8().constData(), width,
                                                             height, bands, GDT_Float32, nullptr)),
                    GDALClose);
    require(dataset != nullptr, lastError(QStringLiteral("无法创建自检影像 %1").arg(path)));
    std::vector<double> row(static_cast<size_t>(width));
    for (int band = 0; band < bands; ++band) {
        GDALRasterBand* target = dataset->GetRasterBand(band + 1);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) row[static_cast<size_t>(x)] = value(band, x, y);
            require(target->RasterIO(GF_Write, 0, y, width, 1, row.data(), width, 1, GDT_Float64, 0,
                                     0) == CE_None,
                    lastError(QStringLiteral("写入自检影像失败")));
        }
    }
    require(dataset->FlushCache() == CE_None, lastError(QStringLiteral("刷新自检影像失败")));
}

std::vector<double> readSyntheticBand(const QString& path, int band) {
    Dataset dataset = openRaster(path);
    require(dataset != nullptr, lastError(QStringLiteral("无法打开 %1").arg(path)));
    const int width = dataset->GetRasterXSize();
    const int height = dataset->GetRasterYSize();
    const BandCursor cursor(dataset->GetRasterBand(band));
    std::vector<double> values(static_cast<size_t>(width) * height,
                               std::numeric_limits<double>::quiet_NaN());
    std::vector<double> raw(static_cast<size_t>(width) * height);
    std::vector<GByte> valid(static_cast<size_t>(width) * height);
    cursor.readRows(0, height, raw.data(), valid.data());
    for (size_t i = 0; i < values.size(); ++i) {
        if (valid[i]) values[i] = raw[i];
    }
    return values;
}

double correlationOf(const std::vector<double>& first, const std::vector<double>& second) {
    require(first.size() == second.size(), QStringLiteral("自检相关分析的缓冲区长度不一致。"));
    PairAccumulator accumulator;
    for (size_t index = 0; index < first.size(); ++index) {
        if (!std::isfinite(first[index]) || !std::isfinite(second[index])) continue;
        accumulator.add(first[index], second[index]);
    }
    return accumulator.correlation();
}

void meanAndDeviation(const std::vector<double>& values, double* mean, double* deviation) {
    double count = 0.0;
    double sum = 0.0;
    double sumSquared = 0.0;
    for (double value : values) {
        if (!std::isfinite(value)) continue;
        count += 1.0;
        sum += value;
        sumSquared += value * value;
    }
    const double average = count > 0.0 ? sum / count : 0.0;
    *mean = average;
    *deviation = count > 0.0 ? std::sqrt(std::max(0.0, sumSquared / count - average * average))
                             : 0.0;
}

std::vector<double> upsampleNearest(const std::vector<double>& values, int width, int height,
                                    int ratio) {
    const int highWidth = width * ratio;
    std::vector<double> result(static_cast<size_t>(highWidth) * height * ratio,
                               std::numeric_limits<double>::quiet_NaN());
    for (int y = 0; y < height * ratio; ++y) {
        for (int x = 0; x < highWidth; ++x) {
            result[static_cast<size_t>(y) * highWidth + x] =
                values[static_cast<size_t>(y / ratio) * width + x / ratio];
        }
    }
    return result;
}

}  // namespace

bool fusionSelfTest(QString* report) {
    if (report) report->clear();
    QStringList results;
    bool allPassed = true;
    const auto check = [&](bool condition, const QString& message) {
        allPassed = allPassed && condition;
        results << QStringLiteral("%1 %2")
                       .arg(condition ? QStringLiteral("PASS") : QStringLiteral("FAIL"), message);
    };
    const auto fuseOrThrow = [](const QString& label, const QString& msPath,
                                const QString& panPath, const QString& target,
                                const FusionOptions& options, FusionReport* result) {
        QString failure;
        const bool fused = fuseImages(msPath, panPath, target, options, result, &failure);
        require(fused, QStringLiteral("%1失败：%2").arg(label, failure));
    };
    try {
        registerGdal();
        CPLErrorReset();
        QTemporaryDir temporary;
        require(temporary.isValid(), QStringLiteral("无法创建自检临时目录。"));
        const QDir directory(temporary.path());

        constexpr int lowWidth = 64;
        constexpr int lowHeight = 64;
        constexpr int ratio = 4;
        constexpr int highWidth = lowWidth * ratio;
        constexpr int highHeight = lowHeight * ratio;
        const std::array<double, 4> color = {1.0, 0.8, 0.6, 0.45};

        const QString uniformMs = directory.filePath(QStringLiteral("self_uniform_ms.tif"));
        const QString uniformPan = directory.filePath(QStringLiteral("self_uniform_pan.tif"));
        writeSyntheticRaster(uniformMs, lowWidth, lowHeight, 4,
                             [&color](int band, int, int) {
                                 return 100.0 * color[static_cast<size_t>(band)];
                             });
        writeSyntheticRaster(uniformPan, highWidth, highHeight, 1, [](int, int, int) {
            return 160.0;
        });

        const QString detailMs = directory.filePath(QStringLiteral("self_detail_ms.tif"));
        const QString detailPan = directory.filePath(QStringLiteral("self_detail_pan.tif"));
        const auto detailField = [](int band, int x, int y) {
            const double base = 60.0 + 25.0 * std::sin(2.0 * kPi * x / 64.0);
            const double waveX = std::cos(2.0 * kPi * y / 32.0);
            const double waveY = std::sin(2.0 * kPi * (x + y) / 48.0);
            const double waveZ = std::cos(2.0 * kPi * (x - y) / 40.0);
            switch (band) {
            case 0: return base + 12.0 * waveX;
            case 1: return 0.85 * base + 10.0 * waveY;
            case 2: return 0.70 * base + 8.0 * waveZ;
            default: return 0.50 * base + 6.0 * waveX - 4.0 * waveY;
            }
        };
        writeSyntheticRaster(detailMs, lowWidth, lowHeight, 4, detailField);
        writeSyntheticRaster(detailPan, highWidth, highHeight, 1, [](int, int x, int y) {
            const double smooth = 50.0 + 25.0 * std::sin(2.0 * kPi * (x / ratio) / 64.0);
            const double checker = ((x / 8 + y / 8) % 2 == 0 ? 1.0 : -1.0) * 18.0;
            return smooth + checker;
        });

        const QString edgeMs = directory.filePath(QStringLiteral("self_edge_ms.tif"));
        const QString edgePan = directory.filePath(QStringLiteral("self_edge_pan.tif"));
        const std::array<double, 4> colorLeft = {1.0, 0.8, 0.6, 0.45};
        const std::array<double, 4> colorRight = {0.6, 0.7, 0.8, 0.9};
        writeSyntheticRaster(edgeMs, lowWidth, lowHeight, 4,
                             [&colorLeft, &colorRight](int band, int x, int) {
                                 const double factor = x < 20 ? colorLeft[static_cast<size_t>(band)]
                                                              : colorRight[static_cast<size_t>(band)];
                                 return 100.0 * factor;
                             });
        writeSyntheticRaster(edgePan, highWidth, highHeight, 1, [](int, int x, int) {
            return x < 128 ? 80.0 : 200.0;
        });

        const QString maskedMs = directory.filePath(QStringLiteral("self_masked_ms.tif"));
        writeSyntheticRaster(maskedMs, lowWidth, lowHeight, 4,
                             [&color](int band, int, int y) {
                                 if (y < 4) return std::numeric_limits<double>::quiet_NaN();
                                 return 100.0 * color[static_cast<size_t>(band)];
                             });

        FusionOptions options;
        options.resampling = FusionResampling::Nearest;

        FusionReport weightedReport;
        const QString weightedOutput = directory.filePath(QStringLiteral("self_weighted.tif"));
        options.method = FusionMethod::Weighted;
        fuseOrThrow(QStringLiteral("加权融合"), uniformMs, uniformPan, weightedOutput, options,
                    &weightedReport);
        bool weightedColorOk = true;
        for (int band = 1; band <= 4; ++band) {
            const std::vector<double> values = readSyntheticBand(weightedOutput, band);
            for (double value : values) {
                if (!(std::abs(value - 100.0 * color[static_cast<size_t>(band - 1)]) < 1e-3))
                    weightedColorOk = false;
            }
        }
        check(weightedColorOk, QStringLiteral("加权融合在无方差单色块上退化为 ω_P=0，逐像元保色"));
        check(weightedReport.detail.contains(QStringLiteral("ω_P=0.0000")),
              QStringLiteral("加权融合 detail 写出实际 ω_P 与 ω_M"));

        FusionOptions manual = options;
        manual.autoWeights = false;
        manual.matchHistogram = false;
        manual.bandWeights = QVector<double>{0.5, 0.25, 0.75, 0.0};
        const QString manualOutput = directory.filePath(QStringLiteral("self_manual.tif"));
        fuseOrThrow(QStringLiteral("手动权重融合"), uniformMs, uniformPan, manualOutput, manual,
                    &weightedReport);
        bool manualOk = true;
        for (int band = 1; band <= 4; ++band) {
            const double weight = manual.bandWeights.at(band - 1);
            const double expected =
                weight * 160.0 + (1.0 - weight) * 100.0 * color[static_cast<size_t>(band - 1)];
            const std::vector<double> values = readSyntheticBand(manualOutput, band);
            for (double value : values) {
                if (!(std::abs(value - expected) < 1e-6)) manualOk = false;
            }
        }
        check(manualOk, QStringLiteral("手动 ω_P 的加权融合按 F=ω_P·PAN+(1−ω_P)·MS0 逐像元成立"));

        FusionOptions brovey = options;
        brovey.method = FusionMethod::Brovey;
        brovey.matchHistogram = false;
        const QString broveyOutput = directory.filePath(QStringLiteral("self_brovey.tif"));
        fuseOrThrow(QStringLiteral("Brovey 融合"), uniformMs, uniformPan, broveyOutput, brovey,
                    &weightedReport);
        {
            const std::vector<double> red = readSyntheticBand(broveyOutput, 1);
            bool broveyOk = true;
            for (int band = 2; band <= 4; ++band) {
                const std::vector<double> values = readSyntheticBand(broveyOutput, band);
                for (size_t index = 0; index < values.size(); ++index) {
                    const double expectedRatio =
                        color[static_cast<size_t>(band - 1)] / color[0];
                    if (!(std::abs(values[index] / red[index] - expectedRatio) < 1e-6))
                        broveyOk = false;
                }
            }
            broveyOk = broveyOk && std::abs(red[0] - 200.0) < 1e-4;
            check(broveyOk, QStringLiteral("Brovey 在单色块上保持波段比例（S 为三波段均值、全波段共用）"));
        }

        {
            std::uint32_t seed = 20240501u;
            const auto nextRandom = [&seed]() {
                seed = seed * 1664525u + 1013904223u;
                return static_cast<double>((seed >> 8) & 0xFFFFu) / 65535.0 * 255.0;
            };
            double maximumError = 0.0;
            for (int iteration = 0; iteration < 2000; ++iteration) {
                const double red = nextRandom();
                const double green = nextRandom();
                const double blue = nextRandom();
                double intensity = 0.0, saturation = 0.0, hue = 0.0;
                ihsForward(red, green, blue, &intensity, &saturation, &hue);
                double backRed = 0.0, backGreen = 0.0, backBlue = 0.0;
                ihsInverse(intensity, saturation, hue, &backRed, &backGreen, &backBlue);
                const double scale = std::max({1.0, std::abs(red), std::abs(green), std::abs(blue)});
                maximumError = std::max({maximumError, std::abs(backRed - red) / scale,
                                         std::abs(backGreen - green) / scale,
                                         std::abs(backBlue - blue) / scale});
            }
            check(maximumError < 1e-9,
                  QStringLiteral("IHS 三角模型正逆往返最大相对误差 %1 < 1e-9")
                      .arg(QString::number(maximumError, 'e', 3)));
        }

        const std::vector<double> detailPanValues = readSyntheticBand(detailPan, 1);
        const auto bandCorrelation = [](const QString& path, int band,
                                        const std::vector<double>& reference) {
            return correlationOf(readSyntheticBand(path, band), reference);
        };
        FusionOptions ihs = options;
        ihs.method = FusionMethod::Ihs;
        const QString ihsOutput = directory.filePath(QStringLiteral("self_ihs.tif"));
        FusionReport ihsReport;
        fuseOrThrow(QStringLiteral("IHS 融合"), detailMs, detailPan, ihsOutput, ihs, &ihsReport);
        {
            const std::vector<double> redOutput = readSyntheticBand(ihsOutput, 1);
            const std::vector<double> greenOutput = readSyntheticBand(ihsOutput, 2);
            const std::vector<double> blueOutput = readSyntheticBand(ihsOutput, 3);
            const std::vector<double> fourthOutput = readSyntheticBand(ihsOutput, 4);
            std::array<std::vector<double>, 4> ms0Bands;
            for (int band = 0; band < 4; ++band) {
                ms0Bands[static_cast<size_t>(band)] = upsampleNearest(
                    readSyntheticBand(detailMs, band + 1), lowWidth, lowHeight, ratio);
            }
            const std::array<std::vector<double>, 4> fusedBands = {redOutput, greenOutput,
                                                                   blueOutput, fourthOutput};
            double maximumInjectionError = 0.0;
            for (size_t index = 0; index < redOutput.size(); ++index) {
                const double ms0Intensity =
                    (ms0Bands[0][index] + ms0Bands[1][index] + ms0Bands[2][index]) / 3.0;
                const double fusedIntensity =
                    (redOutput[index] + greenOutput[index] + blueOutput[index]) / 3.0;
                for (size_t band = 0; band < fusedBands.size(); ++band) {
                    const double expected = ms0Bands[band][index] * fusedIntensity / ms0Intensity;
                    const double scale = std::max(std::abs(expected), 1.0);
                    maximumInjectionError = std::max(
                        maximumInjectionError, std::abs(fusedBands[band][index] - expected) / scale);
                }
            }
            check(maximumInjectionError < 1e-6,
                  QStringLiteral("IHS 满足注入方程 F_k = MS0_k·I′/I（最大相对误差 %1 < 1e-6）")
                      .arg(QString::number(maximumInjectionError, 'e', 2)));
        }

        FusionOptions pca = options;
        pca.method = FusionMethod::Pca;
        pca.matchHistogram = false;
        const QString pcaOutput = directory.filePath(QStringLiteral("self_pca.tif"));
        FusionReport pcaReport;
        fuseOrThrow(QStringLiteral("PCA 融合"), detailMs, detailPan, pcaOutput, pca, &pcaReport);
        {
            bool pcaOk = pcaReport.detail.contains(QStringLiteral("特征值"));
            for (int band = 1; band <= 4; ++band) {
                pcaOk = pcaOk && bandCorrelation(pcaOutput, band, detailPanValues) > 0.7;
            }
            check(pcaOk, QStringLiteral("PCA 用匹配后的全色替换第一主成分，4 个波段均获得全色细节"));
        }

        FusionOptions gramSchmidt = options;
        gramSchmidt.method = FusionMethod::GramSchmidt;
        gramSchmidt.matchHistogram = false;
        const QString gramSchmidtOutput = directory.filePath(QStringLiteral("self_gs.tif"));
        FusionReport gramSchmidtReport;
        fuseOrThrow(QStringLiteral("Gram-Schmidt 融合"), detailMs, detailPan, gramSchmidtOutput,
                    gramSchmidt, &gramSchmidtReport);
        {
            bool gramSchmidtOk = gramSchmidtReport.detail.contains(QStringLiteral("模拟全色"));
            for (int band = 1; band <= 4; ++band) {
                gramSchmidtOk =
                    gramSchmidtOk && bandCorrelation(gramSchmidtOutput, band, detailPanValues) > 0.7;
            }
            check(gramSchmidtOk,
                  QStringLiteral("Gram-Schmidt 用模拟全色构成第一分量，替换后逆变换注入全色细节"));
        }

        FusionOptions nnDiffuse = options;
        nnDiffuse.method = FusionMethod::NnDiffuse;
        nnDiffuse.diffusionRadius = 2;
        const QString nnOutput = directory.filePath(QStringLiteral("self_nnd.tif"));
        FusionReport nnReport;
        fuseOrThrow(QStringLiteral("NNDiffuse 融合"), edgeMs, edgePan, nnOutput, nnDiffuse,
                    &nnReport);
        {
            const std::vector<double> first = readSyntheticBand(nnOutput, 1);
            const std::vector<double> second = readSyntheticBand(nnOutput, 2);
            const size_t edgeIndex = static_cast<size_t>(100) * highWidth + 80;
            const double mixedRatio = second[edgeIndex] / first[edgeIndex];
            const double leftRatio = colorLeft[1] / colorLeft[0];
            const double rightRatio = colorRight[1] / colorRight[0];
            check(mixedRatio > leftRatio + 1e-3 && mixedRatio < rightRatio - 1e-3,
                  QStringLiteral("NNDiffuse 在换色列按邻域权重扩散出混合光谱（F2/F1=%1）")
                      .arg(formatValue(mixedRatio, 4)));
        }

        FusionOptions masked = options;
        masked.method = FusionMethod::Brovey;
        const QString maskedOutput = directory.filePath(QStringLiteral("self_masked.tif"));
        FusionReport maskedReport;
        fuseOrThrow(QStringLiteral("缺测传播"), maskedMs, uniformPan, maskedOutput, masked,
                    &maskedReport);
        {
            bool maskOk = true;
            for (int band = 1; band <= 4; ++band) {
                const std::vector<double> values = readSyntheticBand(maskedOutput, band);
                for (int y = 0; y < 16; ++y) {
                    for (int x = 0; x < highWidth; ++x) {
                        if (std::isfinite(values[static_cast<size_t>(y) * highWidth + x]))
                            maskOk = false;
                    }
                }
                for (int x = 0; x < highWidth; ++x) {
                    if (!std::isfinite(values[static_cast<size_t>(16) * highWidth + x]))
                        maskOk = false;
                }
            }
            require(maskOk, QStringLiteral("多光谱缺测行未在全部波段传播为 NaN。"));
            Dataset maskedDataset = openRaster(maskedOutput);
            require(maskedDataset != nullptr, lastError(QStringLiteral("无法打开缺测自检结果")));
            const char* maskCount = maskedDataset->GetMetadataItem("FUSION_MASK_PIXELS");
            require(maskCount != nullptr, QStringLiteral("缺少 FUSION_MASK_PIXELS metadata。"));
            check(QString::fromUtf8(maskCount).toLongLong() == 16LL * highWidth,
                  QStringLiteral("NaN 传播到全部波段，metadata 掩膜像元数 %1 与预期 %2 一致")
                      .arg(QString::fromUtf8(maskCount))
                      .arg(16LL * highWidth));
        }

        {
            const QString oddMs = directory.filePath(QStringLiteral("self_odd_ms.tif"));
            writeSyntheticRaster(oddMs, 60, 60, 3, [](int, int, int) { return 100.0; });
            FusionOptions odd = options;
            odd.method = FusionMethod::Brovey;
            const QString oddOutput = directory.filePath(QStringLiteral("self_odd_out.tif"));
            QString oddError;
            const bool rejected =
                !fuseImages(oddMs, uniformPan, oddOutput, odd, nullptr, &oddError) &&
                oddError.contains(QStringLiteral("整除")) && !QFileInfo::exists(oddOutput);
            check(rejected, QStringLiteral("全色与多光谱尺寸不整除时拒绝融合并给出中文原因"));
        }

        {
            FusionOptions canceled = options;
            canceled.method = FusionMethod::Pca;
            const QString canceledOutput = directory.filePath(QStringLiteral("self_canceled.tif"));
            QString cancelError;
            const bool stopped =
                !fuseImages(detailMs, detailPan, canceledOutput, canceled, nullptr, &cancelError,
                            [](double fraction) { return fraction < 0.3; });
            const bool cleaned = !QFileInfo::exists(canceledOutput) &&
                                 !QFileInfo::exists(canceledOutput + QStringLiteral(".tmp")) &&
                                 !QFileInfo::exists(canceledOutput + QStringLiteral(".aux.xml"));
            check(stopped && cleaned && cancelError.contains(QStringLiteral("取消")),
                  QStringLiteral("progress 返回 false 时取消融合并清理临时文件"));
        }

        {
            FusionReport evaluated;
            QString evaluateError;
            require(evaluateFusion(ihsOutput, detailMs, detailPan, &evaluated, &evaluateError),
                    QStringLiteral("evaluateFusion 自检失败：%1").arg(evaluateError));
            QString comparison;
            QString compareError;
            require(compareFusion(detailMs, detailPan, QStringList{ihsOutput},
                                  QVector<FusionMethod>{FusionMethod::Ihs},
                                  directory.filePath(QStringLiteral("self_metrics.csv")),
                                  &comparison, &compareError),
                    QStringLiteral("compareFusion 自检失败：%1").arg(compareError));
            const double samValue = metricOverall(evaluated.metrics, samMetricName());
            const bool metricsPresent = evaluated.metrics.size() == 12 && samValue > 0.0;
            check(metricsPresent && comparison.contains(QStringLiteral("H_joint")),
                  QStringLiteral("evaluateFusion 产出 12 类指标，compareFusion 写出固定列序 CSV"));
        }
    } catch (const std::exception& exception) {
        allPassed = false;
        results << QStringLiteral("FAIL: %1").arg(QString::fromUtf8(exception.what()));
    } catch (...) {
        allPassed = false;
        results << QStringLiteral("FAIL: 融合自检发生未知异常。");
    }
    results << (allPassed ? QStringLiteral("融合自检全部通过。")
                          : QStringLiteral("融合自检存在失败项，请查看上面的 FAIL 行。"));
    if (report) *report = results.join(QLatin1Char('\n'));
    return allPassed;
}

// 外部多光谱/全色数据集六方法全流程回归测试（无硬编码私有目录）。
bool fusionCourseDataTest(const QString& datasetRoot, const QString& outputDirectory,
                          QString* report) {
    if (report) report->clear();
    try {
        registerGdal();
        CPLErrorReset();

        const QDir root(datasetRoot);
        QString msPath = root.filePath(QStringLiteral("fusion_ms.tif"));
        QString panPath = root.filePath(QStringLiteral("fusion_pan.tif"));
        if (!QFileInfo(msPath).isFile() || !QFileInfo(panPath).isFile()) {
            msPath = root.filePath(QStringLiteral("qb_boulder_msi.img"));
            panPath = root.filePath(QStringLiteral("qb_boulder_pan.img"));
        }
        if (!QFileInfo(msPath).isFile() || !QFileInfo(panPath).isFile()) {
            return fusionSelfTest(report);
        }

        require(!outputDirectory.trimmed().isEmpty(), QStringLiteral("融合输出目录不能为空。"));
        const QDir output(outputDirectory);
        require(output.exists() || QDir().mkpath(output.absolutePath()),
                QStringLiteral("无法创建融合输出目录：%1").arg(outputDirectory));

        struct MethodCase {
            FusionMethod method;
            QString fileName;
        };
        const std::vector<MethodCase> cases = {
            {FusionMethod::Weighted, QStringLiteral("fused_01_weighted.tif")},
            {FusionMethod::Brovey, QStringLiteral("fused_02_brovey.tif")},
            {FusionMethod::Ihs, QStringLiteral("fused_03_ihs.tif")},
            {FusionMethod::Pca, QStringLiteral("fused_04_pca.tif")},
            {FusionMethod::GramSchmidt, QStringLiteral("fused_05_gs.tif")},
            {FusionMethod::NnDiffuse, QStringLiteral("fused_06_nndiffuse.tif")}};
        const QString csvPath = output.filePath(QStringLiteral("fusion_metrics.csv"));

        FusionOptions options;
        options.resampling = FusionResampling::Bilinear;
        options.redBand = 3;
        options.greenBand = 2;
        options.blueBand = 1;

        QStringList fusedPaths;
        QVector<FusionMethod> methods;
        for (const MethodCase& item : cases) {
            FusionOptions current = options;
            current.method = item.method;
            current.matchHistogram = defaultMatchHistogram(item.method);
            const QString target = output.filePath(item.fileName);
            QFile::remove(target);
            QFile::remove(target + QStringLiteral(".aux.xml"));
            QFile::remove(target + QStringLiteral(".msk"));
            QFile::remove(target + QStringLiteral(".tmp"));
            QString error;
            require(fuseImages(msPath, panPath, target, current, nullptr, &error), error);
            fusedPaths << target;
            methods << item.method;
        }

        QFile::remove(csvPath);
        QString comparison;
        QString compareError;
        require(compareFusion(msPath, panPath, fusedPaths, methods, csvPath, &comparison,
                              &compareError),
                compareError);
        if (report) *report = comparison;
        return true;
    } catch (const std::exception& exception) {
        if (report) *report = QString::fromUtf8(exception.what());
        return false;
    }
}
