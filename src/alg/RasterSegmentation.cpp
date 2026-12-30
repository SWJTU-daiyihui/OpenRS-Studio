// =========================================================================
// RasterSegmentation.cpp — 单波段遥感影像全局阈值分割与标记控制分水岭实现
// -------------------------------------------------------------------------
// 模块职责：
//   实现单波段遥感影像的迭代最优阈值分割、最大类间方差法（Otsu）以及标记控制
//   梯度分水岭分割，并以只读源图 + 临时文件原子提交方式写出 GeoTIFF，同时在
//   直方图统计、平滑去噪、梯度幅值与阈值划分中支持 OpenMP 多核并行加速。
//
// 执行流程：
//   1. 参数校验与防覆盖检查，拒绝覆盖输入或已有文件；
//   2. 只读打开源影像并分块读出目标波段，合并 NoData / 掩膜 / NaN；
//   3. 按所选方法分支计算：
//      - 阈值法：构建直方图 → 求最优阈值（迭代法或 Otsu）→ 以 value > T 切分前景 255 / 背景 0；
//      - 分水岭：3×3 均值平滑 → 中心差分梯度幅值 → 提取低梯度 8 连通标记（负阈值自动 Otsu）
//        → 最小堆优先队列浸没，区域写 1..N、分水岭线写 0；
//   4. 写出 LZW 分块临时 GeoTIFF，复制地理参考与元数据；存在缺测时附加数据集掩膜波段；
//   5. FlushCache 后原子重命名为最终输出路径，并整理结构化中文报告 SegmentationReport。
// =========================================================================

#include "RasterSegmentation.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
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
#include <queue>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、常量与内部数据结构
// =========================================================================

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

constexpr qint64 kMaxSegmentationPixels = 400LL * 1000 * 1000;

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

struct Raster {
    int width = 0;
    int height = 0;
    std::vector<double> values;
    std::vector<GByte> valid;
};

struct Histogram {
    double minimum = 0;
    double maximum = 0;
    double binWidth = 1;
    std::vector<double> counts;
    std::vector<double> centers;
    qint64 validCount = 0;

    double valueOf(int index) const {
        return centers[static_cast<std::size_t>(index)];
    }
};

struct ThresholdResult {
    double threshold = 0;
    int iterations = 0;
    bool degenerate = false;
};

struct SegmentationOutput {
    std::vector<GByte> binaryMask;
    std::vector<GUInt16> watershedLabels;
    std::vector<GByte> validMask;
    qint64 foreground = 0;
    qint64 background = 0;
    qint64 invalid = 0;
    qint64 boundary = 0;
    double sumFore = 0.0;
    double sumBack = 0.0;
    double threshold = 0.0;
    double gradientThreshold = 0.0;
    int regionCount = 0;
    int iterations = 0;
    bool degenerate = false;
    Histogram histogram;
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护）
// =========================================================================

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
    GDALDataset* raw = static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr,
        nullptr,
        nullptr));
    return Dataset(raw, GDALClose);
}

void checkProgress(const std::function<bool(double)>& callback, double fraction) {
    require(!callback || callback(std::clamp(fraction, 0.0, 1.0)),
            QStringLiteral("处理已取消，未保留半成品。"));
}

void validateSegmentationOptions(const QString& input, const QString& output,
                                 const SegmentationOptions& options,
                                 const QFileInfo& sourceInfo, const QFileInfo& outputInfo) {
    require(!input.isEmpty() && !output.isEmpty(),
            QStringLiteral("请选择输入影像和输出文件。"));
    require(options.method == SegmentationMethod::IterativeThreshold ||
                options.method == SegmentationMethod::Otsu ||
                options.method == SegmentationMethod::Watershed,
            QStringLiteral("分割方法无效。"));
    require(std::isfinite(options.tolerance) && options.tolerance > 0,
            QStringLiteral("收敛容差必须为大于 0 的有限数值。"));
    require(options.maxIterations >= 1 && options.maxIterations <= 10000,
            QStringLiteral("最大迭代次数须在 1～10000 之间。"));
    require(options.histogramBins >= 2 && options.histogramBins <= 65536,
            QStringLiteral("直方图级数须在 2～65536 之间。"));
    require(std::isfinite(options.markerThreshold),
            QStringLiteral("分水岭标记阈值必须为有限数值。"));
    require(options.smoothingIterations >= 0 && options.smoothingIterations <= 10,
            QStringLiteral("平滑次数须在 0～10 之间。"));
    require(sourceInfo.absoluteFilePath().compare(
                outputInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
            QStringLiteral("输出不能覆盖输入影像。"));
    require(!outputInfo.exists() &&
                !QFileInfo::exists(output + ".aux.xml") &&
                !QFileInfo::exists(output + ".msk"),
            QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
    require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
}

Raster readRaster(GDALRasterBand* band, const std::function<bool(double)>& progress,
                  double from, double to) {
    Raster raster;
    raster.width = band->GetXSize();
    raster.height = band->GetYSize();
    require(raster.width > 0 && raster.height > 0, QStringLiteral("波段没有有效尺寸。"));
    require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
            QStringLiteral("暂不支持复数波段。"));
    const qint64 total = static_cast<qint64>(raster.width) * raster.height;
    require(total <= kMaxSegmentationPixels,
            QStringLiteral("影像过大，阈值分割最多支持 4 亿像元。"));

    raster.values.assign(static_cast<std::size_t>(total), 0.0);
    raster.valid.assign(static_cast<std::size_t>(total), 0);

    int hasNoDataFlag = FALSE;
    const double noData = band->GetNoDataValue(&hasNoDataFlag);
    const bool hasNoData = hasNoDataFlag != FALSE;
    GDALRasterBand* maskBand =
        (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();

    const int chunkRows = progress ? 64 : std::min(raster.height, 256);
    std::vector<double> chunkValues(static_cast<std::size_t>(raster.width) * chunkRows);
    std::vector<GByte> chunkMask(static_cast<std::size_t>(raster.width) * chunkRows, 255);

    for (int y0 = 0; y0 < raster.height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, raster.height - y0);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * raster.width;
        const CPLErr readStatus = band->RasterIO(
            GF_Read, 0, y0, raster.width, rows, chunkValues.data(),
            raster.width, rows, GDT_Float64, 0, 0);
        require(readStatus == CE_None, lastError(QStringLiteral("读取像元失败")));

        if (maskBand != nullptr) {
            std::fill_n(chunkMask.data(), static_cast<std::size_t>(count), GByte{255});
            const CPLErr maskStatus = maskBand->RasterIO(
                GF_Read, 0, y0, raster.width, rows, chunkMask.data(),
                raster.width, rows, GDT_Byte, 0, 0);
            require(maskStatus == CE_None, lastError(QStringLiteral("读取有效掩膜失败")));
        }

        const std::size_t baseOffset = static_cast<std::size_t>(y0) * raster.width;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double value = chunkValues[idx];
            const bool usable = std::isfinite(value) &&
                                (!hasNoData || value != noData) &&
                                (maskBand == nullptr || chunkMask[idx] != 0);
            if (usable) {
                raster.values[baseOffset + idx] = value;
                raster.valid[baseOffset + idx] = 255;
            }
        }
        checkProgress(progress, from + (to - from) * double(y0 + rows) / raster.height);
    }
    return raster;
}

void writeSegmentationGeoTiff(GDALDataset* source, const QFileInfo& sourceInfo,
                              const QFileInfo& outputInfo, const Raster& raster,
                              const SegmentationOptions& options, bool isWatershed,
                              SegmentationOutput& result, OutputGuard& temporary,
                              const std::function<bool(double)>& progress) {
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));

    temporary.path = outputInfo.absoluteFilePath() + ".segment-" +
                     QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif";
    char** creationOptions = nullptr;
    creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
    creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
    creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
    const GDALDataType outputType = isWatershed ? GDT_UInt16 : GDT_Byte;
    Dataset target(driver->Create(temporary.path.toUtf8().constData(),
                                  raster.width, raster.height, 1,
                                  outputType, creationOptions),
                   GDALClose);
    CSLDestroy(creationOptions);
    require(target != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

    double geoTransform[6]{};
    const bool hasAffine = source->GetGeoTransform(geoTransform) == CE_None;
    if (hasAffine) {
        require(target->SetGeoTransform(geoTransform) == CE_None,
                QStringLiteral("写入仿射参数失败。"));
    }
    if (source->GetSpatialRef() != nullptr) {
        require(target->SetSpatialRef(source->GetSpatialRef()) == CE_None,
                QStringLiteral("写入投影失败。"));
    }
    if (!hasAffine && source->GetGCPCount() > 0) {
        const CPLErr gcpStatus = target->SetGCPs(
            source->GetGCPCount(), source->GetGCPs(), source->GetGCPSpatialRef());
        require(gcpStatus == CE_None, QStringLiteral("写入地面控制点地理参考失败。"));
    }
    if (const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT")) {
        target->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }

    target->SetMetadataItem("SOURCE_DATASET",
                            sourceInfo.absoluteFilePath().toUtf8().constData());
    const char* methodTag = "ITERATIVE_THRESHOLD";
    if (isWatershed) {
        methodTag = "WATERSHED";
    } else if (options.method == SegmentationMethod::Otsu) {
        methodTag = "OTSU";
    }
    target->SetMetadataItem("SEGMENTATION_METHOD", methodTag);
    target->SetMetadataItem("SEGMENTATION_THRESHOLD",
                            QByteArray::number(result.threshold, 'g', 17).constData());
    target->SetMetadataItem("SEGMENTATION_BAND",
                            QByteArray::number(options.band).constData());
    if (isWatershed) {
        target->SetMetadataItem("WATERSHED_REGIONS",
                                QByteArray::number(result.regionCount).constData());
        target->SetMetadataItem("WATERSHED_GRADIENT_THRESHOLD",
                                QByteArray::number(result.gradientThreshold, 'g', 17).constData());
        target->SetMetadataItem("WATERSHED_SMOOTHING",
                                QByteArray::number(options.smoothingIterations).constData());
        target->SetMetadataItem("CLASS_MEANING",
                                "1..N=region id; 0=watershed line or invalid");
    } else {
        target->SetMetadataItem("CLASS_MEANING",
                                "255=foreground above threshold; 0=background or invalid");
    }

    GDALRasterBand* outBand = target->GetRasterBand(1);
    require(outBand != nullptr, QStringLiteral("输出波段创建失败。"));
    outBand->SetDescription("SEGMENTATION_MASK");
    if (isWatershed) {
        const CPLErr writeStatus = outBand->RasterIO(
            GF_Write, 0, 0, raster.width, raster.height, result.watershedLabels.data(),
            raster.width, raster.height, GDT_UInt16, 0, 0);
        require(writeStatus == CE_None, lastError(QStringLiteral("写入分割结果失败")));
    } else {
        const CPLErr writeStatus = outBand->RasterIO(
            GF_Write, 0, 0, raster.width, raster.height, result.binaryMask.data(),
            raster.width, raster.height, GDT_Byte, 0, 0);
        require(writeStatus == CE_None, lastError(QStringLiteral("写入分割结果失败")));
    }

    if (result.invalid > 0) {
        require(target->CreateMaskBand(GMF_PER_DATASET) == CE_None,
                QStringLiteral("创建数据集掩膜失败。"));
        GDALRasterBand* maskBand = outBand->GetMaskBand();
        const bool maskWritten = maskBand != nullptr &&
            maskBand->RasterIO(GF_Write, 0, 0, raster.width, raster.height,
                               result.validMask.data(), raster.width, raster.height,
                               GDT_Byte, 0, 0) == CE_None;
        require(maskWritten, lastError(QStringLiteral("写入数据集掩膜失败")));
    }

    checkProgress(progress, 0.95);
    require(target->FlushCache() == CE_None, lastError(QStringLiteral("保存输出失败")));
    target.reset();
    require(QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
            QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
    temporary.path.clear();
}

SegmentationReport buildSegmentationReport(const Raster& raster,
                                           const SegmentationOptions& options,
                                           bool isWatershed, qint64 total,
                                           const SegmentationOutput& result) {
    SegmentationReport data;
    data.threshold = result.threshold;
    data.foregroundPixels = result.foreground;
    data.backgroundPixels = result.background;
    data.invalidPixels = result.invalid;
    data.foregroundMean =
        result.foreground > 0 ? result.sumFore / static_cast<double>(result.foreground) : 0.0;
    data.backgroundMean =
        result.background > 0 ? result.sumBack / static_cast<double>(result.background) : 0.0;
    const qint64 classifiedPixels = result.foreground + result.background;
    data.foregroundRatio = classifiedPixels > 0
                               ? static_cast<double>(result.foreground) /
                                     static_cast<double>(classifiedPixels)
                               : 0.0;
    data.iterations = result.iterations;
    data.regionCount = result.regionCount;
    data.boundaryPixels = result.boundary;
    data.gradientThreshold = result.gradientThreshold;
    data.histogramMinimum = result.histogram.minimum;
    data.histogramMaximum = result.histogram.maximum;

    data.lines << QStringLiteral("方法：%1；输入波段 %2；影像 %3×%4。")
                      .arg(segmentationMethodName(options.method))
                      .arg(options.band)
                      .arg(raster.width)
                      .arg(raster.height);
    if (isWatershed) {
        data.lines << QStringLiteral("分水岭：平滑 %1 次，内部标记阈值 %2，得到 %3 个区域标记（输出 UInt16，编号 1..%4）。")
                          .arg(options.smoothingIterations)
                          .arg(result.gradientThreshold, 0, 'g', 8)
                          .arg(result.regionCount)
                          .arg(result.regionCount);
        data.lines << QStringLiteral("分区像元 %1，分水岭线或未淹没像元 %2，缺测 %3。")
                          .arg(result.foreground)
                          .arg(result.boundary)
                          .arg(result.invalid);
        const double boundaryPercent =
            total > 0 ? 100.0 * static_cast<double>(result.boundary + result.invalid) / total : 0.0;
        data.lines << QStringLiteral("结果图 0 表示区域边界与缺测像元，1..N 为区域编号；边界密度 %1%。")
                          .arg(boundaryPercent, 0, 'f', 2);
        if (result.degenerate) {
            data.lines << QStringLiteral("影像梯度过于平坦，只得到一个区域，请提高标记阈值或增大平滑次数。");
        }
    } else {
        data.lines << QStringLiteral("灰度范围 %1～%2，直方图 %3 级，有效像元 %4 个。")
                          .arg(result.histogram.minimum, 0, 'g', 8)
                          .arg(result.histogram.maximum, 0, 'g', 8)
                          .arg(options.histogramBins)
                          .arg(result.histogram.validCount);
        data.lines << QStringLiteral("阈值 T=%1；背景均值 %2，前景均值 %3。")
                          .arg(result.threshold, 0, 'g', 8)
                          .arg(data.backgroundMean, 0, 'g', 8)
                          .arg(data.foregroundMean, 0, 'g', 8);
        const QString degenerateNote =
            result.degenerate ? QStringLiteral("影像灰度单一，阈值退化为该灰度值。") : QString();
        data.lines << QStringLiteral("%1 迭代 %2 次收敛（容差 %3）。%4")
                          .arg(segmentationMethodName(options.method))
                          .arg(result.iterations)
                          .arg(options.tolerance, 0, 'g', 4)
                          .arg(degenerateNote);
        data.lines << QStringLiteral("前景 %1 像元（%2%），背景 %3 像元，缺测 %4 像元。")
                          .arg(result.foreground)
                          .arg(data.foregroundRatio * 100.0, 0, 'f', 2)
                          .arg(result.background)
                          .arg(result.invalid);
    }
    return data;
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

Histogram buildHistogram(const Raster& raster, int bins) {
    Histogram histogram;
    histogram.counts.assign(static_cast<std::size_t>(bins), 0.0);

    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(raster.values.size());
    double minVal = std::numeric_limits<double>::infinity();
    double maxVal = -std::numeric_limits<double>::infinity();

#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        double localMin = std::numeric_limits<double>::infinity();
        double localMax = -std::numeric_limits<double>::infinity();
        qint64 localValid = 0;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!raster.valid[idx]) {
                continue;
            }
            localMin = std::min(localMin, raster.values[idx]);
            localMax = std::max(localMax, raster.values[idx]);
            ++localValid;
        }
#pragma omp critical
        {
            if (localValid > 0) {
                minVal = std::min(minVal, localMin);
                maxVal = std::max(maxVal, localMax);
                histogram.validCount += localValid;
            }
        }
    }
#else
    for (std::size_t i = 0; i < raster.values.size(); ++i) {
        if (!raster.valid[i]) {
            continue;
        }
        minVal = std::min(minVal, raster.values[i]);
        maxVal = std::max(maxVal, raster.values[i]);
        ++histogram.validCount;
    }
#endif

    require(histogram.validCount > 0, QStringLiteral("影像没有有效像元，无法统计直方图。"));

    histogram.minimum = minVal;
    histogram.maximum = maxVal;
    histogram.binWidth = (maxVal > minVal) ? (maxVal - minVal) / bins : 1.0;
    histogram.centers.resize(static_cast<std::size_t>(bins));
    for (int i = 0; i < bins; ++i) {
        histogram.centers[static_cast<std::size_t>(i)] = minVal + (i + 0.5) * histogram.binWidth;
    }

    if (!(maxVal > minVal)) {
        histogram.counts[0] = static_cast<double>(histogram.validCount);
        histogram.centers[0] = minVal;
        return histogram;
    }

    const double scale = (bins - 1) / (maxVal - minVal);
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384 && bins <= 8192)
    {
        std::vector<double> localCounts(static_cast<std::size_t>(bins), 0.0);
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!raster.valid[idx]) {
                continue;
            }
            int index = static_cast<int>(std::lround((raster.values[idx] - minVal) * scale));
            index = std::clamp(index, 0, bins - 1);
            localCounts[static_cast<std::size_t>(index)] += 1.0;
        }
#pragma omp critical
        {
            for (int b = 0; b < bins; ++b) {
                histogram.counts[static_cast<std::size_t>(b)] +=
                    localCounts[static_cast<std::size_t>(b)];
            }
        }
    }
#else
    for (std::size_t i = 0; i < raster.values.size(); ++i) {
        if (!raster.valid[i]) {
            continue;
        }
        int index = static_cast<int>(std::lround((raster.values[i] - minVal) * scale));
        index = std::clamp(index, 0, bins - 1);
        histogram.counts[static_cast<std::size_t>(index)] += 1.0;
    }
#endif
    return histogram;
}

ThresholdResult iterativeThreshold(const Histogram& histogram, double tolerance, int maxIterations) {
    ThresholdResult result;
    const int bins = static_cast<int>(histogram.counts.size());
    if (!(histogram.maximum > histogram.minimum)) {
        result.threshold = histogram.minimum;
        result.degenerate = true;
        return result;
    }

    double totalSum = 0.0;
    for (int i = 0; i < bins; ++i) {
        totalSum += histogram.counts[static_cast<std::size_t>(i)] * histogram.valueOf(i);
    }
    double threshold = totalSum / static_cast<double>(histogram.validCount);

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        double weightFore = 0.0;
        double sumFore = 0.0;
        double weightBack = 0.0;
        double sumBack = 0.0;
        for (int i = 0; i < bins; ++i) {
            const double count = histogram.counts[static_cast<std::size_t>(i)];
            if (count <= 0.0) {
                continue;
            }
            const double value = histogram.valueOf(i);
            if (value <= threshold) {
                weightBack += count;
                sumBack += count * value;
            } else {
                weightFore += count;
                sumFore += count * value;
            }
        }

        if (weightFore <= 0.0 || weightBack <= 0.0) {
            result.iterations = iteration + 1;
            break;
        }

        const double meanFore = sumFore / weightFore;
        const double meanBack = sumBack / weightBack;
        const double nextThreshold = 0.5 * (meanFore + meanBack);
        result.iterations = iteration + 1;
        if (std::abs(nextThreshold - threshold) < tolerance) {
            threshold = nextThreshold;
            break;
        }
        threshold = nextThreshold;
    }

    result.threshold = threshold;
    return result;
}

ThresholdResult otsuThreshold(const Histogram& histogram) {
    ThresholdResult result;
    const int bins = static_cast<int>(histogram.counts.size());
    result.iterations = 1;
    if (!(histogram.maximum > histogram.minimum)) {
        result.threshold = histogram.minimum;
        result.degenerate = true;
        return result;
    }

    double totalWeight = 0.0;
    double totalSum = 0.0;
    for (int i = 0; i < bins; ++i) {
        const double count = histogram.counts[static_cast<std::size_t>(i)];
        totalWeight += count;
        totalSum += count * histogram.valueOf(i);
    }

    double weightBack = 0.0;
    double sumBack = 0.0;
    double bestVariance = -1.0;
    int bestIndex = 0;
    for (int i = 0; i < bins; ++i) {
        const double count = histogram.counts[static_cast<std::size_t>(i)];
        weightBack += count;
        sumBack += count * histogram.valueOf(i);
        const double weightFore = totalWeight - weightBack;
        if (weightBack <= 0.0 || weightFore <= 0.0) {
            continue;
        }
        const double meanBack = sumBack / weightBack;
        const double meanFore = (totalSum - sumBack) / weightFore;
        const double diff = meanBack - meanFore;
        const double variance = weightBack * weightFore * diff * diff;
        if (variance > bestVariance) {
            bestVariance = variance;
            bestIndex = i;
        }
    }

    result.threshold = histogram.minimum + (bestIndex + 1) * histogram.binWidth;
    return result;
}

Raster smoothRaster(const Raster& raster, int iterations,
                    const std::function<bool(double)>& progress, double from, double to) {
    Raster current = raster;
    const int chunkRows = progress ? 64 : std::max(1, current.height - 2);
    for (int pass = 0; pass < iterations; ++pass) {
        Raster next = current;
        for (int y0 = 1; y0 + 1 < current.height; y0 += chunkRows) {
            const int yEnd = std::min(current.height - 1, y0 + chunkRows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(yEnd - y0) * current.width >= 4096)
#endif
            for (int y = y0; y < yEnd; ++y) {
                for (int x = 1; x + 1 < current.width; ++x) {
                    const std::size_t index = static_cast<std::size_t>(y) * current.width + x;
                    if (!current.valid[index]) {
                        continue;
                    }
                    double sum = 0.0;
                    int count = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t neighbour =
                                static_cast<std::size_t>(y + dy) * current.width + (x + dx);
                            if (!current.valid[neighbour]) {
                                continue;
                            }
                            sum += current.values[neighbour];
                            ++count;
                        }
                    }
                    if (count > 0) {
                        next.values[index] = sum / count;
                    }
                }
            }
            const double ratio =
                (pass + double(yEnd) / std::max(1, current.height)) / std::max(iterations, 1);
            checkProgress(progress, from + (to - from) * ratio);
        }
        current = std::move(next);
    }
    return current;
}

std::vector<double> gradientMagnitude(const Raster& raster) {
    std::vector<double> gradient(raster.values.size(), 0.0);
    const auto valueAt = [&](int x, int y) -> double {
        x = std::clamp(x, 0, raster.width - 1);
        y = std::clamp(y, 0, raster.height - 1);
        const std::size_t index = static_cast<std::size_t>(y) * raster.width + x;
        return raster.valid[index] ? raster.values[index] : 0.0;
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(raster.width) * raster.height >= 4096)
#endif
    for (int y = 0; y < raster.height; ++y) {
        for (int x = 0; x < raster.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * raster.width + x;
            if (!raster.valid[index]) {
                continue;
            }
            const double gx = 0.5 * (valueAt(x + 1, y) - valueAt(x - 1, y));
            const double gy = 0.5 * (valueAt(x, y + 1) - valueAt(x, y - 1));
            gradient[index] = std::sqrt(gx * gx + gy * gy);
        }
    }
    return gradient;
}

std::vector<int> markerComponents(const Raster& raster, const std::vector<double>& gradient,
                                  double threshold) {
    const int width = raster.width;
    const int height = raster.height;
    std::vector<int> labels(raster.values.size(), 0);
    std::vector<std::size_t> stack;
    int nextLabel = 0;
    const auto inside = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < width && y < height;
    };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t start = static_cast<std::size_t>(y) * width + x;
            if (!raster.valid[start] || labels[start] != 0 || gradient[start] > threshold) {
                continue;
            }
            ++nextLabel;
            labels[start] = nextLabel;
            stack.push_back(start);
            while (!stack.empty()) {
                const std::size_t pixel = stack.back();
                stack.pop_back();
                const int px = static_cast<int>(pixel % width);
                const int py = static_cast<int>(pixel / width);
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const int nx = px + dx;
                        const int ny = py + dy;
                        if (!inside(nx, ny)) {
                            continue;
                        }
                        const std::size_t neighbour = static_cast<std::size_t>(ny) * width + nx;
                        if (!raster.valid[neighbour] ||
                            labels[neighbour] != 0 ||
                            gradient[neighbour] > threshold) {
                            continue;
                        }
                        labels[neighbour] = nextLabel;
                        stack.push_back(neighbour);
                    }
                }
            }
        }
    }
    return labels;
}

std::vector<int> watershedFlood(const Raster& raster, const std::vector<double>& gradient,
                                std::vector<int> labels, int seedCount) {
    const int width = raster.width;
    using QueueEntry = std::pair<double, std::size_t>;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> queue;

    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] > 0) {
            queue.push({gradient[i], i});
        } else if (raster.valid[i]) {
            labels[i] = -1;
        }
    }
    (void)seedCount;

    while (!queue.empty()) {
        const double level = queue.top().first;
        const std::size_t pixel = queue.top().second;
        queue.pop();
        (void)level;
        const int label = labels[pixel];
        if (label <= 0) {
            continue;
        }
        const int px = static_cast<int>(pixel % width);
        const int py = static_cast<int>(pixel / width);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = px + dx;
                const int ny = py + dy;
                if (nx < 0 || ny < 0 || nx >= width || ny >= raster.height) {
                    continue;
                }
                const std::size_t neighbour = static_cast<std::size_t>(ny) * width + nx;
                if (labels[neighbour] == -1) {
                    labels[neighbour] = label;
                    queue.push({gradient[neighbour], neighbour});
                } else if (labels[neighbour] > 0 && labels[neighbour] != label) {
                    labels[neighbour] = 0;
                }
            }
        }
    }

    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] == -1) {
            labels[i] = 0;
        }
    }
    return labels;
}

void runWatershedSegmentation(const Raster& raster, const SegmentationOptions& options,
                              qint64 total, SegmentationOutput& result,
                              const std::function<bool(double)>& progress) {
    checkProgress(progress, 0.5);
    const Raster smoothed =
        smoothRaster(raster, options.smoothingIterations, progress, 0.5, 0.62);
    const std::vector<double> gradient = gradientMagnitude(smoothed);

    double gradientThreshold = options.markerThreshold;
    if (gradientThreshold < 0.0) {
        Raster gradientRaster;
        gradientRaster.width = smoothed.width;
        gradientRaster.height = smoothed.height;
        gradientRaster.values = gradient;
        gradientRaster.valid = raster.valid;
        const Histogram gradientHistogram = buildHistogram(gradientRaster, options.histogramBins);
        gradientThreshold = otsuThreshold(gradientHistogram).threshold;
    }

    std::vector<int> seeds = markerComponents(raster, gradient, gradientThreshold);
    const int seedCount = *std::max_element(seeds.begin(), seeds.end());
    if (seedCount <= 0) {
        std::size_t bestIndex = seeds.size();
        double bestValue = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < gradient.size(); ++i) {
            if (!raster.valid[i] || gradient[i] >= bestValue) {
                continue;
            }
            bestValue = gradient[i];
            bestIndex = i;
        }
        require(bestIndex < seeds.size(), QStringLiteral("影像没有有效像元，无法分水岭分割。"));
        seeds[bestIndex] = 1;
    }

    checkProgress(progress, 0.72);
    const std::vector<int> labels =
        watershedFlood(raster, gradient, seeds, std::max(seedCount, 1));
    for (qint64 i = 0; i < total; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        if (!raster.valid[index]) {
            ++result.invalid;
            continue;
        }
        result.validMask[index] = 255;
        const int label = labels[index];
        if (label <= 0) {
            ++result.boundary;
            continue;
        }
        result.watershedLabels[index] = static_cast<GUInt16>(label);
        ++result.foreground;
    }

    result.regionCount = std::max(seedCount, 1);
    result.gradientThreshold = gradientThreshold;
    result.threshold = gradientThreshold;
    result.degenerate = result.regionCount <= 1;
}

void runThresholdSegmentation(const Raster& raster, const SegmentationOptions& options,
                              qint64 total, SegmentationOutput& result,
                              const std::function<bool(double)>& progress) {
    result.histogram = buildHistogram(raster, options.histogramBins);
    checkProgress(progress, 0.5);
    const ThresholdResult solved =
        options.method == SegmentationMethod::Otsu
            ? otsuThreshold(result.histogram)
            : iterativeThreshold(result.histogram, options.tolerance, options.maxIterations);
    result.threshold = solved.threshold;
    result.iterations = solved.iterations;
    result.degenerate = solved.degenerate;

    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(total);
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        qint64 localFore = 0;
        qint64 localBack = 0;
        qint64 localInvalid = 0;
        double localSumFore = 0.0;
        double localSumBack = 0.0;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t index = static_cast<std::size_t>(i);
            if (!raster.valid[index]) {
                ++localInvalid;
                continue;
            }
            const double value = raster.values[index];
            if (value > result.threshold) {
                result.binaryMask[index] = 255;
                ++localFore;
                localSumFore += value;
            } else {
                ++localBack;
                localSumBack += value;
            }
            result.validMask[index] = 255;
        }
#pragma omp critical
        {
            result.foreground += localFore;
            result.background += localBack;
            result.invalid += localInvalid;
            result.sumFore += localSumFore;
            result.sumBack += localSumBack;
        }
    }
#else
    for (qint64 i = 0; i < total; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        if (!raster.valid[index]) {
            ++result.invalid;
            continue;
        }
        const double value = raster.values[index];
        if (value > result.threshold) {
            result.binaryMask[index] = 255;
            ++result.foreground;
            result.sumFore += value;
        } else {
            ++result.background;
            result.sumBack += value;
        }
        result.validMask[index] = 255;
    }
#endif
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

QString segmentationMethodName(SegmentationMethod method) {
    switch (method) {
    case SegmentationMethod::Otsu:
        return QStringLiteral("最大类间方差法（Otsu）");
    case SegmentationMethod::IterativeThreshold:
        return QStringLiteral("迭代阈值分割");
    case SegmentationMethod::Watershed:
        return QStringLiteral("分水岭分割（标记控制）");
    }
    return QStringLiteral("未知分割方法");
}

QString SegmentationReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool segmentRaster(const QString& input, const QString& output, const SegmentationOptions& options,
                   SegmentationReport* report, QString* error,
                   std::function<bool(double)> progress) {
    if (error != nullptr) {
        error->clear();
    }
    OutputGuard temporary;
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] { GDALAllRegister(); });
        const QFileInfo sourceInfo(input);
        const QFileInfo outputInfo(output);
        validateSegmentationOptions(input, output, options, sourceInfo, outputInfo);
        checkProgress(progress, 0);

        CPLErrorReset();
        Dataset source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int bandCount = source->GetRasterCount();
        require(bandCount > 0, QStringLiteral("影像没有可用波段。"));
        require(options.band >= 1 && options.band <= bandCount,
                QStringLiteral("选择的波段 %1 超出 1～%2 的范围。")
                    .arg(options.band)
                    .arg(bandCount));

        const Raster raster = readRaster(source->GetRasterBand(options.band), progress, 0.0, 0.45);
        const qint64 total = static_cast<qint64>(raster.width) * raster.height;
        const bool isWatershed = options.method == SegmentationMethod::Watershed;

        SegmentationOutput result;
        result.binaryMask.assign(static_cast<std::size_t>(total), 0);
        if (isWatershed) {
            result.watershedLabels.assign(static_cast<std::size_t>(total), 0);
        }
        result.validMask.assign(static_cast<std::size_t>(total), 0);

        if (isWatershed) {
            runWatershedSegmentation(raster, options, total, result, progress);
        } else {
            runThresholdSegmentation(raster, options, total, result, progress);
        }
        checkProgress(progress, 0.75);

        writeSegmentationGeoTiff(source.get(), sourceInfo, outputInfo, raster,
                                 options, isWatershed, result, temporary, progress);
        checkProgress(progress, 1.0);

        if (report != nullptr) {
            *report = buildSegmentationReport(raster, options, isWatershed, total, result);
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = QString::fromUtf8(exception.what());
        }
        return false;
    }
}

// =========================================================================
// 五、内置合成数据自检
// =========================================================================

bool segmentationSelfTest(QString* report) {
    QStringList results;
    QTemporaryDir temp;
    auto fail = [&](const QString& message) {
        results << QStringLiteral("FAIL: %1").arg(message);
        if (report != nullptr) {
            *report = results.join(QLatin1Char('\n'));
        }
        return false;
    };
    if (!temp.isValid()) {
        return fail(QStringLiteral("无法创建临时目录。"));
    }
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] { GDALAllRegister(); });
        const int width = 64;
        const int height = 64;
        const QString sourcePath = temp.filePath(QStringLiteral("bimodal.tif"));
        GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        {
            Dataset source(driver->Create(sourcePath.toUtf8().constData(), width, height, 1,
                                          GDT_UInt16, nullptr),
                           GDALClose);
            require(source != nullptr, QStringLiteral("无法创建自检影像。"));
            double geoTransform[6]{0.0, 1.0, 0.0, static_cast<double>(height), 0.0, -1.0};
            require(source->SetGeoTransform(geoTransform) == CE_None,
                    QStringLiteral("自检写入仿射失败。"));
            std::vector<GUInt16> pixels(static_cast<std::size_t>(width) * height);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const int base = (x < width / 2) ? 40 : 200;
                    pixels[static_cast<std::size_t>(y) * width + x] =
                        static_cast<GUInt16>(base + ((x + y) % 5) - 2);
                }
            }
            require(source->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, width, height, pixels.data(),
                        width, height, GDT_UInt16, 0, 0) == CE_None,
                    QStringLiteral("自检写入像元失败。"));
            require(source->GetRasterBand(1)->SetNoDataValue(0) == CE_None,
                    QStringLiteral("自检设置 NoData 失败。"));
            std::vector<GUInt16> zeroBlock(16, 0);
            require(source->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, 4, 4, zeroBlock.data(),
                        4, 4, GDT_UInt16, 0, 0) == CE_None,
                    QStringLiteral("自检写入缺测块失败。"));
        }

        const qint64 validTotal = static_cast<qint64>(width) * height - 16;
        const SegmentationMethod thresholdMethods[] = {
            SegmentationMethod::Otsu,
            SegmentationMethod::IterativeThreshold
        };
        for (SegmentationMethod method : thresholdMethods) {
            SegmentationOptions options;
            options.method = method;
            options.band = 1;
            const QString output = temp.filePath(
                QStringLiteral("mask_%1.tif").arg(method == SegmentationMethod::Otsu ? 0 : 1));
            SegmentationReport summary;
            QString error;
            require(segmentRaster(sourcePath, output, options, &summary, &error),
                    QStringLiteral("%1 自检失败：%2")
                        .arg(segmentationMethodName(method), error));
            require(summary.threshold > 42.0 && summary.threshold < 198.0,
                    QStringLiteral("%1 阈值 %2 不在两峰之间的低谷内。")
                        .arg(segmentationMethodName(method))
                        .arg(summary.threshold, 0, 'g', 8));
            require(summary.invalidPixels == 16,
                    QStringLiteral("%1 缺测像元计数应为 16，实际 %2。")
                        .arg(segmentationMethodName(method))
                        .arg(summary.invalidPixels));
            require(summary.foregroundPixels + summary.backgroundPixels == validTotal,
                    QStringLiteral("%1 有效像元总数应为 %2。")
                        .arg(segmentationMethodName(method))
                        .arg(validTotal));
            const qint64 expectedFore = static_cast<qint64>(width / 2) * height;
            require(summary.foregroundPixels == expectedFore,
                    QStringLiteral("%1 前景应为 %2 像元，实际 %3。")
                        .arg(segmentationMethodName(method))
                        .arg(expectedFore)
                        .arg(summary.foregroundPixels));
            results << QStringLiteral("PASS %1: T=%2, foreground=%3/%4, NoData excluded")
                           .arg(segmentationMethodName(method))
                           .arg(summary.threshold, 0, 'f', 3)
                           .arg(summary.foregroundPixels)
                           .arg(validTotal);
        }

        {
            SegmentationOptions watershedOptions;
            watershedOptions.method = SegmentationMethod::Watershed;
            watershedOptions.band = 1;
            watershedOptions.markerThreshold = 1.5;
            watershedOptions.smoothingIterations = 2;
            const QString output = temp.filePath(QStringLiteral("watershed.tif"));
            SegmentationReport summary;
            QString error;
            require(segmentRaster(sourcePath, output, watershedOptions, &summary, &error),
                    QStringLiteral("分水岭自检失败：%1").arg(error));
            require(summary.regionCount >= 2,
                    QStringLiteral("分水岭应至少得到 2 个区域，实际 %1。")
                        .arg(summary.regionCount));
            require(summary.invalidPixels == 16,
                    QStringLiteral("分水岭缺测像元计数应为 16，实际 %1。")
                        .arg(summary.invalidPixels));
            results << QStringLiteral("PASS 分水岭: regions=%1, boundary=%2, gradient T=%3")
                           .arg(summary.regionCount)
                           .arg(summary.boundaryPixels)
                           .arg(summary.gradientThreshold, 0, 'f', 3);
        }

        const QString existing = temp.filePath(QStringLiteral("mask_0.tif"));
        SegmentationOptions options;
        QString error;
        SegmentationReport summary;
        require(!segmentRaster(sourcePath, existing, options, &summary, &error),
                QStringLiteral("已存在的输出未被拒绝。"));
        require(error.contains(QStringLiteral("已存在")),
                QStringLiteral("覆盖保护的提示文字异常。"));
        results << QStringLiteral("PASS overwrite guard: existing output rejected");

        const QString flatPath = temp.filePath(QStringLiteral("flat.tif"));
        {
            Dataset flat(driver->Create(flatPath.toUtf8().constData(), 16, 16, 1,
                                        GDT_UInt16, nullptr),
                         GDALClose);
            require(flat != nullptr, QStringLiteral("无法创建纯色影像。"));
            std::vector<GUInt16> pixels(256, 77);
            require(flat->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, 16, 16, pixels.data(),
                        16, 16, GDT_UInt16, 0, 0) == CE_None,
                    QStringLiteral("纯色影像写入失败。"));
        }
        const QString flatOutput = temp.filePath(QStringLiteral("flat_mask.tif"));
        require(segmentRaster(flatPath, flatOutput, options, &summary, &error),
                QStringLiteral("纯色影像分割失败：%1").arg(error));
        require(summary.foregroundPixels == 0 && summary.threshold == 77.0,
                QStringLiteral("纯色影像应全部为背景且阈值为 77。"));
        results << QStringLiteral("PASS degenerate: constant image -> threshold 77, foreground 0");
        if (report != nullptr) {
            *report = results.join(QLatin1Char('\n'));
        }
        return true;
    } catch (const std::exception& exception) {
        return fail(QString::fromUtf8(exception.what()));
    }
}
