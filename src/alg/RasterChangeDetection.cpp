// =========================================================================
// RasterChangeDetection.cpp — 双时相多波段遥感影像变化检测实现
// -------------------------------------------------------------------------
// 模块职责：
//   支持差值法、比值法与变化向量分析（CVA）三种差异度量，Otsu / 人工 / 均值+k·σ
//   三种阈值策略，以及方形开运算与 8 连通最小图斑过滤两级形态学后处理，最终原子
//   输出三波段 Byte RGB 变化叠加图，并在差异图构建、形态学滤波与渲染中通过
//   OpenMP 实现多核并行加速。
//
// 执行流程：
//   1. 参数合法性、源图互异、防覆盖及两期行列尺寸一致性检查；
//   2. 按共同波段（或指定单波段）分块串行读取前后时相，OpenMP 并行构建联合有效
//      掩膜并计算 Difference / Ratio / CVA 差异图；
//   3. 按 Otsu（256 级直方图）、Manual 或 MeanSigma 求解统一阈值 T；
//   4. 以 difference > T 生成初始二值变化掩膜，再依次执行方形开运算（腐蚀 + 膨胀）
//      与 8 连通最小图斑面积过滤去除离散噪点；
//   5. 将后时相展示波段极值线性拉伸为灰度底图，在有效变化像元处叠加红色 (255, 32, 32)，
//      同步统计变化均值与未变化均值；
//   6. 继承后时相地理参考，写入 LZW 分块临时 GeoTIFF 并原子重命名提交。
// =========================================================================

#include "RasterChangeDetection.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>

#include <algorithm>
#include <array>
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

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

constexpr std::size_t kMaxChangePixels = 200ULL * 1000 * 1000;
constexpr double kRatioDenominatorEpsilon = 1e-6;
constexpr int kOtsuHistogramBins = 256;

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

struct Plane {
    int width = 0;
    int height = 0;
    std::vector<double> value;
    std::vector<GByte> valid;
};

struct DifferenceMap {
    std::vector<double> values;
    std::vector<GByte> valid;
};

struct PatchFilterStats {
    qint64 removedPatches = 0;
    qint64 removedPixels = 0;
};

struct OverlayResult {
    std::vector<GByte> red;
    std::vector<GByte> green;
    std::vector<GByte> blue;
    qint64 changedPixels = 0;
    qint64 noChangeCount = 0;
    double changeSum = 0.0;
    double noChangeSum = 0.0;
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

void validateChangeOptions(const QString& before, const QString& after, const QString& output,
                           const ChangeDetectionOptions& options, const QFileInfo& beforeInfo,
                           const QFileInfo& afterInfo, const QFileInfo& outputInfo) {
    require(!before.isEmpty() && !after.isEmpty() && !output.isEmpty(),
            QStringLiteral("请选择前时相、后时相影像和输出文件。"));
    require(options.manualThreshold >= 0.0 && std::isfinite(options.manualThreshold),
            QStringLiteral("人工阈值不能为负数。"));
    require(options.sigmaFactor > 0.0 && options.sigmaFactor <= 10.0,
            QStringLiteral("标准差倍数 k 须在 (0,10] 之间。"));
    require(options.openRadius >= 0 && options.openRadius <= 10,
            QStringLiteral("开运算半径须在 0～10 之间。"));
    require(options.minimumPatchPixels >= 0 && options.minimumPatchPixels <= 1000000,
            QStringLiteral("最小图斑像元数须在 0～1000000 之间。"));
    require(beforeInfo.absoluteFilePath().compare(
                afterInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
            QStringLiteral("前后时相不能是同一个文件。"));
    require(outputInfo.absoluteFilePath().compare(
                beforeInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0 &&
                outputInfo.absoluteFilePath().compare(
                    afterInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
            QStringLiteral("输出不能覆盖输入影像。"));
    require(!outputInfo.exists() &&
                !QFileInfo::exists(output + ".aux.xml") &&
                !QFileInfo::exists(output + ".msk"),
            QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
    require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
}

// 分块串行读取单个 GDAL 波段并利用 OpenMP 并行合并非有限值、NoData 与 GDAL 掩膜。
Plane readPlane(GDALRasterBand* band, const std::function<bool(double)>& progress,
                double from, double to) {
    Plane plane;
    plane.width = band->GetXSize();
    plane.height = band->GetYSize();
    require(plane.width > 0 && plane.height > 0, QStringLiteral("波段没有有效尺寸。"));
    require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
            QStringLiteral("暂不支持复数波段。"));

    const std::size_t total = static_cast<std::size_t>(plane.width) * plane.height;
    plane.value.assign(total, 0.0);
    plane.valid.assign(total, 0);

    int hasNoDataFlag = FALSE;
    const double noData = band->GetNoDataValue(&hasNoDataFlag);
    const bool hasNoData = hasNoDataFlag != FALSE;
    GDALRasterBand* maskBand =
        (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();

    const int chunkRows = progress ? 64 : std::min(plane.height, 256);
    std::vector<double> chunkValues(static_cast<std::size_t>(plane.width) * chunkRows);
    std::vector<GByte> chunkMask(static_cast<std::size_t>(plane.width) * chunkRows, 255);

    for (int y0 = 0; y0 < plane.height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, plane.height - y0);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * plane.width;
        const CPLErr readStatus = band->RasterIO(
            GF_Read, 0, y0, plane.width, rows, chunkValues.data(),
            plane.width, rows, GDT_Float64, 0, 0);
        require(readStatus == CE_None, lastError(QStringLiteral("读取像元失败")));

        if (maskBand != nullptr) {
            std::fill_n(chunkMask.data(), static_cast<std::size_t>(count), GByte{255});
            const CPLErr maskStatus = maskBand->RasterIO(
                GF_Read, 0, y0, plane.width, rows, chunkMask.data(),
                plane.width, rows, GDT_Byte, 0, 0);
            require(maskStatus == CE_None, lastError(QStringLiteral("读取有效掩膜失败")));
        }

        const std::size_t baseOffset = static_cast<std::size_t>(y0) * plane.width;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double sample = chunkValues[idx];
            const bool usable = std::isfinite(sample) &&
                                (!hasNoData || sample != noData) &&
                                (maskBand == nullptr || chunkMask[idx] != 0);
            if (usable) {
                plane.value[baseOffset + idx] = sample;
                plane.valid[baseOffset + idx] = 1;
            }
        }
        checkProgress(progress, from + (to - from) * double(y0 + rows) / plane.height);
    }
    return plane;
}

void writeHeaderDataset(GDALDataset* target, GDALDataset* source, const QFileInfo& sourceInfo,
                        const char* processing) {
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
    target->SetMetadataItem("PROCESSING_METHOD", processing);
}

void writeChangeOverlayGeoTiff(GDALDataset* afterDataset, const QFileInfo& beforeInfo,
                               const QFileInfo& afterInfo, const QFileInfo& outputInfo,
                               int width, int height, const ChangeDetectionOptions& options,
                               double threshold, const OverlayResult& overlay,
                               OutputGuard& temporary) {
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));

    temporary.path = outputInfo.absoluteFilePath() + ".change-" +
                     QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif";
    char** creationOptions = nullptr;
    creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
    creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
    creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
    const QByteArray numThreadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
    creationOptions = CSLSetNameValue(creationOptions, "NUM_THREADS", numThreadsStr.constData());
#endif
    Dataset target(driver->Create(temporary.path.toUtf8().constData(),
                                  width, height, 3, GDT_Byte, creationOptions),
                   GDALClose);
    CSLDestroy(creationOptions);
    require(target != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

    writeHeaderDataset(target.get(), afterDataset, afterInfo, "CHANGE_DETECTION");
    target->SetMetadataItem("CHANGE_METHOD",
                            changeMethodName(options.method).toUtf8().constData());
    target->SetMetadataItem("CHANGE_THRESHOLD",
                            QByteArray::number(threshold, 'g', 12).constData());
    target->SetMetadataItem("BEFORE_DATASET",
                            beforeInfo.absoluteFilePath().toUtf8().constData());
    target->SetMetadataItem("CLASS_MEANING",
                            "red(255,32,32)=changed; grey=unchanged, stretched after image");

    const std::vector<GByte>* buffers[3] = {&overlay.red, &overlay.green, &overlay.blue};
    const char* bandNames[3] = {"CHANGE_RED", "CHANGE_GREEN", "CHANGE_BLUE"};
    const GDALColorInterp interpretations[3] = {GCI_RedBand, GCI_GreenBand, GCI_BlueBand};
    for (int b = 0; b < 3; ++b) {
        GDALRasterBand* outBand = target->GetRasterBand(b + 1);
        require(outBand != nullptr, QStringLiteral("输出波段创建失败。"));
        outBand->SetDescription(bandNames[b]);
        outBand->SetColorInterpretation(interpretations[b]);
        const CPLErr writeStatus = outBand->RasterIO(
            GF_Write, 0, 0, width, height, const_cast<GByte*>(buffers[b]->data()),
            width, height, GDT_Byte, 0, 0);
        require(writeStatus == CE_None, lastError(QStringLiteral("写入叠加图失败")));
    }

    require(target->FlushCache() == CE_None, lastError(QStringLiteral("保存输出失败")));
    target.reset();
    require(QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
            QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
    temporary.path.clear();
}

ChangeDetectionReport buildChangeReport(int width, int height, int firstBand, int lastBand,
                                        int bandsUsed, std::size_t total,
                                        const ChangeDetectionOptions& options, double threshold,
                                        qint64 invalidPixels, const PatchFilterStats& filterStats,
                                        const OverlayResult& overlay) {
    ChangeDetectionReport data;
    data.threshold = threshold;
    data.changeMean = overlay.changedPixels > 0 ? overlay.changeSum / overlay.changedPixels : 0.0;
    data.noChangeMean =
        overlay.noChangeCount > 0 ? overlay.noChangeSum / overlay.noChangeCount : 0.0;
    data.changedPixels = overlay.changedPixels;
    data.totalPixels = static_cast<qint64>(total);
    data.invalidPixels = invalidPixels;
    data.removedPatches = filterStats.removedPatches;
    data.removedPixels = filterStats.removedPixels;
    data.commonBands = bandsUsed;
    const qint64 validPixels = static_cast<qint64>(total) - invalidPixels;
    data.changedRatio =
        validPixels > 0 ? static_cast<double>(overlay.changedPixels) / validPixels : 0.0;

    data.lines << QStringLiteral("方法：%1；阈值：%2。")
                      .arg(changeMethodName(options.method),
                           changeThresholdName(options.thresholdMode));
    data.lines << QStringLiteral("影像 %1×%2，参与比较波段 %3～%4（共 %5 个）。")
                      .arg(width)
                      .arg(height)
                      .arg(firstBand)
                      .arg(lastBand)
                      .arg(bandsUsed);
    data.lines << QStringLiteral("差异图阈值 %1；变化区均值 %2，未变化区均值 %3。")
                      .arg(threshold, 0, 'g', 8)
                      .arg(data.changeMean, 0, 'g', 8)
                      .arg(data.noChangeMean, 0, 'g', 8);
    data.lines << QStringLiteral("变化像元 %1，占有效像元 %2%；缺测 %3。")
                      .arg(overlay.changedPixels)
                      .arg(data.changedRatio * 100.0, 0, 'f', 3)
                      .arg(invalidPixels);
    data.lines << QStringLiteral("开运算半径 %1；最小图斑 %2 像元，剔除 %3 个连通域共 %4 像元。")
                      .arg(options.openRadius)
                      .arg(options.minimumPatchPixels)
                      .arg(filterStats.removedPatches)
                      .arg(filterStats.removedPixels);
    return data;
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

// 逐波段串行读取前后时相影像，利用 OpenMP 多核并行构建联合有效掩膜并计算代数差异图。
DifferenceMap computeDifferenceMap(GDALDataset* beforeDataset, GDALDataset* afterDataset,
                                   int firstBand, int lastBand, std::size_t total,
                                   ChangeMethod method,
                                   const std::function<bool(double)>& progress) {
    const int bandsUsed = lastBand - firstBand + 1;
    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(total);
    DifferenceMap map;
    map.values.assign(total, 0.0);
    map.valid.assign(total, 1);

    for (int b = firstBand; b <= lastBand; ++b) {
        const double from = 0.05 + 0.45 * (b - firstBand) / bandsUsed;
        const double to = 0.05 + 0.45 * (b - firstBand + 1) / bandsUsed;
        const double mid = from + (to - from) * 0.5;
        const Plane beforePlane = readPlane(beforeDataset->GetRasterBand(b), progress, from, mid);
        const Plane afterPlane = readPlane(afterDataset->GetRasterBand(b), progress, mid, to);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (totalSigned >= 4096)
#endif
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!map.valid[idx]) {
                continue;
            }
            const double beforeValue = beforePlane.value[idx];
            const double afterValue = afterPlane.value[idx];
            if (!beforePlane.valid[idx] || !afterPlane.valid[idx]) {
                map.valid[idx] = 0;
                continue;
            }
            switch (method) {
            case ChangeMethod::Difference:
                map.values[idx] += std::abs(afterValue - beforeValue);
                break;
            case ChangeMethod::Ratio:
                if (std::abs(beforeValue) < kRatioDenominatorEpsilon) {
                    map.valid[idx] = 0;
                } else {
                    map.values[idx] += std::abs(afterValue / beforeValue - 1.0);
                }
                break;
            case ChangeMethod::Cva: {
                const double delta = afterValue - beforeValue;
                map.values[idx] += delta * delta;
                break;
            }
            }
        }
    }

    checkProgress(progress, 0.55);
    const double invBands = 1.0 / static_cast<double>(bandsUsed);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (totalSigned >= 4096)
#endif
    for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (!map.valid[idx]) {
            continue;
        }
        if (method == ChangeMethod::Cva) {
            map.values[idx] = std::sqrt(map.values[idx]);
        } else {
            map.values[idx] *= invBands;
        }
    }
    return map;
}

double otsuThreshold(const std::vector<double>& values, const std::vector<GByte>& valid, int bins,
                     double* reportMinimum, double* reportMaximum) {
    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(values.size());
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();

#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        double localMin = std::numeric_limits<double>::infinity();
        double localMax = -std::numeric_limits<double>::infinity();
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!valid[idx]) {
                continue;
            }
            localMin = std::min(localMin, values[idx]);
            localMax = std::max(localMax, values[idx]);
        }
#pragma omp critical
        {
            minimum = std::min(minimum, localMin);
            maximum = std::max(maximum, localMax);
        }
    }
#else
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!valid[i]) {
            continue;
        }
        minimum = std::min(minimum, values[i]);
        maximum = std::max(maximum, values[i]);
    }
#endif

    require(std::isfinite(minimum) && std::isfinite(maximum),
            QStringLiteral("差异图没有有效像元。"));
    if (reportMinimum != nullptr) {
        *reportMinimum = minimum;
    }
    if (reportMaximum != nullptr) {
        *reportMaximum = maximum;
    }
    if (!(maximum > minimum)) {
        return minimum;
    }

    std::vector<qint64> histogram(static_cast<std::size_t>(bins), 0);
    const double scale = (bins - 1) / (maximum - minimum);
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        std::vector<qint64> localHist(static_cast<std::size_t>(bins), 0);
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!valid[idx]) {
                continue;
            }
            int level = static_cast<int>(std::lround((values[idx] - minimum) * scale));
            level = std::clamp(level, 0, bins - 1);
            ++localHist[static_cast<std::size_t>(level)];
        }
#pragma omp critical
        {
            for (int b = 0; b < bins; ++b) {
                histogram[static_cast<std::size_t>(b)] += localHist[static_cast<std::size_t>(b)];
            }
        }
    }
#else
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!valid[i]) {
            continue;
        }
        int level = static_cast<int>(std::lround((values[i] - minimum) * scale));
        level = std::clamp(level, 0, bins - 1);
        ++histogram[static_cast<std::size_t>(level)];
    }
#endif

    qint64 total = 0;
    double weightedSum = 0.0;
    for (int i = 0; i < bins; ++i) {
        const qint64 binCount = histogram[static_cast<std::size_t>(i)];
        total += binCount;
        weightedSum += static_cast<double>(i) * binCount;
    }
    require(total > 0, QStringLiteral("差异图直方图为空。"));

    double sumBackground = 0.0;
    double bestVariance = -1.0;
    qint64 background = 0;
    int bestIndex = 0;
    for (int i = 0; i < bins; ++i) {
        const qint64 binCount = histogram[static_cast<std::size_t>(i)];
        background += binCount;
        if (background == 0) {
            continue;
        }
        const qint64 foreground = total - background;
        if (foreground == 0) {
            break;
        }
        sumBackground += static_cast<double>(i) * binCount;
        const double meanBackground = sumBackground / background;
        const double meanForeground = (weightedSum - sumBackground) / foreground;
        const double diff = meanBackground - meanForeground;
        const double variance = static_cast<double>(background) * foreground * diff * diff;
        if (variance > bestVariance) {
            bestVariance = variance;
            bestIndex = i;
        }
    }
    return minimum + (bestIndex + 1) * (maximum - minimum) / bins;
}

double computeChangeThreshold(const DifferenceMap& differenceMap,
                              const ChangeDetectionOptions& options) {
    double differenceMinimum = 0.0;
    double differenceMaximum = 0.0;
    switch (options.thresholdMode) {
    case ChangeThresholdMode::Otsu:
        return otsuThreshold(differenceMap.values, differenceMap.valid, kOtsuHistogramBins,
                             &differenceMinimum, &differenceMaximum);
    case ChangeThresholdMode::Manual:
        return options.manualThreshold;
    case ChangeThresholdMode::MeanSigma: {
        const std::ptrdiff_t totalSigned =
            static_cast<std::ptrdiff_t>(differenceMap.values.size());
        double sum = 0.0;
        double squareSum = 0.0;
        qint64 count = 0;
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
        {
            double localSum = 0.0;
            double localSqSum = 0.0;
            qint64 localCount = 0;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                if (!differenceMap.valid[idx]) {
                    continue;
                }
                const double value = differenceMap.values[idx];
                localSum += value;
                localSqSum += value * value;
                ++localCount;
            }
#pragma omp critical
            {
                sum += localSum;
                squareSum += localSqSum;
                count += localCount;
            }
        }
#else
        for (std::size_t i = 0; i < differenceMap.values.size(); ++i) {
            if (!differenceMap.valid[i]) {
                continue;
            }
            const double value = differenceMap.values[i];
            sum += value;
            squareSum += value * value;
            ++count;
        }
#endif
        require(count > 0, QStringLiteral("差异图没有有效像元。"));
        const double mean = sum / count;
        const double variance = std::max(0.0, squareSum / count - mean * mean);
        return mean + options.sigmaFactor * std::sqrt(variance);
    }
    }
    return 0.0;
}

std::vector<GByte> erode(const std::vector<GByte>& mask, int width, int height, int radius) {
    std::vector<GByte> output(mask.size(), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(width) * height >= 4096)
#endif
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t center = static_cast<std::size_t>(y) * width + x;
            if (!mask[center]) {
                continue;
            }
            bool keep = true;
            for (int dy = -radius; dy <= radius && keep; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= height) {
                    keep = false;
                    break;
                }
                const std::size_t rowBase = static_cast<std::size_t>(ny) * width;
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int nx = x + dx;
                    if (nx < 0 || nx >= width || !mask[rowBase + static_cast<std::size_t>(nx)]) {
                        keep = false;
                        break;
                    }
                }
            }
            if (keep) {
                output[center] = 1;
            }
        }
    }
    return output;
}

std::vector<GByte> dilate(const std::vector<GByte>& mask, int width, int height, int radius) {
    std::vector<GByte> output(mask.size(), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<std::ptrdiff_t>(width) * height >= 4096)
#endif
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t center = static_cast<std::size_t>(y) * width + x;
            if (mask[center]) {
                output[center] = 1;
                continue;
            }
            bool hit = false;
            const int nyMin = std::max(0, y - radius);
            const int nyMax = std::min(height - 1, y + radius);
            const int nxMin = std::max(0, x - radius);
            const int nxMax = std::min(width - 1, x + radius);
            for (int ny = nyMin; ny <= nyMax && !hit; ++ny) {
                const std::size_t rowBase = static_cast<std::size_t>(ny) * width;
                for (int nx = nxMin; nx <= nxMax; ++nx) {
                    if (mask[rowBase + static_cast<std::size_t>(nx)]) {
                        hit = true;
                        break;
                    }
                }
            }
            if (hit) {
                output[center] = 1;
            }
        }
    }
    return output;
}

PatchFilterStats filterSmallPatches(std::vector<GByte>& changed, int width, int height,
                                    int minimumPatchPixels) {
    PatchFilterStats stats;
    const std::size_t total = changed.size();
    std::vector<GByte> visited(total, 0);
    std::vector<std::size_t> stack;
    std::vector<std::size_t> patch;

    for (std::size_t seed = 0; seed < total; ++seed) {
        if (!changed[seed] || visited[seed]) {
            continue;
        }
        stack.clear();
        patch.clear();
        stack.push_back(seed);
        visited[seed] = 1;
        while (!stack.empty()) {
            const std::size_t current = stack.back();
            stack.pop_back();
            patch.push_back(current);
            const int cx = static_cast<int>(current % width);
            const int cy = static_cast<int>(current / width);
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
                    const std::size_t neighbour = static_cast<std::size_t>(ny) * width + nx;
                    if (!changed[neighbour] || visited[neighbour]) {
                        continue;
                    }
                    visited[neighbour] = 1;
                    stack.push_back(neighbour);
                }
            }
        }
        if (static_cast<qint64>(patch.size()) < minimumPatchPixels) {
            for (std::size_t index : patch) {
                changed[index] = 0;
            }
            ++stats.removedPatches;
            stats.removedPixels += static_cast<qint64>(patch.size());
        }
    }
    return stats;
}

OverlayResult renderChangeOverlay(const Plane& displayPlane, const DifferenceMap& differenceMap,
                                  const std::vector<GByte>& changed) {
    const std::size_t total = differenceMap.values.size();
    const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(total);
    double displayMinimum = std::numeric_limits<double>::infinity();
    double displayMaximum = -std::numeric_limits<double>::infinity();

#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 16384)
    {
        double localMin = std::numeric_limits<double>::infinity();
        double localMax = -std::numeric_limits<double>::infinity();
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!displayPlane.valid[idx]) {
                continue;
            }
            localMin = std::min(localMin, displayPlane.value[idx]);
            localMax = std::max(localMax, displayPlane.value[idx]);
        }
#pragma omp critical
        {
            displayMinimum = std::min(displayMinimum, localMin);
            displayMaximum = std::max(displayMaximum, localMax);
        }
    }
#else
    for (std::size_t i = 0; i < total; ++i) {
        if (!displayPlane.valid[i]) {
            continue;
        }
        displayMinimum = std::min(displayMinimum, displayPlane.value[i]);
        displayMaximum = std::max(displayMaximum, displayPlane.value[i]);
    }
#endif

    if (!std::isfinite(displayMinimum)) {
        displayMinimum = 0.0;
    }
    if (!(displayMaximum > displayMinimum)) {
        displayMaximum = displayMinimum + 1.0;
    }

    OverlayResult overlay;
    overlay.red.assign(total, 0);
    overlay.green.assign(total, 0);
    overlay.blue.assign(total, 0);
    const double invRange = 255.0 / (displayMaximum - displayMinimum);

#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 4096)
    {
        qint64 localChanged = 0;
        qint64 localNoChange = 0;
        double localChangeSum = 0.0;
        double localNoChangeSum = 0.0;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!differenceMap.valid[idx]) {
                continue;
            }
            if (changed[idx]) {
                overlay.red[idx] = 255;
                overlay.green[idx] = 32;
                overlay.blue[idx] = 32;
                ++localChanged;
                localChangeSum += differenceMap.values[idx];
            } else {
                const double stretched = (displayPlane.value[idx] - displayMinimum) * invRange;
                const GByte grey =
                    static_cast<GByte>(std::clamp(std::lround(stretched), 0L, 255L));
                overlay.red[idx] = grey;
                overlay.green[idx] = grey;
                overlay.blue[idx] = grey;
                localNoChangeSum += differenceMap.values[idx];
                ++localNoChange;
            }
        }
#pragma omp critical
        {
            overlay.changedPixels += localChanged;
            overlay.noChangeCount += localNoChange;
            overlay.changeSum += localChangeSum;
            overlay.noChangeSum += localNoChangeSum;
        }
    }
#else
    for (std::size_t i = 0; i < total; ++i) {
        if (!differenceMap.valid[i]) {
            continue;
        }
        if (changed[i]) {
            overlay.red[i] = 255;
            overlay.green[i] = 32;
            overlay.blue[i] = 32;
            ++overlay.changedPixels;
            overlay.changeSum += differenceMap.values[i];
        } else {
            const double stretched = (displayPlane.value[i] - displayMinimum) * invRange;
            const GByte grey = static_cast<GByte>(std::clamp(std::lround(stretched), 0L, 255L));
            overlay.red[i] = grey;
            overlay.green[i] = grey;
            overlay.blue[i] = grey;
            overlay.noChangeSum += differenceMap.values[i];
            ++overlay.noChangeCount;
        }
    }
#endif
    return overlay;
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

QString changeMethodName(ChangeMethod method) {
    switch (method) {
    case ChangeMethod::Difference:
        return QStringLiteral("差值法");
    case ChangeMethod::Ratio:
        return QStringLiteral("比值法");
    case ChangeMethod::Cva:
        return QStringLiteral("变化向量分析 CVA");
    }
    return QString();
}

QString changeThresholdName(ChangeThresholdMode mode) {
    switch (mode) {
    case ChangeThresholdMode::Otsu:
        return QStringLiteral("Otsu 自动阈值");
    case ChangeThresholdMode::Manual:
        return QStringLiteral("人工阈值");
    case ChangeThresholdMode::MeanSigma:
        return QStringLiteral("均值 + k·标准差");
    }
    return QString();
}

QString ChangeDetectionReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool detectChanges(const QString& before, const QString& after, const QString& output,
                   const ChangeDetectionOptions& options, ChangeDetectionReport* report,
                   QString* error, std::function<bool(double)> progress) {
    if (error != nullptr) {
        error->clear();
    }
    OutputGuard temporary;
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] { GDALAllRegister(); });
        const QFileInfo beforeInfo(before);
        const QFileInfo afterInfo(after);
        const QFileInfo outputInfo(output);
        validateChangeOptions(before, after, output, options, beforeInfo, afterInfo, outputInfo);
        checkProgress(progress, 0);

        CPLErrorReset();
        Dataset beforeDataset = openRaster(before);
        require(beforeDataset != nullptr, lastError(QStringLiteral("无法打开前时相影像")));
        Dataset afterDataset = openRaster(after);
        require(afterDataset != nullptr, lastError(QStringLiteral("无法打开后时相影像")));
        require(beforeDataset->GetRasterXSize() == afterDataset->GetRasterXSize() &&
                    beforeDataset->GetRasterYSize() == afterDataset->GetRasterYSize(),
                QStringLiteral("两期影像尺寸不一致（%1×%2 与 %3×%4），请先做几何配准与重采样。")
                    .arg(beforeDataset->GetRasterXSize())
                    .arg(beforeDataset->GetRasterYSize())
                    .arg(afterDataset->GetRasterXSize())
                    .arg(afterDataset->GetRasterYSize()));
        const int width = beforeDataset->GetRasterXSize();
        const int height = beforeDataset->GetRasterYSize();
        const int commonBands =
            std::min(beforeDataset->GetRasterCount(), afterDataset->GetRasterCount());
        require(commonBands > 0, QStringLiteral("影像没有可用波段。"));
        int firstBand = 1;
        int lastBand = commonBands;
        if (options.band > 0) {
            require(options.band <= commonBands,
                    QStringLiteral("选择的波段 %1 超出两期共同波段数 %2。")
                        .arg(options.band)
                        .arg(commonBands));
            firstBand = options.band;
            lastBand = options.band;
        }
        const int bandsUsed = lastBand - firstBand + 1;
        const std::size_t total = static_cast<std::size_t>(width) * height;
        require(total <= kMaxChangePixels,
                QStringLiteral("影像过大，变化检测最多支持 2 亿像元。"));

        const DifferenceMap differenceMap = computeDifferenceMap(
            beforeDataset.get(), afterDataset.get(), firstBand, lastBand,
            total, options.method, progress);
        const double threshold = computeChangeThreshold(differenceMap, options);
        checkProgress(progress, 0.65);

        std::vector<GByte> changed(total, 0);
        qint64 invalidPixels = 0;
        const std::ptrdiff_t totalSigned = static_cast<std::ptrdiff_t>(total);
#ifdef _OPENMP
#pragma omp parallel if (totalSigned >= 4096)
        {
            qint64 localInvalid = 0;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < totalSigned; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                if (!differenceMap.valid[idx]) {
                    ++localInvalid;
                    continue;
                }
                if (differenceMap.values[idx] > threshold) {
                    changed[idx] = 1;
                }
            }
#pragma omp critical
            {
                invalidPixels += localInvalid;
            }
        }
#else
        for (std::size_t i = 0; i < total; ++i) {
            if (!differenceMap.valid[i]) {
                ++invalidPixels;
                continue;
            }
            if (differenceMap.values[i] > threshold) {
                changed[i] = 1;
            }
        }
#endif

        if (options.openRadius > 0) {
            changed = erode(changed, width, height, options.openRadius);
            changed = dilate(changed, width, height, options.openRadius);
        }
        checkProgress(progress, 0.75);

        PatchFilterStats filterStats;
        if (options.minimumPatchPixels > 0) {
            filterStats = filterSmallPatches(changed, width, height, options.minimumPatchPixels);
        }
        checkProgress(progress, 0.85);

        const int displayBand = options.band > 0 ? options.band : 1;
        const Plane displayPlane =
            readPlane(afterDataset->GetRasterBand(displayBand), progress, 0.85, 0.9);
        const OverlayResult overlay = renderChangeOverlay(displayPlane, differenceMap, changed);
        checkProgress(progress, 0.93);

        writeChangeOverlayGeoTiff(afterDataset.get(), beforeInfo, afterInfo, outputInfo,
                                  width, height, options, threshold, overlay, temporary);
        checkProgress(progress, 1.0);

        const ChangeDetectionReport data = buildChangeReport(
            width, height, firstBand, lastBand, bandsUsed, total,
            options, threshold, invalidPixels, filterStats, overlay);
        if (report != nullptr) {
            *report = data;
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

bool changeDetectionSelfTest(QString* report) {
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
        GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        const int size = 100;
        double geoTransform[6]{0.0, 1.0, 0.0, static_cast<double>(size), 0.0, -1.0};
        const QString beforePath = temp.filePath(QStringLiteral("before.tif"));
        const QString afterPath = temp.filePath(QStringLiteral("after.tif"));
        auto createImage = [&](const QString& path, bool isAfter) {
            Dataset image(driver->Create(path.toUtf8().constData(), size, size, 1,
                                         GDT_Byte, nullptr),
                          GDALClose);
            require(image != nullptr, QStringLiteral("无法创建自检影像。"));
            require(image->SetGeoTransform(geoTransform) == CE_None,
                    QStringLiteral("自检写入仿射失败。"));
            std::vector<GByte> pixels(static_cast<std::size_t>(size) * size, 60);
            if (isAfter) {
                for (int y = 30; y < 50; ++y) {
                    for (int x = 30; x < 50; ++x) {
                        pixels[static_cast<std::size_t>(y) * size + x] = 140;
                    }
                }
                pixels[static_cast<std::size_t>(80) * size + 80] = 200;
            }
            require(image->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, size, size, pixels.data(),
                        size, size, GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("自检写入像元失败。"));
        };
        createImage(beforePath, false);
        createImage(afterPath, true);

        ChangeDetectionOptions options;
        options.method = ChangeMethod::Difference;
        options.thresholdMode = ChangeThresholdMode::Manual;
        options.manualThreshold = 40.0;
        options.openRadius = 1;
        options.minimumPatchPixels = 20;
        ChangeDetectionReport changeReport;
        QString error;
        const QString outputPath = temp.filePath(QStringLiteral("change.tif"));
        require(detectChanges(beforePath, afterPath, outputPath, options, &changeReport, &error),
                QStringLiteral("变化检测自检失败：%1").arg(error));
        require(changeReport.changedPixels >= 280 && changeReport.changedPixels <= 400,
                QStringLiteral("变化像元数 %1 与理论值 324 偏差过大。")
                    .arg(changeReport.changedPixels));
        require(changeReport.removedPatches == 0 && changeReport.removedPixels == 0,
                QStringLiteral("开运算应已吸收单像元噪点，最小图斑过滤却剔除了 %1 块 %2 像元。")
                    .arg(changeReport.removedPatches)
                    .arg(changeReport.removedPixels));
        results << QStringLiteral("PASS change detection: changed=%1 (expect 400), opening absorbed the noise")
                       .arg(changeReport.changedPixels);

        ChangeDetectionOptions filterOnly = options;
        filterOnly.openRadius = 0;
        ChangeDetectionReport filterReport;
        const QString filterPath = temp.filePath(QStringLiteral("change_filter.tif"));
        require(detectChanges(beforePath, afterPath, filterPath, filterOnly, &filterReport, &error),
                QStringLiteral("最小图斑过滤自检失败：%1").arg(error));
        require(filterReport.removedPatches == 1 && filterReport.removedPixels == 1,
                QStringLiteral("最小图斑过滤应剔除 1 块 1 像元，实际 %1 块 %2 像元。")
                    .arg(filterReport.removedPatches)
                    .arg(filterReport.removedPixels));
        require(filterReport.changedPixels == 400,
                QStringLiteral("过滤后变化像元应为 400，实际 %1。")
                    .arg(filterReport.changedPixels));
        results << QStringLiteral("PASS min patch filter: 1 pixel patch removed, changed=%1")
                       .arg(filterReport.changedPixels);

        ChangeDetectionOptions otsuOptions = options;
        otsuOptions.thresholdMode = ChangeThresholdMode::Otsu;
        ChangeDetectionReport otsuReport;
        const QString otsuPath = temp.filePath(QStringLiteral("change_otsu.tif"));
        require(detectChanges(beforePath, afterPath, otsuPath, otsuOptions, &otsuReport, &error),
                QStringLiteral("Otsu 自动阈值自检失败：%1").arg(error));
        require(otsuReport.threshold > 0.0 && otsuReport.threshold < 80.0,
                QStringLiteral("Otsu 阈值 %1 未落在 (0,80) 区间。")
                    .arg(otsuReport.threshold));
        require(std::abs(otsuReport.changedPixels - changeReport.changedPixels) <= 40,
                QStringLiteral("Otsu 与人工阈值结果差异过大：%1 与 %2。")
                    .arg(otsuReport.changedPixels)
                    .arg(changeReport.changedPixels));
        results << QStringLiteral("PASS Otsu threshold: T=%1, changed=%2")
                       .arg(otsuReport.threshold, 0, 'f', 2)
                       .arg(otsuReport.changedPixels);

        const QString smallPath = temp.filePath(QStringLiteral("small.tif"));
        {
            Dataset image(driver->Create(smallPath.toUtf8().constData(), 60, 60, 1,
                                         GDT_Byte, nullptr),
                          GDALClose);
            require(image != nullptr, QStringLiteral("无法创建小尺寸影像。"));
            std::vector<GByte> pixels(60 * 60, 10);
            require(image->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, 60, 60, pixels.data(),
                        60, 60, GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("写入小尺寸影像失败。"));
        }
        ChangeDetectionReport mismatchReport;
        require(!detectChanges(beforePath, smallPath, temp.filePath(QStringLiteral("mismatch.tif")),
                               options, &mismatchReport, &error),
                QStringLiteral("尺寸不一致的两期影像未被拒绝。"));
        results << QStringLiteral("PASS size guard: mismatched rasters rejected (%1)").arg(error);
        if (report != nullptr) {
            *report = results.join(QLatin1Char('\n'));
        }
        return true;
    } catch (const std::exception& exception) {
        return fail(QString::fromUtf8(exception.what()));
    }
}
