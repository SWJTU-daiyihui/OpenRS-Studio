#include "RasterClassification.h"

/*
 * =========================================================================
 * RasterClassification.cpp — 遥感影像非监督/监督分类与样本评价实现
 * =========================================================================
 * 模块职责：
 *   负责只读加载多波段影像或训练 ROI 窗口，执行非监督聚类（K 均值聚类、
 *   ISODATA 迭代自组织动态聚类、高斯混合模型 GMM-EM 聚类）与监督分类
 *   （多元高斯最大似然分类），计算训练样本可分离度（Bhattacharyya / JM 距离）
 *   及秩一更新留一交叉验证混淆矩阵，并原子输出单波段 Byte GeoTIFF 与统计报告。
 *   在重负载像元指派、质心/散度归约、EM 后验责任度计算与最大似然判别中全面
 *   集成 OpenMP 多核并行加速（GDAL 数据集读写严格保持单线程串行分块）。
 * =========================================================================
 */

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QUuid>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gdal_priv.h>
#include <ogr_spatialref.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、常量与内部数据结构
// =========================================================================

constexpr int kMaxPixels = 400000000;
constexpr int kMaxClasses = 32;
constexpr int kMaxLooPerClass = 2000;
constexpr int kMaxDimension = 8;
constexpr double kLogTwoPi = 1.83787706640934548356;

class Failure final : public std::runtime_error {
public:
    explicit Failure(const QString& message)
        : std::runtime_error(message.toStdString()) {}
};

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct OutputGuard {
    QString path;
    bool keep = false;

    ~OutputGuard() {
        if (!keep && !path.isEmpty()) {
            QFile::remove(path);
        }
    }
};

struct RasterData {
    int width = 0;
    int height = 0;
    int bandCount = 0;
    std::vector<double> values;      // 布局：values[b * N + index]
    std::vector<std::uint8_t> valid; // 255=全波段有效，0=无效

    int pixelCount() const {
        return width * height;
    }

    double at(int band, int index) const {
        return values[std::size_t(band) * std::size_t(pixelCount()) + std::size_t(index)];
    }
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护、报告与输出）
// =========================================================================

void require(bool condition, const QString& message) {
    if (!condition) {
        throw Failure(message);
    }
}

QString lastError(const QString& context) {
    const char* detail = CPLGetLastErrorMsg();
    if (detail && *detail) {
        return QStringLiteral("%1：%2").arg(context, QString::fromUtf8(detail));
    }
    return context;
}

Dataset openReadOnly(const QString& path) {
    GDALDataset* raw = static_cast<GDALDataset*>(
        GDALOpenEx(path.toUtf8().constData(),
                   GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr, nullptr, nullptr));
    return Dataset(raw, GDALClose);
}

void checkProgress(const std::function<bool(double)>& progress, double fraction) {
    if (progress && !progress(std::clamp(fraction, 0.0, 1.0))) {
        throw Failure(QStringLiteral("处理已取消，未保留半成品。"));
    }
}

std::vector<int> normalizedBands(const std::vector<int>& requested, int bandCount) {
    require(!requested.empty(), QStringLiteral("至少选择一个参与计算的波段。"));
    std::vector<int> bands = requested;
    std::sort(bands.begin(), bands.end());
    require(std::adjacent_find(bands.begin(), bands.end()) == bands.end(),
            QStringLiteral("参与计算的波段不能重复。"));
    for (int band : bands) {
        require(band >= 1 && band <= bandCount,
                QStringLiteral("波段 %1 超出影像范围（1..%2）。").arg(band).arg(bandCount));
    }
    require(static_cast<int>(bands.size()) <= kMaxDimension,
            QStringLiteral("一次最多使用 %1 个波段。").arg(kMaxDimension));
    return bands;
}

// 分块串行读取指定波段及其 GDAL 掩膜到 RasterData，并并行构建有效像元标记。
RasterData readBands(GDALDataset* dataset, const std::vector<int>& bands,
                     const std::function<bool(double)>& progress, double from, double to) {
    const int width = dataset->GetRasterXSize();
    const int height = dataset->GetRasterYSize();
    const int count = static_cast<int>(bands.size());
    require(width > 0 && height > 0, QStringLiteral("输入影像尺寸无效。"));
    require(std::int64_t(width) * height <= kMaxPixels,
            QStringLiteral("影像过大（超过 %1 像元），请先裁剪或降采样。").arg(kMaxPixels));

    RasterData data;
    data.width = width;
    data.height = height;
    data.bandCount = count;
    const int pixelTotal = width * height;
    data.values.assign(std::size_t(count) * std::size_t(pixelTotal), 0.0);
    data.valid.assign(std::size_t(pixelTotal), std::uint8_t(255));

    const int chunkRows = progress ? std::max(1, std::min(64, height / 16)) : std::min(height, 256);
    std::vector<double> chunkBuf(std::size_t(width) * std::size_t(chunkRows));
    std::vector<std::uint8_t> maskBuf(std::size_t(width) * std::size_t(chunkRows));

    for (int b = 0; b < count; ++b) {
        const int bandNumber = bands[static_cast<std::size_t>(b)];
        GDALRasterBand* band = dataset->GetRasterBand(bandNumber);
        require(band != nullptr, QStringLiteral("无法读取波段 %1。").arg(bandNumber));
        const bool allValid = (band->GetMaskFlags() & GMF_ALL_VALID) != 0;
        GDALRasterBand* mask = allValid ? nullptr : band->GetMaskBand();
        const std::size_t bandOffset = std::size_t(b) * std::size_t(pixelTotal);

        for (int y0 = 0; y0 < height; y0 += chunkRows) {
            const int rows = std::min(chunkRows, height - y0);
            const std::ptrdiff_t blockPixels = static_cast<std::ptrdiff_t>(rows) * width;
            const CPLErr readStatus = band->RasterIO(
                GF_Read, 0, y0, width, rows, chunkBuf.data(), width, rows, GDT_Float64, 0, 0);
            if (readStatus != CE_None) {
                throw Failure(lastError(
                    QStringLiteral("读取波段 %1 第 %2 行").arg(bandNumber).arg(y0)));
            }
            if (mask) {
                const CPLErr maskStatus = mask->RasterIO(
                    GF_Read, 0, y0, width, rows, maskBuf.data(), width, rows, GDT_Byte, 0, 0);
                if (maskStatus != CE_None) {
                    throw Failure(lastError(
                        QStringLiteral("读取波段 %1 第 %2 行掩膜").arg(bandNumber).arg(y0)));
                }
            }

            const std::size_t rowOffset = std::size_t(y0) * std::size_t(width);
            double* target = data.values.data() + bandOffset + rowOffset;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (blockPixels >= 16384)
#endif
            for (std::ptrdiff_t i = 0; i < blockPixels; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const double val = chunkBuf[idx];
                if (!std::isfinite(val)) {
                    data.valid[rowOffset + idx] = 0;
                    target[idx] = 0.0;
                } else {
                    target[idx] = val;
                }
                if (mask && maskBuf[idx] == 0) {
                    data.valid[rowOffset + idx] = 0;
                }
            }
            if (progress) {
                const double ratio =
                    (double(b) * height + y0 + rows) / (double(count) * height);
                checkProgress(progress, from + (to - from) * ratio);
            }
        }
    }
    return data;
}

QString joinInts(const std::vector<int>& values, const QString& separator) {
    QStringList list;
    list.reserve(static_cast<int>(values.size()));
    for (int value : values) {
        list << QString::number(value);
    }
    return list.join(separator);
}

int sumInts(const std::vector<int>& values) {
    int total = 0;
    for (int value : values) {
        total += value;
    }
    return total;
}

QString formatPercent(double ratio) {
    return QString::number(ratio * 100.0, 'f', 2) + "%";
}

QString formatDecimal(double value, int decimals = 3) {
    return QString::number(value, 'f', decimals);
}

QString joinCells(const std::vector<QString>& cells) {
    QStringList parts;
    parts.reserve(static_cast<int>(cells.size()));
    for (const auto& cell : cells) {
        parts << cell;
    }
    return parts.join(QStringLiteral(" | "));
}

QString markdownTable(const QStringList& headers,
                      const std::vector<std::vector<QString>>& rows) {
    QStringList lines;
    lines << QStringLiteral("| ") + headers.join(QStringLiteral(" | ")) + QStringLiteral(" |");
    QStringList separators;
    for (int i = 0; i < headers.size(); ++i) {
        separators << QStringLiteral("---");
    }
    lines << QStringLiteral("| ") + separators.join(QStringLiteral(" | "))
                 + QStringLiteral(" |");
    for (const auto& row : rows) {
        lines << QStringLiteral("| ") + joinCells(row) + QStringLiteral(" |");
    }
    return lines.join(QLatin1Char('\n'));
}

QString gradeForJm(double jm) {
    if (jm >= 1.30) {
        return QStringLiteral("良好");
    }
    if (jm >= 0.90) {
        return QStringLiteral("中等");
    }
    return QStringLiteral("较差");
}

QString gradeForKappa(double kappa) {
    if (kappa >= 0.80) {
        return QStringLiteral("极好");
    }
    if (kappa >= 0.60) {
        return QStringLiteral("好");
    }
    if (kappa >= 0.40) {
        return QStringLiteral("中等");
    }
    return QStringLiteral("差");
}

std::vector<std::vector<double>> unpackCenters(const std::vector<double>& flatCenters,
                                               int classCount, int dimension) {
    std::vector<std::vector<double>> means(static_cast<std::size_t>(classCount));
    for (int c = 0; c < classCount; ++c) {
        const std::size_t classIdx = static_cast<std::size_t>(c);
        means[classIdx].resize(static_cast<std::size_t>(dimension));
        for (int d = 0; d < dimension; ++d) {
            const std::size_t flatIdx =
                std::size_t(c) * std::size_t(dimension) + std::size_t(d);
            means[classIdx][static_cast<std::size_t>(d)] = flatCenters[flatIdx];
        }
    }
    return means;
}

QString findMinJmPairLabel(const std::vector<std::vector<double>>& jm, double minimumJm) {
    const int classCount = static_cast<int>(jm.size());
    for (int i = 0; i < classCount; ++i) {
        for (int j = i + 1; j < classCount; ++j) {
            const double value = jm[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            if (std::abs(value - minimumJm) < 1e-12) {
                return QStringLiteral("类别 %1–%2").arg(i + 1).arg(j + 1);
            }
        }
    }
    return QString();
}

void fillClassificationReport(ClassificationReport* report, ClassificationMethod method,
                              const ClassificationOptions& options, const RasterData& data,
                              const std::vector<std::vector<double>>& means,
                              const std::vector<int>& counts,
                              const std::vector<int>* trainingCounts,
                              const std::vector<double>* priors,
                              const std::vector<double>* extraColumnValues,
                              int iterations, double finalChange, bool converged,
                              const double* finalLogLikelihood = nullptr,
                              const QString& extraSummaryLine = QString()) {
    const int classCount = static_cast<int>(means.size());
    const int valid = std::accumulate(counts.begin(), counts.end(), 0);
    report->methodName = classificationMethodName(method);
    report->classCount = classCount;
    report->validPixels = valid;
    report->invalidPixels = data.pixelCount() - valid;

    ClassificationTable table;
    table.title = QStringLiteral("类别统计");
    table.headers << QStringLiteral("类别") << QStringLiteral("像元数")
                  << QStringLiteral("占比");
    if (trainingCounts) {
        table.headers << QStringLiteral("训练样本");
    }
    if (priors) {
        table.headers << ((method == ClassificationMethod::Gmm)
                              ? QStringLiteral("混合权重 π")
                              : QStringLiteral("先验概率"));
    }
    for (int b = 0; b < data.bandCount; ++b) {
        table.headers << QStringLiteral("B%1 均值")
                             .arg(options.bands[static_cast<std::size_t>(b)]);
    }
    if (extraColumnValues) {
        table.headers << ((method == ClassificationMethod::Gmm)
                              ? QStringLiteral("平均最大后验概率")
                              : QStringLiteral("类内最大标准差"));
    }
    for (int c = 0; c < classCount; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        std::vector<QString> row;
        row.push_back(QStringLiteral("类别 %1").arg(c + 1));
        row.push_back(QString::number(counts[ci]));
        row.push_back(formatPercent(valid > 0 ? double(counts[ci]) / valid : 0.0));
        if (trainingCounts) {
            row.push_back(QString::number((*trainingCounts)[ci]));
        }
        if (priors) {
            row.push_back(formatDecimal((*priors)[ci], 4));
        }
        for (int b = 0; b < data.bandCount; ++b) {
            row.push_back(formatDecimal(means[ci][static_cast<std::size_t>(b)], 3));
        }
        if (extraColumnValues) {
            row.push_back(formatDecimal((*extraColumnValues)[ci],
                                        method == ClassificationMethod::Gmm ? 4 : 3));
        }
        table.rows.push_back(std::move(row));
    }
    report->tables.push_back(table);

    QStringList lines;
    lines << QStringLiteral("# %1 结果").arg(report->methodName);
    lines << QString();
    lines << QStringLiteral("- 输入波段：%1（%2 维特征）")
                 .arg(joinInts(options.bands, QStringLiteral(", ")))
                 .arg(data.bandCount);
    if (method == ClassificationMethod::Isodata) {
        lines << QStringLiteral("- 类别数：最终 %1 类（期望初始 %2 类，允许范围 [%3, %4]）")
                     .arg(classCount)
                     .arg(options.clusterCount)
                     .arg(options.minClusters)
                     .arg(options.maxClusters);
    } else {
        lines << QStringLiteral("- 类别数：%1").arg(classCount);
    }
    lines << QStringLiteral("- 有效像元：%1；无效/未分类：%2")
                 .arg(valid)
                 .arg(data.pixelCount() - valid);
    if (method == ClassificationMethod::MaximumLikelihood) {
        const int sampleTotal = sumInts(*trainingCounts);
        lines << QStringLiteral("- 训练样本：%1 个有效像元；先验概率由各类样本数估计")
                     .arg(sampleTotal);
        lines << QStringLiteral("- 协方差正则化：Σ' = Σ + λ·平均方差·I，λ = %1")
                     .arg(formatDecimal(options.covarianceRegularization, 4));
    } else if (method == ClassificationMethod::Gmm) {
        lines << QStringLiteral("- 协方差正则化：Σ' = Σ + λ·平均方差·I，λ = %1")
                     .arg(formatDecimal(options.covarianceRegularization, 4));
        lines << QStringLiteral("- 迭代：%1 次；平均对数似然变化：%2（容差 %3）")
                     .arg(iterations)
                     .arg(formatDecimal(finalChange, 6))
                     .arg(formatDecimal(options.tolerance, 6));
        if (finalLogLikelihood) {
            const double meanLogLik = (valid > 0) ? (*finalLogLikelihood / double(valid)) : 0.0;
            lines << QStringLiteral("- 最终总对数似然 lnL：%1（每像元均值 %2）")
                         .arg(formatDecimal(*finalLogLikelihood, 2))
                         .arg(formatDecimal(meanLogLik, 6));
        }
        lines << QStringLiteral("- 收敛：%1")
                     .arg(converged ? QStringLiteral("是")
                                    : QStringLiteral("达到最大迭代次数"));
    } else {
        if (method == ClassificationMethod::Isodata) {
            lines << QStringLiteral("- ISODATA 阈值：最小像元 θ_N = %1，分裂标准差 θ_S = %2，"
                                    "合并距离 θ_C = %3，单轮最大合并对 L = %4")
                         .arg(options.minSamplesPerClass)
                         .arg(formatDecimal(options.splitStdDev, 2))
                         .arg(formatDecimal(options.mergeDistance, 2))
                         .arg(options.maxMergePairs);
            if (!extraSummaryLine.isEmpty()) {
                lines << QStringLiteral("- 动态调整：%1").arg(extraSummaryLine);
            }
        }
        lines << QStringLiteral("- 迭代：%1 次；中心最大位移：%2（容差 %3）")
                     .arg(iterations)
                     .arg(formatDecimal(finalChange, 6))
                     .arg(formatDecimal(options.tolerance, 6));
        lines << QStringLiteral("- 收敛：%1")
                     .arg(converged ? QStringLiteral("是")
                                    : QStringLiteral("达到最大迭代次数"));
    }
    lines << QString();
    lines << QStringLiteral("## 类别统计");
    lines << QString();
    lines << markdownTable(table.headers, table.rows);
    lines << QString();
    lines << QStringLiteral("说明：分类结果保存为单波段 Byte GeoTIFF，0 表示无效或未分类像元，"
                            "1..%1 为类别编号；波段均值与训练样本统计均按所选波段计算。")
                 .arg(classCount);
    report->details = lines.join(QLatin1Char('\n'));

    const QString compactBands = joinInts(options.bands, QStringLiteral(","));
    if (method == ClassificationMethod::MaximumLikelihood) {
        report->summaryText =
            QStringLiteral("最大似然分类：%1 类，训练样本 %2 个，波段 %3，有效像元 %4")
                .arg(classCount)
                .arg(sumInts(*trainingCounts))
                .arg(compactBands)
                .arg(valid);
    } else {
        report->summaryText =
            QStringLiteral("%1：%2 类，波段 %3，有效像元 %4，迭代 %5 次")
                .arg(report->methodName)
                .arg(classCount)
                .arg(compactBands)
                .arg(valid)
                .arg(iterations);
    }
}

void writeClassifiedRaster(const QString& input, GDALDataset* source, const QString& output,
                           const RasterData& data, const std::vector<int>& labels,
                           const ClassificationOptions& options, int classCount,
                           const std::function<bool(double)>& progress, double from, double to) {
    require(QFileInfo(output).absoluteFilePath() != QFileInfo(input).absoluteFilePath(),
            QStringLiteral("输出文件不能与输入影像相同，避免覆盖原始数据。"));
    require(!QFileInfo::exists(output), QStringLiteral("输出文件已存在：%1").arg(output));
    require(QFileInfo(output).dir().exists(),
            QStringLiteral("输出目录不存在：%1").arg(QFileInfo(output).dir().absolutePath()));
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    require(driver != nullptr, QStringLiteral("当前 GDAL 没有 GeoTIFF 驱动。"));

    const QString temporary = output + QStringLiteral(".classification-%1.tif")
        .arg(QUuid::createUuid().toString(QUuid::WithoutBraces));
    OutputGuard guard{temporary};

    char** creationOptions = nullptr;
    creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
    creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
    creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
    const QByteArray numThreadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
    creationOptions = CSLSetNameValue(creationOptions, "NUM_THREADS", numThreadsStr.constData());
#endif
    Dataset outputDataset(
        driver->Create(temporary.toUtf8().constData(), data.width, data.height, 1,
                       GDT_Byte, creationOptions),
        GDALClose);
    CSLDestroy(creationOptions);
    require(outputDataset != nullptr, lastError(QStringLiteral("创建分类结果")));

    double transform[6]{};
    if (source->GetGeoTransform(transform) == CE_None) {
        outputDataset->SetGeoTransform(transform);
    }
    const char* projection = source->GetProjectionRef();
    if (projection && *projection) {
        outputDataset->SetProjection(projection);
    }
    const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT");
    if (areaOrPoint && *areaOrPoint) {
        outputDataset->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }
    const int gcpCount = source->GetGCPCount();
    if (gcpCount > 0) {
        outputDataset->SetGCPs(gcpCount, source->GetGCPs(), source->GetGCPProjection());
    }

    GDALRasterBand* band = outputDataset->GetRasterBand(1);
    require(band != nullptr, QStringLiteral("无法创建结果波段。"));
    const int chunkRows = progress ? std::max(1, std::min(64, data.height / 16))
                                   : std::min(data.height, 256);
    std::vector<std::uint8_t> chunkBuf(std::size_t(data.width) * std::size_t(chunkRows));
    for (int y0 = 0; y0 < data.height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, data.height - y0);
        const std::ptrdiff_t blockPixels = static_cast<std::ptrdiff_t>(rows) * data.width;
        const std::size_t rowOffset = std::size_t(y0) * std::size_t(data.width);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (blockPixels >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < blockPixels; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            chunkBuf[idx] = static_cast<std::uint8_t>(labels[rowOffset + idx]);
        }
        const CPLErr writeStatus = band->RasterIO(
            GF_Write, 0, y0, data.width, rows, chunkBuf.data(), data.width, rows, GDT_Byte, 0, 0);
        if (writeStatus != CE_None) {
            throw Failure(lastError(QStringLiteral("写入分类结果第 %1 行").arg(y0)));
        }
        if (progress) {
            checkProgress(progress, from + (to - from) * (double(y0 + rows) / data.height));
        }
    }

    band->SetNoDataValue(0);
    outputDataset->SetMetadataItem("SOURCE_DATASET", input.toUtf8().constData());
    outputDataset->SetMetadataItem(
        "CLASSIFICATION_METHOD",
        classificationMethodName(options.method).toUtf8().constData());
    outputDataset->SetMetadataItem(
        "CLASSIFICATION_BANDS",
        joinInts(options.bands, QStringLiteral(",")).toUtf8().constData());
    outputDataset->SetMetadataItem("CLASS_COUNT", QString::number(classCount).toUtf8().constData());
    outputDataset->SetMetadataItem("CLASS_MEANING", "1..N 为类别编号，0 为无效或未分类像元");
    require(outputDataset->FlushCache() == CE_None, lastError(QStringLiteral("刷新分类结果")));
    outputDataset.reset();
    require(QFile::rename(temporary, output),
            QStringLiteral("无法把临时结果改名为正式输出：%1").arg(output));
    guard.keep = true;
}

void validateOutputPath(const QString& input, const QString& output, const QString& label) {
    require(!output.trimmed().isEmpty(), QStringLiteral("%1不能为空。").arg(label));
    require(QFileInfo(output).absoluteFilePath() != QFileInfo(input).absoluteFilePath(),
            QStringLiteral("%1不能与输入影像相同。").arg(label));
    require(!QFileInfo::exists(output), QStringLiteral("%1已存在：%2").arg(label, output));
    require(QFileInfo(output).dir().exists(),
            QStringLiteral("%1所在目录不存在：%2")
                .arg(label, QFileInfo(output).dir().absolutePath()));
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

// --- 训练样本区域校验与采样 ---

struct SampleData {
    int classCount = 0;
    int dimension = 0;
    std::vector<int> counts;
    std::vector<std::vector<double>> pixels;
};

int classCountFromRegions(const std::vector<TrainingRegion>& regions) {
    int classCount = 0;
    for (const auto& region : regions) {
        classCount = std::max(classCount, region.classIndex);
    }
    return classCount;
}

bool clippedRegionBounds(const TrainingRegion& region, int imageWidth, int imageHeight,
                         int* x0, int* y0, int* x1, int* y1) {
    if (imageWidth <= 0 || imageHeight <= 0) {
        return false;
    }
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;
    if (region.isPolygon()) {
        double minX = region.vertices[0].x();
        double maxX = minX;
        double minY = region.vertices[0].y();
        double maxY = minY;
        for (const QPointF& pt : region.vertices) {
            minX = std::min(minX, pt.x());
            maxX = std::max(maxX, pt.x());
            minY = std::min(minY, pt.y());
            maxY = std::max(maxY, pt.y());
        }
        left = static_cast<int>(std::floor(minX));
        top = static_cast<int>(std::floor(minY));
        right = static_cast<int>(std::ceil(maxX));
        bottom = static_cast<int>(std::ceil(maxY));
    } else {
        left = region.x;
        top = region.y;
        right = region.x + region.width;
        bottom = region.y + region.height;
    }
    *x0 = std::max(left, 0);
    *y0 = std::max(top, 0);
    *x1 = std::min(right, imageWidth);
    *y1 = std::min(bottom, imageHeight);
    return (*x1 > *x0) && (*y1 > *y0);
}

void validateRegions(const std::vector<TrainingRegion>& regions, int classCount) {
    require(!regions.empty(), QStringLiteral("请先在影像上绘制训练样本区域。"));
    require(classCount >= 2, QStringLiteral("监督分类至少需要两个类别。"));
    require(classCount <= kMaxClasses, QStringLiteral("类别数不能超过 %1。").arg(kMaxClasses));

    std::vector<std::uint8_t> present(static_cast<std::size_t>(classCount) + 1, 0);
    for (const auto& region : regions) {
        require(region.classIndex >= 1 && region.classIndex <= classCount,
                QStringLiteral("样本区域引用了不存在的类别 %1。").arg(region.classIndex));
        if (region.isPolygon()) {
            double minX = std::numeric_limits<double>::infinity();
            double maxX = -std::numeric_limits<double>::infinity();
            double minY = std::numeric_limits<double>::infinity();
            double maxY = -std::numeric_limits<double>::infinity();
            for (const QPointF& pt : region.vertices) {
                require(std::isfinite(pt.x()) && std::isfinite(pt.y()),
                        QStringLiteral("类别 %1 存在无效的多边形顶点坐标。").arg(region.classIndex));
                minX = std::min(minX, pt.x());
                maxX = std::max(maxX, pt.x());
                minY = std::min(minY, pt.y());
                maxY = std::max(maxY, pt.y());
            }
            require(maxX > minX && maxY > minY,
                    QStringLiteral("类别 %1 存在面积为零的退化多边形区域。").arg(region.classIndex));
        } else {
            require(region.vertices.empty(),
                    QStringLiteral("类别 %1 的多边形样本区域顶点数少于 3 个。").arg(region.classIndex));
            require(region.width > 0 && region.height > 0,
                    QStringLiteral("类别 %1 存在空样本区域。").arg(region.classIndex));
        }
        present[static_cast<std::size_t>(region.classIndex)] = 1;
    }
    for (int c = 1; c <= classCount; ++c) {
        require(present[static_cast<std::size_t>(c)] != 0,
                QStringLiteral("类别 %1 没有样本区域。").arg(c));
    }
}

void requireEnoughSamples(SampleData* samples, int dimension) {
    for (int c = 0; c < samples->classCount; ++c) {
        const int count = samples->counts[static_cast<std::size_t>(c)];
        require(count >= dimension + 2,
                QStringLiteral("类别 %1 的有效样本只有 %2 个，少于 %3（波段数+2）；"
                               "请扩大样本区域或减小采样步长。")
                    .arg(c + 1)
                    .arg(count)
                    .arg(dimension + 2));
    }
}

SampleData collectSamples(const RasterData& data, const std::vector<TrainingRegion>& regions,
                          int stride) {
    const int classCount = classCountFromRegions(regions);
    validateRegions(regions, classCount);

    SampleData samples;
    samples.classCount = classCount;
    samples.dimension = data.bandCount;
    samples.counts.assign(static_cast<std::size_t>(classCount), 0);
    samples.pixels.resize(static_cast<std::size_t>(classCount));
    const int step = std::max(stride, 1);

    for (const auto& region : regions) {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!clippedRegionBounds(region, data.width, data.height, &x0, &y0, &x1, &y1)) {
            continue;
        }
        const bool polygon = region.isPolygon();
        const std::size_t classIdx = static_cast<std::size_t>(region.classIndex - 1);
        auto& target = samples.pixels[classIdx];
        for (int y = y0; y < y1; y += step) {
            const double py = double(y) + 0.5;
            for (int x = x0; x < x1; x += step) {
                if (polygon && !pointInPolygon(region.vertices, double(x) + 0.5, py)) {
                    continue;
                }
                const int index = y * data.width + x;
                if (!data.valid[static_cast<std::size_t>(index)]) {
                    continue;
                }
                for (int b = 0; b < data.bandCount; ++b) {
                    target.push_back(data.at(b, index));
                }
                ++samples.counts[classIdx];
            }
        }
    }
    requireEnoughSamples(&samples, data.bandCount);
    return samples;
}

SampleData collectSamplesFromDataset(GDALDataset* dataset, const std::vector<int>& bands,
                                     const std::vector<TrainingRegion>& regions, int stride,
                                     const std::function<bool(double)>& progress,
                                     double from, double to) {
    const int classCount = classCountFromRegions(regions);
    validateRegions(regions, classCount);

    SampleData samples;
    samples.classCount = classCount;
    samples.dimension = static_cast<int>(bands.size());
    samples.counts.assign(static_cast<std::size_t>(classCount), 0);
    samples.pixels.resize(static_cast<std::size_t>(classCount));
    const int step = std::max(stride, 1);
    const int width = dataset->GetRasterXSize();
    const int height = dataset->GetRasterYSize();
    const double regionCount = std::max<double>(1.0, double(regions.size()));

    for (std::size_t r = 0; r < regions.size(); ++r) {
        const auto& region = regions[r];
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!clippedRegionBounds(region, width, height, &x0, &y0, &x1, &y1)) {
            continue;
        }
        const int windowWidth = x1 - x0;
        const int windowHeight = y1 - y0;
        const std::size_t windowSize = std::size_t(windowWidth) * std::size_t(windowHeight);
        std::vector<std::vector<double>> bandValues(bands.size());
        std::vector<std::uint8_t> valid(windowSize, 255);

        for (std::size_t bi = 0; bi < bands.size(); ++bi) {
            auto& values = bandValues[bi];
            values.assign(windowSize, 0.0);
            GDALRasterBand* band = dataset->GetRasterBand(bands[bi]);
            require(band != nullptr, QStringLiteral("无法读取波段 %1。").arg(bands[bi]));
            const CPLErr readStatus = band->RasterIO(
                GF_Read, x0, y0, windowWidth, windowHeight,
                values.data(), windowWidth, windowHeight, GDT_Float64, 0, 0);
            if (readStatus != CE_None) {
                throw Failure(lastError(QStringLiteral("读取训练区域波段 %1").arg(bands[bi])));
            }
            GDALRasterBand* mask =
                (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();
            if (mask) {
                std::vector<std::uint8_t> maskValues(windowSize, 255);
                const CPLErr maskStatus = mask->RasterIO(
                    GF_Read, x0, y0, windowWidth, windowHeight,
                    maskValues.data(), windowWidth, windowHeight, GDT_Byte, 0, 0);
                if (maskStatus != CE_None) {
                    throw Failure(lastError(
                        QStringLiteral("读取训练区域波段 %1 掩膜").arg(bands[bi])));
                }
                for (std::size_t i = 0; i < windowSize; ++i) {
                    if (maskValues[i] == 0) {
                        valid[i] = 0;
                    }
                }
            }
            for (std::size_t i = 0; i < windowSize; ++i) {
                if (!std::isfinite(values[i])) {
                    valid[i] = 0;
                }
            }
        }

        const bool polygon = region.isPolygon();
        const std::size_t classIdx = static_cast<std::size_t>(region.classIndex - 1);
        auto& target = samples.pixels[classIdx];
        for (int y = 0; y < windowHeight; y += step) {
            const double py = double(y0 + y) + 0.5;
            for (int x = 0; x < windowWidth; x += step) {
                if (polygon && !pointInPolygon(region.vertices, double(x0 + x) + 0.5, py)) {
                    continue;
                }
                const std::size_t index = std::size_t(y) * std::size_t(windowWidth)
                                        + std::size_t(x);
                if (!valid[index]) {
                    continue;
                }
                for (std::size_t bi = 0; bi < bands.size(); ++bi) {
                    target.push_back(bandValues[bi][index]);
                }
                ++samples.counts[classIdx];
            }
        }
        checkProgress(progress, from + (to - from) * (double(r + 1) / regionCount));
    }
    requireEnoughSamples(&samples, samples.dimension);
    return samples;
}

// --- 类别统计、矩阵求逆与最大似然判别 ---

struct ClassStatistics {
    int classCount = 0;
    int dimension = 0;
    int total = 0;
    std::vector<int> counts;
    std::vector<std::vector<double>> means;
    std::vector<std::vector<double>> scatters;
    std::vector<std::vector<double>> covariances;
    std::vector<std::vector<double>> inverses;
    std::vector<double> logDeterminants;
    std::vector<double> logPriors;
    std::vector<double> regularizations;
};

bool invertMatrix(std::vector<double> matrix, int n, std::vector<double>* inverse,
                  double* logDeterminant) {
    const int stride = 2 * n;
    std::vector<double> augmented(static_cast<std::size_t>(n) * std::size_t(stride), 0.0);
    for (int i = 0; i < n; ++i) {
        const std::size_t augRow = std::size_t(i) * std::size_t(stride);
        const std::size_t matRow = std::size_t(i) * std::size_t(n);
        for (int j = 0; j < n; ++j) {
            augmented[augRow + std::size_t(j)] = matrix[matRow + std::size_t(j)];
        }
        augmented[augRow + std::size_t(n + i)] = 1.0;
    }

    double logDet = 0.0;
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = std::fabs(
            augmented[std::size_t(pivot) * std::size_t(stride) + std::size_t(col)]);
        for (int row = col + 1; row < n; ++row) {
            const double candidate = std::fabs(
                augmented[std::size_t(row) * std::size_t(stride) + std::size_t(col)]);
            if (candidate > best) {
                best = candidate;
                pivot = row;
            }
        }
        if (best < 1e-14) {
            return false;
        }
        const std::size_t colRow = std::size_t(col) * std::size_t(stride);
        if (pivot != col) {
            const std::size_t pivotRow = std::size_t(pivot) * std::size_t(stride);
            for (int j = 0; j < stride; ++j) {
                std::swap(augmented[colRow + std::size_t(j)],
                          augmented[pivotRow + std::size_t(j)]);
            }
        }

        const double pivotValue = augmented[colRow + std::size_t(col)];
        logDet += std::log(std::fabs(pivotValue));
        for (int j = 0; j < stride; ++j) {
            augmented[colRow + std::size_t(j)] /= pivotValue;
        }

        for (int row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const std::size_t targetRow = std::size_t(row) * std::size_t(stride);
            const double factor = augmented[targetRow + std::size_t(col)];
            if (factor == 0.0) {
                continue;
            }
            for (int j = 0; j < stride; ++j) {
                augmented[targetRow + std::size_t(j)] -=
                    factor * augmented[colRow + std::size_t(j)];
            }
        }
    }

    inverse->assign(static_cast<std::size_t>(n) * std::size_t(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const std::size_t outRow = std::size_t(i) * std::size_t(n);
        const std::size_t augRow = std::size_t(i) * std::size_t(stride);
        for (int j = 0; j < n; ++j) {
            (*inverse)[outRow + std::size_t(j)] = augmented[augRow + std::size_t(n + j)];
        }
    }
    *logDeterminant = logDet;
    return true;
}

ClassStatistics computeStatistics(const SampleData& samples, double regularization) {
    const int D = samples.dimension;
    const int C = samples.classCount;
    require(D >= 1 && D <= kMaxDimension, QStringLiteral("特征维数无效。"));

    ClassStatistics stats;
    stats.classCount = C;
    stats.dimension = D;
    stats.counts = samples.counts;
    stats.total = std::accumulate(samples.counts.begin(), samples.counts.end(), 0);
    require(stats.total > 0, QStringLiteral("训练样本为空。"));
    stats.means.resize(static_cast<std::size_t>(C));
    stats.scatters.resize(static_cast<std::size_t>(C));
    stats.covariances.resize(static_cast<std::size_t>(C));
    stats.inverses.resize(static_cast<std::size_t>(C));
    stats.logDeterminants.assign(static_cast<std::size_t>(C), 0.0);
    stats.logPriors.assign(static_cast<std::size_t>(C), 0.0);
    stats.regularizations.assign(static_cast<std::size_t>(C), 0.0);

    for (int c = 0; c < C; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        const auto& pixels = samples.pixels[ci];
        const int N = stats.counts[ci];

        std::vector<double> mean(static_cast<std::size_t>(D), 0.0);
        for (int p = 0; p < N; ++p) {
            for (int d = 0; d < D; ++d) {
                mean[static_cast<std::size_t>(d)] +=
                    pixels[std::size_t(p) * D + std::size_t(d)] / N;
            }
        }

        std::vector<double> scatter(static_cast<std::size_t>(D) * std::size_t(D), 0.0);
        for (int p = 0; p < N; ++p) {
            const double* values = pixels.data() + std::size_t(p) * std::size_t(D);
            for (int i = 0; i < D; ++i) {
                const double di = values[i] - mean[static_cast<std::size_t>(i)];
                for (int j = 0; j < D; ++j) {
                    const double dj = values[j] - mean[static_cast<std::size_t>(j)];
                    scatter[std::size_t(i) * D + std::size_t(j)] += di * dj;
                }
            }
        }

        std::vector<double> covariance(static_cast<std::size_t>(D) * std::size_t(D), 0.0);
        double trace = 0.0;
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                const std::size_t idx = std::size_t(i) * D + std::size_t(j);
                covariance[idx] = scatter[idx] / double(N - 1);
            }
            trace += covariance[std::size_t(i) * D + std::size_t(i)];
        }
        const double scale = std::max(trace / D, 1e-12);
        const double added = std::max(regularization * scale, 1e-9);
        for (int i = 0; i < D; ++i) {
            covariance[std::size_t(i) * D + std::size_t(i)] += added;
        }

        stats.means[ci] = mean;
        stats.scatters[ci] = scatter;
        stats.covariances[ci] = covariance;
        stats.regularizations[ci] = added;
        stats.logPriors[ci] = std::log(double(N) / double(stats.total));
        std::vector<double> inverse;
        double logDet = 0.0;
        require(invertMatrix(covariance, D, &inverse, &logDet),
                QStringLiteral("类别 %1 的协方差矩阵不可逆，请增大正则化系数。").arg(c + 1));
        stats.inverses[ci] = inverse;
        stats.logDeterminants[ci] = logDet;
    }
    return stats;
}

double squaredDistance(const double* left, const double* right, int dimension) {
    double sum = 0.0;
    for (int d = 0; d < dimension; ++d) {
        const double diff = left[d] - right[d];
        sum += diff * diff;
    }
    return sum;
}

double discriminant(const ClassStatistics& stats, int c, const double* x) {
    const int D = stats.dimension;
    const std::size_t ci = static_cast<std::size_t>(c);
    const double* mean = stats.means[ci].data();
    const double* inverse = stats.inverses[ci].data();
    double diff[kMaxDimension];
    for (int d = 0; d < D; ++d) {
        diff[d] = x[d] - mean[d];
    }
    double mahalanobis = 0.0;
    for (int i = 0; i < D; ++i) {
        const double diffI = diff[i];
        if (diffI == 0.0) {
            continue;
        }
        const double* invRow = inverse + i * D;
        double sum = 0.0;
        for (int j = 0; j < D; ++j) {
            sum += invRow[j] * diff[j];
        }
        mahalanobis += diffI * sum;
    }
    return stats.logPriors[ci] - 0.5 * stats.logDeterminants[ci] - 0.5 * mahalanobis;
}

// --- K 均值聚类（支持确定性最远点 OpenMP 初始化与线程私有质心归约） ---

std::vector<double> farthestPointCenters(const RasterData& data,
                                         const std::vector<int>& validIndices,
                                         int k) {
    const int D = data.bandCount;
    const std::ptrdiff_t validCount = static_cast<std::ptrdiff_t>(validIndices.size());
    std::vector<double> centers(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
    std::vector<double> minDistance(validIndices.size(), std::numeric_limits<double>::max());

    for (int c = 0; c < k; ++c) {
        int bestPos = 0;
        if (c > 0) {
            const double* previous = &centers[std::size_t(c - 1) * std::size_t(D)];
            double globalBest = -1.0;
            int globalBestPos = 0;
#ifdef _OPENMP
#pragma omp parallel if (validCount >= 8192)
            {
                double localBest = -1.0;
                int localBestPos = 0;
#pragma omp for schedule(static)
                for (std::ptrdiff_t p = 0; p < validCount; ++p) {
                    const std::size_t pu = static_cast<std::size_t>(p);
                    const int pixIdx = validIndices[pu];
                    double pixel[kMaxDimension];
                    for (int d = 0; d < D; ++d) {
                        pixel[d] = data.at(d, pixIdx);
                    }
                    const double distance = squaredDistance(pixel, previous, D);
                    if (distance < minDistance[pu]) {
                        minDistance[pu] = distance;
                    }
                    if (minDistance[pu] > localBest) {
                        localBest = minDistance[pu];
                        localBestPos = static_cast<int>(p);
                    }
                }
#pragma omp critical
                {
                    if (localBest > globalBest ||
                        (localBest == globalBest && localBestPos < globalBestPos)) {
                        globalBest = localBest;
                        globalBestPos = localBestPos;
                    }
                }
            }
#else
            for (std::ptrdiff_t p = 0; p < validCount; ++p) {
                const std::size_t pu = static_cast<std::size_t>(p);
                double pixel[kMaxDimension];
                for (int d = 0; d < D; ++d) {
                    pixel[d] = data.at(d, validIndices[pu]);
                }
                const double distance = squaredDistance(pixel, previous, D);
                if (distance < minDistance[pu]) {
                    minDistance[pu] = distance;
                }
                if (minDistance[pu] > globalBest) {
                    globalBest = minDistance[pu];
                    globalBestPos = static_cast<int>(p);
                }
            }
#endif
            require(globalBest > 0.0, QStringLiteral("有效像元中可区分的类别不足，请减少聚类数。"));
            bestPos = globalBestPos;
        }
        const int chosenPixel = validIndices[static_cast<std::size_t>(bestPos)];
        for (int d = 0; d < D; ++d) {
            centers[std::size_t(c) * std::size_t(D) + std::size_t(d)] = data.at(d, chosenPixel);
        }
    }
    return centers;
}

struct ClusteringResult {
    std::vector<double> centers;
    std::vector<int> labels;
    std::vector<int> counts;
    int iterations = 0;
    double finalShift = 0.0;
    bool converged = false;
};

std::vector<int> buildClusterOrder(const std::vector<double>& centers, int k, int dimension) {
    std::vector<int> order(static_cast<std::size_t>(k));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        for (int d = 0; d < dimension && d < 2; ++d) {
            const double a = centers[std::size_t(left) * dimension + std::size_t(d)];
            const double b = centers[std::size_t(right) * dimension + std::size_t(d)];
            if (a != b) {
                return a < b;
            }
        }
        return left < right;
    });
    return order;
}

void sortClusters(std::vector<double>* centers, std::vector<int>* labels, int k, int dimension,
                  std::vector<int>* counts) {
    const std::vector<int> order = buildClusterOrder(*centers, k, dimension);
    std::vector<int> remap(static_cast<std::size_t>(k), 0);
    for (int position = 0; position < k; ++position) {
        const std::size_t oldIdx =
            static_cast<std::size_t>(order[static_cast<std::size_t>(position)]);
        remap[oldIdx] = position + 1;
    }

    std::vector<double> sorted(static_cast<std::size_t>(k) * std::size_t(dimension));
    for (int position = 0; position < k; ++position) {
        const std::size_t oldIdx =
            static_cast<std::size_t>(order[static_cast<std::size_t>(position)]);
        for (int d = 0; d < dimension; ++d) {
            const std::size_t dstIdx = std::size_t(position) * dimension + std::size_t(d);
            const std::size_t srcIdx = oldIdx * dimension + std::size_t(d);
            sorted[dstIdx] = (*centers)[srcIdx];
        }
    }
    centers->swap(sorted);

    std::vector<int> sortedCounts(static_cast<std::size_t>(k), 0);
    const std::ptrdiff_t labelTotal = static_cast<std::ptrdiff_t>(labels->size());
#ifdef _OPENMP
#pragma omp parallel if (labelTotal >= 16384)
    {
        std::vector<int> localCounts(static_cast<std::size_t>(k), 0);
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < labelTotal; ++i) {
            int& label = (*labels)[static_cast<std::size_t>(i)];
            if (label > 0) {
                label = remap[static_cast<std::size_t>(label - 1)];
                ++localCounts[static_cast<std::size_t>(label - 1)];
            }
        }
#pragma omp critical
        {
            for (int c = 0; c < k; ++c) {
                sortedCounts[static_cast<std::size_t>(c)] +=
                    localCounts[static_cast<std::size_t>(c)];
            }
        }
    }
#else
    for (int& label : *labels) {
        if (label > 0) {
            label = remap[static_cast<std::size_t>(label - 1)];
            ++sortedCounts[static_cast<std::size_t>(label - 1)];
        }
    }
#endif
    if (counts) {
        counts->swap(sortedCounts);
    }
}

ClusteringResult runKMeans(const RasterData& data, int k, int maxIterations, double tolerance,
                           const std::function<bool(double)>& progress, double from, double to) {
    const int D = data.bandCount;
    const int pixelTotal = data.pixelCount();

    std::vector<int> validIndices;
    validIndices.reserve(static_cast<std::size_t>(pixelTotal));
    for (int i = 0; i < pixelTotal; ++i) {
        if (data.valid[static_cast<std::size_t>(i)]) {
            validIndices.push_back(i);
        }
    }
    const std::ptrdiff_t validCount = static_cast<std::ptrdiff_t>(validIndices.size());
    require(!validIndices.empty(), QStringLiteral("影像没有有效像元。"));
    require(k >= 2 && k <= kMaxClasses,
            QStringLiteral("聚类数必须在 2..%1 之间。").arg(kMaxClasses));
    require(k <= static_cast<int>(validIndices.size()),
            QStringLiteral("聚类数多于有效像元数。"));

    ClusteringResult result;
    result.labels.assign(static_cast<std::size_t>(pixelTotal), 0);
    result.centers = farthestPointCenters(data, validIndices, k);
    std::vector<double> sums(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
    std::vector<double> nextCenters(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
    std::vector<int> counts(static_cast<std::size_t>(k), 0);
    std::vector<double> bestDistances(static_cast<std::size_t>(pixelTotal), 0.0);

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        std::int64_t changes = 0;

#ifdef _OPENMP
#pragma omp parallel if (validCount >= 4096)
        {
            std::vector<double> localSums(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
            std::vector<int> localCounts(static_cast<std::size_t>(k), 0);
            std::int64_t localChanges = 0;

#pragma omp for schedule(static)
            for (std::ptrdiff_t p = 0; p < validCount; ++p) {
                const int index = validIndices[static_cast<std::size_t>(p)];
                double pixel[kMaxDimension];
                for (int d = 0; d < D; ++d) {
                    pixel[d] = data.at(d, index);
                }
                int bestClass = 0;
                double bestDistance = std::numeric_limits<double>::max();
                for (int c = 0; c < k; ++c) {
                    const double* center = &result.centers[std::size_t(c) * std::size_t(D)];
                    double distance = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double diff = pixel[d] - center[d];
                        distance += diff * diff;
                        if (distance >= bestDistance) {
                            break;
                        }
                    }
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        bestClass = c;
                    }
                }
                const std::size_t pixelIdx = static_cast<std::size_t>(index);
                if (result.labels[pixelIdx] != bestClass + 1) {
                    ++localChanges;
                }
                result.labels[pixelIdx] = bestClass + 1;
                bestDistances[pixelIdx] = bestDistance;
                ++localCounts[static_cast<std::size_t>(bestClass)];
                double* sum = localSums.data() + std::size_t(bestClass) * std::size_t(D);
                for (int d = 0; d < D; ++d) {
                    sum[d] += pixel[d];
                }
            }

#pragma omp critical
            {
                changes += localChanges;
                for (int c = 0; c < k; ++c) {
                    counts[static_cast<std::size_t>(c)] += localCounts[static_cast<std::size_t>(c)];
                }
                for (std::size_t idx = 0; idx < sums.size(); ++idx) {
                    sums[idx] += localSums[idx];
                }
            }
        }
#else
        for (std::ptrdiff_t p = 0; p < validCount; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            int bestClass = 0;
            double bestDistance = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const double* center = &result.centers[std::size_t(c) * std::size_t(D)];
                double distance = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double diff = data.at(d, index) - center[d];
                    distance += diff * diff;
                    if (distance >= bestDistance) {
                        break;
                    }
                }
                if (distance < bestDistance) {
                    bestDistance = distance;
                    bestClass = c;
                }
            }
            const std::size_t pixelIdx = static_cast<std::size_t>(index);
            if (result.labels[pixelIdx] != bestClass + 1) {
                ++changes;
            }
            result.labels[pixelIdx] = bestClass + 1;
            bestDistances[pixelIdx] = bestDistance;
            ++counts[static_cast<std::size_t>(bestClass)];
            double* sum = sums.data() + std::size_t(bestClass) * std::size_t(D);
            for (int d = 0; d < D; ++d) {
                sum[d] += data.at(d, index);
            }
        }
#endif

        for (int c = 0; c < k; ++c) {
            double* target = nextCenters.data() + std::size_t(c) * std::size_t(D);
            const int count = counts[static_cast<std::size_t>(c)];
            if (count > 0) {
                const double* sum = sums.data() + std::size_t(c) * std::size_t(D);
                for (int d = 0; d < D; ++d) {
                    target[d] = sum[d] / count;
                }
            } else {
                int farthestIndex = validIndices.front();
                double farthest = -1.0;
                for (int index : validIndices) {
                    const double distance = bestDistances[static_cast<std::size_t>(index)];
                    if (distance > farthest) {
                        farthest = distance;
                        farthestIndex = index;
                    }
                }
                for (int d = 0; d < D; ++d) {
                    target[d] = data.at(d, farthestIndex);
                }
            }
        }

        double shift = 0.0;
        for (std::size_t i = 0; i < nextCenters.size(); ++i) {
            shift = std::max(shift, std::fabs(nextCenters[i] - result.centers[i]));
        }
        result.centers.swap(nextCenters);
        result.iterations = iteration + 1;
        result.finalShift = shift;
        checkProgress(progress, from + (to - from) * (double(iteration + 1) / maxIterations));
        if (shift <= tolerance || changes == 0) {
            result.converged = true;
            break;
        }
    }

    sortClusters(&result.centers, &result.labels, k, D, &result.counts);
    return result;
}

// --- ISODATA 迭代自组织聚类 ---

struct IsodataResult {
    std::vector<double> centers;
    std::vector<int> labels;
    std::vector<int> counts;
    std::vector<double> maxStdDevs;
    int clusterCount = 0;
    int iterations = 0;
    double finalShift = 0.0;
    bool converged = false;
    int splitCount = 0;
    int mergeCount = 0;
    int discardCount = 0;
};

IsodataResult runIsodata(const RasterData& data, const ClassificationOptions& options,
                         const std::function<bool(double)>& progress, double from, double to) {
    const int D = data.bandCount;
    const int pixelTotal = data.pixelCount();
    const int desiredK = options.clusterCount;
    const int minK = options.minClusters;
    const int maxK = options.maxClusters;
    const int minSamples = options.minSamplesPerClass;
    const double splitStdDev = options.splitStdDev;
    const double mergeDistance = options.mergeDistance;
    const int maxMergePairs = options.maxMergePairs;
    const int maxIterations = options.maxIterations;
    const double tolerance = options.tolerance;

    std::vector<int> validIndices;
    validIndices.reserve(static_cast<std::size_t>(pixelTotal));
    for (int i = 0; i < pixelTotal; ++i) {
        if (data.valid[static_cast<std::size_t>(i)]) {
            validIndices.push_back(i);
        }
    }
    const std::ptrdiff_t validCount = static_cast<std::ptrdiff_t>(validIndices.size());
    require(!validIndices.empty(), QStringLiteral("影像没有有效像元。"));
    require(minK >= 2 && maxK <= kMaxClasses && minK <= maxK,
            QStringLiteral("ISODATA 类别范围必须满足 2 ≤ 最小类别数 ≤ 最大类别数 ≤ %1。")
                .arg(kMaxClasses));
    require(desiredK >= minK && desiredK <= maxK,
            QStringLiteral("ISODATA 期望聚类数必须在 [最小类别数, 最大类别数] 范围内。"));
    require(minSamples >= 1, QStringLiteral("最小像元数 θ_N 必须大于等于 1。"));
    require(splitStdDev > 0.0 && std::isfinite(splitStdDev),
            QStringLiteral("分裂标准差 θ_S 必须是大于 0 的有限数。"));
    require(mergeDistance >= 0.0 && std::isfinite(mergeDistance),
            QStringLiteral("合并距离 θ_C 必须是非负有限数。"));
    require(maxMergePairs >= 1 && maxMergePairs <= 16,
            QStringLiteral("单轮最大合并对数 L 必须在 1..16 之间。"));
    require(static_cast<int>(validIndices.size()) >= desiredK,
            QStringLiteral("有效像元数少于期望聚类数。"));

    std::vector<std::vector<double>> centers =
        unpackCenters(farthestPointCenters(data, validIndices, desiredK), desiredK, D);
    std::vector<int> labels(static_cast<std::size_t>(pixelTotal), 0);

    auto assignAll = [&](const std::vector<std::vector<double>>& currentCenters,
                         std::vector<int>* outCounts,
                         std::vector<std::vector<double>>* outSums) -> std::int64_t {
        const int k = static_cast<int>(currentCenters.size());
        outCounts->assign(static_cast<std::size_t>(k), 0);
        outSums->assign(static_cast<std::size_t>(k),
                        std::vector<double>(static_cast<std::size_t>(D), 0.0));
        std::int64_t changed = 0;

#ifdef _OPENMP
#pragma omp parallel if (validCount >= 4096)
        {
            std::vector<int> localCounts(static_cast<std::size_t>(k), 0);
            std::vector<double> localSums(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
            std::int64_t localChanged = 0;

#pragma omp for schedule(static)
            for (std::ptrdiff_t p = 0; p < validCount; ++p) {
                const int index = validIndices[static_cast<std::size_t>(p)];
                double pixel[kMaxDimension];
                for (int d = 0; d < D; ++d) {
                    pixel[d] = data.at(d, index);
                }
                int bestClass = 0;
                double bestDist2 = std::numeric_limits<double>::max();
                for (int c = 0; c < k; ++c) {
                    const auto& center = currentCenters[static_cast<std::size_t>(c)];
                    double dist2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double diff = pixel[d] - center[static_cast<std::size_t>(d)];
                        dist2 += diff * diff;
                    }
                    if (dist2 < bestDist2) {
                        bestDist2 = dist2;
                        bestClass = c;
                    }
                }
                const int newLabel = bestClass + 1;
                const std::size_t pixIdx = static_cast<std::size_t>(index);
                if (labels[pixIdx] != newLabel) {
                    ++localChanged;
                    labels[pixIdx] = newLabel;
                }
                ++localCounts[static_cast<std::size_t>(bestClass)];
                double* sumRow = localSums.data() + std::size_t(bestClass) * std::size_t(D);
                for (int d = 0; d < D; ++d) {
                    sumRow[d] += pixel[d];
                }
            }

#pragma omp critical
            {
                changed += localChanged;
                for (int c = 0; c < k; ++c) {
                    const std::size_t ci = static_cast<std::size_t>(c);
                    (*outCounts)[ci] += localCounts[ci];
                    for (int d = 0; d < D; ++d) {
                        (*outSums)[ci][static_cast<std::size_t>(d)] +=
                            localSums[ci * std::size_t(D) + std::size_t(d)];
                    }
                }
            }
        }
#else
        for (int index : validIndices) {
            int bestClass = 0;
            double bestDist2 = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const auto& center = currentCenters[static_cast<std::size_t>(c)];
                double dist2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double diff = data.at(d, index) - center[static_cast<std::size_t>(d)];
                    dist2 += diff * diff;
                }
                if (dist2 < bestDist2) {
                    bestDist2 = dist2;
                    bestClass = c;
                }
            }
            const int newLabel = bestClass + 1;
            if (labels[static_cast<std::size_t>(index)] != newLabel) {
                ++changed;
                labels[static_cast<std::size_t>(index)] = newLabel;
            }
            const std::size_t bi = static_cast<std::size_t>(bestClass);
            ++(*outCounts)[bi];
            for (int d = 0; d < D; ++d) {
                (*outSums)[bi][static_cast<std::size_t>(d)] += data.at(d, index);
            }
        }
#endif
        return changed;
    };

    IsodataResult result;
    const double mergeDist2Threshold = mergeDistance * mergeDistance;

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        const int iterNo = iteration + 1;
        bool topologyChanged = false;
        std::vector<int> counts;
        std::vector<std::vector<double>> sums;
        std::int64_t changed = assignAll(centers, &counts, &sums);

        int k = static_cast<int>(centers.size());
        if (k > minK) {
            std::vector<int> sparse;
            for (int c = 0; c < k; ++c) {
                if (counts[static_cast<std::size_t>(c)] < minSamples) {
                    sparse.push_back(c);
                }
            }
            if (!sparse.empty()) {
                std::sort(sparse.begin(), sparse.end(), [&](int a, int b) {
                    const int ca = counts[static_cast<std::size_t>(a)];
                    const int cb = counts[static_cast<std::size_t>(b)];
                    return (ca != cb) ? (ca < cb) : (a < b);
                });
                const int canRemove = std::min(static_cast<int>(sparse.size()), k - minK);
                if (canRemove > 0) {
                    std::vector<bool> drop(static_cast<std::size_t>(k), false);
                    for (int r = 0; r < canRemove; ++r) {
                        drop[static_cast<std::size_t>(sparse[static_cast<std::size_t>(r)])] = true;
                    }
                    std::vector<std::vector<double>> kept;
                    kept.reserve(static_cast<std::size_t>(k - canRemove));
                    for (int c = 0; c < k; ++c) {
                        if (!drop[static_cast<std::size_t>(c)]) {
                            kept.push_back(centers[static_cast<std::size_t>(c)]);
                        }
                    }
                    centers.swap(kept);
                    result.discardCount += canRemove;
                    topologyChanged = true;
                    changed = assignAll(centers, &counts, &sums);
                    k = static_cast<int>(centers.size());
                }
            }
        }

        double maxShift = 0.0;
        for (int c = 0; c < k; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            if (counts[ci] > 0) {
                for (int d = 0; d < D; ++d) {
                    const std::size_t di = static_cast<std::size_t>(d);
                    const double updated = sums[ci][di] / double(counts[ci]);
                    maxShift = std::max(maxShift, std::fabs(updated - centers[ci][di]));
                    centers[ci][di] = updated;
                }
            } else {
                int farthestIndex = validIndices.front();
                double farthestDist2 = -1.0;
                for (int index : validIndices) {
                    double minDist2 = std::numeric_limits<double>::max();
                    for (int o = 0; o < k; ++o) {
                        if (counts[static_cast<std::size_t>(o)] == 0) {
                            continue;
                        }
                        double dist2 = 0.0;
                        for (int d = 0; d < D; ++d) {
                            const double diff =
                                data.at(d, index) -
                                centers[static_cast<std::size_t>(o)][static_cast<std::size_t>(d)];
                            dist2 += diff * diff;
                        }
                        minDist2 = std::min(minDist2, dist2);
                    }
                    if (minDist2 > farthestDist2) {
                        farthestDist2 = minDist2;
                        farthestIndex = index;
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const std::size_t di = static_cast<std::size_t>(d);
                    const double updated = data.at(d, farthestIndex);
                    maxShift = std::max(maxShift, std::fabs(updated - centers[ci][di]));
                    centers[ci][di] = updated;
                }
                topologyChanged = true;
            }
        }

        if (iterNo < maxIterations) {
            std::vector<double> avgDist(static_cast<std::size_t>(k), 0.0);
            std::vector<std::vector<double>> varSum(
                static_cast<std::size_t>(k), std::vector<double>(static_cast<std::size_t>(D), 0.0));
#ifdef _OPENMP
#pragma omp parallel if (validCount >= 4096)
            {
                std::vector<double> localAvgDist(static_cast<std::size_t>(k), 0.0);
                std::vector<double> localVarSum(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
#pragma omp for schedule(static)
                for (std::ptrdiff_t p = 0; p < validCount; ++p) {
                    const int index = validIndices[static_cast<std::size_t>(p)];
                    const int lbl = labels[static_cast<std::size_t>(index)];
                    if (lbl <= 0 || lbl > k) {
                        continue;
                    }
                    const std::size_t ci = static_cast<std::size_t>(lbl - 1);
                    double dist2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const std::size_t di = static_cast<std::size_t>(d);
                        const double diff = data.at(d, index) - centers[ci][di];
                        localVarSum[ci * std::size_t(D) + di] += diff * diff;
                        dist2 += diff * diff;
                    }
                    localAvgDist[ci] += std::sqrt(dist2);
                }
#pragma omp critical
                {
                    for (int c = 0; c < k; ++c) {
                        const std::size_t ci = static_cast<std::size_t>(c);
                        avgDist[ci] += localAvgDist[ci];
                        for (int d = 0; d < D; ++d) {
                            const std::size_t di = static_cast<std::size_t>(d);
                            varSum[ci][di] += localVarSum[ci * std::size_t(D) + di];
                        }
                    }
                }
            }
#else
            for (int index : validIndices) {
                const int lbl = labels[static_cast<std::size_t>(index)];
                if (lbl <= 0 || lbl > k) {
                    continue;
                }
                const std::size_t ci = static_cast<std::size_t>(lbl - 1);
                double dist2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const std::size_t di = static_cast<std::size_t>(d);
                    const double diff = data.at(d, index) - centers[ci][di];
                    varSum[ci][di] += diff * diff;
                    dist2 += diff * diff;
                }
                avgDist[ci] += std::sqrt(dist2);
            }
#endif
            double totalDist = 0.0;
            int totalAssigned = 0;
            std::vector<std::vector<double>> stdDevs(
                static_cast<std::size_t>(k), std::vector<double>(static_cast<std::size_t>(D), 0.0));
            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                if (counts[ci] > 0) {
                    totalDist += avgDist[ci];
                    totalAssigned += counts[ci];
                    avgDist[ci] /= double(counts[ci]);
                    for (int d = 0; d < D; ++d) {
                        const std::size_t di = static_cast<std::size_t>(d);
                        stdDevs[ci][di] = std::sqrt(std::max(0.0, varSum[ci][di] / double(counts[ci])));
                    }
                }
            }
            const double overallAvgDist =
                (totalAssigned > 0) ? (totalDist / double(totalAssigned)) : 0.0;

            bool didSplit = false;
            const bool allowSplit =
                (k < maxK) && ((k <= desiredK / 2) || ((iterNo % 2 == 1) && (k < 2 * desiredK)));
            if (allowSplit) {
                std::vector<std::vector<double>> nextCenters;
                nextCenters.reserve(static_cast<std::size_t>(maxK));
                int currentK = k;
                for (int c = 0; c < k; ++c) {
                    const std::size_t ci = static_cast<std::size_t>(c);
                    int maxDim = 0;
                    double maxSigma = -1.0;
                    for (int d = 0; d < D; ++d) {
                        const double s = stdDevs[ci][static_cast<std::size_t>(d)];
                        if (s > maxSigma) {
                            maxSigma = s;
                            maxDim = d;
                        }
                    }
                    const bool needSplit =
                        (currentK < maxK) && (maxSigma > splitStdDev) &&
                        (counts[ci] >= 2 * (minSamples + 1)) &&
                        ((avgDist[ci] > overallAvgDist) || (k <= desiredK / 2));
                    if (needSplit) {
                        std::vector<double> plusCenter = centers[ci];
                        std::vector<double> minusCenter = centers[ci];
                        const double offset = 0.5 * maxSigma;
                        plusCenter[static_cast<std::size_t>(maxDim)] += offset;
                        minusCenter[static_cast<std::size_t>(maxDim)] -= offset;
                        nextCenters.push_back(std::move(plusCenter));
                        nextCenters.push_back(std::move(minusCenter));
                        ++currentK;
                        ++result.splitCount;
                        didSplit = true;
                        topologyChanged = true;
                    } else {
                        nextCenters.push_back(centers[ci]);
                    }
                }
                if (didSplit) {
                    centers.swap(nextCenters);
                    k = static_cast<int>(centers.size());
                }
            }

            const bool allowMerge =
                !didSplit && (k > minK) && (mergeDistance > 0.0) &&
                ((iterNo % 2 == 0) || (k >= 2 * desiredK) || !allowSplit);
            if (allowMerge) {
                struct MergeCandidate {
                    int i = 0;
                    int j = 0;
                    double dist2 = 0.0;
                };
                std::vector<MergeCandidate> candidates;
                for (int i = 0; i < k; ++i) {
                    for (int j = i + 1; j < k; ++j) {
                        double dist2 = 0.0;
                        for (int d = 0; d < D; ++d) {
                            const std::size_t di = static_cast<std::size_t>(d);
                            const double diff =
                                centers[static_cast<std::size_t>(i)][di] -
                                centers[static_cast<std::size_t>(j)][di];
                            dist2 += diff * diff;
                        }
                        if (dist2 < mergeDist2Threshold) {
                            candidates.push_back({i, j, dist2});
                        }
                    }
                }
                std::sort(candidates.begin(), candidates.end(),
                          [](const MergeCandidate& a, const MergeCandidate& b) {
                              if (std::fabs(a.dist2 - b.dist2) > 1e-12) {
                                  return a.dist2 < b.dist2;
                              }
                              return (a.i != b.i) ? (a.i < b.i) : (a.j < b.j);
                          });
                std::vector<bool> used(static_cast<std::size_t>(k), false);
                std::vector<std::vector<double>> mergedCenters;
                mergedCenters.reserve(static_cast<std::size_t>(k));
                int mergedPairs = 0;
                int remainingK = k;
                for (const auto& cand : candidates) {
                    if (mergedPairs >= maxMergePairs || remainingK <= minK) {
                        break;
                    }
                    const std::size_t ii = static_cast<std::size_t>(cand.i);
                    const std::size_t jj = static_cast<std::size_t>(cand.j);
                    if (used[ii] || used[jj]) {
                        continue;
                    }
                    used[ii] = true;
                    used[jj] = true;
                    const double wi = std::max(1, counts[ii]);
                    const double wj = std::max(1, counts[jj]);
                    std::vector<double> combined(static_cast<std::size_t>(D), 0.0);
                    for (int d = 0; d < D; ++d) {
                        const std::size_t di = static_cast<std::size_t>(d);
                        combined[di] = (wi * centers[ii][di] + wj * centers[jj][di]) / (wi + wj);
                    }
                    mergedCenters.push_back(std::move(combined));
                    ++mergedPairs;
                    --remainingK;
                }
                if (mergedPairs > 0) {
                    for (int c = 0; c < k; ++c) {
                        if (!used[static_cast<std::size_t>(c)]) {
                            mergedCenters.push_back(centers[static_cast<std::size_t>(c)]);
                        }
                    }
                    centers.swap(mergedCenters);
                    result.mergeCount += mergedPairs;
                    topologyChanged = true;
                }
            }
        }

        result.iterations = iterNo;
        result.finalShift = maxShift;
        checkProgress(progress, from + (to - from) * (double(iterNo) / maxIterations));
        if (!topologyChanged && (maxShift <= tolerance || changed == 0)) {
            result.converged = true;
            break;
        }
    }

    std::vector<int> finalCounts;
    std::vector<std::vector<double>> finalSums;
    assignAll(centers, &finalCounts, &finalSums);
    const int finalK = static_cast<int>(centers.size());
    for (int c = 0; c < finalK; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        if (finalCounts[ci] > 0) {
            for (int d = 0; d < D; ++d) {
                const std::size_t di = static_cast<std::size_t>(d);
                centers[ci][di] = finalSums[ci][di] / double(finalCounts[ci]);
            }
        }
    }

    std::vector<std::vector<double>> finalVarSum(
        static_cast<std::size_t>(finalK), std::vector<double>(static_cast<std::size_t>(D), 0.0));
#ifdef _OPENMP
#pragma omp parallel if (validCount >= 4096)
    {
        std::vector<double> localVarSum(static_cast<std::size_t>(finalK) * std::size_t(D), 0.0);
#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < validCount; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            const int lbl = labels[static_cast<std::size_t>(index)];
            if (lbl <= 0 || lbl > finalK) {
                continue;
            }
            const std::size_t ci = static_cast<std::size_t>(lbl - 1);
            for (int d = 0; d < D; ++d) {
                const std::size_t di = static_cast<std::size_t>(d);
                const double diff = data.at(d, index) - centers[ci][di];
                localVarSum[ci * std::size_t(D) + di] += diff * diff;
            }
        }
#pragma omp critical
        {
            for (int c = 0; c < finalK; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                for (int d = 0; d < D; ++d) {
                    const std::size_t di = static_cast<std::size_t>(d);
                    finalVarSum[ci][di] += localVarSum[ci * std::size_t(D) + di];
                }
            }
        }
    }
#else
    for (int index : validIndices) {
        const int lbl = labels[static_cast<std::size_t>(index)];
        if (lbl <= 0 || lbl > finalK) {
            continue;
        }
        const std::size_t ci = static_cast<std::size_t>(lbl - 1);
        for (int d = 0; d < D; ++d) {
            const std::size_t di = static_cast<std::size_t>(d);
            const double diff = data.at(d, index) - centers[ci][di];
            finalVarSum[ci][di] += diff * diff;
        }
    }
#endif

    std::vector<double> maxStdDevs(static_cast<std::size_t>(finalK), 0.0);
    std::vector<double> flatCenters(static_cast<std::size_t>(finalK) * std::size_t(D), 0.0);
    for (int c = 0; c < finalK; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        double peak = 0.0;
        for (int d = 0; d < D; ++d) {
            const std::size_t di = static_cast<std::size_t>(d);
            flatCenters[ci * std::size_t(D) + di] = centers[ci][di];
            if (finalCounts[ci] > 0) {
                peak = std::max(peak, std::sqrt(std::max(0.0, finalVarSum[ci][di] / double(finalCounts[ci]))));
            }
        }
        maxStdDevs[ci] = peak;
    }

    const std::vector<int> order = buildClusterOrder(flatCenters, finalK, D);
    std::vector<int> remap(static_cast<std::size_t>(finalK), 0);
    result.centers.assign(static_cast<std::size_t>(finalK) * std::size_t(D), 0.0);
    result.maxStdDevs.assign(static_cast<std::size_t>(finalK), 0.0);
    result.counts.assign(static_cast<std::size_t>(finalK), 0);
    for (int pos = 0; pos < finalK; ++pos) {
        const std::size_t pi = static_cast<std::size_t>(pos);
        const std::size_t oi = static_cast<std::size_t>(order[pi]);
        remap[oi] = pos + 1;
        for (int d = 0; d < D; ++d) {
            result.centers[pi * std::size_t(D) + std::size_t(d)] =
                flatCenters[oi * std::size_t(D) + std::size_t(d)];
        }
        result.maxStdDevs[pi] = maxStdDevs[oi];
    }
    result.labels = std::move(labels);
    for (int& label : result.labels) {
        if (label > 0) {
            label = remap[static_cast<std::size_t>(label - 1)];
            ++result.counts[static_cast<std::size_t>(label - 1)];
        }
    }
    result.clusterCount = finalK;
    return result;
}

// --- 高斯混合模型（GMM-EM）多核并行聚类 ---

struct GmmResult {
    std::vector<std::vector<double>> means;
    std::vector<double> weights;
    std::vector<double> meanMaxPosterior;
    std::vector<int> labels;
    std::vector<int> counts;
    int iterations = 0;
    double finalLogLikelihood = 0.0;
    double finalDelta = 0.0;
    bool converged = false;
};

bool regularizeAndInvertCovariance(std::vector<double> covariance, int dimension,
                                   double regularization, std::vector<double>* inverse,
                                   double* logDeterminant) {
    double trace = 0.0;
    for (int i = 0; i < dimension; ++i) {
        for (int j = i + 1; j < dimension; ++j) {
            const std::size_t upper = std::size_t(i) * dimension + std::size_t(j);
            const std::size_t lower = std::size_t(j) * dimension + std::size_t(i);
            const double avg = 0.5 * (covariance[upper] + covariance[lower]);
            covariance[upper] = avg;
            covariance[lower] = avg;
        }
        const std::size_t diag = std::size_t(i) * dimension + std::size_t(i);
        if (covariance[diag] < 0.0) {
            covariance[diag] = 0.0;
        }
        trace += covariance[diag];
    }
    const double scale = std::max(trace / dimension, 1e-12);
    const double added = std::max(regularization * scale, 1e-9);
    for (int i = 0; i < dimension; ++i) {
        covariance[std::size_t(i) * dimension + std::size_t(i)] += added;
    }
    return invertMatrix(covariance, dimension, inverse, logDeterminant);
}

double gmmMahalanobis(const double* pixel, const std::vector<double>& mean,
                      const std::vector<double>& inverse, int dimension) {
    double diff[kMaxDimension];
    for (int d = 0; d < dimension; ++d) {
        diff[d] = pixel[d] - mean[static_cast<std::size_t>(d)];
    }
    double distance = 0.0;
    for (int i = 0; i < dimension; ++i) {
        const double diffI = diff[i];
        if (diffI == 0.0) {
            continue;
        }
        const double* invRow = inverse.data() + i * dimension;
        double sum = 0.0;
        for (int j = 0; j < dimension; ++j) {
            sum += invRow[j] * diff[j];
        }
        distance += diffI * sum;
    }
    return std::max(distance, 0.0);
}

GmmResult runGmm(const RasterData& data, int k, int maxIterations, double tolerance,
                 double regularization, const std::function<bool(double)>& progress,
                 double from, double to) {
    const int D = data.bandCount;
    const int pixelTotal = data.pixelCount();

    std::vector<int> validIndices;
    validIndices.reserve(static_cast<std::size_t>(pixelTotal));
    for (int i = 0; i < pixelTotal; ++i) {
        if (data.valid[static_cast<std::size_t>(i)]) {
            validIndices.push_back(i);
        }
    }
    const int validCount = static_cast<int>(validIndices.size());
    const std::ptrdiff_t validSigned = static_cast<std::ptrdiff_t>(validIndices.size());
    require(validCount > 0, QStringLiteral("影像没有有效像元。"));
    require(k >= 2 && k <= kMaxClasses,
            QStringLiteral("聚类数必须在 2..%1 之间。").arg(kMaxClasses));
    require(k <= validCount, QStringLiteral("聚类数多于有效像元数。"));
    require(std::isfinite(regularization) && regularization >= 0.0 && regularization <= 10.0,
            QStringLiteral("协方差正则化系数必须在 0..10 之间。"));

    std::vector<double> globalMean(static_cast<std::size_t>(D), 0.0);
#ifdef _OPENMP
#pragma omp parallel if (validSigned >= 8192)
    {
        double localMean[kMaxDimension]{};
#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < validSigned; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            for (int d = 0; d < D; ++d) {
                localMean[d] += data.at(d, index);
            }
        }
#pragma omp critical
        {
            for (int d = 0; d < D; ++d) {
                globalMean[static_cast<std::size_t>(d)] += localMean[d];
            }
        }
    }
    for (int d = 0; d < D; ++d) {
        globalMean[static_cast<std::size_t>(d)] /= double(validCount);
    }
#else
    for (int index : validIndices) {
        for (int d = 0; d < D; ++d) {
            globalMean[static_cast<std::size_t>(d)] += data.at(d, index) / double(validCount);
        }
    }
#endif

    std::vector<double> globalCov(static_cast<std::size_t>(D) * std::size_t(D), 0.0);
#ifdef _OPENMP
#pragma omp parallel if (validSigned >= 8192)
    {
        double localCov[kMaxDimension * kMaxDimension]{};
#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < validSigned; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            double diff[kMaxDimension];
            for (int d = 0; d < D; ++d) {
                diff[d] = data.at(d, index) - globalMean[static_cast<std::size_t>(d)];
            }
            for (int i = 0; i < D; ++i) {
                for (int j = i; j < D; ++j) {
                    localCov[i * D + j] += diff[i] * diff[j];
                }
            }
        }
#pragma omp critical
        {
            for (int i = 0; i < D; ++i) {
                for (int j = i; j < D; ++j) {
                    globalCov[std::size_t(i) * D + std::size_t(j)] +=
                        localCov[i * D + j] / double(validCount);
                }
            }
        }
    }
#else
    for (int index : validIndices) {
        double diff[kMaxDimension];
        for (int d = 0; d < D; ++d) {
            diff[d] = data.at(d, index) - globalMean[static_cast<std::size_t>(d)];
        }
        for (int i = 0; i < D; ++i) {
            for (int j = i; j < D; ++j) {
                globalCov[std::size_t(i) * D + std::size_t(j)] +=
                    (diff[i] * diff[j]) / double(validCount);
            }
        }
    }
#endif
    for (int i = 0; i < D; ++i) {
        for (int j = i + 1; j < D; ++j) {
            globalCov[std::size_t(j) * D + std::size_t(i)] =
                globalCov[std::size_t(i) * D + std::size_t(j)];
        }
    }
    std::vector<double> globalInverse;
    double globalLogDet = 0.0;
    require(regularizeAndInvertCovariance(globalCov, D, regularization,
                                          &globalInverse, &globalLogDet),
            QStringLiteral("全图协方差矩阵不可逆，请增大协方差正则化系数。"));

    const double initEnd = from + (to - from) * 0.2;
    const ClusteringResult warmStart =
        runKMeans(data, k, std::min(maxIterations, 15), std::max(tolerance, 1e-3),
                  progress, from, initEnd);

    std::vector<std::vector<double>> means = unpackCenters(warmStart.centers, k, D);
    std::vector<double> weights(static_cast<std::size_t>(k), 1.0 / double(k));
    std::vector<std::vector<double>> inverses(static_cast<std::size_t>(k), globalInverse);
    std::vector<double> logDets(static_cast<std::size_t>(k), globalLogDet);

    std::vector<std::vector<double>> initCovs(
        static_cast<std::size_t>(k),
        std::vector<double>(static_cast<std::size_t>(D) * std::size_t(D), 0.0));
#ifdef _OPENMP
#pragma omp parallel if (validSigned >= 8192)
    {
        std::vector<double> localCovs(
            static_cast<std::size_t>(k) * std::size_t(D) * std::size_t(D), 0.0);
#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < validSigned; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            const int label = warmStart.labels[static_cast<std::size_t>(index)];
            if (label < 1 || label > k) {
                continue;
            }
            const std::size_t ci = static_cast<std::size_t>(label - 1);
            double diff[kMaxDimension];
            for (int d = 0; d < D; ++d) {
                diff[d] = data.at(d, index) - means[ci][static_cast<std::size_t>(d)];
            }
            double* dst = localCovs.data() + ci * std::size_t(D) * std::size_t(D);
            for (int i = 0; i < D; ++i) {
                for (int j = i; j < D; ++j) {
                    dst[std::size_t(i) * D + std::size_t(j)] += diff[i] * diff[j];
                }
            }
        }
#pragma omp critical
        {
            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                const double* src = localCovs.data() + ci * std::size_t(D) * std::size_t(D);
                for (int i = 0; i < D; ++i) {
                    for (int j = i; j < D; ++j) {
                        const std::size_t idx = std::size_t(i) * D + std::size_t(j);
                        initCovs[ci][idx] += src[idx];
                    }
                }
            }
        }
    }
#else
    for (int index : validIndices) {
        const int label = warmStart.labels[static_cast<std::size_t>(index)];
        if (label < 1 || label > k) {
            continue;
        }
        const std::size_t ci = static_cast<std::size_t>(label - 1);
        double diff[kMaxDimension];
        for (int d = 0; d < D; ++d) {
            diff[d] = data.at(d, index) - means[ci][static_cast<std::size_t>(d)];
        }
        for (int i = 0; i < D; ++i) {
            for (int j = i; j < D; ++j) {
                initCovs[ci][std::size_t(i) * D + std::size_t(j)] += diff[i] * diff[j];
            }
        }
    }
#endif

    double weightSum = 0.0;
    for (int c = 0; c < k; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        const int count = warmStart.counts[ci];
        weights[ci] = std::max(double(count) / double(validCount), 1e-4);
        weightSum += weights[ci];
        if (count >= D + 1) {
            for (int i = 0; i < D; ++i) {
                for (int j = i; j < D; ++j) {
                    const std::size_t idx = std::size_t(i) * D + std::size_t(j);
                    const double val = initCovs[ci][idx] / double(count);
                    initCovs[ci][idx] = val;
                    initCovs[ci][std::size_t(j) * D + std::size_t(i)] = val;
                }
            }
            if (!regularizeAndInvertCovariance(initCovs[ci], D, regularization,
                                               &inverses[ci], &logDets[ci])) {
                inverses[ci] = globalInverse;
                logDets[ci] = globalLogDet;
            }
        }
    }
    for (double& weight : weights) {
        weight /= weightSum;
    }

    GmmResult result;
    const double dimLogConst = 0.5 * double(D) * kLogTwoPi;
    const double minSupport = std::max(1.0, double(D) + 1.0);
    std::vector<double> logNormConst(static_cast<std::size_t>(k), 0.0);
    std::vector<double> nextNk(static_cast<std::size_t>(k), 0.0);
    std::vector<std::vector<double>> deltaSum(
        static_cast<std::size_t>(k), std::vector<double>(static_cast<std::size_t>(D), 0.0));
    std::vector<std::vector<double>> secondMoment(
        static_cast<std::size_t>(k),
        std::vector<double>(static_cast<std::size_t>(D) * std::size_t(D), 0.0));
    double previousMeanLogLik = 0.0;

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        for (int c = 0; c < k; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            logNormConst[ci] = std::log(weights[ci]) - 0.5 * logDets[ci] - dimLogConst;
            nextNk[ci] = 0.0;
            std::fill(deltaSum[ci].begin(), deltaSum[ci].end(), 0.0);
            std::fill(secondMoment[ci].begin(), secondMoment[ci].end(), 0.0);
        }

        double totalLogLikelihood = 0.0;
        double worstPixelLogLik = std::numeric_limits<double>::max();
        int worstPixelIndex = validIndices[0];

        // 融合 E 步（Log-Sum-Exp 对数后验责任度）与移位中心 M 步线程私有散度/均值累加。
#ifdef _OPENMP
#pragma omp parallel if (validSigned >= 2048)
        {
            double localLogProb[kMaxClasses];
            std::vector<double> localNk(static_cast<std::size_t>(k), 0.0);
            std::vector<double> localDeltaSum(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
            std::vector<double> localSecondMoment(
                static_cast<std::size_t>(k) * std::size_t(D) * std::size_t(D), 0.0);
            double localTotalLogLik = 0.0;
            double localWorstLogLik = std::numeric_limits<double>::max();
            int localWorstIndex = validIndices[0];

#pragma omp for schedule(static)
            for (std::ptrdiff_t p = 0; p < validSigned; ++p) {
                const int index = validIndices[static_cast<std::size_t>(p)];
                double pixel[kMaxDimension];
                for (int d = 0; d < D; ++d) {
                    pixel[d] = data.at(d, index);
                }
                double maxLogProb = -std::numeric_limits<double>::max();
                for (int c = 0; c < k; ++c) {
                    const std::size_t ci = static_cast<std::size_t>(c);
                    const double maha = gmmMahalanobis(pixel, means[ci], inverses[ci], D);
                    const double lp = logNormConst[ci] - 0.5 * maha;
                    localLogProb[c] = lp;
                    if (lp > maxLogProb) {
                        maxLogProb = lp;
                    }
                }
                double sumExp = 0.0;
                for (int c = 0; c < k; ++c) {
                    sumExp += std::exp(localLogProb[c] - maxLogProb);
                }
                const double pixelLogLik = maxLogProb + std::log(sumExp);
                localTotalLogLik += pixelLogLik;
                if (pixelLogLik < localWorstLogLik) {
                    localWorstLogLik = pixelLogLik;
                    localWorstIndex = index;
                }

                const double invSumExp = 1.0 / sumExp;
                for (int c = 0; c < k; ++c) {
                    const std::size_t ci = static_cast<std::size_t>(c);
                    const double gamma = std::exp(localLogProb[c] - maxLogProb) * invSumExp;
                    if (gamma <= 0.0) {
                        continue;
                    }
                    localNk[ci] += gamma;
                    double diff[kMaxDimension];
                    double* dSum = localDeltaSum.data() + ci * std::size_t(D);
                    const double* meanPtr = means[ci].data();
                    for (int d = 0; d < D; ++d) {
                        diff[d] = pixel[d] - meanPtr[d];
                        dSum[d] += gamma * diff[d];
                    }
                    double* sMom =
                        localSecondMoment.data() + ci * std::size_t(D) * std::size_t(D);
                    for (int i = 0; i < D; ++i) {
                        const double weightedI = gamma * diff[i];
                        for (int j = i; j < D; ++j) {
                            sMom[std::size_t(i) * D + std::size_t(j)] += weightedI * diff[j];
                        }
                    }
                }
            }

#pragma omp critical
            {
                totalLogLikelihood += localTotalLogLik;
                if (localWorstLogLik < worstPixelLogLik ||
                    (localWorstLogLik == worstPixelLogLik && localWorstIndex < worstPixelIndex)) {
                    worstPixelLogLik = localWorstLogLik;
                    worstPixelIndex = localWorstIndex;
                }
                for (int c = 0; c < k; ++c) {
                    const std::size_t ci = static_cast<std::size_t>(c);
                    nextNk[ci] += localNk[ci];
                    for (int d = 0; d < D; ++d) {
                        deltaSum[ci][static_cast<std::size_t>(d)] +=
                            localDeltaSum[ci * std::size_t(D) + std::size_t(d)];
                    }
                    const double* sMom =
                        localSecondMoment.data() + ci * std::size_t(D) * std::size_t(D);
                    for (int i = 0; i < D; ++i) {
                        for (int j = i; j < D; ++j) {
                            const std::size_t idx = std::size_t(i) * D + std::size_t(j);
                            secondMoment[ci][idx] += sMom[idx];
                        }
                    }
                }
            }
        }
#else
        double localLogProb[kMaxClasses];
        for (int index : validIndices) {
            double pixel[kMaxDimension];
            for (int d = 0; d < D; ++d) {
                pixel[d] = data.at(d, index);
            }
            double maxLogProb = -std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                const double maha = gmmMahalanobis(pixel, means[ci], inverses[ci], D);
                localLogProb[c] = logNormConst[ci] - 0.5 * maha;
                if (localLogProb[c] > maxLogProb) {
                    maxLogProb = localLogProb[c];
                }
            }
            double sumExp = 0.0;
            for (int c = 0; c < k; ++c) {
                sumExp += std::exp(localLogProb[c] - maxLogProb);
            }
            const double pixelLogLik = maxLogProb + std::log(sumExp);
            totalLogLikelihood += pixelLogLik;
            if (pixelLogLik < worstPixelLogLik) {
                worstPixelLogLik = pixelLogLik;
                worstPixelIndex = index;
            }

            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                const double gamma = std::exp(localLogProb[c] - maxLogProb) / sumExp;
                if (gamma <= 0.0) {
                    continue;
                }
                nextNk[ci] += gamma;
                double diff[kMaxDimension];
                for (int d = 0; d < D; ++d) {
                    diff[d] = pixel[d] - means[ci][static_cast<std::size_t>(d)];
                    deltaSum[ci][static_cast<std::size_t>(d)] += gamma * diff[d];
                }
                for (int i = 0; i < D; ++i) {
                    const double weightedI = gamma * diff[i];
                    for (int j = i; j < D; ++j) {
                        secondMoment[ci][std::size_t(i) * D + std::size_t(j)] +=
                            weightedI * diff[j];
                    }
                }
            }
        }
#endif

        double nextWeightSum = 0.0;
        for (int c = 0; c < k; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            if (nextNk[ci] < minSupport) {
                for (int d = 0; d < D; ++d) {
                    means[ci][static_cast<std::size_t>(d)] = data.at(d, worstPixelIndex);
                }
                inverses[ci] = globalInverse;
                logDets[ci] = globalLogDet;
                weights[ci] = 1.0 / double(k);
                nextWeightSum += weights[ci];
                continue;
            }

            const double nk = nextNk[ci];
            weights[ci] = std::max(nk / double(validCount), 1e-6);
            nextWeightSum += weights[ci];
            double shift[kMaxDimension];
            for (int d = 0; d < D; ++d) {
                shift[d] = deltaSum[ci][static_cast<std::size_t>(d)] / nk;
                means[ci][static_cast<std::size_t>(d)] += shift[d];
            }
            std::vector<double> cov(static_cast<std::size_t>(D) * std::size_t(D), 0.0);
            for (int i = 0; i < D; ++i) {
                for (int j = i; j < D; ++j) {
                    const std::size_t idx = std::size_t(i) * D + std::size_t(j);
                    const double value = secondMoment[ci][idx] / nk - shift[i] * shift[j];
                    cov[idx] = value;
                    cov[std::size_t(j) * D + std::size_t(i)] = value;
                }
            }
            if (!regularizeAndInvertCovariance(cov, D, regularization,
                                               &inverses[ci], &logDets[ci])) {
                inverses[ci] = globalInverse;
                logDets[ci] = globalLogDet;
            }
        }
        for (double& weight : weights) {
            weight /= nextWeightSum;
        }

        const double meanLogLik = totalLogLikelihood / double(validCount);
        const double delta = (iteration > 0) ? std::fabs(meanLogLik - previousMeanLogLik) : 0.0;
        previousMeanLogLik = meanLogLik;
        result.iterations = iteration + 1;
        result.finalLogLikelihood = totalLogLikelihood;
        result.finalDelta = delta;
        checkProgress(progress,
                      initEnd + (to - initEnd) * (double(iteration + 1) / double(maxIterations)));
        if (iteration > 0 && delta <= tolerance) {
            result.converged = true;
            break;
        }
    }

    for (int c = 0; c < k; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        logNormConst[ci] = std::log(weights[ci]) - 0.5 * logDets[ci] - dimLogConst;
    }
    result.labels.assign(static_cast<std::size_t>(pixelTotal), 0);
    std::vector<int> counts(static_cast<std::size_t>(k), 0);
    std::vector<double> meanMaxPosterior(static_cast<std::size_t>(k), 0.0);
    double finalLogLik = 0.0;

#ifdef _OPENMP
#pragma omp parallel if (validSigned >= 2048)
    {
        double localLogProb[kMaxClasses];
        std::vector<int> localCounts(static_cast<std::size_t>(k), 0);
        std::vector<double> localMaxPost(static_cast<std::size_t>(k), 0.0);
        double localFinalLogLik = 0.0;

#pragma omp for schedule(static)
        for (std::ptrdiff_t p = 0; p < validSigned; ++p) {
            const int index = validIndices[static_cast<std::size_t>(p)];
            double pixel[kMaxDimension];
            for (int d = 0; d < D; ++d) {
                pixel[d] = data.at(d, index);
            }
            int bestClass = 0;
            double maxLogProb = -std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                const double maha = gmmMahalanobis(pixel, means[ci], inverses[ci], D);
                const double lp = logNormConst[ci] - 0.5 * maha;
                localLogProb[c] = lp;
                if (lp > maxLogProb) {
                    maxLogProb = lp;
                    bestClass = c;
                }
            }
            double sumExp = 0.0;
            for (int c = 0; c < k; ++c) {
                sumExp += std::exp(localLogProb[c] - maxLogProb);
            }
            localFinalLogLik += maxLogProb + std::log(sumExp);
            const double maxPosterior = 1.0 / sumExp;
            const std::size_t bestIdx = static_cast<std::size_t>(bestClass);
            result.labels[static_cast<std::size_t>(index)] = bestClass + 1;
            ++localCounts[bestIdx];
            localMaxPost[bestIdx] += maxPosterior;
        }

#pragma omp critical
        {
            finalLogLik += localFinalLogLik;
            for (int c = 0; c < k; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                counts[ci] += localCounts[ci];
                meanMaxPosterior[ci] += localMaxPost[ci];
            }
        }
    }
#else
    double localLogProb[kMaxClasses];
    for (int index : validIndices) {
        double pixel[kMaxDimension];
        for (int d = 0; d < D; ++d) {
            pixel[d] = data.at(d, index);
        }
        int bestClass = 0;
        double maxLogProb = -std::numeric_limits<double>::max();
        for (int c = 0; c < k; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            const double maha = gmmMahalanobis(pixel, means[ci], inverses[ci], D);
            localLogProb[c] = logNormConst[ci] - 0.5 * maha;
            if (localLogProb[c] > maxLogProb) {
                maxLogProb = localLogProb[c];
                bestClass = c;
            }
        }
        double sumExp = 0.0;
        for (int c = 0; c < k; ++c) {
            sumExp += std::exp(localLogProb[c] - maxLogProb);
        }
        finalLogLik += maxLogProb + std::log(sumExp);
        const double maxPosterior = 1.0 / sumExp;
        const std::size_t bestIdx = static_cast<std::size_t>(bestClass);
        result.labels[static_cast<std::size_t>(index)] = bestClass + 1;
        ++counts[bestIdx];
        meanMaxPosterior[bestIdx] += maxPosterior;
    }
#endif

    result.finalLogLikelihood = finalLogLik;
    for (int c = 0; c < k; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        if (counts[ci] > 0) {
            meanMaxPosterior[ci] /= double(counts[ci]);
        }
    }

    std::vector<double> flatCenters(static_cast<std::size_t>(k) * std::size_t(D), 0.0);
    for (int c = 0; c < k; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        for (int d = 0; d < D; ++d) {
            flatCenters[ci * std::size_t(D) + std::size_t(d)] =
                means[ci][static_cast<std::size_t>(d)];
        }
    }
    const std::vector<int> order = buildClusterOrder(flatCenters, k, D);
    std::vector<int> remap(static_cast<std::size_t>(k), 0);
    result.means.resize(static_cast<std::size_t>(k));
    result.weights.assign(static_cast<std::size_t>(k), 0.0);
    result.meanMaxPosterior.assign(static_cast<std::size_t>(k), 0.0);
    for (int position = 0; position < k; ++position) {
        const std::size_t posIdx = static_cast<std::size_t>(position);
        const std::size_t oldIdx = static_cast<std::size_t>(order[posIdx]);
        remap[oldIdx] = position + 1;
        result.means[posIdx] = means[oldIdx];
        result.weights[posIdx] = weights[oldIdx];
        result.meanMaxPosterior[posIdx] = meanMaxPosterior[oldIdx];
    }
    result.counts.assign(static_cast<std::size_t>(k), 0);
    for (int& label : result.labels) {
        if (label > 0) {
            label = remap[static_cast<std::size_t>(label - 1)];
            ++result.counts[static_cast<std::size_t>(label - 1)];
        }
    }
    return result;
}

// --- 混淆矩阵与精度指标 ---

struct ConfusionMetrics {
    int total = 0;
    double overallAccuracy = 0.0;
    double expectedAgreement = 0.0;
    double kappa = 0.0;
    std::vector<int> rowSums;
    std::vector<int> columnSums;
    std::vector<double> producerAccuracy;
    std::vector<double> userAccuracy;
};

ConfusionMetrics computeConfusionMetrics(const std::vector<std::vector<int>>& matrix) {
    const int k = static_cast<int>(matrix.size());
    ConfusionMetrics metrics;
    metrics.rowSums.assign(static_cast<std::size_t>(k), 0);
    metrics.columnSums.assign(static_cast<std::size_t>(k), 0);
    metrics.producerAccuracy.assign(static_cast<std::size_t>(k), 0.0);
    metrics.userAccuracy.assign(static_cast<std::size_t>(k), 0.0);

    require(k >= 2, QStringLiteral("混淆矩阵至少需要两类。"));
    for (const auto& row : matrix) {
        require(static_cast<int>(row.size()) == k, QStringLiteral("混淆矩阵必须为方阵。"));
    }
    int diagonal = 0;
    for (int i = 0; i < k; ++i) {
        const std::size_t ri = static_cast<std::size_t>(i);
        for (int j = 0; j < k; ++j) {
            const std::size_t cj = static_cast<std::size_t>(j);
            const int count = matrix[ri][cj];
            require(count >= 0, QStringLiteral("混淆矩阵计数不能为负。"));
            metrics.rowSums[ri] += count;
            metrics.columnSums[cj] += count;
            metrics.total += count;
            if (i == j) {
                diagonal += count;
            }
        }
    }
    if (metrics.total <= 0) {
        return metrics;
    }

    metrics.overallAccuracy = double(diagonal) / metrics.total;
    double expected = 0.0;
    for (int i = 0; i < k; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        expected += double(metrics.rowSums[idx]) * double(metrics.columnSums[idx]) /
                    (double(metrics.total) * metrics.total);
    }
    metrics.expectedAgreement = expected;
    metrics.kappa = (expected < 1.0 - 1e-12)
        ? (metrics.overallAccuracy - expected) / (1.0 - expected)
        : 0.0;

    for (int c = 0; c < k; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        const int correct = matrix[ci][ci];
        metrics.producerAccuracy[ci] = (metrics.columnSums[ci] > 0)
            ? double(correct) / metrics.columnSums[ci]
            : 0.0;
        metrics.userAccuracy[ci] = (metrics.rowSums[ci] > 0)
            ? double(correct) / metrics.rowSums[ci]
            : 0.0;
    }
    return metrics;
}

// --- 两两可分离度与留一交叉验证 ---

struct SeparabilityResult {
    std::vector<std::vector<double>> jm;
    std::vector<std::vector<double>> bhattacharyya;
    ClassificationTable table;
    double minimumJm = std::numeric_limits<double>::max();
    double sumJm = 0.0;
    int pairCount = 0;
};

SeparabilityResult computePairwiseSeparability(const ClassStatistics& stats) {
    const int C = stats.classCount;
    const int D = stats.dimension;
    SeparabilityResult result;
    result.jm.assign(static_cast<std::size_t>(C),
                     std::vector<double>(static_cast<std::size_t>(C), 0.0));
    result.bhattacharyya.assign(static_cast<std::size_t>(C),
                                std::vector<double>(static_cast<std::size_t>(C), 0.0));
    result.table.title = QStringLiteral("可分离度");
    result.table.headers << QStringLiteral("类别对")
                         << QStringLiteral("样本数 i")
                         << QStringLiteral("样本数 j")
                         << QStringLiteral("Bhattacharyya 距离 B")
                         << QStringLiteral("JM 距离")
                         << QStringLiteral("可分性");

    for (int i = 0; i < C; ++i) {
        const std::size_t ii = static_cast<std::size_t>(i);
        for (int j = i + 1; j < C; ++j) {
            const std::size_t ji = static_cast<std::size_t>(j);
            std::vector<double> meanDifference(static_cast<std::size_t>(D), 0.0);
            for (int d = 0; d < D; ++d) {
                const std::size_t di = static_cast<std::size_t>(d);
                meanDifference[di] = stats.means[ii][di] - stats.means[ji][di];
            }

            std::vector<double> averageCovariance(
                static_cast<std::size_t>(D) * std::size_t(D), 0.0);
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    const std::size_t idx = std::size_t(r) * D + std::size_t(c);
                    averageCovariance[idx] =
                        0.5 * (stats.covariances[ii][idx] + stats.covariances[ji][idx]);
                }
            }

            std::vector<double> averageInverse;
            double averageLogDet = 0.0;
            require(invertMatrix(averageCovariance, D, &averageInverse, &averageLogDet),
                    QStringLiteral("类别 %1 与 %2 的平均协方差不可逆。").arg(i + 1).arg(j + 1));

            double quadratic = 0.0;
            for (int r = 0; r < D; ++r) {
                double sum = 0.0;
                for (int c = 0; c < D; ++c) {
                    const std::size_t idx = std::size_t(r) * D + std::size_t(c);
                    sum += averageInverse[idx] * meanDifference[static_cast<std::size_t>(c)];
                }
                quadratic += meanDifference[static_cast<std::size_t>(r)] * sum;
            }
            const double determinantTerm = 0.5 * (averageLogDet -
                0.5 * (stats.logDeterminants[ii] + stats.logDeterminants[ji]));
            const double B = 0.125 * quadratic + determinantTerm;
            const double jmValue = std::sqrt(2.0 * (1.0 - std::exp(-B)));

            result.bhattacharyya[ii][ji] = B;
            result.bhattacharyya[ji][ii] = B;
            result.jm[ii][ji] = jmValue;
            result.jm[ji][ii] = jmValue;
            result.minimumJm = std::min(result.minimumJm, jmValue);
            result.sumJm += jmValue;
            ++result.pairCount;

            std::vector<QString> row;
            row.push_back(QStringLiteral("%1–%2").arg(i + 1).arg(j + 1));
            row.push_back(QString::number(stats.counts[ii]));
            row.push_back(QString::number(stats.counts[ji]));
            row.push_back(formatDecimal(B, 4));
            row.push_back(formatDecimal(jmValue, 4));
            row.push_back(gradeForJm(jmValue));
            result.table.rows.push_back(std::move(row));
        }
    }
    return result;
}

std::vector<std::vector<int>> runLeaveOneOutValidation(
    const SampleData& samples, const ClassStatistics& stats,
    const std::function<bool(double)>& progress) {
    const int C = stats.classCount;
    const int D = stats.dimension;
    std::vector<std::vector<int>> confusion(
        static_cast<std::size_t>(C),
        std::vector<int>(static_cast<std::size_t>(C), 0));

    for (int c = 0; c < C; ++c) {
        const std::size_t ci = static_cast<std::size_t>(c);
        const auto& pixels = samples.pixels[ci];
        const int N = stats.counts[ci];
        const int stride = std::max(1, (N + kMaxLooPerClass - 1) / kMaxLooPerClass);

        for (int p = 0; p < N; p += stride) {
            const double* x = pixels.data() + std::size_t(p) * D;
            const double* mean = stats.means[ci].data();

            std::vector<double> adjustedMean(static_cast<std::size_t>(D), 0.0);
            for (int d = 0; d < D; ++d) {
                adjustedMean[static_cast<std::size_t>(d)] =
                    (double(N) * mean[d] - x[d]) / double(N - 1);
            }
            std::vector<double> covariance(static_cast<std::size_t>(D) * std::size_t(D), 0.0);
            for (int r = 0; r < D; ++r) {
                for (int col = 0; col < D; ++col) {
                    const double dr = x[r] - mean[r];
                    const double dc = x[col] - mean[col];
                    const std::size_t idx = std::size_t(r) * D + std::size_t(col);
                    covariance[idx] =
                        (stats.scatters[ci][idx] - double(N) / double(N - 1) * dr * dc) /
                        double(N - 2);
                }
                covariance[std::size_t(r) * D + std::size_t(r)] += stats.regularizations[ci];
            }

            std::vector<double> adjustedInverse;
            double adjustedLogDet = 0.0;
            require(invertMatrix(covariance, D, &adjustedInverse, &adjustedLogDet),
                    QStringLiteral("留一交叉验证中类别 %1 的协方差不可逆。").arg(c + 1));

            int bestClass = 0;
            double best = -std::numeric_limits<double>::max();
            const int totalAfter = stats.total - 1;
            for (int k = 0; k < C; ++k) {
                const std::size_t ki = static_cast<std::size_t>(k);
                const auto& inverse = (k == c) ? adjustedInverse : stats.inverses[ki];
                const auto& meanK = (k == c) ? adjustedMean : stats.means[ki];
                const double logDet = (k == c) ? adjustedLogDet : stats.logDeterminants[ki];
                const double prior = double(stats.counts[ki] - (k == c ? 1 : 0)) / totalAfter;
                double mahalanobis = 0.0;
                for (int r = 0; r < D; ++r) {
                    const double diffR = x[r] - meanK[static_cast<std::size_t>(r)];
                    if (diffR == 0.0) {
                        continue;
                    }
                    double sum = 0.0;
                    for (int col = 0; col < D; ++col) {
                        const std::size_t idx = std::size_t(r) * D + std::size_t(col);
                        sum += inverse[idx] * (x[col] - meanK[static_cast<std::size_t>(col)]);
                    }
                    mahalanobis += diffR * sum;
                }
                const double value = std::log(prior) - 0.5 * logDet - 0.5 * mahalanobis;
                if (value > best) {
                    best = value;
                    bestClass = k;
                }
            }
            ++confusion[static_cast<std::size_t>(bestClass)][ci];
        }
        checkProgress(progress, 0.45 + 0.5 * (double(c + 1) / C));
    }
    return confusion;
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

QString classificationMethodName(ClassificationMethod method) {
    switch (method) {
    case ClassificationMethod::KMeans:
        return QStringLiteral("K 均值聚类");
    case ClassificationMethod::Isodata:
        return QStringLiteral("ISODATA 聚类");
    case ClassificationMethod::Gmm:
        return QStringLiteral("高斯混合模型聚类（GMM）");
    case ClassificationMethod::MaximumLikelihood:
        return QStringLiteral("最大似然监督分类");
    }
    return QStringLiteral("分类");
}

bool pointInPolygon(const std::vector<QPointF>& vertices, double px, double py) {
    const std::size_t n = vertices.size();
    if (n < 3) {
        return false;
    }
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xi = vertices[i].x();
        const double yi = vertices[i].y();
        const double xj = vertices[j].x();
        const double yj = vertices[j].y();
        const bool crossesY = (yi > py) != (yj > py);
        if (crossesY) {
            const double intersectX = (xj - xi) * (py - yi) / (yj - yi) + xi;
            if (px < intersectX) {
                inside = !inside;
            }
        }
    }
    return inside;
}

int estimateRegionSamples(const TrainingRegion& region, int imageWidth, int imageHeight, int stride) {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (!clippedRegionBounds(region, imageWidth, imageHeight, &x0, &y0, &x1, &y1)) {
        return 0;
    }
    const int step = std::max(stride, 1);
    if (!region.isPolygon()) {
        const int columns = (x1 - x0 + step - 1) / step;
        const int rows = (y1 - y0 + step - 1) / step;
        return columns * rows;
    }
    int count = 0;
    for (int y = y0; y < y1; y += step) {
        const double py = double(y) + 0.5;
        for (int x = x0; x < x1; x += step) {
            if (pointInPolygon(region.vertices, double(x) + 0.5, py)) {
                ++count;
            }
        }
    }
    return count;
}

bool classifyRaster(const QString& input, const QString& output, const ClassificationOptions& options,
                    ClassificationReport* report, QString* error,
                    const std::function<bool(double)>& progress) {
    try {
        require(!input.trimmed().isEmpty(), QStringLiteral("输入影像为空。"));
        validateOutputPath(input, output, QStringLiteral("输出路径"));
        Dataset source = openReadOnly(input);
        require(source != nullptr, lastError(QStringLiteral("打开输入影像")));
        const std::vector<int> bands = normalizedBands(options.bands, source->GetRasterCount());
        ClassificationOptions effective = options;
        effective.bands = bands;
        require(effective.clusterCount >= 2 && effective.clusterCount <= kMaxClasses,
                QStringLiteral("聚类数必须在 2..%1 之间。").arg(kMaxClasses));
        require(effective.maxIterations >= 1 && effective.maxIterations <= 10000,
                QStringLiteral("最大迭代次数必须在 1..10000 之间。"));
        require(effective.tolerance > 0.0 && std::isfinite(effective.tolerance),
                QStringLiteral("收敛容差必须是大于 0 的有限数。"));
        require(effective.sampleStride >= 1 && effective.sampleStride <= 32,
                QStringLiteral("采样步长必须在 1..32 之间。"));

        RasterData data = readBands(source.get(), bands, progress, 0.0, 0.25);
        ClassificationReport local;
        std::vector<int> labels(static_cast<std::size_t>(data.pixelCount()), 0);

        if (effective.method == ClassificationMethod::MaximumLikelihood) {
            SampleData samples =
                collectSamples(data, effective.trainingRegions, effective.sampleStride);
            checkProgress(progress, 0.30);
            ClassStatistics stats = computeStatistics(samples, effective.covarianceRegularization);
            checkProgress(progress, 0.35);

            const int dimension = data.bandCount;
            const int total = data.pixelCount();
            const int chunkSize = progress ? std::max(4096, total / 16) : std::max(1, total);
            std::vector<int> counts(static_cast<std::size_t>(stats.classCount), 0);

            for (int start = 0; start < total; start += chunkSize) {
                const int end = std::min(total, start + chunkSize);
#ifdef _OPENMP
#pragma omp parallel if (end - start >= 4096)
                {
                    std::vector<int> localCounts(static_cast<std::size_t>(stats.classCount), 0);
#pragma omp for schedule(static)
                    for (int index = start; index < end; ++index) {
                        const std::size_t pixelIdx = static_cast<std::size_t>(index);
                        if (!data.valid[pixelIdx]) {
                            continue;
                        }
                        double pixel[kMaxDimension];
                        for (int d = 0; d < dimension; ++d) {
                            pixel[d] = data.at(d, index);
                        }
                        int bestClass = 0;
                        double best = -std::numeric_limits<double>::max();
                        for (int c = 0; c < stats.classCount; ++c) {
                            const double value = discriminant(stats, c, pixel);
                            if (value > best) {
                                best = value;
                                bestClass = c;
                            }
                        }
                        labels[pixelIdx] = bestClass + 1;
                        ++localCounts[static_cast<std::size_t>(bestClass)];
                    }
#pragma omp critical
                    {
                        for (int c = 0; c < stats.classCount; ++c) {
                            counts[static_cast<std::size_t>(c)] +=
                                localCounts[static_cast<std::size_t>(c)];
                        }
                    }
                }
#else
                for (int index = start; index < end; ++index) {
                    const std::size_t pixelIdx = static_cast<std::size_t>(index);
                    if (!data.valid[pixelIdx]) {
                        continue;
                    }
                    double pixel[kMaxDimension];
                    for (int d = 0; d < dimension; ++d) {
                        pixel[d] = data.at(d, index);
                    }
                    int bestClass = 0;
                    double best = -std::numeric_limits<double>::max();
                    for (int c = 0; c < stats.classCount; ++c) {
                        const double value = discriminant(stats, c, pixel);
                        if (value > best) {
                            best = value;
                            bestClass = c;
                        }
                    }
                    labels[pixelIdx] = bestClass + 1;
                    ++counts[static_cast<std::size_t>(bestClass)];
                }
#endif
                if (progress) {
                    checkProgress(progress, 0.35 + 0.55 * (double(end) / std::max(1, total)));
                }
            }

            std::vector<std::vector<double>> means(static_cast<std::size_t>(stats.classCount));
            std::vector<double> priors(static_cast<std::size_t>(stats.classCount), 0.0);
            for (int c = 0; c < stats.classCount; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                means[ci] = stats.means[ci];
                priors[ci] = std::exp(stats.logPriors[ci]);
            }
            fillClassificationReport(&local, effective.method, effective, data, means, counts,
                                     &stats.counts, &priors, nullptr, 0, 0.0, true);
            writeClassifiedRaster(input, source.get(), output, data, labels, effective,
                                  stats.classCount, progress, 0.92, 1.0);
        } else if (effective.method == ClassificationMethod::KMeans) {
            ClusteringResult result =
                runKMeans(data, effective.clusterCount, effective.maxIterations,
                          effective.tolerance, progress, 0.25, 0.90);
            labels = result.labels;
            const auto means = unpackCenters(result.centers, effective.clusterCount, data.bandCount);
            fillClassificationReport(&local, effective.method, effective, data, means, result.counts,
                                     nullptr, nullptr, nullptr, result.iterations, result.finalShift,
                                     result.converged);
            writeClassifiedRaster(input, source.get(), output, data, labels, effective,
                                  effective.clusterCount, progress, 0.92, 1.0);
        } else if (effective.method == ClassificationMethod::Gmm) {
            GmmResult result =
                runGmm(data, effective.clusterCount, effective.maxIterations,
                       effective.tolerance, effective.covarianceRegularization,
                       progress, 0.25, 0.90);
            labels = result.labels;
            fillClassificationReport(&local, effective.method, effective, data, result.means,
                                     result.counts, nullptr, &result.weights,
                                     &result.meanMaxPosterior, result.iterations,
                                     result.finalDelta, result.converged,
                                     &result.finalLogLikelihood);
            writeClassifiedRaster(input, source.get(), output, data, labels, effective,
                                  effective.clusterCount, progress, 0.92, 1.0);
        } else {
            IsodataResult result = runIsodata(data, effective, progress, 0.25, 0.90);
            labels = result.labels;
            const auto means = unpackCenters(result.centers, result.clusterCount, data.bandCount);
            const QString dynSummary = QStringLiteral("分裂 %1 次、合并 %2 次、删过小类 %3 次")
                                           .arg(result.splitCount)
                                           .arg(result.mergeCount)
                                           .arg(result.discardCount);
            fillClassificationReport(&local, effective.method, effective, data, means,
                                     result.counts, nullptr, nullptr, &result.maxStdDevs,
                                     result.iterations, result.finalShift, result.converged,
                                     nullptr, dynSummary);
            writeClassifiedRaster(input, source.get(), output, data, labels, effective,
                                  result.clusterCount, progress, 0.92, 1.0);
        }

        if (report) {
            *report = local;
        }
        return true;
    } catch (const Failure& failure) {
        if (error) {
            *error = QString::fromUtf8(failure.what());
        }
        return false;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QStringLiteral("分类异常：%1").arg(QString::fromUtf8(exception.what()));
        }
        return false;
    }
}

bool evaluateTrainingSamples(const QString& input, const ClassificationOptions& options,
                             ClassificationReport* report, QString* error,
                             const std::function<bool(double)>& progress) {
    try {
        require(!input.trimmed().isEmpty(), QStringLiteral("输入影像为空。"));
        Dataset source = openReadOnly(input);
        require(source != nullptr, lastError(QStringLiteral("打开输入影像")));
        const std::vector<int> bands = normalizedBands(options.bands, source->GetRasterCount());
        ClassificationOptions effective = options;
        effective.bands = bands;
        require(effective.covarianceRegularization >= 0.0 &&
                    effective.covarianceRegularization <= 10.0,
                QStringLiteral("协方差正则化系数必须在 0..10 之间。"));

        SampleData samples = collectSamplesFromDataset(
            source.get(), bands, effective.trainingRegions,
            effective.sampleStride, progress, 0.0, 0.30);
        ClassStatistics stats = computeStatistics(samples, effective.covarianceRegularization);
        checkProgress(progress, 0.35);

        const int C = stats.classCount;
        const int D = stats.dimension;

        SeparabilityResult separability = computePairwiseSeparability(stats);
        checkProgress(progress, 0.45);

        const std::vector<std::vector<int>> confusion =
            runLeaveOneOutValidation(samples, stats, progress);
        const ConfusionMetrics metrics = computeConfusionMetrics(confusion);

        ClassificationTable meanTable;
        meanTable.title = QStringLiteral("类别统计");
        meanTable.headers << QStringLiteral("类别") << QStringLiteral("训练样本")
                          << QStringLiteral("先验概率");
        for (int b = 0; b < D; ++b) {
            meanTable.headers << QStringLiteral("B%1 均值").arg(bands[static_cast<std::size_t>(b)]);
        }
        for (int c = 0; c < C; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            std::vector<QString> row;
            row.push_back(QStringLiteral("类别 %1").arg(c + 1));
            row.push_back(QString::number(stats.counts[ci]));
            row.push_back(formatDecimal(std::exp(stats.logPriors[ci]), 4));
            for (int d = 0; d < D; ++d) {
                row.push_back(formatDecimal(stats.means[ci][static_cast<std::size_t>(d)], 3));
            }
            meanTable.rows.push_back(std::move(row));
        }

        ClassificationTable confusionTable;
        confusionTable.title = QStringLiteral("混淆矩阵");
        confusionTable.headers << QStringLiteral("分类 \\ 参考");
        for (int c = 0; c < C; ++c) {
            confusionTable.headers << QStringLiteral("参考 %1").arg(c + 1);
        }
        confusionTable.headers << QStringLiteral("行合计");
        for (int i = 0; i < C; ++i) {
            const std::size_t ri = static_cast<std::size_t>(i);
            std::vector<QString> row;
            row.push_back(QStringLiteral("分类 %1").arg(i + 1));
            for (int j = 0; j < C; ++j) {
                row.push_back(QString::number(confusion[ri][static_cast<std::size_t>(j)]));
            }
            row.push_back(QString::number(metrics.rowSums[ri]));
            confusionTable.rows.push_back(std::move(row));
        }
        std::vector<QString> totalRow;
        totalRow.push_back(QStringLiteral("列合计"));
        for (int c = 0; c < C; ++c) {
            totalRow.push_back(QString::number(metrics.columnSums[static_cast<std::size_t>(c)]));
        }
        totalRow.push_back(QString::number(metrics.total));
        confusionTable.rows.push_back(std::move(totalRow));

        ClassificationTable accuracyTable;
        accuracyTable.title = QStringLiteral("精度指标");
        accuracyTable.headers << QStringLiteral("类别") << QStringLiteral("参考样本")
                              << QStringLiteral("分类样本") << QStringLiteral("生产者精度 PA")
                              << QStringLiteral("用户精度 UA") << QStringLiteral("漏分误差")
                              << QStringLiteral("错分误差");
        for (int c = 0; c < C; ++c) {
            const std::size_t ci = static_cast<std::size_t>(c);
            std::vector<QString> row;
            row.push_back(QStringLiteral("类别 %1").arg(c + 1));
            row.push_back(QString::number(metrics.columnSums[ci]));
            row.push_back(QString::number(metrics.rowSums[ci]));
            row.push_back(formatPercent(metrics.producerAccuracy[ci]));
            row.push_back(formatPercent(metrics.userAccuracy[ci]));
            row.push_back(formatPercent(1.0 - metrics.producerAccuracy[ci]));
            row.push_back(formatPercent(1.0 - metrics.userAccuracy[ci]));
            accuracyTable.rows.push_back(std::move(row));
        }

        ClassificationTable overallTable;
        overallTable.title = QStringLiteral("总体精度");
        overallTable.headers << QStringLiteral("指标") << QStringLiteral("数值");
        overallTable.rows.push_back(
            {QStringLiteral("总体精度 OA"), formatPercent(metrics.overallAccuracy)});
        overallTable.rows.push_back(
            {QStringLiteral("Kappa 系数"), formatDecimal(metrics.kappa, 4)});
        overallTable.rows.push_back(
            {QStringLiteral("Kappa 分级"), gradeForKappa(metrics.kappa)});
        overallTable.rows.push_back(
            {QStringLiteral("期望一致率 Pe"), formatDecimal(metrics.expectedAgreement, 4)});
        overallTable.rows.push_back(
            {QStringLiteral("参与评价像元"), QString::number(metrics.total)});

        ClassificationReport local;
        local.methodName = QStringLiteral("训练样本可分离度与混淆矩阵");
        local.classCount = C;
        local.validPixels = metrics.total;
        local.overallAccuracy = metrics.overallAccuracy;
        local.kappa = metrics.kappa;
        local.separability = separability.jm;
        local.tables = {meanTable, separability.table, confusionTable, accuracyTable, overallTable};

        const double meanJm = (separability.pairCount > 0)
            ? separability.sumJm / separability.pairCount
            : 0.0;
        const QString minPairLabel = findMinJmPairLabel(separability.jm, separability.minimumJm);
        QStringList lines;
        lines << QStringLiteral("# 训练样本可分离度与混淆矩阵评价");
        lines << QString();
        lines << QStringLiteral("- 输入影像：%1").arg(input);
        lines << QStringLiteral("- 参与波段：%1（%2 维特征）")
                     .arg(joinInts(bands, QStringLiteral(", ")))
                     .arg(D);
        lines << QStringLiteral("- 类别数：%1；每类训练像元：%2")
                     .arg(C)
                     .arg(joinInts(stats.counts, QStringLiteral(" / ")));
        lines << QStringLiteral("- 协方差正则化：λ = %1（Σ' = Σ + λ·平均方差·I）")
                     .arg(formatDecimal(effective.covarianceRegularization, 4));
        lines << QStringLiteral("- 混淆矩阵：留一交叉验证，行=分类、列=参考；每类最多取 %1 个"
                                "像元计算，PA=x_ii/列和，UA=x_ii/行和。")
                     .arg(kMaxLooPerClass);
        lines << QString();
        lines << QStringLiteral("## 类别统计");
        lines << markdownTable(meanTable.headers, meanTable.rows);
        lines << QString();
        lines << QStringLiteral("## 可分离度");
        lines << QStringLiteral("Bhattacharyya 距离 B 与 JM = sqrt(2(1-exp(-B)))；JM 取值 0..√2，"
                                "越大越可分，分级阈值：≥1.30 良好、0.90–1.30 中等、<0.90 较差。");
        lines << markdownTable(separability.table.headers, separability.table.rows);
        lines << QStringLiteral("最小 JM = %1（%2）；平均 JM = %3；按最小值评估的类别可分性：%4。")
                     .arg(formatDecimal(separability.minimumJm, 4))
                     .arg(minPairLabel)
                     .arg(formatDecimal(meanJm, 4))
                     .arg(gradeForJm(separability.minimumJm));
        lines << QString();
        lines << QStringLiteral("## 混淆矩阵（行=分类，列=参考）");
        lines << markdownTable(confusionTable.headers, confusionTable.rows);
        lines << QString();
        lines << QStringLiteral("## 精度");
        lines << QStringLiteral("总体精度 OA = %1；Kappa = %2（%3）；期望一致率 Pe = %4。")
                     .arg(formatPercent(metrics.overallAccuracy),
                          formatDecimal(metrics.kappa, 4),
                          gradeForKappa(metrics.kappa),
                          formatDecimal(metrics.expectedAgreement, 4));
        lines << markdownTable(accuracyTable.headers, accuracyTable.rows);
        lines << markdownTable(overallTable.headers, overallTable.rows);
        lines << QString();
        lines << QStringLiteral("说明：混淆矩阵来自训练样本的留一交叉验证，不是独立地面真值；"
                                "它衡量当前样本与最大似然判别规则的一致性，"
                                "精度数值用于相对比较，不直接等同于外业精度。");
        local.details = lines.join(QLatin1Char('\n'));
        local.summaryText =
            QStringLiteral("样本评价：%1 类，最小 JM = %2，平均 JM = %3；"
                           "留一交叉验证 OA = %4，Kappa = %5")
                .arg(C)
                .arg(formatDecimal(separability.minimumJm, 4))
                .arg(formatDecimal(meanJm, 4))
                .arg(formatPercent(metrics.overallAccuracy), formatDecimal(metrics.kappa, 4));

        if (report) {
            *report = local;
        }
        return true;
    } catch (const Failure& failure) {
        if (error) {
            *error = QString::fromUtf8(failure.what());
        }
        return false;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QStringLiteral("样本评价异常：%1").arg(QString::fromUtf8(exception.what()));
        }
        return false;
    }
}

// =========================================================================
// 五、内置合成数据自检
// =========================================================================

namespace {

bool writeSyntheticRaster(const QString& path, int width, int height, int bandCount,
                          const std::function<double(int x, int y, int band)>& value) {
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!driver) {
        return false;
    }
    GDALDataset* raw = driver->Create(
        path.toUtf8().constData(), width, height, bandCount, GDT_UInt16, nullptr);
    if (!raw) {
        return false;
    }
    Dataset dataset(raw, GDALClose);
    double transform[6] = {500000.0, 1.0, 0.0, 3300000.0, 0.0, -1.0};
    if (dataset->SetGeoTransform(transform) != CE_None) {
        return false;
    }
    OGRSpatialReference srs;
    if (srs.importFromEPSG(32648) != OGRERR_NONE) {
        return false;
    }
    srs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    if (dataset->SetSpatialRef(&srs) != CE_None) {
        return false;
    }

    std::vector<std::uint16_t> row(static_cast<std::size_t>(width));
    for (int band = 0; band < bandCount; ++band) {
        GDALRasterBand* rasterBand = dataset->GetRasterBand(band + 1);
        if (!rasterBand) {
            return false;
        }
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                row[static_cast<std::size_t>(x)] = static_cast<std::uint16_t>(value(x, y, band));
            }
            const CPLErr writeStatus = rasterBand->RasterIO(
                GF_Write, 0, y, width, 1, row.data(), width, 1, GDT_UInt16, 0, 0);
            if (writeStatus != CE_None) {
                return false;
            }
        }
        rasterBand->SetNoDataValue(0);
    }
    return dataset->FlushCache() == CE_None;
}

bool readLabels(const QString& path, int* width, int* height, std::vector<int>* labels) {
    Dataset dataset = openReadOnly(path);
    if (!dataset || dataset->GetRasterCount() != 1) {
        return false;
    }
    *width = dataset->GetRasterXSize();
    *height = dataset->GetRasterYSize();
    labels->assign(static_cast<std::size_t>(*width) * std::size_t(*height), 0);
    std::vector<std::uint8_t> row(static_cast<std::size_t>(*width), 0);
    for (int y = 0; y < *height; ++y) {
        const CPLErr readStatus = dataset->GetRasterBand(1)->RasterIO(
            GF_Read, 0, y, *width, 1, row.data(), *width, 1, GDT_Byte, 0, 0);
        if (readStatus != CE_None) {
            return false;
        }
        const std::size_t rowOffset = std::size_t(y) * std::size_t(*width);
        for (int x = 0; x < *width; ++x) {
            const std::size_t col = static_cast<std::size_t>(x);
            (*labels)[rowOffset + col] = row[col];
        }
    }
    return true;
}

} // namespace

bool classificationSelfTest(QString* details) {
    QStringList lines;
    bool ok = true;
    auto record = [&](const QString& name, bool passed, const QString& note = QString()) {
        const QString status = passed ? QStringLiteral("PASS") : QStringLiteral("FAIL");
        const QString suffix = note.isEmpty() ? QString() : QStringLiteral("：") + note;
        lines << QStringLiteral("%1 %2%3").arg(status, name, suffix);
        ok = passed && ok;
    };

    QTemporaryDir temporary;
    if (!temporary.isValid()) {
        if (details) {
            *details = QStringLiteral("FAIL 临时目录不可用");
        }
        return false;
    }

    const QString input = temporary.filePath(QStringLiteral("classification-input.tif"));
    const bool written = writeSyntheticRaster(input, 64, 64, 3, [](int x, int y, int) {
        if (x < 4 && y < 4) {
            return 0.0;
        }
        if (y < 32) {
            return (x < 32) ? 20.0 : 120.0;
        }
        return 220.0;
    });
    record(QStringLiteral("合成三波段影像写出"), written);

    if (written) {
        ClassificationOptions options;
        options.bands = {1, 2, 3};
        options.clusterCount = 3;
        options.maxIterations = 80;
        options.tolerance = 1e-6;
        ClassificationReport report;
        QString error;

        const QString kmeansOutput = temporary.filePath(QStringLiteral("kmeans.tif"));
        options.method = ClassificationMethod::KMeans;
        const bool kmeansOk = classifyRaster(input, kmeansOutput, options, &report, &error, nullptr);
        bool labelsOk = false;
        QString note = error;
        if (kmeansOk) {
            int width = 0;
            int height = 0;
            std::vector<int> labels;
            if (readLabels(kmeansOutput, &width, &height, &labels)) {
                const int left = labels[std::size_t(20) * 64 + 20];
                const int topRight = labels[std::size_t(20) * 64 + 40];
                const int bottom = labels[std::size_t(40) * 64 + 20];
                labelsOk = width == 64 && height == 64 &&
                           labels[std::size_t(0) * 64 + 0] == 0 &&
                           left > 0 && topRight > 0 && bottom > 0 &&
                           left != topRight && left != bottom && topRight != bottom &&
                           report.classCount == 3 && report.validPixels == 64 * 64 - 16;
                note = QStringLiteral("类别 %1/%2/%3，无效角 %4")
                           .arg(left)
                           .arg(topRight)
                           .arg(bottom)
                           .arg(labels[std::size_t(0) * 64 + 0]);
            } else {
                note = QStringLiteral("无法读取 K 均值结果");
            }
        }
        record(QStringLiteral("K 均值聚类标签与 NoData"), kmeansOk && labelsOk, note);

        options.method = ClassificationMethod::Isodata;
        options.clusterCount = 2;
        options.minClusters = 2;
        options.maxClusters = 6;
        options.minSamplesPerClass = 20;
        options.splitStdDev = 30.0;
        options.mergeDistance = 20.0;
        options.maxMergePairs = 2;
        options.tolerance = 1e-6;
        ClassificationReport isodataReport;
        const QString isodataOutput = temporary.filePath(QStringLiteral("isodata.tif"));
        const bool isodataOk =
            classifyRaster(input, isodataOutput, options, &isodataReport, &error, nullptr);
        bool isodataLabelsOk = false;
        QString isodataNote = error;
        if (isodataOk) {
            int width = 0;
            int height = 0;
            std::vector<int> labels;
            if (readLabels(isodataOutput, &width, &height, &labels)) {
                const int left = labels[std::size_t(20) * 64 + 20];
                const int topRight = labels[std::size_t(20) * 64 + 40];
                const int bottom = labels[std::size_t(40) * 64 + 20];
                const int nodata = labels[std::size_t(0) * 64 + 0];
                isodataLabelsOk = isodataReport.classCount == 3 && left > 0 && topRight > 0 &&
                                  bottom > 0 && left != topRight && left != bottom &&
                                  topRight != bottom && nodata == 0;
                isodataNote = QStringLiteral("初始 2 类动态分裂为 %1 类（%2/%3/%4，NoData=%5）")
                                  .arg(isodataReport.classCount)
                                  .arg(left)
                                  .arg(topRight)
                                  .arg(bottom)
                                  .arg(nodata);
            } else {
                isodataNote = QStringLiteral("无法读取 ISODATA 结果");
            }
        }
        record(QStringLiteral("ISODATA 动态分裂与 NoData"), isodataOk && isodataLabelsOk,
               isodataNote);
        options.clusterCount = 3;

        options.method = ClassificationMethod::Gmm;
        options.tolerance = 1e-6;
        options.covarianceRegularization = 0.01;
        ClassificationReport gmmReport;
        const QString gmmOutput = temporary.filePath(QStringLiteral("gmm.tif"));
        const bool gmmOk = classifyRaster(input, gmmOutput, options, &gmmReport, &error, nullptr);
        bool gmmLabelsOk = false;
        QString gmmNote = error;
        if (gmmOk) {
            int width = 0;
            int height = 0;
            std::vector<int> labels;
            if (readLabels(gmmOutput, &width, &height, &labels)) {
                const int left = labels[std::size_t(20) * 64 + 20];
                const int topRight = labels[std::size_t(20) * 64 + 40];
                const int bottom = labels[std::size_t(40) * 64 + 20];
                double weightSum = 0.0;
                double minimumPosterior = 1.0;
                for (const auto& table : gmmReport.tables) {
                    if (table.title != QStringLiteral("类别统计")) {
                        continue;
                    }
                    const int weightCol = table.headers.indexOf(QStringLiteral("混合权重 π"));
                    const int postCol = table.headers.indexOf(QStringLiteral("平均最大后验概率"));
                    for (const auto& row : table.rows) {
                        if (weightCol >= 0) {
                            weightSum += row[static_cast<std::size_t>(weightCol)].toDouble();
                        }
                        if (postCol >= 0) {
                            minimumPosterior = std::min(
                                minimumPosterior,
                                row[static_cast<std::size_t>(postCol)].toDouble());
                        }
                    }
                }
                gmmLabelsOk = width == 64 && height == 64 &&
                              labels[std::size_t(0) * 64 + 0] == 0 &&
                              left > 0 && topRight > 0 && bottom > 0 &&
                              left != topRight && left != bottom && topRight != bottom &&
                              gmmReport.classCount == 3 &&
                              gmmReport.validPixels == 64 * 64 - 16 &&
                              std::fabs(weightSum - 1.0) < 1e-3 &&
                              minimumPosterior > 0.99;
                gmmNote = QStringLiteral("类别 %1/%2/%3，权重和 %4，最小平均最大后验 %5")
                              .arg(left)
                              .arg(topRight)
                              .arg(bottom)
                              .arg(weightSum, 0, 'f', 4)
                              .arg(minimumPosterior, 0, 'f', 4);
            } else {
                gmmNote = QStringLiteral("无法读取 GMM 结果");
            }
        }
        record(QStringLiteral("GMM（EM）标签、权重与后验"), gmmOk && gmmLabelsOk, gmmNote);

        options.method = ClassificationMethod::MaximumLikelihood;
        options.trainingRegions = {{1, 4, 4, 20, 20}, {2, 36, 4, 20, 20}, {3, 4, 36, 20, 20}};
        ClassificationReport mlReport;
        const QString mlOutput = temporary.filePath(QStringLiteral("ml.tif"));
        const bool mlOk = classifyRaster(input, mlOutput, options, &mlReport, &error, nullptr);
        bool mlLabelsOk = false;
        QString mlNote = error;
        if (mlOk) {
            int width = 0;
            int height = 0;
            std::vector<int> labels;
            if (readLabels(mlOutput, &width, &height, &labels)) {
                const int left = labels[std::size_t(20) * 64 + 20];
                const int topRight = labels[std::size_t(20) * 64 + 40];
                const int bottom = labels[std::size_t(40) * 64 + 20];
                int wrong = 0;
                for (int y = 0; y < 64; ++y) {
                    for (int x = 0; x < 64; ++x) {
                        if (x < 4 && y < 4) {
                            continue;
                        }
                        const int expected = (y < 32) ? (x < 32 ? left : topRight) : bottom;
                        if (labels[std::size_t(y) * 64 + x] != expected) {
                            ++wrong;
                        }
                    }
                }
                mlLabelsOk = left > 0 && topRight > 0 && bottom > 0 &&
                             left != topRight && left != bottom && topRight != bottom &&
                             wrong == 0;
                mlNote = QStringLiteral("回代错误像元 %1，类别 %2/%3/%4")
                             .arg(wrong)
                             .arg(left)
                             .arg(topRight)
                             .arg(bottom);
            } else {
                mlNote = QStringLiteral("无法读取最大似然结果");
            }
        }
        record(QStringLiteral("最大似然分类回代"), mlOk && mlLabelsOk, mlNote);

        ClassificationOptions polyOptions = options;
        auto makePoly = [](int cls, std::vector<QPointF> pts) {
            TrainingRegion r;
            r.classIndex = cls;
            r.vertices = std::move(pts);
            return r;
        };
        polyOptions.trainingRegions = {
            makePoly(1, {{6, 6}, {26, 6}, {26, 18}, {14, 26}, {6, 20}}),
            makePoly(2, {{38, 6}, {58, 6}, {52, 26}, {38, 22}}),
            makePoly(3, {{8, 38}, {54, 38}, {46, 56}, {26, 46}, {12, 56}})
        };
        ClassificationReport polyMlReport;
        ClassificationReport polyEvalReport;
        const QString polyOutput = temporary.filePath(QStringLiteral("ml_poly.tif"));
        const bool polyMlOk = classifyRaster(input, polyOutput, polyOptions, &polyMlReport, &error, nullptr);
        const bool polyEvalOk = evaluateTrainingSamples(input, polyOptions, &polyEvalReport, &error, nullptr);
        bool polyLabelsOk = false;
        QString polyNote = error;
        if (polyMlOk && polyEvalOk) {
            int width = 0, height = 0;
            std::vector<int> labels;
            const int est0 = estimateRegionSamples(polyOptions.trainingRegions[0], 64, 64, 1);
            const int est2 = estimateRegionSamples(polyOptions.trainingRegions[2], 64, 64, 1);
            const bool concaveExcluded =
                !pointInPolygon(polyOptions.trainingRegions[2].vertices, 26.5, 53.5);
            if (readLabels(polyOutput, &width, &height, &labels)) {
                const int left = labels[std::size_t(20) * 64 + 20];
                const int topRight = labels[std::size_t(20) * 64 + 40];
                const int bottom = labels[std::size_t(40) * 64 + 20];
                int wrong = 0;
                for (int y = 0; y < 64; ++y) {
                    for (int x = 0; x < 64; ++x) {
                        if (x < 4 && y < 4) continue;
                        const int expected = (y < 32) ? (x < 32 ? left : topRight) : bottom;
                        if (labels[std::size_t(y) * 64 + x] != expected) ++wrong;
                    }
                }
                polyLabelsOk = concaveExcluded && est0 > 100 && est2 > 200 && wrong == 0 &&
                               polyEvalReport.overallAccuracy > 0.99 && polyEvalReport.kappa > 0.99;
                polyNote = QStringLiteral("凹多边形剔除=%1，采样 %2/%3，错分 %4，OA %5")
                               .arg(concaveExcluded ? QStringLiteral("是") : QStringLiteral("否"))
                               .arg(est0).arg(est2).arg(wrong)
                               .arg(polyEvalReport.overallAccuracy, 0, 'f', 4);
            }
        }
        record(QStringLiteral("多边形 ROI 射线采样与分类"), polyMlOk && polyEvalOk && polyLabelsOk, polyNote);

        ClassificationReport evaluation;
        const bool evaluationOk =
            evaluateTrainingSamples(input, options, &evaluation, &error, nullptr);
        bool metricsOk = false;
        QString evaluationNote = error;
        if (evaluationOk) {
            double minimumJm = 1e9;
            for (int i = 0; i < evaluation.classCount; ++i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                for (int j = i + 1; j < evaluation.classCount; ++j) {
                    minimumJm = std::min(
                        minimumJm, evaluation.separability[ii][static_cast<std::size_t>(j)]);
                }
            }
            metricsOk = evaluation.tables.size() >= 4 &&
                        evaluation.separability.size() == 3 &&
                        evaluation.separability[0][0] == 0.0 &&
                        minimumJm > 1.3 &&
                        evaluation.overallAccuracy > 0.99 &&
                        evaluation.kappa > 0.99;
            evaluationNote = QStringLiteral("最小 JM %1，OA %2，Kappa %3")
                                 .arg(minimumJm, 0, 'f', 4)
                                 .arg(evaluation.overallAccuracy, 0, 'f', 4)
                                 .arg(evaluation.kappa, 0, 'f', 4);
        }
        record(QStringLiteral("可分离度与混淆矩阵"), evaluationOk && metricsOk, evaluationNote);

        const std::vector<std::vector<int>> matrix{{50, 2, 0}, {5, 45, 3}, {0, 1, 40}};
        const ConfusionMetrics metrics = computeConfusionMetrics(matrix);
        const int total = 146;
        const int diagonal = 135;
        const double oa = double(diagonal) / total;
        const double pe = (52.0 * 55.0 + 53.0 * 48.0 + 41.0 * 43.0) / (double(total) * total);
        const double kappa = (oa - pe) / (1.0 - pe);
        const bool formulaOk = metrics.total == total &&
            std::abs(metrics.overallAccuracy - oa) < 1e-12 &&
            std::abs(metrics.expectedAgreement - pe) < 1e-12 &&
            std::abs(metrics.kappa - kappa) < 1e-12 &&
            std::abs(metrics.producerAccuracy[0] - 50.0 / 55.0) < 1e-12 &&
            std::abs(metrics.userAccuracy[1] - 45.0 / 53.0) < 1e-12;
        record(QStringLiteral("混淆矩阵指标公式"), formulaOk,
               QStringLiteral("OA %1，Kappa %2")
                   .arg(metrics.overallAccuracy, 0, 'f', 6)
                   .arg(metrics.kappa, 0, 'f', 6));
    }

    if (details) {
        *details = lines.join(QLatin1Char('\n'));
    }
    return ok;
}
