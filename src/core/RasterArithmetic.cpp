/*
 * =========================================================================
 * OpenRS Studio — Band Arithmetic & Spectral Index Engine
 * =========================================================================
 * Implementation Notes:
 *   1. RAII Temporary Commit: Writes to a UUID-suffixed temporary GeoTIFF in
 *      the destination directory and renames only after verifying valid pixel
 *      presence and flushing GDAL caches; OutputGuard removes partial files
 *      and sidecars on any exception or user cancellation.
 *   2. Double-Precision Intermediate Evaluation: Reads integer and float bands
 *      as IEEE-754 double scanlines to avoid integer truncation and overflow,
 *      clamping non-finite or out-of-Float32-range results to NaN NoData.
 *   3. Normalized Difference Protection: Guards (a − b) / (a + b) with
 *      |a + b| <= 1e-12 * (|a| + |b|) so zero-sum or near-cancelling pixels
 *      safely emit NaN NoData instead of unstable spikes.
 * =========================================================================
 */

#include "RasterArithmetic.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStringList>
#include <QTemporaryDir>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

// =========================================================================
// 1. Internal Types & RAII Guards
// =========================================================================

using DatasetPtr = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct Failure : std::runtime_error {
    explicit Failure(const QString& message)
        : std::runtime_error(message.toUtf8().constData()) {}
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

// Scanline reader combining GDAL validity masks, NoData sentinels, and IEEE-754 finiteness.
struct BandReader {
    GDALRasterBand* band = nullptr;
    GDALRasterBand* mask = nullptr;
    bool hasNoData = false;
    double noData = 0.0;
    int width = 0;

    explicit BandReader(GDALRasterBand* rasterBand) : band(rasterBand) {
        require(band != nullptr, QStringLiteral("无法读取波段。"));
        require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
                QStringLiteral("暂不支持复数波段。"));
        width = band->GetXSize();
        int found = FALSE;
        noData = band->GetNoDataValue(&found);
        hasNoData = found != FALSE;
        if (!(band->GetMaskFlags() & GMF_ALL_VALID)) {
            mask = band->GetMaskBand();
        }
    }

    void row(int y, std::vector<double>& values, std::vector<GByte>& valid) const {
        values.resize(width);
        valid.assign(width, 255);
        require(band->RasterIO(GF_Read, 0, y, width, 1, values.data(), width, 1,
                               GDT_Float64, 0, 0) == CE_None,
                lastError(QStringLiteral("读取像元失败")));
        if (mask) {
            require(mask->RasterIO(GF_Read, 0, y, width, 1, valid.data(), width, 1,
                                   GDT_Byte, 0, 0) == CE_None,
                    lastError(QStringLiteral("读取有效掩膜失败")));
        }
        for (int x = 0; x < width; ++x) {
            if (!std::isfinite(values[x]) || (hasNoData && values[x] == noData)) {
                valid[x] = 0;
            }
        }
    }
};

struct Operand {
    std::unique_ptr<BandReader> reader;
    double constant = 0.0;
    int band = 0;

    bool isBand() const {
        return reader != nullptr;
    }

    void readRow(int y, std::vector<double>& values, std::vector<GByte>& valid, int width) const {
        if (reader) {
            reader->row(y, values, valid);
            return;
        }
        values.assign(width, constant);
        valid.assign(width, 255);
    }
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

// =========================================================================
// 2. Formatting & Output Dataset Creation Helpers
// =========================================================================

DatasetPtr openRaster(const QString& path) {
    auto* rawDataset = static_cast<GDALDataset*>(
        GDALOpenEx(path.toUtf8().constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr, nullptr, nullptr));
    return DatasetPtr(rawDataset, GDALClose);
}

void checkProgress(const std::function<bool(double)>& callback, double fraction) {
    require(!callback || callback(std::clamp(fraction, 0.0, 1.0)),
            QStringLiteral("处理已取消，未保留半成品。"));
}

QString symbolOf(ArithmeticOperator op) {
    switch (op) {
        case ArithmeticOperator::Add:
            return QStringLiteral("+");
        case ArithmeticOperator::Subtract:
            return QStringLiteral("−");
        case ArithmeticOperator::Multiply:
            return QStringLiteral("×");
        case ArithmeticOperator::Divide:
            return QStringLiteral("÷");
        case ArithmeticOperator::NormalizedDiff:
            return QStringLiteral("ND");
    }
    return QStringLiteral("?");
}

QString nameOf(ArithmeticOperator op) {
    switch (op) {
        case ArithmeticOperator::Add:
            return QStringLiteral("相加");
        case ArithmeticOperator::Subtract:
            return QStringLiteral("相减");
        case ArithmeticOperator::Multiply:
            return QStringLiteral("相乘");
        case ArithmeticOperator::Divide:
            return QStringLiteral("相除");
        case ArithmeticOperator::NormalizedDiff:
            return QStringLiteral("归一化差值");
    }
    return QStringLiteral("未知运算");
}

const char* codeOf(ArithmeticOperator op) {
    switch (op) {
        case ArithmeticOperator::Add:
            return "ADD";
        case ArithmeticOperator::Subtract:
            return "SUBTRACT";
        case ArithmeticOperator::Multiply:
            return "MULTIPLY";
        case ArithmeticOperator::Divide:
            return "DIVIDE";
        case ArithmeticOperator::NormalizedDiff:
            return "NORMALIZED_DIFF";
    }
    return "UNKNOWN";
}

QString operandText(ArithmeticOperand source, int band, double constant) {
    return source == ArithmeticOperand::Band ? QStringLiteral("B%1").arg(band)
                                             : QString::number(constant, 'g', 12);
}

QString expressionOf(const ArithmeticOptions& options) {
    const QString left = operandText(options.leftSource, options.leftBand, options.leftConstant);
    const QString right =
        operandText(options.rightSource, options.rightBand, options.rightConstant);
    if (options.op == ArithmeticOperator::NormalizedDiff) {
        return QStringLiteral("(%1 − %2) / (%1 + %2)").arg(left, right);
    }
    return left + QStringLiteral(" ") + symbolOf(options.op) + QStringLiteral(" ") + right;
}

DatasetPtr createOutputDataset(const QString& tempPath, GDALDataset* source,
                               const QFileInfo& sourceInfo, int width, int height,
                               const ArithmeticOptions& options, const Operand& left,
                               const Operand& right, const QString& expression) {
    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));

    char** creationOptions = nullptr;
    creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
    creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
    creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
    DatasetPtr result(driver->Create(tempPath.toUtf8().constData(), width, height, 1,
                                     GDT_Float32, creationOptions),
                      GDALClose);
    CSLDestroy(creationOptions);
    require(result != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

    double geoTransform[6]{};
    const bool hasAffine = source->GetGeoTransform(geoTransform) == CE_None;
    if (hasAffine) {
        require(result->SetGeoTransform(geoTransform) == CE_None,
                QStringLiteral("写入仿射参数失败。"));
    }
    if (source->GetSpatialRef()) {
        require(result->SetSpatialRef(source->GetSpatialRef()) == CE_None,
                QStringLiteral("写入投影失败。"));
    }
    if (!hasAffine && source->GetGCPCount() > 0) {
        require(result->SetGCPs(source->GetGCPCount(), source->GetGCPs(),
                                source->GetGCPSpatialRef()) == CE_None,
                QStringLiteral("写入地面控制点地理参考失败。"));
    }
    if (const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT")) {
        result->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }

    result->SetMetadataItem("SOURCE_DATASET", sourceInfo.absoluteFilePath().toUtf8().constData());
    result->SetMetadataItem("ARITHMETIC_OPERATOR", codeOf(options.op));
    result->SetMetadataItem("ARITHMETIC_EXPRESSION", expression.toUtf8().constData());
    if (left.isBand()) {
        result->SetMetadataItem("LEFT_BAND", QByteArray::number(left.band).constData());
    } else {
        result->SetMetadataItem("LEFT_CONSTANT",
                                QByteArray::number(left.constant, 'g', 17).constData());
    }
    if (right.isBand()) {
        result->SetMetadataItem("RIGHT_BAND", QByteArray::number(right.band).constData());
    } else {
        result->SetMetadataItem("RIGHT_CONSTANT",
                                QByteArray::number(right.constant, 'g', 17).constData());
    }

    auto* outputBand = result->GetRasterBand(1);
    require(outputBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) == CE_None,
            QStringLiteral("设置输出 NoData 失败。"));
    outputBand->SetDescription(expression.toUtf8().constData());
    return result;
}

// =========================================================================
// 3. Per-Pixel Arithmetic & Spectral Index Kernel
// =========================================================================

bool evaluateArithmeticPixel(ArithmeticOperator op, double leftValue, double rightValue,
                             double* outValue, bool* dividedByZero) {
    *dividedByZero = false;
    double value = 0.0;
    switch (op) {
        case ArithmeticOperator::Add:
            value = leftValue + rightValue;
            break;
        case ArithmeticOperator::Subtract:
            value = leftValue - rightValue;
            break;
        case ArithmeticOperator::Multiply:
            value = leftValue * rightValue;
            break;
        case ArithmeticOperator::Divide:
            if (rightValue == 0.0) {
                *dividedByZero = true;
                return false;
            }
            value = leftValue / rightValue;
            break;
        case ArithmeticOperator::NormalizedDiff: {
            const double a = leftValue;
            const double b = rightValue;
            if (std::abs(a + b) <= 1e-12 * (std::abs(a) + std::abs(b))) {
                *dividedByZero = true;
                return false;
            }
            value = (a - b) / (a + b);
            break;
        }
    }
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
        return false;
    }
    *outValue = value;
    return true;
}

} // namespace

// =========================================================================
// 4. Public Entry Point
// =========================================================================

bool computeBandArithmetic(const QString& input, const QString& output,
                           const ArithmeticOptions& options, QString* summary, QString* error,
                           std::function<bool(double)> progress) {
    if (summary) {
        summary->clear();
    }
    if (error) {
        error->clear();
    }
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] { GDALAllRegister(); });

        require(!input.isEmpty() && !output.isEmpty(),
                QStringLiteral("请选择输入影像和输出文件。"));
        const QFileInfo sourceInfo(input);
        const QFileInfo outputInfo(output);
        require(sourceInfo.absoluteFilePath().compare(outputInfo.absoluteFilePath(),
                                                      Qt::CaseInsensitive) != 0,
                QStringLiteral("输出不能覆盖输入影像。"));
        require(!outputInfo.exists() && !QFileInfo::exists(output + ".aux.xml") &&
                    !QFileInfo::exists(output + ".msk"),
                QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
        require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
        require(std::isfinite(options.leftConstant) && std::isfinite(options.rightConstant),
                QStringLiteral("常数操作数必须为有限数值。"));
        checkProgress(progress, 0);

        CPLErrorReset();
        auto source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int width = source->GetRasterXSize();
        const int height = source->GetRasterYSize();
        const int sourceBands = source->GetRasterCount();
        require(width > 0 && height > 0 && sourceBands > 0,
                QStringLiteral("影像没有有效尺寸或波段。"));

        Operand left;
        Operand right;
        const auto prepareOperand = [&](ArithmeticOperand kind, int band, Operand& target) {
            if (kind == ArithmeticOperand::Constant) {
                return;
            }
            require(band >= 1 && band <= sourceBands,
                    QStringLiteral("选择的波段必须位于 1 到 %1。").arg(sourceBands));
            target.band = band;
            target.reader = std::make_unique<BandReader>(source->GetRasterBand(band));
        };
        prepareOperand(options.leftSource, options.leftBand, left);
        prepareOperand(options.rightSource, options.rightBand, right);
        left.constant = options.leftConstant;
        right.constant = options.rightConstant;
        require(left.isBand() || right.isBand(),
                QStringLiteral("至少有一个操作数必须是影像波段；两个常数相运算没有意义。"));

        const QString expression = expressionOf(options);
        OutputGuard tempOutput{
            outputInfo.absoluteFilePath() + ".arithmetic-" +
            QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif"};
        DatasetPtr result = createOutputDataset(tempOutput.path, source.get(), sourceInfo,
                                                width, height, options, left, right, expression);
        auto* outputBand = result->GetRasterBand(1);

        QStringList summaryLines;
        summaryLines << QStringLiteral("方法：波段与光谱运算（%1）；输出 %2×%3，1 个 Float32 波段。")
                            .arg(nameOf(options.op))
                            .arg(width)
                            .arg(height);
        summaryLines << QStringLiteral("表达式：%1。两个操作数共用源影像网格，继承空间参考与仿射变换。")
                            .arg(expression);

        std::vector<double> leftValues;
        std::vector<double> rightValues;
        std::vector<GByte> leftValid;
        std::vector<GByte> rightValid;
        std::vector<float> computed(width);
        const float invalidValue = std::numeric_limits<float>::quiet_NaN();
        std::uint64_t writtenValid = 0;
        std::uint64_t writtenInvalid = 0;
        std::uint64_t zeroDivisor = 0;
        double minimum = std::numeric_limits<double>::infinity();
        double maximum = -std::numeric_limits<double>::infinity();

        for (int y = 0; y < height; ++y) {
            left.readRow(y, leftValues, leftValid, width);
            right.readRow(y, rightValues, rightValid, width);
            for (int x = 0; x < width; ++x) {
                computed[x] = invalidValue;
                if (!leftValid[x] || !rightValid[x]) {
                    ++writtenInvalid;
                    continue;
                }
                double value = 0.0;
                bool dividedByZero = false;
                if (!evaluateArithmeticPixel(options.op, leftValues[x], rightValues[x],
                                             &value, &dividedByZero)) {
                    if (dividedByZero) {
                        ++zeroDivisor;
                    }
                    ++writtenInvalid;
                    continue;
                }
                computed[x] = static_cast<float>(value);
                minimum = std::min(minimum, value);
                maximum = std::max(maximum, value);
                ++writtenValid;
            }
            require(outputBand->RasterIO(GF_Write, 0, y, width, 1, computed.data(), width, 1,
                                         GDT_Float32, 0, 0) == CE_None,
                    lastError(QStringLiteral("写入运算结果像元失败")));
            checkProgress(progress, static_cast<double>(y + 1) / height);
        }

        require(writtenValid > 0, QStringLiteral("运算结果没有有效像元。"));
        summaryLines << QStringLiteral("输出有效=%1，NoData=%2；结果值域 %3 ～ %4。")
                            .arg(writtenValid)
                            .arg(writtenInvalid)
                            .arg(minimum, 0, 'g', 12)
                            .arg(maximum, 0, 'g', 12);
        if (zeroDivisor) {
            summaryLines << QStringLiteral("其中 %1 个像元因分母为 0 记为 NoData。").arg(zeroDivisor);
        }
        summaryLines << QStringLiteral("结果保留真实物理/光谱量纲，未做显示拉伸；渲染时由视图引擎独立拉伸。");
        require(result->FlushCache() == CE_None, lastError(QStringLiteral("保存 GeoTIFF 失败")));
        result.reset();

        require(!QFileInfo::exists(outputInfo.absoluteFilePath()) &&
                    !QFileInfo::exists(outputInfo.absoluteFilePath() + ".aux.xml") &&
                    !QFileInfo::exists(outputInfo.absoluteFilePath() + ".msk") &&
                    QFile::rename(tempOutput.path, outputInfo.absoluteFilePath()),
                QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
        summaryLines << QStringLiteral("输入只读；源 NoData/掩膜在结果中统一编码为 NaN NoData。");
        if (summary) {
            *summary = summaryLines.join('\n');
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QString::fromUtf8(exception.what());
        }
        return false;
    } catch (...) {
        if (error) {
            *error = QStringLiteral("波段运算发生未知异常；未保留半成品。");
        }
        return false;
    }
}

// =========================================================================
// 5. Synthetic Regression Self-Test
// =========================================================================

bool arithmeticSelfTest(QString* report) {
    QStringList log;
    bool allPassed = true;
    const auto check = [&](bool condition, const QString& message) {
        allPassed = allPassed && condition;
        log << QStringLiteral("%1 %2")
                   .arg(condition ? QStringLiteral("PASS") : QStringLiteral("FAIL"), message);
    };
    try {
        GDALAllRegister();
        QTemporaryDir temporary;
        require(temporary.isValid(), QStringLiteral("无法建立运算自检目录。"));
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver, QStringLiteral("没有 GeoTIFF 驱动。"));

        const int width = 9;
        const int height = 9;
        double geoTransform[6]{500000, 10, 0, 3400000, 0, -10};
        OGRSpatialReference srs;
        require(srs.importFromEPSG(32648) == OGRERR_NONE, QStringLiteral("自检投影失败。"));
        const QString input = temporary.filePath("source.tif");
        {
            DatasetPtr source(driver->Create(input.toUtf8().constData(), width, height, 2,
                                             GDT_Float64, nullptr),
                              GDALClose);
            require(source != nullptr, QStringLiteral("自检建图失败。"));
            require(source->SetGeoTransform(geoTransform) == CE_None &&
                        source->SetSpatialRef(&srs) == CE_None,
                    QStringLiteral("自检写入空间参考失败。"));
            std::vector<double> first(width * height);
            std::vector<double> second(width * height, 2.0);
            for (int i = 0; i < width * height; ++i) {
                first[i] = 10.0 + i;
            }
            first[0] = -9999.0;
            second[3] = 0.0;
            first[4] = 0.0;
            second[4] = 0.0;
            for (int b = 1; b <= 2; ++b) {
                require(source->GetRasterBand(b)->SetNoDataValue(-9999.0) == CE_None &&
                            source->GetRasterBand(b)->RasterIO(
                                GF_Write, 0, 0, width, height,
                                (b == 1 ? first : second).data(), width, height,
                                GDT_Float64, 0, 0) == CE_None,
                        QStringLiteral("自检写入源影像失败。"));
            }
            require(source->CreateMaskBand(GMF_PER_DATASET) == CE_None,
                    QStringLiteral("自检创建掩膜失败。"));
            std::vector<GByte> mask(width * height, 255);
            mask[1] = 0;
            require(source->GetRasterBand(1)->GetMaskBand()->RasterIO(
                        GF_Write, 0, 0, width, height, mask.data(), width, height,
                        GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("自检写入掩膜失败。"));
        }

        const auto readResult = [&](const QString& path) {
            auto dataset = openRaster(path);
            require(dataset != nullptr && dataset->GetRasterXSize() == width &&
                        dataset->GetRasterYSize() == height && dataset->GetRasterCount() == 1 &&
                        dataset->GetSpatialRef() && dataset->GetSpatialRef()->IsSame(&srs),
                    QStringLiteral("自检输出的尺寸、波段数或空间参考不符。"));
            double actualGeoTransform[6]{};
            require(dataset->GetGeoTransform(actualGeoTransform) == CE_None,
                    QStringLiteral("自检输出仿射缺失。"));
            for (int i = 0; i < 6; ++i) {
                require(actualGeoTransform[i] == geoTransform[i],
                        QStringLiteral("自检输出网格不一致。"));
            }
            auto* band = dataset->GetRasterBand(1);
            require(band && band->GetRasterDataType() == GDT_Float32,
                    QStringLiteral("自检输出波段或类型错误。"));
            std::vector<double> values(width * height);
            require(band->RasterIO(GF_Read, 0, 0, width, height, values.data(), width, height,
                                   GDT_Float64, 0, 0) == CE_None,
                    QStringLiteral("自检读取结果失败。"));
            return values;
        };

        QString summary;
        QString error;
        ArithmeticOptions options;
        const int probe = 40; // B1 = 50, B2 = 2
        const std::array<std::pair<ArithmeticOperator, double>, 5> cases{{
            {ArithmeticOperator::Add, 52.0},
            {ArithmeticOperator::Subtract, 48.0},
            {ArithmeticOperator::Multiply, 100.0},
            {ArithmeticOperator::Divide, 25.0},
            {ArithmeticOperator::NormalizedDiff, 48.0 / 52.0},
        }};
        for (const auto& item : cases) {
            options.op = item.first;
            const QString path =
                temporary.filePath(QStringLiteral("case-%1.tif").arg(static_cast<int>(item.first)));
            require(computeBandArithmetic(input, path, options, &summary, &error), error);
            const auto values = readResult(path);
            const QString label = nameOf(item.first);
            check(std::isnan(values[0]) && std::isnan(values[1]),
                  QStringLiteral("%1：NoData 与显式掩膜传播为 NaN").arg(label));
            check(std::abs(values[probe] - item.second) <= 1e-6,
                  QStringLiteral("%1：像元 %2 期望 %3，实际 %4")
                      .arg(label)
                      .arg(probe)
                      .arg(item.second)
                      .arg(values[probe]));
            if (item.first == ArithmeticOperator::Divide) {
                check(std::isnan(values[3]), QStringLiteral("相除：除数为 0 记为 NaN NoData"));
            }
            if (item.first == ArithmeticOperator::NormalizedDiff) {
                check(std::isnan(values[4]),
                      QStringLiteral("归一化差值：零和分母 (0 + 0) 记为 NaN NoData"));
            }
        }
        check(QDir(temporary.path()).entryList({"*.arithmetic-*"}, QDir::Files).isEmpty(),
              QStringLiteral("成功后无残留临时文件"));

        // Constant operand and near-cancellation NormalizedDiff check (50 + (-50) = 0 -> NaN)
        options.op = ArithmeticOperator::Divide;
        options.rightSource = ArithmeticOperand::Constant;
        options.rightConstant = 100.0;
        const QString constantPath = temporary.filePath("constant.tif");
        require(computeBandArithmetic(input, constantPath, options, &summary, &error), error);
        check(std::abs(readResult(constantPath)[probe] - 0.5) <= 1e-6,
              QStringLiteral("常数操作数：50 ÷ 100 为 0.5"));

        options.op = ArithmeticOperator::NormalizedDiff;
        options.rightSource = ArithmeticOperand::Constant;
        options.rightConstant = -50.0;
        const QString cancelDenomPath = temporary.filePath("normdiff-cancel.tif");
        require(computeBandArithmetic(input, cancelDenomPath, options, &summary, &error), error);
        check(std::isnan(readResult(cancelDenomPath)[probe]),
              QStringLiteral("归一化差值：抵消分母 (50 + (−50) = 0) 记为 NaN NoData"));

        options.op = ArithmeticOperator::Divide;
        options.rightSource = ArithmeticOperand::Band;
        options.rightConstant = 1.0;

        // Output overwrite, source protection, and cancellation cleanup checks
        require(!computeBandArithmetic(input, constantPath, options, &summary, &error),
                QStringLiteral("已存在输出未拒绝。"));
        require(!computeBandArithmetic(input, input, options, &summary, &error),
                QStringLiteral("覆盖源文件未拒绝。"));
        const QString canceledPath = temporary.filePath("cancelled.tif");
        const auto cancelEarly = [](double progressFraction) { return progressFraction < 0.3; };
        require(!computeBandArithmetic(input, canceledPath, options, &summary, &error,
                                       cancelEarly) &&
                    !QFileInfo::exists(canceledPath),
                QStringLiteral("取消清理断言失败。"));
        check(QDir(temporary.path()).entryList({"*.arithmetic-*"}, QDir::Files).isEmpty(),
              QStringLiteral("取消后无残留临时文件"));

        // Parameter validation checks
        options.leftSource = ArithmeticOperand::Constant;
        options.leftConstant = 1.0;
        options.rightSource = ArithmeticOperand::Constant;
        options.rightConstant = 2.0;
        require(!computeBandArithmetic(input, temporary.filePath("both.tif"), options, &summary,
                                       &error),
                QStringLiteral("两个常数操作数未拒绝。"));
        options.leftSource = ArithmeticOperand::Band;
        options.rightSource = ArithmeticOperand::Band;
        options.rightBand = 7;
        require(!computeBandArithmetic(input, temporary.filePath("range.tif"), options, &summary,
                                       &error),
                QStringLiteral("波段越界未拒绝。"));
        options.rightBand = 2;
        options.rightSource = ArithmeticOperand::Constant;
        options.rightConstant = std::numeric_limits<double>::quiet_NaN();
        require(!computeBandArithmetic(input, temporary.filePath("nan.tif"), options, &summary,
                                       &error),
                QStringLiteral("非有限常数未拒绝。"));
        check(true, QStringLiteral("参数保护：两常数、波段越界、非有限常数均被拒绝"));

        if (report) {
            *report = log.join('\n');
        }
        return allPassed;
    } catch (const std::exception& exception) {
        log << QStringLiteral("FAIL 自检中断：%1").arg(QString::fromUtf8(exception.what()));
        if (report) {
            *report = log.join('\n');
        }
        return false;
    }
}
