// ============================================================================
// PipelineEngine.cpp — Declarative JSON Geospatial Processing & Batch Engine
// ============================================================================

#include "PipelineEngine.h"

#include "RasterAiInference.h"
#include "RasterArithmetic.h"
#include "RasterChangeDetection.h"
#include "RasterClassification.h"
#include "RasterEnhancement.h"
#include "RasterRadiometry.h"
#include "RasterSegmentation.h"
#include "RasterVectorize.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>
#include <QRegularExpression>

#include <gdal_priv.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

namespace {

struct DatasetDeleter {
    void operator()(GDALDataset* ds) const {
        if (ds != nullptr) {
            GDALClose(ds);
        }
    }
};
using DatasetPtr = std::unique_ptr<GDALDataset, DatasetDeleter>;

bool fail(QString* error, const QString& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

struct ParsedStep {
    QString id;
    QString op;
    QString inputTemplate;
    QString outputTemplate;
    QJsonObject params;
};

struct ParsedPipeline {
    QString name;
    QString description;
    QString sourceFileDir;
    std::vector<ParsedStep> steps;
};

QString normalizeOpName(const QString& rawOp) {
    const QString op = rawOp.trimmed().toLower();
    if (op == QStringLiteral("radiometric_calibration") ||
        op == QStringLiteral("calibration") ||
        op == QStringLiteral("radiometry")) {
        return QStringLiteral("radiometric_calibration");
    }
    if (op == QStringLiteral("stretch") ||
        op == QStringLiteral("contrast_stretch") ||
        op == QStringLiteral("enhancement_stretch") ||
        op == QStringLiteral("histogram_equalize")) {
        return QStringLiteral("stretch");
    }
    if (op == QStringLiteral("spatial_filter") ||
        op == QStringLiteral("filter") ||
        op == QStringLiteral("convolution") ||
        op == QStringLiteral("median_filter") ||
        op == QStringLiteral("gaussian_filter")) {
        return QStringLiteral("spatial_filter");
    }
    if (op == QStringLiteral("band_math") ||
        op == QStringLiteral("normalized_diff") ||
        op == QStringLiteral("ndvi") ||
        op == QStringLiteral("ndwi") ||
        op == QStringLiteral("arithmetic") ||
        op == QStringLiteral("spectral_index")) {
        return QStringLiteral("band_math");
    }
    if (op == QStringLiteral("otsu_threshold") ||
        op == QStringLiteral("otsu") ||
        op == QStringLiteral("threshold") ||
        op == QStringLiteral("threshold_segmentation") ||
        op == QStringLiteral("segmentation") ||
        op == QStringLiteral("watershed")) {
        return QStringLiteral("otsu_threshold");
    }
    if (op == QStringLiteral("kmeans") ||
        op == QStringLiteral("kmeans_clustering") ||
        op == QStringLiteral("isodata") ||
        op == QStringLiteral("gmm")) {
        return QStringLiteral("kmeans");
    }
    if (op == QStringLiteral("onnx_segmentation") ||
        op == QStringLiteral("ai_segmentation") ||
        op == QStringLiteral("onnx_inference")) {
        return QStringLiteral("onnx_segmentation");
    }
    if (op == QStringLiteral("cva_change") ||
        op == QStringLiteral("change_detection") ||
        op == QStringLiteral("difference_change") ||
        op == QStringLiteral("ratio_change")) {
        return QStringLiteral("cva_change");
    }
    if (op == QStringLiteral("vectorize") ||
        op == QStringLiteral("polygonize") ||
        op == QStringLiteral("raster_to_vector")) {
        return QStringLiteral("vectorize");
    }
    return QString();
}

bool parsePipelineDefinition(const QString& jsonTextOrFile,
                             ParsedPipeline* out,
                             QString* error) {
    const QString trimmed = jsonTextOrFile.trimmed();
    if (trimmed.isEmpty()) {
        return fail(error, QStringLiteral("Pipeline JSON input is empty."));
    }

    QByteArray utf8Bytes;
    QString sourceDir;
    if (!trimmed.startsWith(QLatin1Char('{'))) {
        const QFileInfo fi(trimmed);
        if (!fi.exists() || !fi.isFile()) {
            return fail(error, QStringLiteral("Pipeline JSON file does not exist: %1").arg(trimmed));
        }
        QFile file(fi.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            return fail(error, QStringLiteral("Cannot open pipeline JSON file: %1").arg(trimmed));
        }
        utf8Bytes = file.readAll();
        sourceDir = fi.dir().absolutePath();
    } else {
        utf8Bytes = trimmed.toUtf8();
    }

    QJsonParseError parseError{};
    const QJsonDocument doc = QJsonDocument::fromJson(utf8Bytes, &parseError);
    if (parseError.error != QJsonParseError::NoError || !doc.isObject()) {
        return fail(error, QStringLiteral("Invalid JSON pipeline syntax at offset %1: %2")
                               .arg(parseError.offset)
                               .arg(parseError.errorString()));
    }

    const QJsonObject root = doc.object();
    ParsedPipeline parsed;
    parsed.name = root.value(QStringLiteral("name")).toString(QStringLiteral("Unnamed Geospatial Pipeline")).trimmed();
    parsed.description = root.value(QStringLiteral("description")).toString().trimmed();
    parsed.sourceFileDir = sourceDir;

    const QJsonValue stepsVal = root.value(QStringLiteral("steps"));
    if (!stepsVal.isArray()) {
        return fail(error, QStringLiteral("Pipeline JSON must contain a 'steps' array."));
    }
    const QJsonArray stepsArr = stepsVal.toArray();
    if (stepsArr.isEmpty()) {
        return fail(error, QStringLiteral("Pipeline JSON 'steps' array cannot be empty."));
    }

    QStringList seenIds;
    parsed.steps.reserve(static_cast<std::size_t>(stepsArr.size()));
    for (int i = 0; i < stepsArr.size(); ++i) {
        if (!stepsArr[i].isObject()) {
            return fail(error, QStringLiteral("Step %1 must be a JSON object.").arg(i + 1));
        }
        const QJsonObject stepObj = stepsArr[i].toObject();
        ParsedStep step;
        step.id = stepObj.value(QStringLiteral("id")).toString(QStringLiteral("step%1").arg(i + 1)).trimmed();
        if (step.id.isEmpty()) {
            step.id = QStringLiteral("step%1").arg(i + 1);
        }
        if (seenIds.contains(step.id, Qt::CaseInsensitive)) {
            return fail(error, QStringLiteral("Duplicate step id '%1' in JSON pipeline.").arg(step.id));
        }
        seenIds << step.id;

        step.op = stepObj.value(QStringLiteral("op")).toString().trimmed();
        if (normalizeOpName(step.op).isEmpty()) {
            return fail(error, QStringLiteral("Step '%1' specifies unsupported operation '%2'.")
                                   .arg(step.id, step.op));
        }

        step.inputTemplate = stepObj.value(QStringLiteral("input")).toString().trimmed();
        step.outputTemplate = stepObj.value(QStringLiteral("output")).toString().trimmed();
        if (stepObj.value(QStringLiteral("params")).isObject()) {
            step.params = stepObj.value(QStringLiteral("params")).toObject();
        }
        parsed.steps.push_back(std::move(step));
    }

    if (out != nullptr) {
        *out = std::move(parsed);
    }
    return true;
}

QString detectProjectRoot(const PipelineRunContext& ctx, const QString& pipelineFileDir) {
    if (!ctx.workingDirectory.trimmed().isEmpty()) {
        return QDir(ctx.workingDirectory).absolutePath();
    }
    if (!pipelineFileDir.isEmpty()) {
        QDir candidate(pipelineFileDir);
        for (int depth = 0; depth < 4; ++depth) {
            if (QFileInfo::exists(candidate.filePath(QStringLiteral("CMakeLists.txt"))) ||
                QFileInfo::exists(candidate.filePath(QStringLiteral("samples")))) {
                return candidate.absolutePath();
            }
            if (!candidate.cdUp()) {
                break;
            }
        }
    }
    return QDir::currentPath();
}

QString expandVariables(const QString& text, const QMap<QString, QString>& vars) {
    QString result = text;
    static const QRegularExpression tokenRegex(QStringLiteral("\\$\\{([^}]+)\\}"));
    int guard = 0;
    while (guard++ < 8) {
        bool replacedAny = false;
        auto it = tokenRegex.globalMatch(result);
        QString rebuilt;
        int lastPos = 0;
        while (it.hasNext()) {
            const QRegularExpressionMatch m = it.next();
            rebuilt += result.mid(lastPos, m.capturedStart() - lastPos);
            const QString key = m.captured(1).trimmed();
            if (vars.contains(key)) {
                rebuilt += vars.value(key);
                replacedAny = true;
            } else {
                rebuilt += m.captured(0);
            }
            lastPos = m.capturedEnd();
        }
        rebuilt += result.mid(lastPos);
        result = rebuilt;
        if (!replacedAny) {
            break;
        }
    }
    return result;
}

QString resolveAssetOrRasterPath(const QString& rawExpanded,
                                 const QString& projectRoot,
                                 const QString& pipelineFileDir) {
    const QString trimmed = rawExpanded.trimmed();
    if (trimmed.isEmpty()) {
        return QString();
    }
    const QFileInfo fi(trimmed);
    if (fi.isAbsolute()) {
        return QDir::cleanPath(fi.absoluteFilePath());
    }

    QStringList searchBases;
    if (!projectRoot.isEmpty()) searchBases << projectRoot;
    if (!pipelineFileDir.isEmpty()) searchBases << pipelineFileDir;
    searchBases << QDir::currentPath();
    if (!QCoreApplication::applicationDirPath().isEmpty()) {
        searchBases << QCoreApplication::applicationDirPath();
    }

    for (const QString& base : searchBases) {
        const QString candidate = QDir(base).filePath(trimmed);
        if (QFileInfo::exists(candidate)) {
            return QDir::cleanPath(QFileInfo(candidate).absoluteFilePath());
        }
    }
    const QString fallbackBase = !projectRoot.isEmpty() ? projectRoot : QDir::currentPath();
    return QDir::cleanPath(QDir(fallbackBase).filePath(trimmed));
}

void removePreExistingStepOutput(const QString& outputPath) {
    const QFileInfo info(outputPath);
    if (info.suffix().compare(QStringLiteral("shp"), Qt::CaseInsensitive) == 0) {
        const QString base = info.dir().filePath(info.completeBaseName());
        const QStringList exts = {
            QStringLiteral(".shp"), QStringLiteral(".shx"), QStringLiteral(".dbf"),
            QStringLiteral(".prj"), QStringLiteral(".cpg"), QStringLiteral(".qpj")
        };
        for (const QString& ext : exts) {
            QFile::remove(base + ext);
        }
    } else {
        QFile::remove(outputPath);
        QFile::remove(outputPath + QStringLiteral(".aux.xml"));
        QFile::remove(outputPath + QStringLiteral(".msk"));
        QFile::remove(outputPath + QStringLiteral(".tmp"));
    }
}

int queryRasterBandCount(const QString& rasterPath) {
    GDALAllRegister();
    DatasetPtr ds(static_cast<GDALDataset*>(
        GDALOpenEx(rasterPath.toUtf8().constData(),
                   GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr,
                   nullptr,
                   nullptr)));
    return ds ? ds->GetRasterCount() : 0;
}

} // namespace

QString PipelineRunReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

QString BatchPipelineReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

QStringList supportedPipelineOperations() {
    return {
        QStringLiteral("radiometric_calibration"),
        QStringLiteral("stretch"),
        QStringLiteral("spatial_filter"),
        QStringLiteral("band_math"),
        QStringLiteral("otsu_threshold"),
        QStringLiteral("kmeans"),
        QStringLiteral("onnx_segmentation"),
        QStringLiteral("cva_change"),
        QStringLiteral("vectorize")
    };
}

bool validateJsonPipeline(const QString& jsonTextOrFile,
                          QString* pipelineName,
                          int* stepCount,
                          QString* error) {
    if (error != nullptr) {
        error->clear();
    }
    ParsedPipeline parsed;
    if (!parsePipelineDefinition(jsonTextOrFile, &parsed, error)) {
        return false;
    }
    if (pipelineName != nullptr) {
        *pipelineName = parsed.name;
    }
    if (stepCount != nullptr) {
        *stepCount = static_cast<int>(parsed.steps.size());
    }
    return true;
}

bool runJsonPipeline(const QString& jsonTextOrFile,
                     const PipelineRunContext& ctx,
                     PipelineRunReport* report,
                     QString* error,
                     std::function<bool(double)> progress) {
    const auto pipelineStart = std::chrono::steady_clock::now();
    if (error != nullptr) {
        error->clear();
    }
    if (report != nullptr) {
        *report = PipelineRunReport{};
    }

    ParsedPipeline parsed;
    if (!parsePipelineDefinition(jsonTextOrFile, &parsed, error)) {
        return false;
    }

    if (ctx.inputPath.trimmed().isEmpty()) {
        return fail(error, QStringLiteral("Pipeline execution requires a primary input raster path."));
    }
    const QFileInfo primaryInInfo(ctx.inputPath);
    if (!primaryInInfo.exists() || !primaryInInfo.isFile()) {
        return fail(error, QStringLiteral("Primary input raster does not exist: %1").arg(ctx.inputPath));
    }
    const QString primaryInputAbs = QDir::cleanPath(primaryInInfo.absoluteFilePath());

    const QString outDirRaw = ctx.outputDirectory.trimmed().isEmpty()
        ? primaryInInfo.dir().filePath(QStringLiteral("pipeline_out"))
        : ctx.outputDirectory.trimmed();
    const QString outputDirAbs = QDir::cleanPath(QFileInfo(outDirRaw).absoluteFilePath());
    if (!QDir(outputDirAbs).exists() && !QDir().mkpath(outputDirAbs)) {
        return fail(error, QStringLiteral("Failed to create pipeline output directory: %1").arg(outputDirAbs));
    }

    const QString projectRoot = detectProjectRoot(ctx, parsed.sourceFileDir);
    const QString secondaryAbs = ctx.secondaryInputPath.trimmed().isEmpty()
        ? QString()
        : QDir::cleanPath(QFileInfo(ctx.secondaryInputPath).absoluteFilePath());

    QMap<QString, QString> vars = ctx.variables;
    vars.insert(QStringLiteral("input"), primaryInputAbs);
    vars.insert(QStringLiteral("secondary_input"), secondaryAbs);
    vars.insert(QStringLiteral("after"), secondaryAbs);
    vars.insert(QStringLiteral("input_2"), secondaryAbs);
    vars.insert(QStringLiteral("output_dir"), outputDirAbs);
    vars.insert(QStringLiteral("input_dir"), QDir::cleanPath(primaryInInfo.dir().absolutePath()));
    vars.insert(QStringLiteral("stem"), primaryInInfo.completeBaseName());
    vars.insert(QStringLiteral("filename"), primaryInInfo.fileName());
    vars.insert(QStringLiteral("project_dir"), projectRoot);
    vars.insert(QStringLiteral("workspace_dir"), projectRoot);

    PipelineRunReport localReport;
    localReport.pipelineName = parsed.name;
    localReport.pipelineDescription = parsed.description;
    localReport.primaryInputPath = primaryInputAbs;
    localReport.outputDirectory = outputDirAbs;

    const int numSteps = static_cast<int>(parsed.steps.size());
    QString prevOutputAbs;

    for (int idx = 0; idx < numSteps; ++idx) {
        const ParsedStep& step = parsed.steps[static_cast<std::size_t>(idx)];
        const QString canonicalOp = normalizeOpName(step.op);
        const QString rawOpLower = step.op.trimmed().toLower();
        const auto stepStart = std::chrono::steady_clock::now();

        QString stepInTpl = step.inputTemplate;
        if (stepInTpl.isEmpty()) {
            stepInTpl = (idx == 0) ? QStringLiteral("${input}") : QStringLiteral("${prev_output}");
        }
        const QString stepInputAbs = resolveAssetOrRasterPath(
            expandVariables(stepInTpl, vars), projectRoot, parsed.sourceFileDir);
        if (stepInputAbs.isEmpty() || !QFileInfo::exists(stepInputAbs)) {
            return fail(error, QStringLiteral("Step '%1' (%2) input does not exist: %3")
                                   .arg(step.id, step.op, stepInputAbs));
        }

        QString stepOutTpl = step.outputTemplate;
        if (stepOutTpl.isEmpty()) {
            const QString defaultExt = (canonicalOp == QStringLiteral("vectorize"))
                ? QStringLiteral("geojson")
                : QStringLiteral("tif");
            stepOutTpl = QStringLiteral("${output_dir}/${stem}_%1.%2").arg(step.id, defaultExt);
        }
        QString stepOutputAbs = expandVariables(stepOutTpl, vars).trimmed();
        if (!QFileInfo(stepOutputAbs).isAbsolute()) {
            stepOutputAbs = QDir(outputDirAbs).filePath(stepOutputAbs);
        }
        stepOutputAbs = QDir::cleanPath(QFileInfo(stepOutputAbs).absoluteFilePath());

        if (stepOutputAbs.compare(primaryInputAbs, Qt::CaseInsensitive) == 0 ||
            stepOutputAbs.compare(stepInputAbs, Qt::CaseInsensitive) == 0 ||
            (!secondaryAbs.isEmpty() && stepOutputAbs.compare(secondaryAbs, Qt::CaseInsensitive) == 0)) {
            return fail(error, QStringLiteral("Step '%1' output cannot overwrite source input: %2")
                                   .arg(step.id, stepOutputAbs));
        }

        const QFileInfo stepOutInfo(stepOutputAbs);
        if (!stepOutInfo.dir().exists() && !QDir().mkpath(stepOutInfo.dir().absolutePath())) {
            return fail(error, QStringLiteral("Cannot create directory for step '%1': %2")
                                   .arg(step.id, stepOutInfo.dir().absolutePath()));
        }
        if (ctx.overwriteExisting) {
            removePreExistingStepOutput(stepOutputAbs);
        }

        auto stepProgress = [&](double p) -> bool {
            if (!progress) {
                return true;
            }
            const double overall = (static_cast<double>(idx) + std::clamp(p, 0.0, 1.0)) /
                                   static_cast<double>(numSteps);
            return progress(overall);
        };

        const QJsonObject& p = step.params;
        QString stepError;
        QString stepSummary;
        bool ok = false;

        if (canonicalOp == QStringLiteral("radiometric_calibration")) {
            RadiometryOptions opts;
            const QString mode = p.value(QStringLiteral("mode")).toString(QStringLiteral("calibration")).toLower();
            if (mode == QStringLiteral("c_correction") || mode == QStringLiteral("ccorrection")) {
                opts.method = RadiometryMethod::CCorrection;
                const QString demRaw = p.value(QStringLiteral("dem")).toString(
                    p.value(QStringLiteral("dem_path")).toString());
                opts.demPath = resolveAssetOrRasterPath(
                    expandVariables(demRaw, vars), projectRoot, parsed.sourceFileDir);
                opts.sunZenith = p.value(QStringLiteral("sun_zenith")).toDouble(30.0);
                opts.sunAzimuth = p.value(QStringLiteral("sun_azimuth")).toDouble(135.0);
            } else {
                opts.method = RadiometryMethod::Calibration;
            }
            opts.band = p.value(QStringLiteral("band")).toInt(0);
            opts.gain = p.value(QStringLiteral("gain")).toDouble(1.0);
            opts.offset = p.value(QStringLiteral("offset")).toDouble(0.0);
            ok = correctRadiometry(stepInputAbs, stepOutputAbs, opts, &stepSummary, &stepError, stepProgress);
        } else if (canonicalOp == QStringLiteral("stretch")) {
            EnhancementOptions opts;
            const QString mode = p.value(QStringLiteral("mode"))
                .toString(p.value(QStringLiteral("method")).toString(
                    rawOpLower == QStringLiteral("histogram_equalize")
                        ? QStringLiteral("equalize")
                        : QStringLiteral("minmax")))
                .toLower();
            if (mode == QStringLiteral("percentile")) {
                opts.method = EnhancementMethod::Percentile;
            } else if (mode == QStringLiteral("stddev") || mode == QStringLiteral("standard_deviation")) {
                opts.method = EnhancementMethod::StandardDeviation;
            } else if (mode == QStringLiteral("equalize")) {
                opts.method = EnhancementMethod::Equalize;
            } else if (mode == QStringLiteral("normalize")) {
                opts.method = EnhancementMethod::Normalize;
            } else {
                opts.method = EnhancementMethod::MinMax;
            }
            opts.band = p.value(QStringLiteral("band")).toInt(0);
            opts.lowerPercent = p.value(QStringLiteral("lower_percent"))
                .toDouble(p.value(QStringLiteral("lower")).toDouble(2.0));
            opts.upperPercent = p.value(QStringLiteral("upper_percent"))
                .toDouble(p.value(QStringLiteral("upper")).toDouble(98.0));
            opts.sigma = p.value(QStringLiteral("sigma")).toDouble(2.0);
            ok = enhanceRaster(stepInputAbs, stepOutputAbs, opts, &stepSummary, &stepError, stepProgress);
        } else if (canonicalOp == QStringLiteral("spatial_filter")) {
            EnhancementOptions opts;
            QString defaultFilter = QStringLiteral("gaussian");
            if (rawOpLower == QStringLiteral("median_filter")) defaultFilter = QStringLiteral("median");
            if (rawOpLower == QStringLiteral("convolution") && p.value(QStringLiteral("kernel")).isArray()) {
                defaultFilter = QStringLiteral("custom");
            }
            const QString mode = p.value(QStringLiteral("mode"))
                .toString(p.value(QStringLiteral("method")).toString(defaultFilter))
                .toLower();
            if (p.value(QStringLiteral("kernel")).isArray()) {
                const QJsonArray kArr = p.value(QStringLiteral("kernel")).toArray();
                for (const QJsonValue& v : kArr) {
                    opts.kernel.push_back(v.toDouble(0.0));
                }
            }
            if (mode == QStringLiteral("mean")) {
                opts.method = EnhancementMethod::Mean;
            } else if (mode == QStringLiteral("sharpen")) {
                opts.method = EnhancementMethod::Sharpen;
            } else if (mode == QStringLiteral("median")) {
                opts.method = EnhancementMethod::Median;
            } else if (mode == QStringLiteral("custom") ||
                       mode == QStringLiteral("custom_convolution") ||
                       !opts.kernel.empty()) {
                opts.method = EnhancementMethod::CustomConvolution;
            } else {
                opts.method = EnhancementMethod::Gaussian;
            }
            opts.band = p.value(QStringLiteral("band")).toInt(0);
            ok = enhanceRaster(stepInputAbs, stepOutputAbs, opts, &stepSummary, &stepError, stepProgress);
        } else if (canonicalOp == QStringLiteral("band_math")) {
            ArithmeticOptions opts;
            QString defaultMathOp = QStringLiteral("normalized_diff");
            if (rawOpLower == QStringLiteral("ndvi") || rawOpLower == QStringLiteral("ndwi") ||
                rawOpLower == QStringLiteral("normalized_diff")) {
                defaultMathOp = rawOpLower;
            } else {
                defaultMathOp = QStringLiteral("normalized_diff");
            }
            const QString mode = p.value(QStringLiteral("operator"))
                .toString(p.value(QStringLiteral("mode"))
                    .toString(p.value(QStringLiteral("preset")).toString(defaultMathOp)))
                .toLower();

            if (mode == QStringLiteral("add") || mode == QStringLiteral("+")) {
                opts.op = ArithmeticOperator::Add;
            } else if (mode == QStringLiteral("subtract") || mode == QStringLiteral("sub") || mode == QStringLiteral("-")) {
                opts.op = ArithmeticOperator::Subtract;
            } else if (mode == QStringLiteral("multiply") || mode == QStringLiteral("mul") || mode == QStringLiteral("*")) {
                opts.op = ArithmeticOperator::Multiply;
            } else if (mode == QStringLiteral("divide") || mode == QStringLiteral("div") || mode == QStringLiteral("/")) {
                opts.op = ArithmeticOperator::Divide;
            } else {
                opts.op = ArithmeticOperator::NormalizedDiff;
            }

            const int defaultLeft = (mode == QStringLiteral("ndwi") || rawOpLower == QStringLiteral("ndwi"))
                ? 2
                : ((opts.op == ArithmeticOperator::NormalizedDiff) ? 4 : 1);
            const int defaultRight = (mode == QStringLiteral("ndwi") || rawOpLower == QStringLiteral("ndwi"))
                ? 4
                : ((opts.op == ArithmeticOperator::NormalizedDiff) ? 3 : 2);

            if (p.contains(QStringLiteral("left_constant"))) {
                opts.leftSource = ArithmeticOperand::Constant;
                opts.leftConstant = p.value(QStringLiteral("left_constant")).toDouble(0.0);
            } else {
                opts.leftSource = ArithmeticOperand::Band;
                opts.leftBand = p.value(QStringLiteral("left_band"))
                    .toInt(p.value(QStringLiteral("band_a"))
                        .toInt(p.value(QStringLiteral("nir_band"))
                            .toInt(p.value(QStringLiteral("green_band")).toInt(defaultLeft))));
            }

            if (p.contains(QStringLiteral("right_constant"))) {
                opts.rightSource = ArithmeticOperand::Constant;
                opts.rightConstant = p.value(QStringLiteral("right_constant")).toDouble(1.0);
            } else {
                opts.rightSource = ArithmeticOperand::Band;
                opts.rightBand = p.value(QStringLiteral("right_band"))
                    .toInt(p.value(QStringLiteral("band_b"))
                        .toInt(p.value(QStringLiteral("red_band")).toInt(defaultRight)));
            }

            // Clamp default 4/3 NDVI bands gracefully when run on a <=3-band raster without explicit bands
            const int availBands = queryRasterBandCount(stepInputAbs);
            if (availBands > 0) {
                if (!p.contains(QStringLiteral("left_band")) &&
                    !p.contains(QStringLiteral("band_a")) &&
                    !p.contains(QStringLiteral("nir_band")) &&
                    opts.leftSource == ArithmeticOperand::Band &&
                    opts.leftBand > availBands) {
                    opts.leftBand = availBands;
                }
                if (!p.contains(QStringLiteral("right_band")) &&
                    !p.contains(QStringLiteral("band_b")) &&
                    !p.contains(QStringLiteral("red_band")) &&
                    opts.rightSource == ArithmeticOperand::Band &&
                    opts.rightBand > availBands) {
                    opts.rightBand = std::max(1, availBands - 1);
                }
            }

            ok = computeBandArithmetic(stepInputAbs, stepOutputAbs, opts, &stepSummary, &stepError, stepProgress);
        } else if (canonicalOp == QStringLiteral("otsu_threshold")) {
            SegmentationOptions opts;
            const QString defaultSeg = (rawOpLower == QStringLiteral("watershed"))
                ? QStringLiteral("watershed")
                : QStringLiteral("otsu");
            const QString mode = p.value(QStringLiteral("mode"))
                .toString(p.value(QStringLiteral("method")).toString(defaultSeg))
                .toLower();
            if (mode == QStringLiteral("iterative")) {
                opts.method = SegmentationMethod::IterativeThreshold;
            } else if (mode == QStringLiteral("watershed")) {
                opts.method = SegmentationMethod::Watershed;
            } else {
                opts.method = SegmentationMethod::Otsu;
            }
            opts.band = p.value(QStringLiteral("band")).toInt(1);
            opts.histogramBins = p.value(QStringLiteral("bins"))
                .toInt(p.value(QStringLiteral("histogram_bins")).toInt(256));
            opts.tolerance = p.value(QStringLiteral("tolerance")).toDouble(0.5);
            opts.maxIterations = p.value(QStringLiteral("max_iterations")).toInt(100);
            opts.smoothingIterations = p.value(QStringLiteral("smoothing_iterations")).toInt(2);
            SegmentationReport segReport;
            ok = segmentRaster(stepInputAbs, stepOutputAbs, opts, &segReport, &stepError, stepProgress);
            if (ok) {
                stepSummary = segReport.summaryText();
            }
        } else if (canonicalOp == QStringLiteral("kmeans")) {
            ClassificationOptions opts;
            if (rawOpLower == QStringLiteral("isodata")) {
                opts.method = ClassificationMethod::Isodata;
            } else if (rawOpLower == QStringLiteral("gmm")) {
                opts.method = ClassificationMethod::Gmm;
            } else {
                opts.method = ClassificationMethod::KMeans;
            }

            opts.bands.clear();
            if (p.value(QStringLiteral("bands")).isArray()) {
                for (const QJsonValue& b : p.value(QStringLiteral("bands")).toArray()) {
                    opts.bands.push_back(b.toInt(1));
                }
            }
            if (opts.bands.empty()) {
                const int avail = std::max(1, std::min(4, queryRasterBandCount(stepInputAbs)));
                for (int b = 1; b <= avail; ++b) {
                    opts.bands.push_back(b);
                }
            }
            opts.clusterCount = p.value(QStringLiteral("k"))
                .toInt(p.value(QStringLiteral("clusters"))
                    .toInt(p.value(QStringLiteral("cluster_count")).toInt(4)));
            opts.maxIterations = p.value(QStringLiteral("max_iterations")).toInt(30);
            opts.tolerance = p.value(QStringLiteral("tolerance")).toDouble(0.01);
            ClassificationReport clsReport;
            ok = classifyRaster(stepInputAbs, stepOutputAbs, opts, &clsReport, &stepError, stepProgress);
            if (ok) {
                stepSummary = clsReport.summaryText;
            }
        } else if (canonicalOp == QStringLiteral("onnx_segmentation")) {
            OnnxSegmentationOptions opts;
            const QString rawModel = p.value(QStringLiteral("model"))
                .toString(p.value(QStringLiteral("model_path")).toString());
            opts.modelPath = resolveAssetOrRasterPath(
                expandVariables(rawModel, vars), projectRoot, parsed.sourceFileDir);

            if (p.value(QStringLiteral("bands")).isArray()) {
                for (const QJsonValue& b : p.value(QStringLiteral("bands")).toArray()) {
                    opts.bandIndices.push_back(b.toInt(1));
                }
            }
            opts.tileSize = p.value(QStringLiteral("tile_size")).toInt(128);
            opts.overlap = p.value(QStringLiteral("overlap")).toInt(32);
            opts.useHannBlending = p.value(QStringLiteral("hann_blending"))
                .toBool(p.value(QStringLiteral("use_hann_blending")).toBool(true));

            const QString normStr = p.value(QStringLiteral("normalization"))
                .toString(QStringLiteral("minmax_01"))
                .trimmed()
                .toLower();
            if (normStr == QStringLiteral("raw")) {
                opts.normalization = OnnxNormalizationMode::Raw;
            } else if (normStr == QStringLiteral("reflectance_10000") ||
                       normStr == QStringLiteral("div10000") ||
                       normStr == QStringLiteral("sentinel")) {
                opts.normalization = OnnxNormalizationMode::Reflectance10000;
            } else if (normStr == QStringLiteral("zscore") ||
                       normStr == QStringLiteral("per_band_zscore") ||
                       normStr == QStringLiteral("standardize")) {
                opts.normalization = OnnxNormalizationMode::PerBandZScore;
            } else {
                opts.normalization = OnnxNormalizationMode::Scale01FromMinMax;
            }
            opts.scaleFactor = p.value(QStringLiteral("scale_factor")).toDouble(1.0);

            if (p.value(QStringLiteral("class_names")).isArray()) {
                for (const QJsonValue& cname : p.value(QStringLiteral("class_names")).toArray()) {
                    opts.classNames << cname.toString();
                }
            }

            const QString rawConf = p.value(QStringLiteral("confidence_output")).toString().trimmed();
            if (!rawConf.isEmpty()) {
                QString confExpanded = expandVariables(rawConf, vars).trimmed();
                if (!QFileInfo(confExpanded).isAbsolute()) {
                    confExpanded = QDir(outputDirAbs).filePath(confExpanded);
                }
                opts.confidenceOutputPath = QDir::cleanPath(QFileInfo(confExpanded).absoluteFilePath());
                if (ctx.overwriteExisting) {
                    removePreExistingStepOutput(opts.confidenceOutputPath);
                }
            }
            opts.intraOpThreads = p.value(QStringLiteral("threads"))
                .toInt(p.value(QStringLiteral("intra_op_threads")).toInt(0));

            OnnxSegmentationReport aiReport;
            ok = runOnnxSemanticSegmentation(stepInputAbs, stepOutputAbs, opts, &aiReport, &stepError, stepProgress);
            if (ok) {
                stepSummary = aiReport.summaryText();
            }
        } else if (canonicalOp == QStringLiteral("cva_change")) {
            ChangeDetectionOptions opts;
            QString rawAfter = p.value(QStringLiteral("after_input"))
                .toString(p.value(QStringLiteral("input_after"))
                    .toString(p.value(QStringLiteral("after"))
                        .toString(p.value(QStringLiteral("secondary_input")).toString())));
            if (rawAfter.trimmed().isEmpty()) {
                rawAfter = secondaryAbs;
            }
            const QString afterAbs = resolveAssetOrRasterPath(
                expandVariables(rawAfter, vars), projectRoot, parsed.sourceFileDir);
            if (afterAbs.isEmpty() || !QFileInfo::exists(afterAbs)) {
                return fail(error, QStringLiteral("Step '%1' (cva_change) requires a valid 'after_input' raster.")
                                       .arg(step.id));
            }

            const QString mode = p.value(QStringLiteral("mode")).toString(QStringLiteral("cva")).toLower();
            if (mode == QStringLiteral("difference") || rawOpLower == QStringLiteral("difference_change")) {
                opts.method = ChangeMethod::Difference;
            } else if (mode == QStringLiteral("ratio") || rawOpLower == QStringLiteral("ratio_change")) {
                opts.method = ChangeMethod::Ratio;
            } else {
                opts.method = ChangeMethod::Cva;
            }

            const QString threshMode = p.value(QStringLiteral("threshold_mode"))
                .toString(QStringLiteral("otsu"))
                .toLower();
            if (threshMode == QStringLiteral("manual")) {
                opts.thresholdMode = ChangeThresholdMode::Manual;
            } else if (threshMode == QStringLiteral("mean_sigma")) {
                opts.thresholdMode = ChangeThresholdMode::MeanSigma;
            } else {
                opts.thresholdMode = ChangeThresholdMode::Otsu;
            }
            opts.manualThreshold = p.value(QStringLiteral("manual_threshold")).toDouble(0.0);
            opts.sigmaFactor = p.value(QStringLiteral("sigma_factor")).toDouble(2.0);
            opts.openRadius = p.value(QStringLiteral("open_radius")).toInt(1);
            opts.minimumPatchPixels = p.value(QStringLiteral("min_patch_pixels"))
                .toInt(p.value(QStringLiteral("minimum_patch_pixels")).toInt(30));
            opts.band = p.value(QStringLiteral("band")).toInt(0);

            ChangeDetectionReport chgReport;
            ok = detectChanges(stepInputAbs, afterAbs, stepOutputAbs, opts, &chgReport, &stepError, stepProgress);
            if (ok) {
                stepSummary = chgReport.summaryText();
            }
        } else if (canonicalOp == QStringLiteral("vectorize")) {
            VectorizeOptions opts;
            opts.bandIndex = p.value(QStringLiteral("band"))
                .toInt(p.value(QStringLiteral("band_index")).toInt(1));
            if (p.contains(QStringLiteral("eight_connected"))) {
                opts.eightConnected = p.value(QStringLiteral("eight_connected")).toBool(true);
            } else if (p.contains(QStringLiteral("connectivity"))) {
                opts.eightConnected = (p.value(QStringLiteral("connectivity")).toInt(8) == 8);
            }
            opts.minPatchPixels = p.value(QStringLiteral("min_patch_pixels"))
                .toInt(p.value(QStringLiteral("sieve_pixels")).toInt(4));
            opts.excludeZeroAndNoData = p.value(QStringLiteral("exclude_zero"))
                .toBool(p.value(QStringLiteral("exclude_zero_and_nodata")).toBool(true));

            const QString fmt = p.value(QStringLiteral("format")).toString(QStringLiteral("auto")).toLower();
            if (fmt == QStringLiteral("geojson")) {
                opts.format = VectorExportFormat::GeoJson;
            } else if (fmt == QStringLiteral("esri shapefile") ||
                       fmt == QStringLiteral("shapefile") ||
                       fmt == QStringLiteral("shp")) {
                opts.format = VectorExportFormat::EsriShapefile;
            } else {
                opts.format = VectorExportFormat::Auto;
            }

            const QJsonValue cnamesVal = p.value(QStringLiteral("class_names"));
            if (cnamesVal.isArray()) {
                for (const QJsonValue& v : cnamesVal.toArray()) {
                    opts.orderedClassNames << v.toString();
                }
            } else if (cnamesVal.isObject()) {
                const QJsonObject cObj = cnamesVal.toObject();
                for (auto it = cObj.begin(); it != cObj.end(); ++it) {
                    bool idOk = false;
                    const int cid = it.key().trimmed().toInt(&idOk);
                    if (idOk) {
                        opts.classNames.insert(cid, it.value().toString());
                    }
                }
            }

            VectorizeReport vecReport;
            ok = vectorizeThematicRaster(stepInputAbs, stepOutputAbs, opts, &vecReport, &stepError, stepProgress);
            if (ok) {
                stepSummary = vecReport.summaryText();
            }
        }

        if (!ok) {
            return fail(error, QStringLiteral("Pipeline step '%1' (%2) failed: %3")
                                   .arg(step.id, step.op, stepError));
        }

        const double stepMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stepStart).count();

        prevOutputAbs = stepOutputAbs;
        vars.insert(QStringLiteral("prev_output"), stepOutputAbs);
        vars.insert(QStringLiteral("step.%1.output").arg(step.id), stepOutputAbs);
        vars.insert(QStringLiteral("steps.%1.output").arg(step.id), stepOutputAbs);
        vars.insert(QStringLiteral("%1.output").arg(step.id), stepOutputAbs);
        vars.insert(QStringLiteral("step_%1_output").arg(idx), stepOutputAbs);

        PipelineStepResult sr;
        sr.id = step.id;
        sr.op = step.op;
        sr.inputPath = stepInputAbs;
        sr.outputPath = stepOutputAbs;
        sr.elapsedMs = stepMs;
        sr.summary = stepSummary;
        localReport.steps.push_back(std::move(sr));
    }

    localReport.finalOutputPath = prevOutputAbs;
    localReport.totalElapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - pipelineStart).count();

    localReport.lines << QStringLiteral("流水线 [%1] 执行成功（共 %2 步，总耗时 %3 ms）")
                             .arg(localReport.pipelineName)
                             .arg(localReport.steps.size())
                             .arg(localReport.totalElapsedMs, 0, 'f', 1);
    for (std::size_t i = 0; i < localReport.steps.size(); ++i) {
        const auto& s = localReport.steps[i];
        localReport.lines << QStringLiteral("  %1. [%2] %3 -> %4 (%5 ms)")
                                 .arg(i + 1)
                                 .arg(s.id, s.op, QFileInfo(s.outputPath).fileName())
                                 .arg(s.elapsedMs, 0, 'f', 1);
    }

    if (report != nullptr) {
        *report = std::move(localReport);
    }
    if (progress) {
        progress(1.0);
    }
    return true;
}

bool runBatchJsonPipeline(const QString& pipelineFile,
                          const QString& inputDirectory,
                          const QString& outputDirectory,
                          BatchPipelineReport* report,
                          QString* error,
                          std::function<bool(double)> progress) {
    const auto batchStart = std::chrono::steady_clock::now();
    if (error != nullptr) {
        error->clear();
    }
    if (report != nullptr) {
        *report = BatchPipelineReport{};
    }

    QString pName;
    int stepCount = 0;
    if (!validateJsonPipeline(pipelineFile, &pName, &stepCount, error)) {
        return false;
    }

    const QDir inDir(inputDirectory);
    if (inputDirectory.trimmed().isEmpty() || !inDir.exists()) {
        return fail(error, QStringLiteral("Batch input directory does not exist: %1").arg(inputDirectory));
    }
    if (outputDirectory.trimmed().isEmpty()) {
        return fail(error, QStringLiteral("Batch output directory is empty."));
    }
    const QString outDirAbs = QDir::cleanPath(QFileInfo(outputDirectory).absoluteFilePath());
    if (!QDir(outDirAbs).exists() && !QDir().mkpath(outDirAbs)) {
        return fail(error, QStringLiteral("Cannot create batch output directory: %1").arg(outDirAbs));
    }

    const QFileInfoList entries = inDir.entryInfoList(
        {QStringLiteral("*.tif"), QStringLiteral("*.tiff"), QStringLiteral("*.TIF"), QStringLiteral("*.TIFF")},
        QDir::Files | QDir::Readable,
        QDir::Name);
    if (entries.isEmpty()) {
        return fail(error, QStringLiteral("No GeoTIFF (.tif/.tiff) files found in: %1").arg(inputDirectory));
    }

    BatchPipelineReport batch;
    batch.pipelineName = pName;
    batch.inputDirectory = QDir::cleanPath(inDir.absolutePath());
    batch.outputDirectory = outDirAbs;
    batch.totalFiles = entries.size();

    for (int i = 0; i < entries.size(); ++i) {
        PipelineRunContext ctx;
        ctx.inputPath = entries[i].absoluteFilePath();
        ctx.outputDirectory = outDirAbs;
        ctx.overwriteExisting = true;

        PipelineRunReport fileRep;
        QString fileErr;
        auto fileProgress = [&](double p) -> bool {
            if (!progress) {
                return true;
            }
            return progress((static_cast<double>(i) + std::clamp(p, 0.0, 1.0)) /
                            static_cast<double>(entries.size()));
        };

        if (runJsonPipeline(pipelineFile, ctx, &fileRep, &fileErr, fileProgress)) {
            ++batch.succeededFiles;
            batch.fileReports.push_back(std::move(fileRep));
        } else {
            ++batch.failedFiles;
            batch.errors << QStringLiteral("%1: %2").arg(entries[i].fileName(), fileErr);
        }
    }

    batch.totalElapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - batchStart).count();

    batch.lines << QStringLiteral("批量流水线 [%1] 完成：成功 %2/%3 景影像，总耗时 %4 ms")
                       .arg(batch.pipelineName)
                       .arg(batch.succeededFiles)
                       .arg(batch.totalFiles)
                       .arg(batch.totalElapsedMs, 0, 'f', 1);
    for (const QString& errLine : batch.errors) {
        batch.lines << QStringLiteral("  [失败] %1").arg(errLine);
    }

    const bool allSucceeded = (batch.succeededFiles > 0 && batch.failedFiles == 0);
    if (!allSucceeded && error != nullptr) {
        *error = batch.errors.isEmpty()
            ? QStringLiteral("No files succeeded in batch pipeline.")
            : batch.errors.join(QStringLiteral("; "));
    }
    if (report != nullptr) {
        *report = std::move(batch);
    }
    if (progress) {
        progress(1.0);
    }
    return allSucceeded;
}
