// ============================================================================
// RasterAiInference.cpp — ONNX Runtime Overlap-Tile Hann-Blended AI Engine
// ============================================================================

#include "RasterAiInference.h"
#include "RasterVectorize.h"

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QUuid>

#include <cpl_conv.h>
#include <cpl_error.h>
#include <cpl_string.h>
#include <gdal_priv.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef OPENRS_HAS_ONNXRUNTIME
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT
#endif

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

struct DatasetDeleter {
    void operator()(GDALDataset* ds) const {
        if (ds != nullptr) {
            GDALClose(ds);
        }
    }
};
using DatasetPtr = std::unique_ptr<GDALDataset, DatasetDeleter>;

struct TempFileGuard {
    QString path;
    ~TempFileGuard() {
        if (!path.isEmpty()) {
            QFile::remove(path);
            QFile::remove(path + QStringLiteral(".aux.xml"));
            QFile::remove(path + QStringLiteral(".msk"));
        }
    }
    void release() { path.clear(); }
};

void ensureGdalRegistered() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        GDALAllRegister();
        CPLSetConfigOption("GDAL_FILENAME_IS_UTF8", "YES");
    });
}

bool fail(QString* error, const QString& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

QString gdalErrorOr(const QString& prefix) {
    const char* msg = CPLGetLastErrorMsg();
    if (msg != nullptr && *msg != '\0') {
        return QStringLiteral("%1: %2").arg(prefix, QString::fromUtf8(msg));
    }
    return prefix;
}

QString formatShape(const std::vector<qint64>& dims) {
    QStringList parts;
    for (qint64 d : dims) {
        parts << (d > 0 ? QString::number(d) : QStringLiteral("Dynamic"));
    }
    return QStringLiteral("[%1]").arg(parts.join(QStringLiteral(", ")));
}

int mirrorCoordinate(int coord, int limit) {
    if (limit <= 1) {
        return 0;
    }
    int c = coord;
    while (c < 0 || c >= limit) {
        if (c < 0) {
            c = -c;
        }
        if (c >= limit) {
            c = 2 * limit - 2 - c;
        }
    }
    return c;
}

// Builds a strictly-positive half-sample-shifted 2D separable Hann (raised-cosine) window:
//   w_N(k) = max(1e-4, 0.5 * (1 - cos(2*pi*(k + 0.5) / N)))
std::vector<float> buildHann2D(int tileH, int tileW, bool enabled) {
    const std::size_t count = static_cast<std::size_t>(tileH) * static_cast<std::size_t>(tileW);
    std::vector<float> weights(count, 1.0f);
    if (!enabled) {
        return weights;
    }
    std::vector<double> wy(static_cast<std::size_t>(tileH), 1.0);
    std::vector<double> wx(static_cast<std::size_t>(tileW), 1.0);
    for (int v = 0; v < tileH; ++v) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * (static_cast<double>(v) + 0.5) /
                                               static_cast<double>(tileH)));
        wy[static_cast<std::size_t>(v)] = std::max(1.0e-4, w);
    }
    for (int u = 0; u < tileW; ++u) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * (static_cast<double>(u) + 0.5) /
                                               static_cast<double>(tileW)));
        wx[static_cast<std::size_t>(u)] = std::max(1.0e-4, w);
    }
    for (int v = 0; v < tileH; ++v) {
        for (int u = 0; u < tileW; ++u) {
            weights[static_cast<std::size_t>(v) * static_cast<std::size_t>(tileW) +
                    static_cast<std::size_t>(u)] =
                static_cast<float>(wy[static_cast<std::size_t>(v)] * wx[static_cast<std::size_t>(u)]);
        }
    }
    return weights;
}

std::vector<int> buildTileStarts(int imageExtent, int tileExtent, int overlap) {
    std::vector<int> starts;
    if (imageExtent <= 0) {
        return starts;
    }
    const int stride = std::max(1, tileExtent - overlap);
    const int pad = overlap / 2;
    if (imageExtent + 2 * pad <= tileExtent) {
        starts.push_back(-(tileExtent - imageExtent) / 2);
        return starts;
    }
    int pos = -pad;
    const int targetEnd = imageExtent + pad;
    while (true) {
        starts.push_back(pos);
        if (pos + tileExtent >= targetEnd) {
            break;
        }
        pos += stride;
    }
    return starts;
}

#ifdef OPENRS_HAS_ONNXRUNTIME
bool ensureOrtApiInitialized() {
    static std::once_flag once;
    static bool initialized = false;
    std::call_once(once, []() {
        const OrtApiBase* base = OrtGetApiBase();
        if (base == nullptr) {
            return;
        }
        const std::uint32_t candidates[] = {ORT_API_VERSION, 19U, 18U, 17U, 16U, 15U, 14U};
        for (std::uint32_t ver : candidates) {
            if (ver <= ORT_API_VERSION) {
                const OrtApi* api = base->GetApi(ver);
                if (api != nullptr) {
                    Ort::InitApi(api);
                    initialized = true;
                    break;
                }
            }
        }
    });
    return initialized;
}

Ort::Env& sharedOrtEnv() {
    ensureOrtApiInitialized();
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "OpenRSStudioAiEngine");
    return env;
}

bool populateModelInfoFromSession(const Ort::Session& session,
                                  const QString& modelPath,
                                  OnnxModelInfo* outInfo,
                                  QString* error) {
    Ort::AllocatorWithDefaultOptions allocator;
    const std::size_t numInputs = session.GetInputCount();
    const std::size_t numOutputs = session.GetOutputCount();
    if (numInputs < 1 || numOutputs < 1) {
        return fail(error, QStringLiteral("ONNX model must define at least 1 input and 1 output tensor."));
    }

    OnnxModelInfo info;
    info.modelPath = QFileInfo(modelPath).absoluteFilePath();

    auto inNamePtr = session.GetInputNameAllocated(0, allocator);
    auto outNamePtr = session.GetOutputNameAllocated(0, allocator);
    info.inputName = QString::fromUtf8(inNamePtr.get() ? inNamePtr.get() : "");
    info.outputName = QString::fromUtf8(outNamePtr.get() ? outNamePtr.get() : "");

    const auto inTypeInfo = session.GetInputTypeInfo(0);
    const auto outTypeInfo = session.GetOutputTypeInfo(0);
    if (inTypeInfo.GetONNXType() != ONNX_TYPE_TENSOR ||
        outTypeInfo.GetONNXType() != ONNX_TYPE_TENSOR) {
        return fail(error, QStringLiteral("ONNX model input and output must be float tensors."));
    }

    const auto inTensorInfo = inTypeInfo.GetTensorTypeAndShapeInfo();
    const auto outTensorInfo = outTypeInfo.GetTensorTypeAndShapeInfo();
    if (inTensorInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        outTensorInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        return fail(error, QStringLiteral("ONNX model input and output tensors must have Float32 element type."));
    }

    const std::vector<int64_t> inDims = inTensorInfo.GetShape();
    const std::vector<int64_t> outDims = outTensorInfo.GetShape();
    if (inDims.size() != 4 || outDims.size() != 4) {
        return fail(error, QStringLiteral("Expected 4D NCHW tensors [N, C, H, W], got %1D -> %2D.")
                               .arg(inDims.size())
                               .arg(outDims.size()));
    }

    info.inputShape.assign(inDims.begin(), inDims.end());
    info.outputShape.assign(outDims.begin(), outDims.end());
    info.expectedChannels = (inDims[1] > 0) ? static_cast<int>(inDims[1]) : 0;
    const int rawOutChannels = (outDims[1] > 0) ? static_cast<int>(outDims[1]) : 0;
    info.numClasses = (rawOutChannels == 1) ? 2 : rawOutChannels;
    info.fixedTileHeight = (inDims[2] > 0) ? static_cast<int>(inDims[2]) : 0;
    info.fixedTileWidth = (inDims[3] > 0) ? static_cast<int>(inDims[3]) : 0;
    info.dynamicSpatialAxes = (inDims[2] <= 0 && inDims[3] <= 0);

    try {
        Ort::ModelMetadata meta = session.GetModelMetadata();
        auto prod = meta.GetProducerNameAllocated(allocator);
        if (prod.get() != nullptr) {
            info.producerName = QString::fromUtf8(prod.get());
        }
        info.opsetVersion = meta.GetVersion();
    } catch (...) {
        // Optional metadata fields may be omitted by minimal ONNX graphs.
    }

    if (outInfo != nullptr) {
        *outInfo = std::move(info);
    }
    return true;
}
#endif

} // namespace

QString OnnxModelInfo::summaryText() const {
    QStringList lines;
    lines << QStringLiteral("模型文件：%1").arg(QFileInfo(modelPath).fileName());
    lines << QStringLiteral("输入张量：%1 %2 (通道数 C=%3)")
                 .arg(inputName, formatShape(inputShape))
                 .arg(expectedChannels);
    lines << QStringLiteral("输出张量：%1 %2 (语义类别数 K=%3)")
                 .arg(outputName, formatShape(outputShape))
                 .arg(numClasses);
    lines << QStringLiteral("空间尺寸模式：%1")
                 .arg(dynamicSpatialAxes
                          ? QStringLiteral("动态滑窗尺寸 (支持任意 Tile Size)")
                          : QStringLiteral("固定窗口 %1×%2").arg(fixedTileWidth).arg(fixedTileHeight));
    return lines.join(QLatin1Char('\n'));
}

QString OnnxSegmentationReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool onnxRuntimeAvailable() {
#ifdef OPENRS_HAS_ONNXRUNTIME
    return ensureOrtApiInitialized();
#else
    return false;
#endif
}

QString onnxRuntimeVersionString() {
#ifdef OPENRS_HAS_ONNXRUNTIME
    if (!ensureOrtApiInitialized()) {
        return QStringLiteral("Unavailable");
    }
    const OrtApiBase* base = OrtGetApiBase();
    const char* ver = (base != nullptr) ? base->GetVersionString() : nullptr;
    return (ver != nullptr && *ver != '\0')
        ? QString::fromUtf8(ver)
        : QStringLiteral("Enabled");
#else
    return QStringLiteral("Unavailable");
#endif
}

QString onnxNormalizationModeName(OnnxNormalizationMode mode) {
    switch (mode) {
    case OnnxNormalizationMode::Raw:
        return QStringLiteral("Raw Scale (x * scaleFactor)");
    case OnnxNormalizationMode::Scale01FromMinMax:
        return QStringLiteral("Global Per-Band Min-Max [0, 1]");
    case OnnxNormalizationMode::Reflectance10000:
        return QStringLiteral("Surface Reflectance (DN / 10000)");
    case OnnxNormalizationMode::PerBandZScore:
        return QStringLiteral("Global Per-Band Z-Score");
    }
    return QStringLiteral("Unknown");
}

bool inspectOnnxModel(const QString& modelPath,
                      OnnxModelInfo* info,
                      QString* error) {
    if (error != nullptr) {
        error->clear();
    }
#ifndef OPENRS_HAS_ONNXRUNTIME
    (void)modelPath;
    (void)info;
    return fail(error, QStringLiteral("ONNX Runtime C++ support is disabled in this build."));
#else
    if (!ensureOrtApiInitialized()) {
        return fail(error, QStringLiteral("Failed to initialize ONNX Runtime C API."));
    }
    if (modelPath.trimmed().isEmpty() || !QFileInfo::exists(modelPath)) {
        return fail(error, QStringLiteral("ONNX model file does not exist: %1").arg(modelPath));
    }
    try {
        Ort::SessionOptions sessionOpts;
        sessionOpts.SetIntraOpNumThreads(1);
        sessionOpts.SetInterOpNumThreads(1);
        sessionOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);

#ifdef _WIN32
        const std::wstring ortPath = QFileInfo(modelPath).absoluteFilePath().toStdWString();
#else
        const std::string ortPath = QFileInfo(modelPath).absoluteFilePath().toUtf8().toStdString();
#endif
        Ort::Session session(sharedOrtEnv(), ortPath.c_str(), sessionOpts);
        return populateModelInfoFromSession(session, modelPath, info, error);
    } catch (const Ort::Exception& ex) {
        return fail(error, QStringLiteral("ONNX Runtime model load error: %1")
                               .arg(QString::fromUtf8(ex.what())));
    } catch (const std::exception& ex) {
        return fail(error, QStringLiteral("Model inspection error: %1")
                               .arg(QString::fromUtf8(ex.what())));
    }
#endif
}

bool runOnnxSemanticSegmentation(const QString& inputRaster,
                                 const QString& outputClassRaster,
                                 const OnnxSegmentationOptions& options,
                                 OnnxSegmentationReport* report,
                                 QString* error,
                                 std::function<bool(double)> progress) {
    const auto wallStart = std::chrono::steady_clock::now();
    if (error != nullptr) {
        error->clear();
    }
    if (report != nullptr) {
        *report = OnnxSegmentationReport{};
    }

#ifndef OPENRS_HAS_ONNXRUNTIME
    (void)inputRaster;
    (void)outputClassRaster;
    (void)options;
    (void)progress;
    return fail(error, QStringLiteral("ONNX Runtime C++ support is disabled in this build."));
#else
    if (!ensureOrtApiInitialized()) {
        return fail(error, QStringLiteral("Failed to initialize ONNX Runtime C API."));
    }
    ensureGdalRegistered();
    CPLErrorReset();

    if (inputRaster.trimmed().isEmpty() || outputClassRaster.trimmed().isEmpty()) {
        return fail(error, QStringLiteral("Input raster and output classification path are required."));
    }
    if (options.modelPath.trimmed().isEmpty() || !QFileInfo::exists(options.modelPath)) {
        return fail(error, QStringLiteral("ONNX model file does not exist: %1").arg(options.modelPath));
    }

    const QFileInfo inInfo(inputRaster);
    const QFileInfo outInfo(outputClassRaster);
    if (!inInfo.exists() || !inInfo.isFile()) {
        return fail(error, QStringLiteral("Input raster does not exist: %1").arg(inputRaster));
    }
    if (inInfo.absoluteFilePath().compare(outInfo.absoluteFilePath(), Qt::CaseInsensitive) == 0) {
        return fail(error, QStringLiteral("Output classification raster cannot overwrite source input."));
    }
    if (!outInfo.dir().exists() && !QDir().mkpath(outInfo.dir().absolutePath())) {
        return fail(error, QStringLiteral("Cannot create output directory: %1").arg(outInfo.dir().absolutePath()));
    }

    const bool writeConfidence = !options.confidenceOutputPath.trimmed().isEmpty();
    const QFileInfo confInfo(options.confidenceOutputPath);
    if (writeConfidence) {
        if (confInfo.absoluteFilePath().compare(inInfo.absoluteFilePath(), Qt::CaseInsensitive) == 0 ||
            confInfo.absoluteFilePath().compare(outInfo.absoluteFilePath(), Qt::CaseInsensitive) == 0) {
            return fail(error, QStringLiteral("Confidence output path must differ from input and class output."));
        }
        if (!confInfo.dir().exists() && !QDir().mkpath(confInfo.dir().absolutePath())) {
            return fail(error, QStringLiteral("Cannot create confidence output directory."));
        }
    }

    if (progress && !progress(0.02)) {
        return fail(error, QStringLiteral("ONNX inference cancelled."));
    }

    try {
        // Initialize ONNX Runtime session with 1 intra-op thread per call and parallelize across
        // disjoint checkerboard tile phases via OpenMP for lock-free, bit-exact multi-core scaling.
        Ort::SessionOptions sessionOpts;
        sessionOpts.SetIntraOpNumThreads(1);
        sessionOpts.SetInterOpNumThreads(1);
        sessionOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        const std::wstring ortPath = QFileInfo(options.modelPath).absoluteFilePath().toStdWString();
#else
        const std::string ortPath = QFileInfo(options.modelPath).absoluteFilePath().toUtf8().toStdString();
#endif
        Ort::Session session(sharedOrtEnv(), ortPath.c_str(), sessionOpts);

        OnnxModelInfo modelInfo;
        if (!populateModelInfoFromSession(session, options.modelPath, &modelInfo, error)) {
            return false;
        }

        DatasetPtr srcDs(static_cast<GDALDataset*>(
            GDALOpenEx(inputRaster.toUtf8().constData(),
                       GDAL_OF_RASTER | GDAL_OF_READONLY,
                       nullptr,
                       nullptr,
                       nullptr)));
        if (!srcDs) {
            return fail(error, gdalErrorOr(QStringLiteral("Failed to open input raster")));
        }

        const int width = srcDs->GetRasterXSize();
        const int height = srcDs->GetRasterYSize();
        const int rasterBands = srcDs->GetRasterCount();
        if (width <= 0 || height <= 0 || rasterBands <= 0) {
            return fail(error, QStringLiteral("Input raster has invalid dimensions or zero bands."));
        }

        std::vector<int> bandIndices = options.bandIndices;
        if (bandIndices.empty()) {
            const int targetChannels = (modelInfo.expectedChannels > 0)
                ? modelInfo.expectedChannels
                : rasterBands;
            bandIndices.resize(static_cast<std::size_t>(targetChannels));
            for (int c = 0; c < targetChannels; ++c) {
                bandIndices[static_cast<std::size_t>(c)] = c + 1;
            }
        }

        const int channels = static_cast<int>(bandIndices.size());
        if (modelInfo.expectedChannels > 0 && channels != modelInfo.expectedChannels) {
            return fail(error, QStringLiteral("Model expects %1 input channels, but %2 bands were selected.")
                                   .arg(modelInfo.expectedChannels)
                                   .arg(channels));
        }
        for (int b : bandIndices) {
            if (b < 1 || b > rasterBands) {
                return fail(error, QStringLiteral("Selected band %1 is outside input range 1..%2.")
                                       .arg(b)
                                       .arg(rasterBands));
            }
        }

        int tileH = (modelInfo.fixedTileHeight > 0)
            ? modelInfo.fixedTileHeight
            : std::clamp(options.tileSize, 16, 1024);
        int tileW = (modelInfo.fixedTileWidth > 0)
            ? modelInfo.fixedTileWidth
            : std::clamp(options.tileSize, 16, 1024);
        const int maxAllowedOverlap = std::max(0, std::min(tileH, tileW) - 8);
        const int overlap = std::clamp(options.overlap, 0, maxAllowedOverlap);
        const bool useHann = options.useHannBlending && (overlap > 0);

        const std::size_t numPixels =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        if (numPixels > 64ULL * 1000ULL * 1000ULL) {
            return fail(error, QStringLiteral("Input raster exceeds 64M pixel in-memory AI buffer limit."));
        }

        // Step 1: Read selected bands sequentially via GDAL and compute global per-band normalization.
        std::vector<float> normalizedBands(static_cast<std::size_t>(channels) * numPixels, 0.0f);
        std::vector<std::uint8_t> validMask(numPixels, 1);

        std::vector<double> rowBuf(static_cast<std::size_t>(width) * 256, 0.0);
        std::vector<GByte> maskBuf(static_cast<std::size_t>(width) * 256, 255);

        for (int c = 0; c < channels; ++c) {
            GDALRasterBand* band = srcDs->GetRasterBand(bandIndices[static_cast<std::size_t>(c)]);
            if (band == nullptr) {
                return fail(error, QStringLiteral("Cannot access band %1.").arg(bandIndices[static_cast<std::size_t>(c)]));
            }
            int hasNoData = 0;
            const double noData = band->GetNoDataValue(&hasNoData);
            GDALRasterBand* maskBand =
                (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();

            float* dstPlane = normalizedBands.data() + static_cast<std::size_t>(c) * numPixels;
            for (int y0 = 0; y0 < height; y0 += 256) {
                const int rows = std::min(256, height - y0);
                const std::size_t blockCount =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
                if (band->RasterIO(GF_Read,
                                   0,
                                   y0,
                                   width,
                                   rows,
                                   rowBuf.data(),
                                   width,
                                   rows,
                                   GDT_Float64,
                                   0,
                                   0) != CE_None) {
                    return fail(error, gdalErrorOr(QStringLiteral("Failed reading input band")));
                }
                if (maskBand != nullptr) {
                    if (maskBand->RasterIO(GF_Read,
                                           0,
                                           y0,
                                           width,
                                           rows,
                                           maskBuf.data(),
                                           width,
                                           rows,
                                           GDT_Byte,
                                           0,
                                           0) != CE_None) {
                        return fail(error, gdalErrorOr(QStringLiteral("Failed reading input mask")));
                    }
                }
                const std::size_t baseOffset =
                    static_cast<std::size_t>(y0) * static_cast<std::size_t>(width);
                for (std::size_t i = 0; i < blockCount; ++i) {
                    const double v = rowBuf[i];
                    const bool ok = std::isfinite(v) &&
                                    (maskBand == nullptr || maskBuf[i] != 0) &&
                                    (!hasNoData || std::abs(v - noData) > 1.0e-9);
                    if (!ok) {
                        validMask[baseOffset + i] = 0;
                        dstPlane[baseOffset + i] = 0.0f;
                    } else {
                        dstPlane[baseOffset + i] = static_cast<float>(v);
                    }
                }
            }
        }
        std::vector<double>().swap(rowBuf);
        std::vector<GByte>().swap(maskBuf);

        int effectiveThreads = 1;
#ifdef _OPENMP
        effectiveThreads = (options.intraOpThreads > 0)
            ? options.intraOpThreads
            : std::max(1, omp_get_max_threads());
#else
        if (options.intraOpThreads > 0) {
            effectiveThreads = options.intraOpThreads;
        }
#endif

        // Global per-band normalization across valid pixels
        const std::ptrdiff_t numPixelsSigned = static_cast<std::ptrdiff_t>(numPixels);
        for (int c = 0; c < channels; ++c) {
            float* plane = normalizedBands.data() + static_cast<std::size_t>(c) * numPixels;
            if (options.normalization == OnnxNormalizationMode::Raw) {
                const float factor = static_cast<float>(options.scaleFactor);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(effectiveThreads) if (numPixelsSigned >= 16384)
#endif
                for (std::ptrdiff_t i = 0; i < numPixelsSigned; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    plane[idx] = validMask[idx] ? (plane[idx] * factor) : 0.0f;
                }
            } else if (options.normalization == OnnxNormalizationMode::Reflectance10000) {
                constexpr float inv10000 = 1.0f / 10000.0f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(effectiveThreads) if (numPixelsSigned >= 16384)
#endif
                for (std::ptrdiff_t i = 0; i < numPixelsSigned; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    plane[idx] = validMask[idx] ? (plane[idx] * inv10000) : 0.0f;
                }
            } else if (options.normalization == OnnxNormalizationMode::Scale01FromMinMax) {
                double bandMin = std::numeric_limits<double>::infinity();
                double bandMax = -std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < numPixels; ++i) {
                    if (validMask[i]) {
                        const double v = plane[i];
                        if (v < bandMin) bandMin = v;
                        if (v > bandMax) bandMax = v;
                    }
                }
                if (!std::isfinite(bandMin)) {
                    bandMin = 0.0;
                    bandMax = 1.0;
                }
                const double denom = std::max(bandMax - bandMin, 1.0e-9);
                const double invDenom = 1.0 / denom;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(effectiveThreads) if (numPixelsSigned >= 16384)
#endif
                for (std::ptrdiff_t i = 0; i < numPixelsSigned; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    plane[idx] = validMask[idx]
                        ? static_cast<float>((static_cast<double>(plane[idx]) - bandMin) * invDenom)
                        : 0.0f;
                }
            } else if (options.normalization == OnnxNormalizationMode::PerBandZScore) {
                double sum = 0.0;
                double sumSq = 0.0;
                qint64 count = 0;
                for (std::size_t i = 0; i < numPixels; ++i) {
                    if (validMask[i]) {
                        const double v = plane[i];
                        sum += v;
                        sumSq += v * v;
                        ++count;
                    }
                }
                const double mean = (count > 0) ? (sum / static_cast<double>(count)) : 0.0;
                const double var = (count > 0)
                    ? std::max(0.0, sumSq / static_cast<double>(count) - mean * mean)
                    : 1.0;
                const double invStd = 1.0 / std::max(std::sqrt(var), 1.0e-9);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(effectiveThreads) if (numPixelsSigned >= 16384)
#endif
                for (std::ptrdiff_t i = 0; i < numPixelsSigned; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    plane[idx] = validMask[idx]
                        ? static_cast<float>((static_cast<double>(plane[idx]) - mean) * invStd)
                        : 0.0f;
                }
            }
        }

        if (progress && !progress(0.15)) {
            return fail(error, QStringLiteral("ONNX inference cancelled."));
        }

        // Step 2: Build overlap-tile grid and 2D separable Hann blending weights.
        const std::vector<int> yStarts = buildTileStarts(height, tileH, overlap);
        const std::vector<int> xStarts = buildTileStarts(width, tileW, overlap);
        const int numTilesY = static_cast<int>(yStarts.size());
        const int numTilesX = static_cast<int>(xStarts.size());
        const int totalTiles = numTilesY * numTilesX;
        if (totalTiles <= 0) {
            return fail(error, QStringLiteral("No valid inference tiles could be scheduled."));
        }

        const std::vector<float> hann2D = buildHann2D(tileH, tileW, useHann);

        // Determine output class count by probing or using static shape
        int numClasses = modelInfo.numClasses;
        const std::string inputNameStd = modelInfo.inputName.toUtf8().toStdString();
        const std::string outputNameStd = modelInfo.outputName.toUtf8().toStdString();
        const char* inputNames[] = {inputNameStd.c_str()};
        const char* outputNames[] = {outputNameStd.c_str()};
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        const std::size_t tilePixels =
            static_cast<std::size_t>(tileH) * static_cast<std::size_t>(tileW);
        const std::size_t patchElems = static_cast<std::size_t>(channels) * tilePixels;
        const std::array<int64_t, 4> inputDims = {
            1,
            static_cast<int64_t>(channels),
            static_cast<int64_t>(tileH),
            static_cast<int64_t>(tileW)
        };

        if (numClasses <= 0) {
            std::vector<float> probeInput(patchElems, 0.0f);
            Ort::Value probeTensor = Ort::Value::CreateTensor<float>(
                memInfo, probeInput.data(), probeInput.size(), inputDims.data(), inputDims.size());
            auto probeOut = session.Run(Ort::RunOptions{nullptr}, inputNames, &probeTensor, 1, outputNames, 1);
            const auto outShape = probeOut[0].GetTensorTypeAndShapeInfo().GetShape();
            if (outShape.size() != 4 || outShape[1] <= 0) {
                return fail(error, QStringLiteral("Model output tensor did not return a valid [1, K, H, W] shape."));
            }
            numClasses = (outShape[1] == 1) ? 2 : static_cast<int>(outShape[1]);
            modelInfo.numClasses = numClasses;
        }
        if (numClasses < 2 || numClasses > 254) {
            return fail(error, QStringLiteral("Unsupported output class count %1 (supported: 2..254).").arg(numClasses));
        }

        std::vector<float> probAccum(static_cast<std::size_t>(numClasses) * numPixels, 0.0f);
        std::vector<float> weightAccum(numPixels, 0.0f);

        // Disjoint color-phase schedule guarantees zero overlap write contention and
        // bit-exact floating-point addition order regardless of thread count.
        const int strideY = std::max(1, tileH - overlap);
        const int strideX = std::max(1, tileW - overlap);
        const int periodY = std::max(1, (tileH + strideY - 1) / strideY);
        const int periodX = std::max(1, (tileW + strideX - 1) / strideX);

        std::atomic<bool> inferFailed{false};
        QString firstInferError;
        int completedTiles = 0;

        for (int py = 0; py < periodY; ++py) {
            for (int px = 0; px < periodX; ++px) {
                std::vector<std::pair<int, int>> phaseTiles;
                for (int ty = py; ty < numTilesY; ty += periodY) {
                    for (int tx = px; tx < numTilesX; tx += periodX) {
                        phaseTiles.emplace_back(ty, tx);
                    }
                }
                if (phaseTiles.empty()) {
                    continue;
                }

                const int phaseCount = static_cast<int>(phaseTiles.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(effectiveThreads) if (phaseCount > 1 && effectiveThreads > 1)
#endif
                {
                    std::vector<float> patchBuffer(patchElems, 0.0f);
                    std::vector<double> expLogits(static_cast<std::size_t>(numClasses), 0.0);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (int idx = 0; idx < phaseCount; ++idx) {
                        if (inferFailed.load(std::memory_order_relaxed)) {
                            continue;
                        }
                        try {
                            const int ty = phaseTiles[static_cast<std::size_t>(idx)].first;
                            const int tx = phaseTiles[static_cast<std::size_t>(idx)].second;
                            const int y0 = yStarts[static_cast<std::size_t>(ty)];
                            const int x0 = xStarts[static_cast<std::size_t>(tx)];

                            // Extract mirror-padded NCHW Float32 patch
                            for (int c = 0; c < channels; ++c) {
                                const float* srcPlane =
                                    normalizedBands.data() + static_cast<std::size_t>(c) * numPixels;
                                float* dstPatchPlane =
                                    patchBuffer.data() + static_cast<std::size_t>(c) * tilePixels;
                                for (int v = 0; v < tileH; ++v) {
                                    const int sy = mirrorCoordinate(y0 + v, height);
                                    const float* srcRow =
                                        srcPlane + static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
                                    float* dstRow =
                                        dstPatchPlane + static_cast<std::size_t>(v) * static_cast<std::size_t>(tileW);
                                    for (int u = 0; u < tileW; ++u) {
                                        const int sx = mirrorCoordinate(x0 + u, width);
                                        dstRow[u] = srcRow[sx];
                                    }
                                }
                            }

                            Ort::Value inTensor = Ort::Value::CreateTensor<float>(
                                memInfo,
                                patchBuffer.data(),
                                patchBuffer.size(),
                                inputDims.data(),
                                inputDims.size());

                            auto outTensors = session.Run(Ort::RunOptions{nullptr},
                                                          inputNames,
                                                          &inTensor,
                                                          1,
                                                          outputNames,
                                                          1);
                            const auto outShape = outTensors[0].GetTensorTypeAndShapeInfo().GetShape();
                            if (outShape.size() != 4 ||
                                outShape[2] != tileH ||
                                outShape[3] != tileW) {
                                throw std::runtime_error(
                                    "ONNX output spatial shape mismatch against input tile dimensions.");
                            }

                            const float* logits = outTensors[0].GetTensorData<float>();
                            const int rawOutChannels = static_cast<int>(outShape[1]);

                            // Softmax + 2D Hann-weighted accumulation onto in-bounds raster pixels
                            const int vBegin = std::max(0, -y0);
                            const int vEnd = std::min(tileH, height - y0);
                            const int uBegin = std::max(0, -x0);
                            const int uEnd = std::min(tileW, width - x0);

                            for (int v = vBegin; v < vEnd; ++v) {
                                const int iy = y0 + v;
                                for (int u = uBegin; u < uEnd; ++u) {
                                    const int ix = x0 + u;
                                    const std::size_t tileIdx =
                                        static_cast<std::size_t>(v) * static_cast<std::size_t>(tileW) +
                                        static_cast<std::size_t>(u);
                                    const std::size_t imgIdx =
                                        static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
                                        static_cast<std::size_t>(ix);
                                    const float w = hann2D[tileIdx];

                                    if (rawOutChannels == 1) {
                                        const double z = logits[tileIdx];
                                        const double p1 = 1.0 / (1.0 + std::exp(-std::clamp(z, -60.0, 60.0)));
                                        const double p0 = 1.0 - p1;
                                        probAccum[0 * numPixels + imgIdx] += static_cast<float>(w * p0);
                                        probAccum[1 * numPixels + imgIdx] += static_cast<float>(w * p1);
                                    } else {
                                        double maxLogit = -std::numeric_limits<double>::infinity();
                                        for (int k = 0; k < numClasses; ++k) {
                                            const double z =
                                                logits[static_cast<std::size_t>(k) * tilePixels + tileIdx];
                                            if (z > maxLogit) {
                                                maxLogit = z;
                                            }
                                        }
                                        double sumExp = 0.0;
                                        for (int k = 0; k < numClasses; ++k) {
                                            const double e = std::exp(
                                                logits[static_cast<std::size_t>(k) * tilePixels + tileIdx] - maxLogit);
                                            expLogits[static_cast<std::size_t>(k)] = e;
                                            sumExp += e;
                                        }
                                        const double invSum = (sumExp > 0.0) ? (1.0 / sumExp) : 0.0;
                                        for (int k = 0; k < numClasses; ++k) {
                                            probAccum[static_cast<std::size_t>(k) * numPixels + imgIdx] +=
                                                static_cast<float>(w * expLogits[static_cast<std::size_t>(k)] * invSum);
                                        }
                                    }
                                    weightAccum[imgIdx] += w;
                                }
                            }
                        } catch (const std::exception& ex) {
#ifdef _OPENMP
#pragma omp critical
#endif
                            {
                                if (!inferFailed.load()) {
                                    firstInferError = QString::fromUtf8(ex.what());
                                    inferFailed.store(true);
                                }
                            }
                        }
                    }
                }

                if (inferFailed.load()) {
                    return fail(error, QStringLiteral("ONNX tile inference failed: %1").arg(firstInferError));
                }

                completedTiles += phaseCount;
                if (progress) {
                    const double frac = 0.15 + 0.70 * (static_cast<double>(completedTiles) /
                                                       static_cast<double>(totalTiles));
                    if (!progress(frac)) {
                        return fail(error, QStringLiteral("ONNX inference cancelled."));
                    }
                }
            }
        }

        std::vector<float>().swap(normalizedBands);

        // Step 3: Normalize Hann-blended class probabilities, select MAP class 1..K, and tally stats.
        std::vector<GByte> classMap(numPixels, 0);
        std::vector<float> confMap;
        if (writeConfidence) {
            confMap.assign(numPixels, std::numeric_limits<float>::quiet_NaN());
        }

        std::vector<qint64> classCounts(static_cast<std::size_t>(numClasses), 0);
        std::vector<double> classConfSums(static_cast<std::size_t>(numClasses), 0.0);
        qint64 validCount = 0;
        qint64 invalidCount = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(effectiveThreads) if (numPixelsSigned >= 4096)
#endif
        {
            std::vector<qint64> localCounts(static_cast<std::size_t>(numClasses), 0);
            std::vector<double> localConfSums(static_cast<std::size_t>(numClasses), 0.0);
            qint64 localValid = 0;
            qint64 localInvalid = 0;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t i = 0; i < numPixelsSigned; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const float wSum = weightAccum[idx];
                if (!validMask[idx] || !(wSum > 0.0f)) {
                    classMap[idx] = 0;
                    ++localInvalid;
                    continue;
                }
                int bestClass = 0;
                float bestProb = -1.0f;
                const float invW = 1.0f / wSum;
                for (int k = 0; k < numClasses; ++k) {
                    const float p = probAccum[static_cast<std::size_t>(k) * numPixels + idx] * invW;
                    if (p > bestProb) {
                        bestProb = p;
                        bestClass = k;
                    }
                }
                const float clampedConf = std::clamp(bestProb, 0.0f, 1.0f);
                classMap[idx] = static_cast<GByte>(bestClass + 1);
                if (writeConfidence) {
                    confMap[idx] = clampedConf;
                }
                ++localCounts[static_cast<std::size_t>(bestClass)];
                localConfSums[static_cast<std::size_t>(bestClass)] += static_cast<double>(clampedConf);
                ++localValid;
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                validCount += localValid;
                invalidCount += localInvalid;
                for (int k = 0; k < numClasses; ++k) {
                    const std::size_t ki = static_cast<std::size_t>(k);
                    classCounts[ki] += localCounts[ki];
                    classConfSums[ki] += localConfSums[ki];
                }
            }
        }

        std::vector<float>().swap(probAccum);
        std::vector<float>().swap(weightAccum);

        // Step 4: Write color-mapped GDT_Byte thematic GeoTIFF + optional Float32 confidence GeoTIFF.
        GDALDriver* gtiff = GetGDALDriverManager()->GetDriverByName("GTiff");
        if (gtiff == nullptr) {
            return fail(error, QStringLiteral("GDAL GTiff driver is unavailable."));
        }

        QStringList resolvedNames;
        QStringList metaNamePairs;
        for (int k = 1; k <= numClasses; ++k) {
            QString cname = (k - 1 < options.classNames.size() &&
                             !options.classNames[k - 1].trimmed().isEmpty())
                ? options.classNames[k - 1].trimmed()
                : thematicDefaultClassName(k);
            resolvedNames << cname;
            metaNamePairs << QStringLiteral("%1:%2").arg(k).arg(cname);
        }

        TempFileGuard classGuard{
            outInfo.absoluteFilePath() + QStringLiteral(".onnx-%1.tif")
                .arg(QUuid::createUuid().toString(QUuid::WithoutBraces))
        };

        char** createOpts = nullptr;
        createOpts = CSLSetNameValue(createOpts, "TILED", "YES");
        createOpts = CSLSetNameValue(createOpts, "COMPRESS", "LZW");
        createOpts = CSLSetNameValue(createOpts, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
        const QByteArray threadsStr = QByteArray::number(std::max(1, effectiveThreads));
        createOpts = CSLSetNameValue(createOpts, "NUM_THREADS", threadsStr.constData());
#endif

        {
            DatasetPtr dstDs(gtiff->Create(classGuard.path.toUtf8().constData(),
                                           width,
                                           height,
                                           1,
                                           GDT_Byte,
                                           createOpts));
            if (!dstDs) {
                CSLDestroy(createOpts);
                return fail(error, gdalErrorOr(QStringLiteral("Failed creating output classification GeoTIFF")));
            }

            double gt[6]{};
            if (srcDs->GetGeoTransform(gt) == CE_None) {
                dstDs->SetGeoTransform(gt);
            }
            const char* proj = srcDs->GetProjectionRef();
            if (proj != nullptr && *proj != '\0') {
                dstDs->SetProjection(proj);
            }

            dstDs->SetMetadataItem("CLASS_NAMES", metaNamePairs.join(QLatin1Char('|')).toUtf8().constData());
            dstDs->SetMetadataItem("AI_ENGINE",
                                   QStringLiteral("ONNX Runtime %1").arg(onnxRuntimeVersionString()).toUtf8().constData());
            dstDs->SetMetadataItem("AI_MODEL", QFileInfo(options.modelPath).fileName().toUtf8().constData());
            dstDs->SetMetadataItem("AI_TILE_SIZE", QByteArray::number(tileW).constData());
            dstDs->SetMetadataItem("AI_OVERLAP", QByteArray::number(overlap).constData());
            dstDs->SetMetadataItem("AI_HANN_BLENDING", useHann ? "YES" : "NO");

            GDALRasterBand* outBand = dstDs->GetRasterBand(1);
            outBand->SetNoDataValue(0.0);

            GDALColorTable colorTable(GPI_RGB);
            const GDALColorEntry transparent{0, 0, 0, 0};
            colorTable.SetColorEntry(0, &transparent);
            char** catNames = nullptr;
            catNames = CSLAddString(catNames, "NoData");
            for (int k = 1; k <= numClasses; ++k) {
                int r = 0, g = 0, b = 0;
                thematicClassDefaultColor(k, &r, &g, &b);
                const GDALColorEntry entry{
                    static_cast<short>(r),
                    static_cast<short>(g),
                    static_cast<short>(b),
                    255
                };
                colorTable.SetColorEntry(k, &entry);
                catNames = CSLAddString(catNames, resolvedNames[k - 1].toUtf8().constData());
            }
            outBand->SetColorTable(&colorTable);
            outBand->SetColorInterpretation(GCI_PaletteIndex);
            outBand->SetCategoryNames(catNames);
            CSLDestroy(catNames);

            if (outBand->RasterIO(GF_Write,
                                  0,
                                  0,
                                  width,
                                  height,
                                  classMap.data(),
                                  width,
                                  height,
                                  GDT_Byte,
                                  0,
                                  0) != CE_None) {
                CSLDestroy(createOpts);
                return fail(error, gdalErrorOr(QStringLiteral("Failed writing thematic classification pixels")));
            }
            dstDs->FlushCache();
        }

        TempFileGuard confGuard;
        if (writeConfidence) {
            confGuard.path = confInfo.absoluteFilePath() + QStringLiteral(".conf-%1.tif")
                .arg(QUuid::createUuid().toString(QUuid::WithoutBraces));
            DatasetPtr confDs(gtiff->Create(confGuard.path.toUtf8().constData(),
                                            width,
                                            height,
                                            1,
                                            GDT_Float32,
                                            createOpts));
            if (!confDs) {
                CSLDestroy(createOpts);
                return fail(error, gdalErrorOr(QStringLiteral("Failed creating confidence GeoTIFF")));
            }
            double gt[6]{};
            if (srcDs->GetGeoTransform(gt) == CE_None) {
                confDs->SetGeoTransform(gt);
            }
            const char* proj = srcDs->GetProjectionRef();
            if (proj != nullptr && *proj != '\0') {
                confDs->SetProjection(proj);
            }
            GDALRasterBand* confBand = confDs->GetRasterBand(1);
            confBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN());
            confBand->SetDescription("Max Softmax Confidence [0..1]");
            if (confBand->RasterIO(GF_Write,
                                   0,
                                   0,
                                   width,
                                   height,
                                   confMap.data(),
                                   width,
                                   height,
                                   GDT_Float32,
                                   0,
                                   0) != CE_None) {
                CSLDestroy(createOpts);
                return fail(error, gdalErrorOr(QStringLiteral("Failed writing confidence raster pixels")));
            }
            confDs->FlushCache();
        }
        CSLDestroy(createOpts);

        // Atomic commit
        QFile::remove(outInfo.absoluteFilePath());
        QFile::remove(outInfo.absoluteFilePath() + QStringLiteral(".aux.xml"));
        if (!QFile::rename(classGuard.path, outInfo.absoluteFilePath())) {
            return fail(error, QStringLiteral("Failed committing output classification GeoTIFF: %1")
                                   .arg(outputClassRaster));
        }
        classGuard.release();

        if (writeConfidence) {
            QFile::remove(confInfo.absoluteFilePath());
            QFile::remove(confInfo.absoluteFilePath() + QStringLiteral(".aux.xml"));
            if (!QFile::rename(confGuard.path, confInfo.absoluteFilePath())) {
                return fail(error, QStringLiteral("Failed committing confidence GeoTIFF: %1")
                                       .arg(options.confidenceOutputPath));
            }
            confGuard.release();
        }

        const double elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wallStart).count();
        const double megaPixels = static_cast<double>(numPixels) / 1.0e6;
        const double throughput = megaPixels / std::max(1.0e-6, elapsedMs / 1000.0);

        double totalConfSum = 0.0;
        for (double s : classConfSums) {
            totalConfSum += s;
        }
        const double overallMeanConf =
            (validCount > 0) ? (totalConfSum / static_cast<double>(validCount)) : 0.0;

        if (report != nullptr) {
            report->modelInfo = modelInfo;
            report->rasterWidth = width;
            report->rasterHeight = height;
            report->numClasses = numClasses;
            report->tileSizeUsed = tileW;
            report->overlapUsed = overlap;
            report->hannBlendingUsed = useHann;
            report->tilesProcessed = totalTiles;
            report->validPixels = validCount;
            report->invalidPixels = invalidCount;
            report->meanConfidence = overallMeanConf;
            report->elapsedMs = elapsedMs;
            report->throughputMPixelsPerSec = throughput;
            report->outputClassRasterPath = outInfo.absoluteFilePath();
            if (writeConfidence) {
                report->confidenceRasterPath = confInfo.absoluteFilePath();
            }

            for (int k = 1; k <= numClasses; ++k) {
                const std::size_t ki = static_cast<std::size_t>(k - 1);
                OnnxClassStat cs;
                cs.classId = k;
                cs.className = resolvedNames[k - 1];
                thematicClassDefaultColor(k, &cs.colorR, &cs.colorG, &cs.colorB);
                cs.pixelCount = classCounts[ki];
                cs.ratio = (validCount > 0)
                    ? (static_cast<double>(cs.pixelCount) / static_cast<double>(validCount))
                    : 0.0;
                cs.meanConfidence = (cs.pixelCount > 0)
                    ? (classConfSums[ki] / static_cast<double>(cs.pixelCount))
                    : 0.0;
                report->classes.push_back(cs);
            }

            report->lines << QStringLiteral("ONNX Runtime %1 重叠滑窗推理完成：%2×%3 (%4 块 %5×%6，重叠 %7 px，2D Hann 羽化：%8)")
                                 .arg(onnxRuntimeVersionString())
                                 .arg(width)
                                 .arg(height)
                                 .arg(totalTiles)
                                 .arg(tileW)
                                 .arg(tileH)
                                 .arg(overlap)
                                 .arg(useHann ? QStringLiteral("开启") : QStringLiteral("关闭"));
            report->lines << QStringLiteral("平均置信度：%1%，吞吐率：%2 MPixels/s，总耗时：%3 ms")
                                 .arg(overallMeanConf * 100.0, 0, 'f', 2)
                                 .arg(throughput, 0, 'f', 2)
                                 .arg(elapsedMs, 0, 'f', 1);
            for (const auto& cs : report->classes) {
                report->lines << QStringLiteral("  - [%1] %2：%3 像元 (%4%)，平均置信度 %5%")
                                     .arg(cs.classId)
                                     .arg(cs.className)
                                     .arg(cs.pixelCount)
                                     .arg(cs.ratio * 100.0, 0, 'f', 2)
                                     .arg(cs.meanConfidence * 100.0, 0, 'f', 2);
            }
        }

        if (progress) {
            progress(1.0);
        }
        return true;
    } catch (const Ort::Exception& ex) {
        return fail(error, QStringLiteral("ONNX Runtime exception: %1").arg(QString::fromUtf8(ex.what())));
    } catch (const std::exception& ex) {
        return fail(error, QStringLiteral("AI segmentation failed: %1").arg(QString::fromUtf8(ex.what())));
    }
#endif
}
