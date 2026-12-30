// ============================================================================
// openrs_bench.cpp — OpenRS Studio v2.0 Quantitative Multi-Core & AI Benchmark
// ----------------------------------------------------------------------------
// Standalone C++17 CLI benchmark evaluating single-thread (1T) vs multi-thread
// (NT) wall-clock execution time, speedup (T1 / TN), and pixel throughput
// (MPixels/s) across 12 heavy remote sensing & geospatial AI workloads:
//   1. Gram-Schmidt Pansharpening Fusion (512x512x4 MS + 2048x2048 Pan -> 4.19 MP)
//   2. PCA Pansharpening Fusion          (512x512x4 MS + 2048x2048 Pan -> 4.19 MP)
//   3. Fusion Quality Evaluation         (12 Metrics, Full-Res + Wald, 2048x2048x4)
//   4. Spatial 5x5 Gaussian Convolution  (2048x2048x4 -> 4.19 MP)
//   5. Spatial 3x3 Median Filter         (2048x2048x4 -> 4.19 MP)
//   6. K-Means Unsupervised Clustering   (2048x2048x4, K=6, 15 iterations)
//   7. Maximum Likelihood Classification (2048x2048x4, 4 classes, 4 bands)
//   8. Bi-Temporal CVA Change Detection  (2048x2048x4 T1/T2, Otsu + 7x7 morphology)
//   9. Sliding-Window GLCM Texture       (1024x1024x1, 7x7 window, 32 gray levels)
//  10. GMM-EM Probabilistic Clustering   (1024x1024x1, K=4, 10 EM iterations)
//  11. ONNX Overlap-Tile AI Segmentation (1024x1024x4, 128x128 tiles, 32px Hann)
//  12. OGR Sieve + GeoJSON Vectorization (1024x1024x1 thematic -> OGR polygons)
//
// Usage:
//   openrs_bench [--output <report.md>] [--threads <N>]
// ============================================================================

#include "RasterAiInference.h"
#include "RasterChangeDetection.h"
#include "RasterClassification.h"
#include "RasterEnhancement.h"
#include "RasterFusion.h"
#include "RasterTexture.h"
#include "RasterVectorize.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QString>
#include <QStringList>
#include <QSysInfo>
#include <QTemporaryDir>
#include <QTextStream>

#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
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

// Deterministic SplitMix64 pseudo-random generator for reproducible synthetic scenes.
class DeterministicRng {
public:
    explicit DeterministicRng(std::uint64_t seed) : state_(seed) {}

    std::uint64_t nextU64() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return static_cast<double>(nextU64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double normal(double mean, double stddev) {
        const double u1 = std::max(1e-12, uniform01());
        const double u2 = uniform01();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        return mean + stddev * mag * std::cos(2.0 * kPi * u2);
    }

private:
    std::uint64_t state_;
};

// ----------------------------------------------------------------------------
// Minimal Self-Contained ONNX Opset 13 Protobuf Builder
// Synthesizes a valid 3-layer 4-band -> 4-class Conv2D + ReLU CNN .onnx model
// whenever samples/models/landcover_4band_seg.onnx is not present in the working
// directory, keeping openrs_bench 100% standalone.
// ----------------------------------------------------------------------------
namespace OnnxProtoBuilder {

void appendVarint(std::string* buf, std::uint64_t v) {
    while (v >= 0x80ULL) {
        buf->push_back(static_cast<char>((v & 0x7FULL) | 0x80ULL));
        v >>= 7;
    }
    buf->push_back(static_cast<char>(v & 0x7FULL));
}

void appendTag(std::string* buf, std::uint32_t fieldNumber, std::uint32_t wireType) {
    appendVarint(buf, (static_cast<std::uint64_t>(fieldNumber) << 3) | wireType);
}

void appendVarintField(std::string* buf, std::uint32_t fieldNumber, std::uint64_t value) {
    appendTag(buf, fieldNumber, 0);
    appendVarint(buf, value);
}

void appendBytesField(std::string* buf, std::uint32_t fieldNumber, const std::string& payload) {
    appendTag(buf, fieldNumber, 2);
    appendVarint(buf, payload.size());
    buf->append(payload);
}

std::string buildAttrInts(const std::string& name, const std::vector<std::int64_t>& values) {
    std::string a;
    appendBytesField(&a, 1, name);
    for (std::int64_t v : values) {
        appendVarintField(&a, 8, static_cast<std::uint64_t>(v));
    }
    appendVarintField(&a, 20, 7); // AttributeProto::INTS = 7
    return a;
}

std::string buildFloatInitializer(const std::string& name,
                                  const std::vector<std::int64_t>& dims,
                                  const std::vector<float>& values) {
    std::string t;
    for (std::int64_t d : dims) {
        appendVarintField(&t, 1, static_cast<std::uint64_t>(d));
    }
    appendVarintField(&t, 2, 1); // TensorProto::FLOAT = 1
    appendBytesField(&t, 8, name);
    std::string raw(values.size() * sizeof(float), '\0');
    if (!values.empty()) {
        std::memcpy(&raw[0], values.data(), values.size() * sizeof(float));
    }
    appendBytesField(&t, 9, raw);
    return t;
}

std::string build4DValueInfo(const std::string& name, std::int64_t n, std::int64_t c) {
    auto dimVal = [](std::int64_t v) {
        std::string d;
        appendVarintField(&d, 1, static_cast<std::uint64_t>(v));
        return d;
    };
    auto dimParam = [](const std::string& p) {
        std::string d;
        appendBytesField(&d, 2, p);
        return d;
    };
    std::string shape;
    appendBytesField(&shape, 1, dimVal(n));
    appendBytesField(&shape, 1, dimVal(c));
    appendBytesField(&shape, 1, dimParam("H"));
    appendBytesField(&shape, 1, dimParam("W"));

    std::string tensorType;
    appendVarintField(&tensorType, 1, 1); // FLOAT = 1
    appendBytesField(&tensorType, 2, shape);

    std::string typeProto;
    appendBytesField(&typeProto, 1, tensorType);

    std::string vi;
    appendBytesField(&vi, 1, name);
    appendBytesField(&vi, 2, typeProto);
    return vi;
}

std::string buildNode(const std::string& opType,
                      const std::string& name,
                      const std::vector<std::string>& inputs,
                      const std::vector<std::string>& outputs,
                      const std::vector<std::string>& attrs = {}) {
    std::string n;
    for (const auto& in : inputs) appendBytesField(&n, 1, in);
    for (const auto& out : outputs) appendBytesField(&n, 2, out);
    appendBytesField(&n, 3, name);
    appendBytesField(&n, 4, opType);
    for (const auto& at : attrs) appendBytesField(&n, 5, at);
    return n;
}

bool writeSynthetic4BandSegOnnx(const QString& path) {
    DeterministicRng rng(0x202604B00CULL);
    auto initWeights = [&](std::size_t n, double scale) {
        std::vector<float> w(n);
        for (std::size_t i = 0; i < n; ++i) {
            w[i] = static_cast<float>(rng.normal(0.0, scale));
        }
        return w;
    };

    // Architecture: Conv(4->16, 3x3, pad=1) -> Relu -> Conv(16->16, 3x3, pad=1) -> Relu -> Conv(16->4, 1x1)
    const auto w1 = initWeights(16 * 4 * 3 * 3, 0.25);
    const std::vector<float> b1(16, 0.05f);
    const auto w2 = initWeights(16 * 16 * 3 * 3, 0.18);
    const std::vector<float> b2(16, 0.02f);
    const auto w3 = initWeights(4 * 16 * 1 * 1, 0.30);
    const std::vector<float> b3 = {-0.10f, 0.08f, -0.04f, 0.06f};

    const std::vector<std::string> conv3x3Attrs = {
        buildAttrInts("kernel_shape", {3, 3}),
        buildAttrInts("pads", {1, 1, 1, 1}),
        buildAttrInts("strides", {1, 1})
    };
    const std::vector<std::string> conv1x1Attrs = {
        buildAttrInts("kernel_shape", {1, 1}),
        buildAttrInts("pads", {0, 0, 0, 0}),
        buildAttrInts("strides", {1, 1})
    };

    std::string graph;
    appendBytesField(&graph, 1, buildNode("Conv", "conv1", {"input", "w1", "b1"}, {"h1"}, conv3x3Attrs));
    appendBytesField(&graph, 1, buildNode("Relu", "relu1", {"h1"}, {"a1"}));
    appendBytesField(&graph, 1, buildNode("Conv", "conv2", {"a1", "w2", "b2"}, {"h2"}, conv3x3Attrs));
    appendBytesField(&graph, 1, buildNode("Relu", "relu2", {"h2"}, {"a2"}));
    appendBytesField(&graph, 1, buildNode("Conv", "conv3", {"a2", "w3", "b3"}, {"logits"}, conv1x1Attrs));
    appendBytesField(&graph, 2, "openrs_bench_4band_seg");
    appendBytesField(&graph, 5, buildFloatInitializer("w1", {16, 4, 3, 3}, w1));
    appendBytesField(&graph, 5, buildFloatInitializer("b1", {16}, b1));
    appendBytesField(&graph, 5, buildFloatInitializer("w2", {16, 16, 3, 3}, w2));
    appendBytesField(&graph, 5, buildFloatInitializer("b2", {16}, b2));
    appendBytesField(&graph, 5, buildFloatInitializer("w3", {4, 16, 1, 1}, w3));
    appendBytesField(&graph, 5, buildFloatInitializer("b3", {4}, b3));
    appendBytesField(&graph, 11, build4DValueInfo("input", 1, 4));
    appendBytesField(&graph, 12, build4DValueInfo("logits", 1, 4));

    std::string opset;
    appendBytesField(&opset, 1, "");
    appendVarintField(&opset, 2, 13);

    std::string model;
    appendVarintField(&model, 1, 7); // ir_version = 7
    appendBytesField(&model, 2, "OpenRS-Studio-Bench");
    appendBytesField(&model, 7, graph);
    appendBytesField(&model, 8, opset);

    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        return false;
    }
    f.write(model.data(), static_cast<qint64>(model.size()));
    f.close();
    return true;
}

} // namespace OnnxProtoBuilder

QString queryCpuModel() {
#ifdef _WIN32
    HKEY hKey = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                      L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                      0,
                      KEY_READ,
                      &hKey) == ERROR_SUCCESS) {
        wchar_t buffer[256]{};
        DWORD bufferBytes = sizeof(buffer) - sizeof(wchar_t);
        DWORD valueType = 0;
        const LONG status = RegQueryValueExW(
            hKey, L"ProcessorNameString", nullptr, &valueType,
            reinterpret_cast<LPBYTE>(buffer), &bufferBytes);
        RegCloseKey(hKey);
        if (status == ERROR_SUCCESS && (valueType == REG_SZ || valueType == REG_EXPAND_SZ)) {
            const QString name = QString::fromWCharArray(buffer).trimmed();
            if (!name.isEmpty()) {
                return name;
            }
        }
    }
#endif
    const QByteArray envCpu = qgetenv("PROCESSOR_IDENTIFIER");
    if (!envCpu.isEmpty()) {
        return QString::fromLocal8Bit(envCpu).trimmed();
    }
    return QSysInfo::currentCpuArchitecture();
}

QString queryCompilerDescription() {
#if defined(_MSC_FULL_VER)
    return QStringLiteral("MSVC %1 (_MSC_VER %2, C++17)")
        .arg(_MSC_FULL_VER)
        .arg(_MSC_VER);
#elif defined(__clang__)
    return QStringLiteral("Clang %1.%2.%3 (C++17)")
        .arg(__clang_major__)
        .arg(__clang_minor__)
        .arg(__clang_patchlevel__);
#elif defined(__GNUC__)
    return QStringLiteral("GCC %1.%2.%3 (C++17)")
        .arg(__GNUC__)
        .arg(__GNUC_MINOR__)
        .arg(__GNUC_PATCHLEVEL__);
#else
    return QStringLiteral("C++17 Compiler");
#endif
}

QString queryOpenMpDescription() {
#ifdef _OPENMP
    return QStringLiteral("Enabled (_OPENMP=%1)").arg(_OPENMP);
#else
    return QStringLiteral("Disabled (Single-Thread Fallback)");
#endif
}

void removeOutputArtifacts(const QString& outputPath) {
    if (outputPath.isEmpty()) {
        return;
    }
    QFile::remove(outputPath);
    QFile::remove(outputPath + QStringLiteral(".aux.xml"));
    QFile::remove(outputPath + QStringLiteral(".msk"));
    QFile::remove(outputPath + QStringLiteral(".tmp"));
}

// Writes an uncompressed tiled GeoTIFF fixture with UTM Zone 48N CRS.
void writeSyntheticGeoTiff(const QString& path,
                           int width,
                           int height,
                           int bands,
                           double pixelSizeMeters,
                           const std::vector<float>& bandMajorBuffer) {
    const std::size_t planeSize = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (bandMajorBuffer.size() != planeSize * static_cast<std::size_t>(bands)) {
        throw std::runtime_error("Synthetic buffer size mismatch.");
    }

    removeOutputArtifacts(path);
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (driver == nullptr) {
        throw std::runtime_error("GDAL GTiff driver is unavailable.");
    }

    char** options = nullptr;
    options = CSLSetNameValue(options, "TILED", "YES");
    options = CSLSetNameValue(options, "BLOCKXSIZE", "256");
    options = CSLSetNameValue(options, "BLOCKYSIZE", "256");
    DatasetPtr ds(driver->Create(path.toUtf8().constData(),
                                 width,
                                 height,
                                 bands,
                                 GDT_Float32,
                                 options));
    CSLDestroy(options);
    if (!ds) {
        throw std::runtime_error("Failed to create synthetic GeoTIFF fixture: " +
                                 path.toStdString());
    }

    double geoTransform[6] = {
        400000.0, pixelSizeMeters, 0.0,
        3400000.0, 0.0, -pixelSizeMeters
    };
    ds->SetGeoTransform(geoTransform);

    OGRSpatialReference srs;
    if (srs.importFromEPSG(32648) == OGRERR_NONE) {
        char* wkt = nullptr;
        if (srs.exportToWkt(&wkt) == OGRERR_NONE && wkt != nullptr) {
            ds->SetProjection(wkt);
            CPLFree(wkt);
        }
    }

    for (int b = 0; b < bands; ++b) {
        GDALRasterBand* band = ds->GetRasterBand(b + 1);
        const float* src = bandMajorBuffer.data() + static_cast<std::size_t>(b) * planeSize;
        if (band->RasterIO(GF_Write,
                           0,
                           0,
                           width,
                           height,
                           const_cast<float*>(src),
                           width,
                           height,
                           GDT_Float32,
                           0,
                           0) != CE_None) {
            throw std::runtime_error("Failed writing synthetic band data.");
        }
    }
    ds->FlushCache();
}

struct SyntheticFixtures {
    QString ms512Path;
    QString pan2048Path;
    QString fusedRefPath;
    QString ms2048T1Path;
    QString ms2048T2Path;
    QString ms1024Path;
    QString tex1024Path;
    QString thematic1024Path;
    QString onnxModelPath;
    std::vector<TrainingRegion> mlcTrainingRegions;
};

QString resolveOrCreateBenchmarkOnnxModel(const QString& tempDirPath) {
    QStringList candidateRoots;
    candidateRoots << QDir::currentPath();
    if (!QCoreApplication::applicationDirPath().isEmpty()) {
        QDir appDir(QCoreApplication::applicationDirPath());
        candidateRoots << appDir.absolutePath();
        if (appDir.cdUp()) {
            candidateRoots << appDir.absolutePath();
            if (appDir.cdUp()) {
                candidateRoots << appDir.absolutePath();
            }
        }
    }
    for (const QString& root : candidateRoots) {
        const QString bundled =
            QDir(root).filePath(QStringLiteral("samples/models/landcover_4band_seg.onnx"));
        if (QFileInfo::exists(bundled)) {
            OnnxModelInfo info;
            QString err;
            if (!onnxRuntimeAvailable() ||
                (inspectOnnxModel(bundled, &info, &err) && info.expectedChannels == 4)) {
                return QFileInfo(bundled).absoluteFilePath();
            }
        }
    }
    const QString synthModel =
        QDir(tempDirPath).filePath(QStringLiteral("bench_4band_cnn_seg.onnx"));
    if (!OnnxProtoBuilder::writeSynthetic4BandSegOnnx(synthModel)) {
        throw std::runtime_error("Failed writing synthetic ONNX benchmark model.");
    }
    return synthModel;
}

// Builds all synthetic remote sensing GeoTIFF & ONNX fixtures in tempDir.
SyntheticFixtures generateFixtures(const QString& tempDirPath) {
    SyntheticFixtures fx;
    const QDir dir(tempDirPath);
    fx.ms512Path = dir.filePath(QStringLiteral("bench_ms_512x512_4b.tif"));
    fx.pan2048Path = dir.filePath(QStringLiteral("bench_pan_2048x2048_1b.tif"));
    fx.fusedRefPath = dir.filePath(QStringLiteral("bench_fused_gs_ref_2048x2048_4b.tif"));
    fx.ms2048T1Path = dir.filePath(QStringLiteral("bench_ms_2048x2048_4b_t1.tif"));
    fx.ms2048T2Path = dir.filePath(QStringLiteral("bench_ms_2048x2048_4b_t2.tif"));
    fx.ms1024Path = dir.filePath(QStringLiteral("bench_ms_1024x1024_4b.tif"));
    fx.tex1024Path = dir.filePath(QStringLiteral("bench_tex_1024x1024_1b.tif"));
    fx.thematic1024Path = dir.filePath(QStringLiteral("bench_thematic_1024x1024_1b.tif"));
    fx.onnxModelPath = resolveOrCreateBenchmarkOnnxModel(tempDirPath);

    // ------------------------------------------------------------------------
    // 1. 2048x2048x4 Multispectral Scene (T1 & T2) + 1024x1024x4 Crop + 4 ROIs
    // ------------------------------------------------------------------------
    {
        constexpr int W = 2048;
        constexpr int H = 2048;
        constexpr int B = 4;
        const std::size_t plane = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        std::vector<float> t1(plane * B, 0.0f);
        std::vector<float> t2(plane * B, 0.0f);

        const double endmembers[6][4] = {
            {320.0, 410.0, 260.0, 140.0},
            {380.0, 620.0, 340.0, 2150.0},
            {460.0, 780.0, 520.0, 1780.0},
            {760.0, 980.0, 1240.0, 1420.0},
            {890.0, 940.0, 980.0, 1020.0},
            {1580.0, 1660.0, 1740.0, 1820.0}
        };

        const TrainingRegion r1{1, 96, 96, 64, 64, {}};
        const TrainingRegion r2{2, 1720, 120, 64, 64, {}};
        const TrainingRegion r3{3, 140, 1720, 64, 64, {}};
        const TrainingRegion r4{4, 1700, 1700, 64, 64, {}};
        fx.mlcTrainingRegions = {r1, r2, r3, r4};

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < H; ++y) {
            DeterministicRng rng(0xA51C9E37ULL ^ (static_cast<std::uint64_t>(y) * 0x9E3779B97F4A7C15ULL));
            const double ny = static_cast<double>(y) / static_cast<double>(H);
            for (int x = 0; x < W; ++x) {
                const double nx = static_cast<double>(x) / static_cast<double>(W);
                const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(W) +
                                        static_cast<std::size_t>(x);

                double w[6];
                const double riverDist = std::abs(ny - (0.32 + 0.12 * std::sin(2.0 * kPi * nx * 1.5)));
                w[0] = std::exp(-riverDist * riverDist / 0.0045);
                w[1] = std::exp(-((nx - 0.78) * (nx - 0.78) + (ny - 0.24) * (ny - 0.24)) / 0.11);
                w[2] = 0.55 + 0.45 * std::sin(2.0 * kPi * (1.7 * nx + 1.3 * ny));
                w[3] = std::exp(-((nx - 0.22) * (nx - 0.22) + (ny - 0.78) * (ny - 0.78)) / 0.12);
                w[4] = std::exp(-((nx - 0.74) * (nx - 0.74) + (ny - 0.74) * (ny - 0.74)) / 0.09);
                const double roadGrid = (std::abs(std::sin(kPi * nx * 28.0)) < 0.08 ||
                                         std::abs(std::sin(kPi * ny * 28.0)) < 0.08)
                                            ? 0.85
                                            : 0.12;
                w[5] = roadGrid * (0.3 + 0.7 * nx * ny);

                auto inRect = [&](const TrainingRegion& r) {
                    return x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
                };
                if (inRect(r1)) {
                    w[0] = 1.0; w[1] = w[2] = w[3] = w[4] = w[5] = 0.0;
                } else if (inRect(r2)) {
                    w[1] = 1.0; w[0] = w[2] = w[3] = w[4] = w[5] = 0.0;
                } else if (inRect(r3)) {
                    w[3] = 1.0; w[0] = w[1] = w[2] = w[4] = w[5] = 0.0;
                } else if (inRect(r4)) {
                    w[5] = 1.0; w[0] = w[1] = w[2] = w[3] = w[4] = 0.0;
                }

                double wSum = 0.0;
                for (double wk : w) {
                    wSum += wk;
                }
                const double invWSum = (wSum > 1e-9) ? (1.0 / wSum) : 1.0;
                const double topoShade =
                    1.0 + 0.08 * std::cos(2.0 * kPi * nx * 6.0) * std::sin(2.0 * kPi * ny * 5.0);

                const bool urbanExpansionChange =
                    (x >= 520 && x < 920 && y >= 560 && y < 880) ||
                    ((x - 1380) * (x - 1380) + (y - 980) * (y - 980) < 180 * 180);
                const bool vegetationLossChange =
                    (x >= 1080 && x < 1360 && y >= 340 && y < 560);

                for (int b = 0; b < B; ++b) {
                    double baseVal = 0.0;
                    for (int k = 0; k < 6; ++k) {
                        baseVal += (w[k] * invWSum) * endmembers[k][b];
                    }
                    const double n1 = rng.normal(0.0, 38.0);
                    const double n2 = rng.normal(0.0, 38.0);
                    const double v1 = std::clamp(baseVal * topoShade + n1, 40.0, 3500.0);

                    double delta = 6.0 * std::sin(2.0 * kPi * (nx + ny));
                    if (urbanExpansionChange) {
                        const double targetUrban[4] = {1520.0, 1610.0, 1700.0, 1760.0};
                        delta = (targetUrban[b] - baseVal) * 0.85;
                    } else if (vegetationLossChange) {
                        const double targetSoil[4] = {790.0, 1010.0, 1290.0, 1360.0};
                        delta = (targetSoil[b] - baseVal) * 0.85;
                    }
                    const double v2 = std::clamp(baseVal * topoShade + delta + n2, 40.0, 3500.0);

                    t1[static_cast<std::size_t>(b) * plane + idx] = static_cast<float>(v1);
                    t2[static_cast<std::size_t>(b) * plane + idx] = static_cast<float>(v2);
                }
            }
        }

        writeSyntheticGeoTiff(fx.ms2048T1Path, W, H, B, 2.5, t1);
        writeSyntheticGeoTiff(fx.ms2048T2Path, W, H, B, 2.5, t2);

        // 1024x1024x4 sub-scene for ONNX Overlap-Tile AI Segmentation benchmark
        constexpr int AI_W = 1024;
        constexpr int AI_H = 1024;
        const std::size_t aiPlane = static_cast<std::size_t>(AI_W) * static_cast<std::size_t>(AI_H);
        std::vector<float> ms1024(aiPlane * B, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int y = 0; y < AI_H; ++y) {
                const float* srcRow = t1.data() + static_cast<std::size_t>(b) * plane +
                                      static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                float* dstRow = ms1024.data() + static_cast<std::size_t>(b) * aiPlane +
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(AI_W);
                std::copy_n(srcRow, AI_W, dstRow);
            }
        }
        writeSyntheticGeoTiff(fx.ms1024Path, AI_W, AI_H, B, 2.5, ms1024);

        // --------------------------------------------------------------------
        // 2. 1:4 Pansharpening Pair: 512x512x4 MS (10 m) + 2048x2048x1 Pan (2.5 m)
        // --------------------------------------------------------------------
        constexpr int MS_W = 512;
        constexpr int MS_H = 512;
        constexpr int RATIO = 4;
        const std::size_t msPlane = static_cast<std::size_t>(MS_W) * static_cast<std::size_t>(MS_H);
        std::vector<float> ms512(msPlane * B, 0.0f);
        std::vector<float> pan2048(plane, 0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < H; ++y) {
            DeterministicRng panRng(0x5F3759DFULL ^ (static_cast<std::uint64_t>(y) * 2654435761ULL));
            for (int x = 0; x < W; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(W) +
                                        static_cast<std::size_t>(x);
                const double b0 = t1[0 * plane + idx];
                const double b1 = t1[1 * plane + idx];
                const double b2 = t1[2 * plane + idx];
                const double b3 = t1[3 * plane + idx];
                const double fineDetail =
                    95.0 * std::sin(0.35 * x) * std::cos(0.35 * y) +
                    55.0 * (((x / 6 + y / 6) % 2 == 0) ? 1.0 : -1.0);
                const double panVal =
                    0.18 * b0 + 0.32 * b1 + 0.30 * b2 + 0.20 * b3 + fineDetail + panRng.normal(0.0, 14.0);
                pan2048[idx] = static_cast<float>(std::clamp(panVal, 40.0, 3600.0));
            }
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int my = 0; my < MS_H; ++my) {
            for (int mx = 0; mx < MS_W; ++mx) {
                const std::size_t mIdx =
                    static_cast<std::size_t>(my) * static_cast<std::size_t>(MS_W) +
                    static_cast<std::size_t>(mx);
                for (int b = 0; b < B; ++b) {
                    double acc = 0.0;
                    for (int dy = 0; dy < RATIO; ++dy) {
                        const std::size_t py = static_cast<std::size_t>(my * RATIO + dy);
                        for (int dx = 0; dx < RATIO; ++dx) {
                            const std::size_t px = static_cast<std::size_t>(mx * RATIO + dx);
                            acc += t1[static_cast<std::size_t>(b) * plane + py * W + px];
                        }
                    }
                    ms512[static_cast<std::size_t>(b) * msPlane + mIdx] =
                        static_cast<float>(acc * (1.0 / (RATIO * RATIO)));
                }
            }
        }

        writeSyntheticGeoTiff(fx.ms512Path, MS_W, MS_H, B, 10.0, ms512);
        writeSyntheticGeoTiff(fx.pan2048Path, W, H, 1, 2.5, pan2048);
    }

    // ------------------------------------------------------------------------
    // 3. 1024x1024x1 Textured Scene (GLCM / GMM) & 1024x1024x1 Thematic Map
    // ------------------------------------------------------------------------
    {
        constexpr int W = 1024;
        constexpr int H = 1024;
        std::vector<float> tex(static_cast<std::size_t>(W) * static_cast<std::size_t>(H), 0.0f);
        std::vector<float> thematic(static_cast<std::size_t>(W) * static_cast<std::size_t>(H), 1.0f);
        const double modes[4] = {240.0, 680.0, 1180.0, 1720.0};

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < H; ++y) {
            DeterministicRng rng(0xC0FFEE1234ULL ^ (static_cast<std::uint64_t>(y) * 0x94D049BB133111EBULL));
            const double ny = static_cast<double>(y) / static_cast<double>(H);
            for (int x = 0; x < W; ++x) {
                const double nx = static_cast<double>(x) / static_cast<double>(W);
                const std::size_t idx =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(W) +
                    static_cast<std::size_t>(x);

                const double zoneField =
                    1.5 + 1.45 * std::sin(2.0 * kPi * (1.2 * nx + 0.9 * ny)) +
                    0.55 * std::cos(2.0 * kPi * (2.3 * nx - 1.7 * ny));
                const double pos = std::clamp(zoneField, 0.0, 3.0);
                const int lowIdx = std::min(2, static_cast<int>(std::floor(pos)));
                const double frac = pos - static_cast<double>(lowIdx);
                const double blendedMean =
                    (1.0 - frac) * modes[lowIdx] + frac * modes[lowIdx + 1];

                const double microTexture =
                    115.0 * std::sin(0.55 * x + 0.25 * y) * std::cos(0.45 * y - 0.20 * x) +
                    65.0 * (((x / 3 + y / 4) % 2 == 0) ? 1.0 : -1.0);
                const double val =
                    std::clamp(blendedMean + microTexture + rng.normal(0.0, 95.0), 20.0, 2400.0);
                tex[idx] = static_cast<float>(val);

                // Coherent 4-class thematic parcels + realistic salt-and-pepper speckle for OGR Sieve+Polygonize
                int cls = std::clamp(static_cast<int>(std::floor(pos + 0.5)) + 1, 1, 4);
                if (rng.uniform01() < 0.004) {
                    cls = ((cls % 4) + 1);
                }
                thematic[idx] = static_cast<float>(cls);
            }
        }

        writeSyntheticGeoTiff(fx.tex1024Path, W, H, 1, 5.0, tex);
        writeSyntheticGeoTiff(fx.thematic1024Path, W, H, 1, 2.8, thematic);
    }

    // Pre-generate reference Gram-Schmidt fused GeoTIFF for Fusion Evaluation benchmark.
    {
        FusionOptions gsOpts;
        gsOpts.method = FusionMethod::GramSchmidt;
        gsOpts.resampling = FusionResampling::Bilinear;
        gsOpts.matchHistogram = true;
        gsOpts.stretchOutput = false;
        FusionReport report;
        QString err;
        if (!fuseImages(fx.ms512Path, fx.pan2048Path, fx.fusedRefPath, gsOpts, &report, &err)) {
            throw std::runtime_error("Failed to generate reference fused image: " +
                                     err.toStdString());
        }
    }

    return fx;
}

struct BenchmarkCase {
    QString name;
    QString dimensionsLabel;
    double megaPixels = 0.0;
    QString tempOutputPath;
    int repetitions = 2;
    bool parallelKernel = true;
    std::function<bool(int threads, QString* error)> runner;
};

struct BenchmarkResult {
    QString name;
    QString dimensionsLabel;
    double megaPixels = 0.0;
    double time1ThreadMs = 0.0;
    double timeNThreadsMs = 0.0;
    double speedup = 1.0;
    double throughputMPixelsPerSec = 0.0;
    bool parallelKernel = true;
};

double measureMedianMs(int threads,
                       int repetitions,
                       const QString& outputToClean,
                       const std::function<bool(int threads, QString* error)>& fn) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#endif

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repetitions));

    for (int r = 0; r < repetitions; ++r) {
        removeOutputArtifacts(outputToClean);
        QString error;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = fn(threads, &error);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            throw std::runtime_error("Benchmark execution failed: " + error.toStdString());
        }
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(elapsedMs);
    }

    removeOutputArtifacts(outputToClean);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main(int argc, char* argv[]) {
    QCoreApplication app(argc, argv);

    QString outputMarkdownPath;
    int requestedThreads = 0;

    const QStringList args = app.arguments();
    for (int i = 1; i < args.size(); ++i) {
        const QString& arg = args[i];
        if ((arg == QStringLiteral("--output") || arg == QStringLiteral("-o")) &&
            i + 1 < args.size()) {
            outputMarkdownPath = args[++i];
        } else if (arg == QStringLiteral("--threads") && i + 1 < args.size()) {
            requestedThreads = std::max(1, args[++i].toInt());
        } else if (arg == QStringLiteral("--help") || arg == QStringLiteral("-h")) {
            std::cout << "Usage: openrs_bench [--output <path.md>] [--threads <N>]\n";
            return 0;
        }
    }

    GDALAllRegister();
    CPLSetConfigOption("GDAL_CACHEMAX", "512");

    int maxThreads = 1;
#ifdef _OPENMP
    omp_set_dynamic(0);
    maxThreads = (requestedThreads > 0) ? requestedThreads : std::max(1, omp_get_max_threads());
    omp_set_num_threads(maxThreads);
#else
    if (requestedThreads > 0) {
        maxThreads = requestedThreads;
    }
#endif

    std::unique_ptr<QTemporaryDir> tempDirPtr = std::make_unique<QTemporaryDir>();
    if (!tempDirPtr->isValid()) {
        tempDirPtr = std::make_unique<QTemporaryDir>(
            QDir::current().filePath(QStringLiteral(".openrs_bench_tmp_XXXXXX")));
    }
    QTemporaryDir& tempDir = *tempDirPtr;
    if (!tempDir.isValid()) {
        std::cerr << "[openrs_bench] Failed to create temporary benchmark directory.\n";
        return 1;
    }

    try {
        std::cerr << "[openrs_bench] Generating synthetic GeoTIFF & ONNX benchmark fixtures in "
                  << tempDir.path().toStdString() << " ...\n";
        const SyntheticFixtures fx = generateFixtures(tempDir.path());
        const QDir outDir(tempDir.path());

        const std::vector<double> gaussian5x5 = {
            1.0 / 273.0,  4.0 / 273.0,  7.0 / 273.0,  4.0 / 273.0, 1.0 / 273.0,
            4.0 / 273.0, 16.0 / 273.0, 26.0 / 273.0, 16.0 / 273.0, 4.0 / 273.0,
            7.0 / 273.0, 26.0 / 273.0, 41.0 / 273.0, 26.0 / 273.0, 7.0 / 273.0,
            4.0 / 273.0, 16.0 / 273.0, 26.0 / 273.0, 16.0 / 273.0, 4.0 / 273.0,
            1.0 / 273.0,  4.0 / 273.0,  7.0 / 273.0,  4.0 / 273.0, 1.0 / 273.0
        };

        constexpr double kMp2048 = (2048.0 * 2048.0) / 1.0e6; // 4.194304 MPixels
        constexpr double kMp1024 = (1024.0 * 1024.0) / 1.0e6; // 1.048576 MPixels

        std::vector<BenchmarkCase> cases;

        // 1. Gram-Schmidt Pansharpening Fusion
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_gs_fusion.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Pansharpening Fusion (Gram-Schmidt)"),
                QStringLiteral("512x512x4 MS + 2048x2048 Pan"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    FusionOptions opts;
                    opts.method = FusionMethod::GramSchmidt;
                    opts.resampling = FusionResampling::Bilinear;
                    opts.matchHistogram = true;
                    opts.stretchOutput = false;
                    FusionReport report;
                    return fuseImages(fx.ms512Path, fx.pan2048Path, outPath, opts, &report, err);
                }
            });
        }

        // 2. PCA Pansharpening Fusion
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_pca_fusion.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Pansharpening Fusion (PCA)"),
                QStringLiteral("512x512x4 MS + 2048x2048 Pan"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    FusionOptions opts;
                    opts.method = FusionMethod::Pca;
                    opts.resampling = FusionResampling::Bilinear;
                    opts.matchHistogram = true;
                    opts.stretchOutput = false;
                    FusionReport report;
                    return fuseImages(fx.ms512Path, fx.pan2048Path, outPath, opts, &report, err);
                }
            });
        }

        // 3. Quantitative Fusion Evaluation (12 metrics: Full-Res + Wald Protocol)
        {
            cases.push_back(BenchmarkCase{
                QStringLiteral("Fusion Quality Evaluation (12 Metrics)"),
                QStringLiteral("2048x2048x4 Fused vs MS/Pan"),
                kMp2048,
                QString(),
                2,
                true,
                [fx](int, QString* err) {
                    FusionReport report;
                    return evaluateFusion(fx.fusedRefPath, fx.ms512Path, fx.pan2048Path, &report, err);
                }
            });
        }

        // 4. Spatial 5x5 Convolution (4 bands)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_conv5x5.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Spatial 5x5 Convolution (All Bands)"),
                QStringLiteral("2048x2048x4 (Float32)"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath, gaussian5x5](int, QString* err) {
                    EnhancementOptions opts;
                    opts.method = EnhancementMethod::CustomConvolution;
                    opts.band = 0;
                    opts.kernel = gaussian5x5;
                    QString summary;
                    return enhanceRaster(fx.ms2048T1Path, outPath, opts, &summary, err);
                }
            });
        }

        // 5. Spatial 3x3 Median Filter (4 bands)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_median3x3.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Spatial 3x3 Median Filter (All Bands)"),
                QStringLiteral("2048x2048x4 (Float32)"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    EnhancementOptions opts;
                    opts.method = EnhancementMethod::Median;
                    opts.band = 0;
                    QString summary;
                    return enhanceRaster(fx.ms2048T1Path, outPath, opts, &summary, err);
                }
            });
        }

        // 6. K-Means Unsupervised Clustering (K=6, 15 iterations)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_kmeans.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("K-Means Clustering (K=6, 15 iters)"),
                QStringLiteral("2048x2048x4 (Float32)"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    ClassificationOptions opts;
                    opts.method = ClassificationMethod::KMeans;
                    opts.bands = {1, 2, 3, 4};
                    opts.clusterCount = 6;
                    opts.maxIterations = 15;
                    opts.tolerance = 1.0e-12;
                    ClassificationReport report;
                    return classifyRaster(fx.ms2048T1Path, outPath, opts, &report, err, {});
                }
            });
        }

        // 7. Maximum Likelihood Supervised Classification (4 classes, 4 bands)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_mlc.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Maximum Likelihood (4 Classes, 4 Bands)"),
                QStringLiteral("2048x2048x4 (Float32)"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    ClassificationOptions opts;
                    opts.method = ClassificationMethod::MaximumLikelihood;
                    opts.bands = {1, 2, 3, 4};
                    opts.covarianceRegularization = 0.01;
                    opts.trainingRegions = fx.mlcTrainingRegions;
                    ClassificationReport report;
                    return classifyRaster(fx.ms2048T1Path, outPath, opts, &report, err, {});
                }
            });
        }

        // 8. Bi-Temporal CVA Change Detection
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_cva_change.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("CVA Change Detection (Otsu + Morphology)"),
                QStringLiteral("2x 2048x2048x4 (Float32)"),
                kMp2048,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    ChangeDetectionOptions opts;
                    opts.method = ChangeMethod::Cva;
                    opts.thresholdMode = ChangeThresholdMode::Otsu;
                    opts.band = 0;
                    opts.openRadius = 3;
                    opts.minimumPatchPixels = 30;
                    ChangeDetectionReport report;
                    return detectChanges(fx.ms2048T1Path, fx.ms2048T2Path, outPath, opts, &report, err);
                }
            });
        }

        // 9. Sliding-Window GLCM Haralick Texture (7x7 window, 32 gray levels)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_glcm_7x7.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("Sliding-Window GLCM Texture (7x7, 32 Levels)"),
                QStringLiteral("1024x1024x1 -> 4 Features"),
                kMp1024,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    GlcmOptions opts;
                    opts.band = 1;
                    opts.windowSize = 7;
                    opts.levels = 32;
                    opts.distance = 1;
                    GlcmReport report;
                    return computeGlcmTexture(fx.tex1024Path, outPath, opts, &report, err);
                }
            });
        }

        // 10. GMM-EM Probabilistic Clustering (K=4, 10 EM iterations)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_gmm_k4.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("GMM-EM Clustering (K=4, 10 iters)"),
                QStringLiteral("1024x1024x1 (Float32)"),
                kMp1024,
                outPath,
                2,
                true,
                [fx, outPath](int, QString* err) {
                    ClassificationOptions opts;
                    opts.method = ClassificationMethod::Gmm;
                    opts.bands = {1};
                    opts.clusterCount = 4;
                    opts.maxIterations = 10;
                    opts.tolerance = 1.0e-12;
                    opts.covarianceRegularization = 0.01;
                    ClassificationReport report;
                    return classifyRaster(fx.tex1024Path, outPath, opts, &report, err, {});
                }
            });
        }

        // 11. ONNX Runtime Overlap-Tile Hann-Blended AI Segmentation (v2.0)
        if (onnxRuntimeAvailable()) {
            const QString outPath = outDir.filePath(QStringLiteral("out_onnx_ai_seg.tif"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("ONNX Overlap-Tile AI Segmentation (Hann 128/32)"),
                QStringLiteral("1024x1024x4 -> 4 Classes"),
                kMp1024,
                outPath,
                2,
                true,
                [fx, outPath](int threads, QString* err) {
                    OnnxSegmentationOptions opts;
                    opts.modelPath = fx.onnxModelPath;
                    opts.bandIndices = {1, 2, 3, 4};
                    opts.tileSize = 128;
                    opts.overlap = 32;
                    opts.useHannBlending = true;
                    opts.normalization = OnnxNormalizationMode::Scale01FromMinMax;
                    opts.classNames = {
                        QStringLiteral("Water"),
                        QStringLiteral("Vegetation"),
                        QStringLiteral("Urban"),
                        QStringLiteral("BareSoil")
                    };
                    opts.intraOpThreads = threads;
                    OnnxSegmentationReport report;
                    return runOnnxSemanticSegmentation(fx.ms1024Path, outPath, opts, &report, err);
                }
            });
        }

        // 12. GDAL/OGR Thematic Sieve + GeoJSON Polygonization (v2.0)
        {
            const QString outPath = outDir.filePath(QStringLiteral("out_polygons.geojson"));
            cases.push_back(BenchmarkCase{
                QStringLiteral("OGR Sieve + Polygonization (GeoJSON + Area m^2)"),
                QStringLiteral("1024x1024x1 Thematic -> Polygons"),
                kMp1024,
                outPath,
                2,
                false,
                [fx, outPath](int, QString* err) {
                    VectorizeOptions opts;
                    opts.bandIndex = 1;
                    opts.eightConnected = true;
                    opts.minPatchPixels = 8;
                    opts.excludeZeroAndNoData = true;
                    opts.format = VectorExportFormat::GeoJson;
                    opts.orderedClassNames = {
                        QStringLiteral("Water"),
                        QStringLiteral("Vegetation"),
                        QStringLiteral("Urban"),
                        QStringLiteral("BareSoil")
                    };
                    VectorizeReport report;
                    return vectorizeThematicRaster(fx.thematic1024Path, outPath, opts, &report, err);
                }
            });
        }

        std::vector<BenchmarkResult> results;
        results.reserve(cases.size());

        for (std::size_t i = 0; i < cases.size(); ++i) {
            const BenchmarkCase& bc = cases[i];
            std::cerr << "[openrs_bench] (" << (i + 1) << "/" << cases.size() << ") "
                      << bc.name.toStdString() << " ...\n";

            // Untimed warm-up run at maxThreads to prime OS file cache, ORT arena, and OpenMP pool
            (void)measureMedianMs(maxThreads, 1, bc.tempOutputPath, bc.runner);

            const double tN =
                measureMedianMs(maxThreads, bc.repetitions, bc.tempOutputPath, bc.runner);
            const double t1 = bc.parallelKernel
                ? measureMedianMs(1, bc.repetitions, bc.tempOutputPath, bc.runner)
                : tN;

            const double safeTN = std::max(0.01, tN);
            const double speedup = bc.parallelKernel ? (t1 / safeTN) : 1.0;
            const double throughput = bc.megaPixels / (safeTN / 1000.0);

            results.push_back(BenchmarkResult{
                bc.name,
                bc.dimensionsLabel,
                bc.megaPixels,
                t1,
                tN,
                speedup,
                throughput,
                bc.parallelKernel
            });
        }

        double parallelGeomeanLogSum = 0.0;
        double parallelArithmeticSum = 0.0;
        int parallelCount = 0;
        double peakSpeedup = 0.0;
        QString peakWorkloadName;
        double onnxThroughput = 0.0;
        double ogrThroughput = 0.0;

        for (const auto& r : results) {
            if (r.parallelKernel) {
                parallelGeomeanLogSum += std::log(std::max(1e-6, r.speedup));
                parallelArithmeticSum += r.speedup;
                ++parallelCount;
                if (r.speedup > peakSpeedup) {
                    peakSpeedup = r.speedup;
                    peakWorkloadName = r.name;
                }
            }
            if (r.name.startsWith(QStringLiteral("ONNX"))) {
                onnxThroughput = r.throughputMPixelsPerSec;
            } else if (r.name.startsWith(QStringLiteral("OGR"))) {
                ogrThroughput = r.throughputMPixelsPerSec;
            }
        }

        const double meanSpeedup =
            (parallelCount > 0) ? (parallelArithmeticSum / static_cast<double>(parallelCount)) : 1.0;
        const double geomeanSpeedup =
            (parallelCount > 0) ? std::exp(parallelGeomeanLogSum / static_cast<double>(parallelCount)) : 1.0;

        const QString cpuModel = queryCpuModel();
        const QString compilerDesc = queryCompilerDescription();
        const QString openMpDesc = queryOpenMpDescription();
        const QString onnxDesc = onnxRuntimeAvailable()
            ? QStringLiteral("ONNX Runtime %1 (Overlap-Tile Hann Engine)").arg(onnxRuntimeVersionString())
            : QStringLiteral("Disabled");
        const QString gdalRelease =
            QString::fromUtf8(GDALVersionInfo("RELEASE_NAME"));
        const QString osDesc = QSysInfo::prettyProductName();
        const QString timestampUtc =
            QDateTime::currentDateTimeUtc().toString(Qt::ISODate);

        QString markdown;
        QTextStream md(&markdown);
        md << "# OpenRS Studio v2.0 Quantitative Multi-Core & AI Benchmark Report\n\n";
        md << "## Test Environment\n\n";
        md << "| Property | Value |\n";
        md << "| :--- | :--- |\n";
        md << "| **Timestamp (UTC)** | `" << timestampUtc << "` |\n";
        md << "| **Operating System** | " << osDesc << " |\n";
        md << "| **CPU Model** | " << cpuModel << " |\n";
        md << "| **Thread Configuration** | `1` Thread vs `" << maxThreads << "` Threads |\n";
        md << "| **Compiler** | " << compilerDesc << " |\n";
        md << "| **OpenMP Runtime** | " << openMpDesc << " |\n";
        md << "| **AI Inference Engine** | " << onnxDesc << " |\n";
        md << "| **GDAL / OGR Version** | GDAL " << gdalRelease << " |\n";
        md << "| **Qt Version** | Qt " << QString::fromLatin1(qVersion()) << " |\n\n";

        md << "## Benchmark Results (End-to-End File-Level GeoTIFF / OGR / ONNX Pipeline)\n\n";
        md << "> **Methodology**: Each benchmark executes the complete file-level `openrs_alg` pipeline "
              "(sequential GDAL `RasterIO` input read, in-memory OpenMP / ONNX Runtime numeric computation, and "
              "LZW-compressed tiled GeoTIFF or OGR GeoJSON output commit). "
              "Wall-clock latency is measured with `std::chrono::steady_clock` after an untimed "
              "cache/thread-pool warm-up pass, reporting the median of "
           << 2 << " timed runs.\n\n";

        md << "| Workload | Synthetic Dataset | 1-Thread (ms) | " << maxThreads
           << "-Threads (ms) | Speedup (`T1/TN`) | Throughput (MPixels/s) |\n";
        md << "| :--- | :--- | ---: | ---: | ---: | ---: |\n";
        for (const auto& r : results) {
            const QString speedupCell = r.parallelKernel
                ? QStringLiteral("**%1x**").arg(QString::number(r.speedup, 'f', 2))
                : QStringLiteral("OGR C++");
            md << "| " << r.name
               << " | `" << r.dimensionsLabel << "`"
               << " | " << QString::number(r.time1ThreadMs, 'f', 1)
               << " | " << QString::number(r.timeNThreadsMs, 'f', 1)
               << " | " << speedupCell
               << " | " << QString::number(r.throughputMPixelsPerSec, 'f', 2)
               << " |\n";
        }
        md << "\n";
        md << "## Summary Metrics\n\n";
        md << "- **Peak Multi-Core Speedup**: **" << QString::number(peakSpeedup, 'f', 2)
           << "x** (" << peakWorkloadName << ")\n";
        md << "- **Arithmetic Mean Parallel Speedup**: **" << QString::number(meanSpeedup, 'f', 2)
           << "x** across " << parallelCount << " parallelized OpenMP/ONNX workloads\n";
        md << "- **Geometric Mean Parallel Speedup**: **" << QString::number(geomeanSpeedup, 'f', 2)
           << "x** across " << parallelCount << " parallelized OpenMP/ONNX workloads\n";
        if (onnxThroughput > 0.0) {
            md << "- **ONNX Overlap-Tile AI Inference Throughput**: **"
               << QString::number(onnxThroughput, 'f', 2) << " MPixels/s** (128x128 tiles, 32px 2D Hann blending)\n";
        }
        if (ogrThroughput > 0.0) {
            md << "- **GDAL/OGR Sieve + GeoJSON Polygonization Throughput**: **"
               << QString::number(ogrThroughput, 'f', 2) << " MPixels/s** (with geodesic/planar m^2 area attributes)\n";
        }

        md.flush();

        std::cout << markdown.toUtf8().constData();
        std::cout.flush();

        if (!outputMarkdownPath.isEmpty()) {
            const QFileInfo outInfo(outputMarkdownPath);
            if (!outInfo.dir().exists()) {
                QDir().mkpath(outInfo.dir().absolutePath());
            }
            QFile outFile(outputMarkdownPath);
            if (!outFile.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
                std::cerr << "[openrs_bench] Failed to open output report path for writing: "
                          << outputMarkdownPath.toStdString() << "\n";
                return 2;
            }
            outFile.write(markdown.toUtf8());
            outFile.close();
            std::cerr << "[openrs_bench] Wrote Markdown benchmark report to "
                      << outInfo.absoluteFilePath().toStdString() << "\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[openrs_bench] FATAL: " << ex.what() << "\n";
        return 1;
    }
}
