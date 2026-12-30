#pragma once

// ============================================================================
// RasterAiInference.h — ONNX Runtime Overlap-Tile Hann-Blended AI Engine
// ----------------------------------------------------------------------------
// Module Responsibilities:
//   Provides pure C++17 ONNX Runtime model inspection and seamless large-raster
//   semantic segmentation using mirror-padded sliding tiles and 2D separable
//   Hann (raised-cosine) window blending:
//     W(v, u) = w_H(v) * w_W(u),  w_N(k) = 0.5 * (1 - cos(2*pi*(k + 0.5) / N))
//   eliminating block-boundary seam artifacts across arbitrary raster sizes.
//
// Key Guarantees:
//   - Source datasets are opened strictly read-only (GDAL_OF_READONLY) and are
//     never overwritten.
//   - Normalization statistics (Scale01FromMinMax / PerBandZScore) are computed
//     globally per band across valid source pixels prior to tiling so tile
//     predictions remain spatially invariant across tile borders.
//   - Source NaN / Inf / NoData / zero-mask pixels propagate to class 0 (NoData)
//     in the thematic GDT_Byte output and NaN in the optional Float32 confidence
//     raster.
//   - Output thematic GeoTIFF embeds a vivid GDALColorTable, CLASS_NAMES
//     metadata, CRS/GeoTransform, and commits atomically via a temporary file.
// ============================================================================

#include <QString>
#include <QStringList>

#include <cstdint>
#include <functional>
#include <vector>

// Input radiance/reflectance normalization modes applied before NCHW tensor feed.
enum class OnnxNormalizationMode {
    Raw,               // x_norm = x * scaleFactor
    Scale01FromMinMax, // Global per-band linear [min, max] -> [0, 1]: (x - min_b) / max(max_b - min_b, 1e-9)
    Reflectance10000,  // Standard surface reflectance DN scaling: x / 10000.0
    PerBandZScore      // Global per-band standardization: (x - mean_b) / max(std_b, 1e-9)
};

// Introspected metadata for a 4D NCHW semantic segmentation ONNX model.
struct OnnxModelInfo {
    QString modelPath;
    QString inputName;
    QString outputName;
    std::vector<qint64> inputShape;   // [N, C, H, W] (-1 indicates dynamic axis)
    std::vector<qint64> outputShape;  // [N, NumClasses, H, W]
    int expectedChannels = 0;         // C (expected input spectral bands)
    int numClasses = 0;               // NumClasses (output semantic classes)
    int fixedTileHeight = 0;          // > 0 when H is static; 0 when dynamic
    int fixedTileWidth = 0;           // > 0 when W is static; 0 when dynamic
    bool dynamicSpatialAxes = true;   // true when H and W accept arbitrary tileSize
    QString producerName;
    qint64 opsetVersion = 0;

    QString summaryText() const;
};

// Configuration for overlap-tile semantic segmentation inference.
struct OnnxSegmentationOptions {
    QString modelPath;
    // 1-based source raster band indices mapped to model channels 0..C-1.
    // When empty, automatically defaults to {1, 2, ..., expectedChannels}.
    std::vector<int> bandIndices;
    int tileSize = 128;               // Sliding tile width/height (32..1024; auto-uses fixed H/W if static)
    int overlap = 32;                 // Overlap margin in pixels between adjacent tiles (0 .. tileSize - 8)
    bool useHannBlending = true;      // 2D separable Hann window probability blending across overlaps
    OnnxNormalizationMode normalization = OnnxNormalizationMode::Scale01FromMinMax;
    double scaleFactor = 1.0;         // Multiplier used when normalization == Raw
    QStringList classNames;           // Optional 1-based class labels (index 0 -> class 1 .. NumClasses)
    QString confidenceOutputPath;     // Optional Float32 GeoTIFF path storing max softmax probability [0, 1]
    int intraOpThreads = 0;           // 0 = automatic multi-core thread count
};

// Per-class coverage and confidence summary for the segmented thematic raster.
struct OnnxClassStat {
    int classId = 1;                  // 1-based thematic class value (1..numClasses; 0 is NoData)
    QString className;
    int colorR = 0;
    int colorG = 0;
    int colorB = 0;
    qint64 pixelCount = 0;
    double ratio = 0.0;               // Fraction of valid pixels [0, 1]
    double meanConfidence = 0.0;      // Mean max-softmax probability for this class [0, 1]
};

// Structured execution report returned by runOnnxSemanticSegmentation().
struct OnnxSegmentationReport {
    OnnxModelInfo modelInfo;
    int rasterWidth = 0;
    int rasterHeight = 0;
    int numClasses = 0;
    int tileSizeUsed = 0;
    int overlapUsed = 0;
    bool hannBlendingUsed = true;
    int tilesProcessed = 0;
    qint64 validPixels = 0;
    qint64 invalidPixels = 0;
    double meanConfidence = 0.0;
    double elapsedMs = 0.0;
    double throughputMPixelsPerSec = 0.0;
    QString outputClassRasterPath;
    QString confidenceRasterPath;
    std::vector<OnnxClassStat> classes;
    QStringList lines;

    QString summaryText() const;
};

// Returns true when OpenRS Studio was compiled with ONNX Runtime C++ SDK support.
bool onnxRuntimeAvailable();

// Returns the linked ONNX Runtime library version string (e.g. "1.20.1"), or "Unavailable".
QString onnxRuntimeVersionString();

// Returns a readable label for the given normalization mode.
QString onnxNormalizationModeName(OnnxNormalizationMode mode);

// Loads an ONNX model header/session and validates 4D NCHW input/output tensor metadata.
bool inspectOnnxModel(const QString& modelPath,
                      OnnxModelInfo* info,
                      QString* error);

// Executes seamless overlap-tile ONNX semantic segmentation on inputRaster, writing a
// color-mapped GDT_Byte thematic GeoTIFF (1..NumClasses, 0 = NoData) to outputClassRaster
// and optionally a Float32 [0, 1] max-softmax confidence GeoTIFF to options.confidenceOutputPath.
bool runOnnxSemanticSegmentation(const QString& inputRaster,
                                 const QString& outputClassRaster,
                                 const OnnxSegmentationOptions& options,
                                 OnnxSegmentationReport* report,
                                 QString* error,
                                 std::function<bool(double)> progress = {});
