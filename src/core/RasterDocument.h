/*
 * =========================================================================
 * OpenRS Studio — Core Raster Data Layer (RasterDocument.h)
 * =========================================================================
 * Module Responsibilities:
 *   Encapsulates a read-only GDAL dataset handle and provides structured
 *   metadata inspection, on-demand windowed preview rendering (Gray, RGB,
 *   and 5-anchor rainbow PseudoColor), unstretched raw pixel DN queries,
 *   pixel-center affine georeferencing conversion, and lossless GeoTIFF
 *   dataset export.
 *
 * Design Invariants:
 *   1. Read-Only Source Safety: Source files are always opened with
 *      GDAL_OF_RASTER | GDAL_OF_READONLY and are never mutated in place.
 *   2. Indexing Conventions: Band indices follow GDAL 1-based numbering
 *      (1 .. bandCount()); pixel coordinates (x, y) are 0-based (col, row).
 *   3. Display vs. Data Separation: Quantile display stretching (default
 *      2%–98% sampled range, or fixed DISPLAY_RANGE_MIN / DISPLAY_RANGE_MAX
 *      metadata bounds) applies strictly to QImage::Format_ARGB32 previews
 *      and never alters pixelValues() or exportGeoTiff() outputs.
 *   4. Missing Data Semantics: NaN / Inf, declared NoData sentinels, and
 *      zero-valued mask pixels are excluded from stretch estimation and
 *      rendered transparent (in RGB mode, any invalid channel renders the
 *      composite pixel transparent).
 *   5. Threading Model: Individual RasterDocument instances are not
 *      internally synchronized across threads; background tile workers open
 *      independent read-only RasterDocument handles per worker task.
 * =========================================================================
 */
#pragma once

#include <QImage>
#include <QRect>
#include <QSize>
#include <QString>
#include <QStringList>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class GDALDataset;
class GDALRasterBand;

// Hierarchical metadata node for two-column UI tree inspection (field name + summary/value).
struct MetadataNode {
    QString name;
    QString value;
    std::vector<MetadataNode> children;
};

// Preview rendering modes supported by the viewport renderer.
enum class DisplayMode {
    Gray,        // Single-band grayscale (R = G = B = stretched 0..255 byte)
    Rgb,         // Three-band RGB composite (each channel independently stretched)
    PseudoColor  // Single-band pseudo-color mapped via a 5-anchor rainbow LUT
};

// Read-only GDAL raster document wrapper separating display rendering from raw radiometric values.
class RasterDocument final {
public:
    RasterDocument() = default;
    ~RasterDocument();

    RasterDocument(const RasterDocument&) = delete;
    RasterDocument& operator=(const RasterDocument&) = delete;

    // Atomically opens a new raster dataset; preserves the existing open dataset on failure.
    bool open(const QString& path, QString* error = nullptr);
    // Releases the active read-only GDAL handle and clears cached display statistics.
    void close();
    bool isOpen() const;
    QString path() const;
    int width() const;
    int height() const;
    int bandCount() const;

    // Generates a multi-line plain-text metadata overview for logging and diagnostics.
    QString metadataText() const;
    // Generates a structured four-group metadata tree (Overview / Spatial Reference / Bands / Raw).
    std::vector<MetadataNode> metadataTree() const;
    // Formats a human-readable label for a 1-based band (index, description, data type, color role).
    QString bandDescription(int oneBased) const;

    // Renders sourceWindow resampled to outputSize into an ARGB32 QImage using 1-based band indices.
    bool render(const QRect& sourceWindow, const QSize& outputSize,
                const std::array<int, 3>& oneBasedBands, DisplayMode mode,
                QImage* image, QString* error = nullptr) const;

    // Reads raw, unstretched pixel DN values across all bands at 0-based (x, y) as IEEE-754 doubles.
    bool pixelValues(int x, int y, std::vector<double>* values,
                     QString* error = nullptr) const;

    // Transforms pixel center (x + 0.5, y + 0.5) to projected/geographic coordinates via 6-term GeoTransform.
    bool geoCoordinate(int x, int y, double* gx, double* gy) const;

    // Exports a complete lossless GeoTIFF copy via GDAL CreateCopy while guarding against source overwrite.
    bool exportGeoTiff(const QString& path, QString* error = nullptr) const;

private:
    struct DatasetCloser {
        void operator()(GDALDataset* dataset) const noexcept;
    };

    // Per-band lazy preview stretch cache populated on first render or sampling inspection.
    struct BandStatistics {
        bool ready = false;
        bool hasValidValues = false;
        std::size_t validSampleCount = 0;
        double sampleMinimum = 0.0;
        double sampleMaximum = 0.0;
        double stretchMinimum = 0.0;
        double stretchMaximum = 1.0;
        bool fixedDisplayRange = false;
    };

    bool ensureBandStatistics(int oneBased, QString* error = nullptr) const;
    bool computeBandStatistics(GDALRasterBand* band, BandStatistics* computed,
                               QString* error) const;
    bool readSampleGrid(GDALRasterBand* band, std::vector<double>* samples,
                        std::vector<std::uint8_t>* mask, QString* error) const;
    void updateSampleRange(BandStatistics* computed, std::vector<double>& valid) const;
    void applyFixedDisplayRange(BandStatistics* computed) const;

    QStringList overviewTextLines() const;
    QStringList georeferenceTextLines() const;
    QStringList datasetMetadataTextLines() const;
    QStringList bandDetailTextLines(int oneBased, GDALRasterBand* band) const;
    MetadataNode overviewNode() const;
    MetadataNode spatialReferenceNode() const;
    MetadataNode geotransformNode() const;
    MetadataNode bandsNode() const;
    MetadataNode bandNode(int oneBased, GDALRasterBand* band) const;
    MetadataNode samplingNode(int oneBased) const;
    MetadataNode rawMetadataNode() const;
    QString driverLongName() const;

    bool prepareRenderBands(const std::array<int, 3>& oneBasedBands, int channelCount,
                            QString* error) const;
    bool readWindow(GDALRasterBand* band, const QRect& sourceWindow, const QSize& outputSize,
                    std::vector<double>* samples, QString* error) const;
    bool readMask(GDALRasterBand* band, int maskFlags, const QRect& sourceWindow,
                  const QSize& outputSize, std::vector<std::uint8_t>* mask,
                  QString* error) const;
    void drawGray(QImage& image, const std::vector<double>& samples,
                  const std::vector<std::uint8_t>& mask, int maskFlags,
                  const BandStatistics& stats, bool hasNoData, double noData) const;
    void drawPseudoColor(QImage& image, const std::vector<double>& samples,
                         const std::vector<std::uint8_t>& mask, int maskFlags,
                         const BandStatistics& stats, bool hasNoData, double noData) const;
    void drawRgbChannel(QImage& image, const std::vector<double>& samples,
                        const std::vector<std::uint8_t>& mask, int maskFlags,
                        const BandStatistics& stats, bool hasNoData, double noData,
                        int channel, std::vector<std::uint8_t>* rgbValid) const;

    std::unique_ptr<GDALDataset, DatasetCloser> dataset_;
    QString path_;
    mutable std::vector<BandStatistics> statistics_;
};
