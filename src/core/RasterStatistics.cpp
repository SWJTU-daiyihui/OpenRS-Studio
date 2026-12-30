/*
 * =========================================================================
 * OpenRS Studio — Multi-Band Raster Statistics & Histogram Engine
 * =========================================================================
 * Implementation Notes:
 *   1. Bounded-Memory Streaming: Reads scanlines in chunks of at most 4096
 *      columns so memory footprint scales with O(B × min(width, 4096))
 *      independently of raster height.
 *   2. Single-Pass Integer Histogram Acceleration: Compact integer domains
 *      record an exact int64 DN -> count table during Pass 1 and fold bins
 *      directly once [min, max] is finalized.
 *   3. Joint-Valid Matrix Consistency: Covariance and Pearson correlation
 *      share joint means computed over the exact same jointly-valid pixel
 *      subset, guaranteeing symmetry and positive semi-definite diagonals.
 * =========================================================================
 */

#include "RasterStatistics.h"

#include <QByteArray>
#include <QStringList>
#include <QTemporaryDir>
#include <cpl_error.h>
#include <gdal_priv.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

namespace {

// =========================================================================
// 1. Constants & Internal Data Structures
// =========================================================================

constexpr int kMaximumCovarianceBands = 64;
constexpr int kChunkWidth = 4096;
constexpr std::uint64_t kMaximumTablePixels = 4'000'000;

struct DatasetCloser {
    void operator()(GDALDataset* dataset) const noexcept {
        if (dataset) {
            GDALClose(dataset);
        }
    }
};

struct SourceRaster {
    std::unique_ptr<GDALDataset, DatasetCloser> dataset;
    int width = 0;
    int height = 0;
    int bandCount = 0;
    std::vector<GDALRasterBand*> rasterBands;
    std::vector<GDALRasterBand*> maskBands;
    std::vector<bool> hasNoData;
    std::vector<bool> hasMask;
    std::vector<double> noData;
    std::vector<GDALDataType> dataTypes;
};

struct ScanBuffers {
    int bufferWidth = 0;
    std::vector<std::vector<double>> values;
    std::vector<std::vector<GByte>> masks;
};

struct BandAccumulator {
    std::uint64_t count = 0;
    double sum = 0.0;
    double sumSquares = 0.0;
    double min = 0.0;
    double max = 0.0;
    bool usesTable = false;
    std::map<std::int64_t, std::uint64_t> table;

    void add(double value) {
        if (count == 0) {
            min = value;
            max = value;
        } else {
            min = std::min(min, value);
            max = std::max(max, value);
        }
        ++count;
        sum += value;
        sumSquares += value * value;
        if (usesTable) {
            // IEEE-754 double has a 53-bit significand, exact for all signed/unsigned 32-bit integers.
            ++table[static_cast<std::int64_t>(value)];
        }
    }
};

// =========================================================================
// 2. GDAL Setup, Validation & Streaming Row-Chunk Scanner
// =========================================================================

void ensureGdalRegistered() {
    static std::once_flag registrationFlag;
    std::call_once(registrationFlag, [] { GDALAllRegister(); });
}

QString gdalError(const QString& context) {
    const char* message = CPLGetLastErrorMsg();
    if (message && *message) {
        return context + QStringLiteral(": ") + QString::fromUtf8(message);
    }
    return context;
}

bool fail(QString* error, const QString& message) {
    if (error) {
        *error = message;
    }
    return false;
}

bool prepareRaster(const QByteArray& encodedPath, SourceRaster* source, QString* error) {
    ensureGdalRegistered();

    // Open strictly read-only so source geospatial files are never modified.
    CPLErrorReset();
    source->dataset.reset(static_cast<GDALDataset*>(
        GDALOpenEx(encodedPath.constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr, nullptr, nullptr)));
    if (!source->dataset) {
        return fail(error, gdalError(QStringLiteral("Cannot open raster")));
    }

    source->width = source->dataset->GetRasterXSize();
    source->height = source->dataset->GetRasterYSize();
    source->bandCount = source->dataset->GetRasterCount();
    if (source->width <= 0 || source->height <= 0 || source->bandCount <= 0) {
        return fail(error, QStringLiteral("Raster has no pixels or bands."));
    }
    if (source->bandCount > kMaximumCovarianceBands) {
        const QString message =
            QStringLiteral("Raster has %1 bands; full covariance is limited to %2 bands.")
                .arg(source->bandCount)
                .arg(kMaximumCovarianceBands);
        return fail(error, message);
    }

    source->rasterBands.assign(source->bandCount, nullptr);
    source->maskBands.assign(source->bandCount, nullptr);
    source->hasNoData.assign(source->bandCount, false);
    source->hasMask.assign(source->bandCount, false);
    source->noData.assign(source->bandCount, 0.0);
    source->dataTypes.assign(source->bandCount, GDT_Unknown);

    for (int bandIndex = 0; bandIndex < source->bandCount; ++bandIndex) {
        auto* band = source->dataset->GetRasterBand(bandIndex + 1);
        if (!band) {
            return fail(error,
                        QStringLiteral("Cannot access raster band %1.").arg(bandIndex + 1));
        }
        if (GDALDataTypeIsComplex(band->GetRasterDataType())) {
            return fail(error,
                        QStringLiteral("Complex raster band %1 is not supported.")
                            .arg(bandIndex + 1));
        }
        source->rasterBands[bandIndex] = band;
        source->dataTypes[bandIndex] = band->GetRasterDataType();

        int nodataPresent = FALSE;
        source->noData[bandIndex] = band->GetNoDataValue(&nodataPresent);
        source->hasNoData[bandIndex] = nodataPresent != FALSE;

        source->hasMask[bandIndex] = (band->GetMaskFlags() & GMF_ALL_VALID) == 0;
        if (source->hasMask[bandIndex]) {
            source->maskBands[bandIndex] = band->GetMaskBand();
            if (!source->maskBands[bandIndex]) {
                return fail(error,
                            QStringLiteral("Cannot access mask for band %1.").arg(bandIndex + 1));
            }
        }
    }
    return true;
}

void prepareBuffers(const SourceRaster& source, ScanBuffers* buffers) {
    buffers->bufferWidth = std::min(source.width, kChunkWidth);
    buffers->values.assign(source.bandCount, std::vector<double>(buffers->bufferWidth));
    buffers->masks.assign(source.bandCount, std::vector<GByte>());
    for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
        if (source.hasMask[bandIndex]) {
            buffers->masks[bandIndex].resize(buffers->bufferWidth);
        }
    }
}

bool validAt(const SourceRaster& source, const ScanBuffers& buffers, int bandIndex, int offset) {
    const double value = buffers.values[bandIndex][offset];
    return std::isfinite(value) &&
           (!source.hasNoData[bandIndex] || value != source.noData[bandIndex]) &&
           (!source.hasMask[bandIndex] || buffers.masks[bandIndex][offset] != 0);
}

template <typename ConsumePixel>
bool scanPixels(const SourceRaster& source, ScanBuffers& buffers, QString* error,
                ConsumePixel&& consumePixel) {
    for (int row = 0; row < source.height; ++row) {
        for (int column = 0; column < source.width;) {
            const int chunkLength = std::min(buffers.bufferWidth, source.width - column);
            for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
                CPLErrorReset();
                if (source.rasterBands[bandIndex]->RasterIO(
                        GF_Read, column, row, chunkLength, 1, buffers.values[bandIndex].data(),
                        chunkLength, 1, GDT_Float64, 0, 0, nullptr) != CE_None) {
                    const QString context = QStringLiteral("Cannot read band %1 at row %2")
                                                .arg(bandIndex + 1)
                                                .arg(row);
                    return fail(error, gdalError(context));
                }
                if (source.hasMask[bandIndex]) {
                    CPLErrorReset();
                    if (source.maskBands[bandIndex]->RasterIO(
                            GF_Read, column, row, chunkLength, 1, buffers.masks[bandIndex].data(),
                            chunkLength, 1, GDT_Byte, 0, 0, nullptr) != CE_None) {
                        const QString context =
                            QStringLiteral("Cannot read mask for band %1 at row %2")
                                .arg(bandIndex + 1)
                                .arg(row);
                        return fail(error, gdalError(context));
                    }
                }
            }
            for (int offset = 0; offset < chunkLength; ++offset) {
                consumePixel(offset);
            }
            column += chunkLength;
        }
    }
    return true;
}

// =========================================================================
// 3. Moments, Matrices & 256-Bin Histogram Reduction
// =========================================================================

bool finalizeBandStatistics(std::vector<BandAccumulator>* accumulators,
                            std::vector<BandStatistics>* bands, QString* error) {
    for (std::size_t bandIndex = 0; bandIndex < accumulators->size(); ++bandIndex) {
        const auto& accumulator = (*accumulators)[bandIndex];
        auto& band = (*bands)[bandIndex];
        if (accumulator.count == 0) {
            continue;
        }
        band.validCount = accumulator.count;
        band.min = accumulator.min;
        band.max = accumulator.max;
        band.mean = accumulator.sum / static_cast<double>(accumulator.count);
        band.variance = accumulator.sumSquares / static_cast<double>(accumulator.count) -
                        band.mean * band.mean;
        band.variance = std::max(0.0, band.variance);
        if (!std::isfinite(band.mean) || !std::isfinite(band.variance)) {
            const QString message =
                QStringLiteral("Statistics exceed floating-point range in band %1.")
                    .arg(bandIndex + 1);
            return fail(error, message);
        }
    }
    return true;
}

bool buildCovariance(const std::vector<double>& jointSum,
                     const std::vector<std::vector<double>>& jointCross,
                     std::uint64_t jointValidCount, RasterStatistics* result, QString* error) {
    if (jointValidCount == 0) {
        return true;
    }
    const double count = static_cast<double>(jointValidCount);
    const std::size_t bandCount = result->covariance.size();
    for (std::size_t row = 0; row < bandCount; ++row) {
        const double rowMean = jointSum[row] / count;
        for (std::size_t column = 0; column <= row; ++column) {
            const double columnMean = jointSum[column] / count;
            const double covariance = jointCross[row][column] / count - rowMean * columnMean;
            if (!std::isfinite(covariance)) {
                return fail(error, QStringLiteral("Joint covariance exceeds floating-point range."));
            }
            result->covariance[row][column] = covariance;
            result->covariance[column][row] = covariance;
        }
        result->covariance[row][row] = std::max(0.0, result->covariance[row][row]);
    }
    return true;
}

void buildCorrelation(RasterStatistics* result) {
    if (result->jointValidCount < 2) {
        return;
    }
    const std::size_t bandCount = result->correlation.size();
    for (std::size_t row = 0; row < bandCount; ++row) {
        for (std::size_t column = 0; column <= row; ++column) {
            double correlation = 0.0;
            const double rowVariance = result->covariance[row][row];
            const double columnVariance = result->covariance[column][column];
            if (rowVariance > 0.0 && columnVariance > 0.0) {
                correlation = result->covariance[row][column] / std::sqrt(rowVariance) /
                              std::sqrt(columnVariance);
                correlation = std::clamp(correlation, -1.0, 1.0);
            }
            result->correlation[row][column] = correlation;
            result->correlation[column][row] = correlation;
        }
    }
}

bool hasCompactDomain(GDALDataType type) {
    return type == GDT_Byte || type == GDT_Int16 || type == GDT_UInt16 ||
           type == GDT_UInt32 || type == GDT_Int32;
}

bool usesTableFor(const SourceRaster& source, int bandIndex) {
    const GDALDataType type = source.dataTypes[bandIndex];
    if (!hasCompactDomain(type)) {
        return false;
    }
    if (type != GDT_UInt32 && type != GDT_Int32) {
        return true;
    }
    const std::uint64_t pixelCount =
        static_cast<std::uint64_t>(source.width) * static_cast<std::uint64_t>(source.height);
    return pixelCount <= kMaximumTablePixels;
}

std::size_t histogramBin(double min, double max, double value) {
    if (!(max > min)) {
        return 0;
    }
    const double range = max - min;
    double fraction = 0.0;
    if (std::isfinite(range)) {
        fraction = (value - min) / range;
    } else {
        const double scale = std::max(std::abs(min), std::abs(max));
        fraction = (value / scale - min / scale) / (max / scale - min / scale);
    }
    fraction = std::clamp(fraction, 0.0, 1.0);
    return fraction >= 1.0 ? 255 : static_cast<std::size_t>(fraction * 256.0);
}

void fillHistogramFromTable(const BandAccumulator& accumulator,
                            std::array<std::uint64_t, 256>* histogram) {
    for (const auto& [digitalNumber, pixelCount] : accumulator.table) {
        const auto bin = histogramBin(accumulator.min, accumulator.max,
                                      static_cast<double>(digitalNumber));
        (*histogram)[bin] += pixelCount;
    }
}

} // namespace

// =========================================================================
// 4. Public Entry Point
// =========================================================================

bool computeRasterStatistics(const QString& path, RasterStatistics* out, QString* error) {
    if (error) {
        error->clear();
    }
    if (!out) {
        return fail(error, QStringLiteral("Statistics output is null."));
    }
    if (path.isEmpty()) {
        return fail(error, QStringLiteral("Raster path is empty."));
    }

    try {
        const QByteArray encodedPath = path.toUtf8();
        SourceRaster source;
        if (!prepareRaster(encodedPath, &source, error)) {
            return false;
        }

        ScanBuffers buffers;
        prepareBuffers(source, &buffers);

        RasterStatistics result;
        result.bands.resize(source.bandCount);
        result.covariance.assign(source.bandCount, std::vector<double>(source.bandCount, 0.0));
        result.correlation.assign(source.bandCount, std::vector<double>(source.bandCount, 0.0));

        std::vector<BandAccumulator> accumulators(source.bandCount);
        for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
            accumulators[bandIndex].usesTable = usesTableFor(source, bandIndex);
        }
        std::vector<double> pixelValues(source.bandCount, 0.0);
        std::vector<double> jointSum(source.bandCount, 0.0);
        std::vector<std::vector<double>> jointCross(
            source.bandCount, std::vector<double>(source.bandCount, 0.0));

        const bool firstPassOk = scanPixels(source, buffers, error, [&](int offset) {
            bool jointlyValid = true;
            for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
                if (!validAt(source, buffers, bandIndex, offset)) {
                    jointlyValid = false;
                    continue;
                }
                pixelValues[bandIndex] = buffers.values[bandIndex][offset];
                accumulators[bandIndex].add(pixelValues[bandIndex]);
            }
            if (!jointlyValid) {
                return;
            }
            ++result.jointValidCount;
            for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
                jointSum[bandIndex] += pixelValues[bandIndex];
            }
            for (int row = 0; row < source.bandCount; ++row) {
                for (int column = 0; column <= row; ++column) {
                    jointCross[row][column] += pixelValues[row] * pixelValues[column];
                }
            }
        });
        if (!firstPassOk) {
            return false;
        }

        if (!finalizeBandStatistics(&accumulators, &result.bands, error)) {
            return false;
        }
        if (!buildCovariance(jointSum, jointCross, result.jointValidCount, &result, error)) {
            return false;
        }
        buildCorrelation(&result);

        bool needsSecondPass = false;
        for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
            if (accumulators[bandIndex].usesTable) {
                fillHistogramFromTable(accumulators[bandIndex],
                                       &result.bands[bandIndex].histogram);
            } else {
                needsSecondPass = true;
            }
        }
        if (needsSecondPass) {
            const bool secondPassOk = scanPixels(source, buffers, error, [&](int offset) {
                for (int bandIndex = 0; bandIndex < source.bandCount; ++bandIndex) {
                    if (accumulators[bandIndex].usesTable) {
                        continue;
                    }
                    if (!validAt(source, buffers, bandIndex, offset)) {
                        continue;
                    }
                    const auto& band = result.bands[bandIndex];
                    const auto bin = histogramBin(band.min, band.max,
                                                  buffers.values[bandIndex][offset]);
                    ++result.bands[bandIndex].histogram[bin];
                }
            });
            if (!secondPassOk) {
                return false;
            }
        }

        *out = std::move(result);
        return true;
    } catch (const std::bad_alloc&) {
        return fail(error, QStringLiteral("Not enough memory to compute raster statistics."));
    }
}

// =========================================================================
// 5. Synthetic Regression Self-Test
// =========================================================================

namespace {

bool writeSyntheticRaster(const QString& path, GDALDataType type, int width, int height,
                          const std::vector<std::vector<double>>& bands) {
    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!driver) {
        return false;
    }
    GDALDataset* dataset = driver->Create(path.toUtf8().constData(), width, height,
                                          static_cast<int>(bands.size()), type, nullptr);
    if (!dataset) {
        return false;
    }
    bool ok = true;
    for (int bandIndex = 0; bandIndex < static_cast<int>(bands.size()); ++bandIndex) {
        const CPLErr writeStatus = dataset->GetRasterBand(bandIndex + 1)->RasterIO(
            GF_Write, 0, 0, width, height, const_cast<double*>(bands[bandIndex].data()),
            width, height, GDT_Float64, 0, 0, nullptr);
        ok = ok && writeStatus == CE_None;
    }
    ok = ok && dataset->FlushCache() == CE_None;
    GDALClose(dataset);
    return ok;
}

} // namespace

bool statisticsSelfTest(QString* report) {
    QStringList log;
    bool allPassed = true;
    auto check = [&](bool passed, const QString& message) {
        log << (passed ? QStringLiteral("PASS ") : QStringLiteral("FAIL ")) + message;
        allPassed &= passed;
    };
    auto near = [](double actual, double expected, double tolerance) {
        return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
    };
    auto histogramSum = [](const BandStatistics& band) {
        std::uint64_t sum = 0;
        for (const auto count : band.histogram) {
            sum += count;
        }
        return sum;
    };

    ensureGdalRegistered();
    QTemporaryDir temporary;
    if (!temporary.isValid()) {
        if (report) {
            *report = QStringLiteral("FAIL 无法创建统计自检的临时目录。");
        }
        return false;
    }
    const QString bytePath = temporary.filePath(QStringLiteral("statistics-byte.tif"));
    const QString floatPath = temporary.filePath(QStringLiteral("statistics-float.tif"));
    const QString nodataPath = temporary.filePath(QStringLiteral("statistics-nodata.tif"));
    const QString pairPath = temporary.filePath(QStringLiteral("statistics-pair.tif"));
    QString error;
    RasterStatistics statistics;

    // 1. Byte raster via integer frequency table path
    bool ok = writeSyntheticRaster(bytePath, GDT_Byte, 4, 1, {{10, 20, 30, 40}}) &&
              computeRasterStatistics(bytePath, &statistics, &error);
    const BandStatistics byteBand = ok ? statistics.bands.front() : BandStatistics{};
    check(ok && byteBand.validCount == 4 && near(byteBand.min, 10, 1e-12) &&
              near(byteBand.max, 40, 1e-12) && near(byteBand.mean, 25, 1e-12) &&
              near(byteBand.variance, 125, 1e-12),
          QStringLiteral("Byte 频数表：N=4、min=10、max=40、均值 25、方差 125（实际 N=%1、均值 %2、方差 %3）")
              .arg(byteBand.validCount)
              .arg(byteBand.mean, 0, 'g', 10)
              .arg(byteBand.variance, 0, 'g', 10));
    check(ok && histogramSum(byteBand) == 4 && byteBand.histogram[0] == 1 &&
              byteBand.histogram[85] == 1 && byteBand.histogram[170] == 1 &&
              byteBand.histogram[255] == 1,
          QStringLiteral("Byte 直方图由频数表得到：4 个像元分别落在桶 0、85、170、255"));

    // 2. Signed Int16 negative values in int64 frequency table
    ok = writeSyntheticRaster(bytePath, GDT_Int16, 4, 1, {{-5, -1, 0, 10}}) &&
         computeRasterStatistics(bytePath, &statistics, &error);
    const BandStatistics signedBand = ok ? statistics.bands.front() : BandStatistics{};
    check(ok && signedBand.validCount == 4 && near(signedBand.min, -5, 1e-12) &&
              near(signedBand.max, 10, 1e-12) && near(signedBand.mean, 1, 1e-12) &&
              near(signedBand.variance, 30.5, 1e-12),
          QStringLiteral("Int16 负值频数表：min=−5、max=10、均值 1、方差 30.5（实际均值 %1、方差 %2）")
              .arg(signedBand.mean, 0, 'g', 10)
              .arg(signedBand.variance, 0, 'g', 10));

    // 3. NoData sentinel exclusion
    ok = writeSyntheticRaster(nodataPath, GDT_Byte, 3, 1, {{0, 4, 8}});
    if (ok) {
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        GDALDataset* dataset =
            driver ? static_cast<GDALDataset*>(GDALOpen(nodataPath.toUtf8().constData(), GA_Update))
                   : nullptr;
        if (!dataset) {
            ok = false;
        } else {
            ok = dataset->GetRasterBand(1)->SetNoDataValue(0) == CE_None;
            GDALClose(dataset);
        }
    }
    ok = ok && computeRasterStatistics(nodataPath, &statistics, &error);
    const BandStatistics nodataBand = ok ? statistics.bands.front() : BandStatistics{};
    check(ok && nodataBand.validCount == 2 && near(nodataBand.min, 4, 1e-12) &&
              near(nodataBand.max, 8, 1e-12) && near(nodataBand.mean, 6, 1e-12) &&
              near(nodataBand.variance, 4, 1e-12),
          QStringLiteral("NoData 不参与统计：有效像元数=2、均值 6、方差 4"));

    // 4. Float32 two-pass histogram binning
    ok = writeSyntheticRaster(floatPath, GDT_Float32, 4, 1, {{0.5, 1.5, 2.5, 3.5}}) &&
         computeRasterStatistics(floatPath, &statistics, &error);
    const BandStatistics floatBand = ok ? statistics.bands.front() : BandStatistics{};
    check(ok && floatBand.validCount == 4 && near(floatBand.mean, 2, 1e-12) &&
              near(floatBand.variance, 1.25, 1e-12) && histogramSum(floatBand) == 4 &&
              floatBand.histogram[0] == 1 && floatBand.histogram[255] == 1,
          QStringLiteral("Float32 影像：均值 2、方差 1.25，直方图 4 个像元（第二遍逐像元分桶）"));

    // 5. Multi-band covariance and Pearson correlation
    ok = writeSyntheticRaster(pairPath, GDT_Byte, 2, 2, {{1, 2, 3, 4}, {2, 4, 6, 8}}) &&
         computeRasterStatistics(pairPath, &statistics, &error);
    const bool pairOk = ok && statistics.jointValidCount == 4 &&
                        near(statistics.covariance[1][0], 2.5, 1e-12) &&
                        near(statistics.covariance[1][1], 5, 1e-12) &&
                        near(statistics.correlation[1][0], 1, 1e-12);
    check(pairOk, QStringLiteral("两波段协方差：cov=2.5、第二波段方差 5、相关系数 1"));

    Q_UNUSED(temporary);
    if (report) {
        *report = log.join('\n');
    }
    return allPassed;
}
