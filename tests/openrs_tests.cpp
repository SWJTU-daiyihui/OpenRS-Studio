#include "PipelineEngine.h"
#include "RasterAiInference.h"
#include "RasterArithmetic.h"
#include "RasterChangeDetection.h"
#include "RasterClassification.h"
#include "RasterDocument.h"
#include "RasterEnhancement.h"
#include "RasterFeature.h"
#include "RasterFusion.h"
#include "RasterGeometry.h"
#include "RasterRadiometry.h"
#include "RasterSegmentation.h"
#include "RasterStatistics.h"
#include "RasterTexture.h"
#include "RasterVectorize.h"

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QMap>
#include <QString>
#include <QStringList>
#include <QTemporaryDir>

#include <cpl_conv.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct GdalCloser {
    void operator()(GDALDataset* ds) const noexcept {
        if (ds) {
            GDALClose(ds);
        }
    }
};
using UniqueDataset = std::unique_ptr<GDALDataset, GdalCloser>;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkNear(double actual, double expected, double tol, const std::string& label) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        throw std::runtime_error(label + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual) +
                                 " (tol=" + std::to_string(tol) + ")");
    }
}

UniqueDataset createGeoTiff(const QString& path,
                            int width,
                            int height,
                            int bands,
                            GDALDataType dtype,
                            int epsgCode,
                            const std::array<double, 6>& geoTransform,
                            bool hasNoData = false,
                            double noDataValue = -9999.0) {
    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    check(driver != nullptr, "GTiff driver unavailable");

    char** opts = nullptr;
    opts = CSLSetNameValue(opts, "COMPRESS", "LZW");
    UniqueDataset ds(driver->Create(path.toUtf8().constData(), width, height, bands, dtype, opts));
    CSLDestroy(opts);
    check(ds != nullptr, "Failed to create GeoTIFF: " + path.toStdString());

    double gt[6];
    std::copy(geoTransform.begin(), geoTransform.end(), gt);
    check(ds->SetGeoTransform(gt) == CE_None, "SetGeoTransform failed");

    if (epsgCode > 0) {
        OGRSpatialReference srs;
        srs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
        check(srs.importFromEPSG(epsgCode) == OGRERR_NONE, "importFromEPSG failed");
        check(ds->SetSpatialRef(&srs) == CE_None, "SetSpatialRef failed");
    }

    if (hasNoData) {
        for (int b = 1; b <= bands; ++b) {
            check(ds->GetRasterBand(b)->SetNoDataValue(noDataValue) == CE_None,
                  "SetNoDataValue failed");
        }
    }
    return ds;
}

void writeBandDoubles(GDALDataset* ds, int oneBasedBand, const std::vector<double>& buffer) {
    const int w = ds->GetRasterXSize();
    const int h = ds->GetRasterYSize();
    check(static_cast<int>(buffer.size()) == w * h, "Buffer size mismatch in writeBandDoubles");
    std::vector<double> copy = buffer;
    check(ds->GetRasterBand(oneBasedBand)->RasterIO(
              GF_Write, 0, 0, w, h, copy.data(), w, h, GDT_Float64, 0, 0) == CE_None,
          "RasterIO write failed");
}

std::vector<double> readBandDoubles(const QString& path,
                                    int oneBasedBand,
                                    int* outW = nullptr,
                                    int* outH = nullptr,
                                    int* outBands = nullptr) {
    UniqueDataset ds(static_cast<GDALDataset*>(
        GDALOpenEx(path.toUtf8().constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr, nullptr, nullptr)));
    check(ds != nullptr, "Failed to open GeoTIFF for reading: " + path.toStdString());
    const int w = ds->GetRasterXSize();
    const int h = ds->GetRasterYSize();
    const int b = ds->GetRasterCount();
    if (outW) *outW = w;
    if (outH) *outH = h;
    if (outBands) *outBands = b;
    check(oneBasedBand >= 1 && oneBasedBand <= b, "Band index out of range");

    std::vector<double> data(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0);
    check(ds->GetRasterBand(oneBasedBand)->RasterIO(
              GF_Read, 0, 0, w, h, data.data(), w, h, GDT_Float64, 0, 0) == CE_None,
          "RasterIO read failed");
    return data;
}

// ============================================================================
// 1. Document I/O, Rendering, Georeferencing & Exact Multi-Band Statistics
// ============================================================================
std::string testDocumentAndStatistics() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int width = 8;
    const int height = 6;
    const int total = width * height;
    const double noData = -9999.0;
    const std::array<double, 6> gt{500000.0, 10.0, 0.0, 4400000.0, 0.0, -10.0};
    const QString rasterPath = tempDir.filePath("doc_stats_fixture.tif");

    std::vector<double> b1(total, 0.0);
    std::vector<double> b2(total, 0.0);
    std::vector<double> b3(total, 0.0);

    // Pixel 0: explicit NoData (-9999); Pixel 1: quiet NaN; Pixels 2..47: 46 valid samples.
    b1[0] = noData;
    b2[0] = noData;
    b3[0] = noData;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    b1[1] = qnan;
    b2[1] = qnan;
    b3[1] = qnan;

    std::vector<double> validV1;
    validV1.reserve(total - 2);
    for (int i = 2; i < total; ++i) {
        const double v = 10.0 + 2.0 * static_cast<double>(i - 2);  // 10, 12, ..., 100
        b1[i] = v;
        b2[i] = 3.0 * v + 5.0;       // Exact positive linear correlation (+1.0)
        b3[i] = 200.0 - 0.5 * v;     // Exact negative linear correlation (-1.0)
        validV1.push_back(v);
    }

    {
        auto ds = createGeoTiff(rasterPath, width, height, 3, GDT_Float64, 32613, gt, true, noData);
        ds->GetRasterBand(1)->SetDescription("Blue");
        ds->GetRasterBand(2)->SetDescription("Green");
        ds->GetRasterBand(3)->SetDescription("Red");
        writeBandDoubles(ds.get(), 1, b1);
        writeBandDoubles(ds.get(), 2, b2);
        writeBandDoubles(ds.get(), 3, b3);
    }

    // Verify RasterDocument read, metadata, pixel query, geotransform, rendering, and export
    RasterDocument doc;
    QString error;
    check(doc.open(rasterPath, &error), "RasterDocument::open failed: " + error.toStdString());
    check(doc.isOpen(), "RasterDocument should report isOpen() == true");
    check(doc.width() == width && doc.height() == height && doc.bandCount() == 3,
          "Unexpected dimensions or band count");
    check(!doc.metadataText().isEmpty(), "metadataText() should not be empty");
    check(!doc.metadataTree().empty(), "metadataTree() should not be empty");
    check(doc.bandDescription(1).contains("Blue"), "bandDescription(1) missing band label");

    std::vector<double> pxValues;
    check(doc.pixelValues(3, 2, &pxValues, &error), "pixelValues failed: " + error.toStdString());
    const int idx = 2 * width + 3;
    check(pxValues.size() == 3, "Expected 3 band values");
    checkNear(pxValues[0], b1[idx], 1e-12, "pixelValues B1");
    checkNear(pxValues[1], b2[idx], 1e-12, "pixelValues B2");
    checkNear(pxValues[2], b3[idx], 1e-12, "pixelValues B3");

    double gx = 0.0;
    double gy = 0.0;
    check(doc.geoCoordinate(2, 3, &gx, &gy), "geoCoordinate failed");
    checkNear(gx, 500000.0 + 2.5 * 10.0, 1e-9, "geoCoordinate X");
    checkNear(gy, 4400000.0 - 3.5 * 10.0, 1e-9, "geoCoordinate Y");

    QImage grayImg;
    check(doc.render(QRect(0, 0, width, height), QSize(width, height), {1, 1, 1},
                     DisplayMode::Gray, &grayImg, &error),
          "Gray render failed: " + error.toStdString());
    check(!grayImg.isNull() && grayImg.size() == QSize(width, height), "Invalid Gray QImage");
    check(qAlpha(grayImg.pixel(0, 0)) == 0 && qAlpha(grayImg.pixel(1, 0)) == 0,
          "NoData and NaN pixels must render transparent");
    check(qAlpha(grayImg.pixel(2, 0)) == 255, "Valid pixel must render opaque");

    QImage rgbImg;
    check(doc.render(QRect(0, 0, width, height), QSize(16, 12), {3, 2, 1},
                     DisplayMode::Rgb, &rgbImg, &error),
          "RGB render failed: " + error.toStdString());
    check(!rgbImg.isNull() && rgbImg.size() == QSize(16, 12), "Invalid RGB QImage");

    QImage pseudoImg;
    check(doc.render(QRect(0, 0, width, height), QSize(width, height), {1, 1, 1},
                     DisplayMode::PseudoColor, &pseudoImg, &error),
          "PseudoColor render failed: " + error.toStdString());
    bool hasChromaticPixel = false;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const QRgb c = pseudoImg.pixel(x, y);
            if (qAlpha(c) == 255 && (qRed(c) != qGreen(c) || qGreen(c) != qBlue(c))) {
                hasChromaticPixel = true;
            }
        }
    }
    check(hasChromaticPixel, "PseudoColor render must produce chromatic LUT colors");

    const QString exportedPath = tempDir.filePath("exported_copy.tif");
    check(doc.exportGeoTiff(exportedPath, &error), "exportGeoTiff failed: " + error.toStdString());
    check(QFileInfo::exists(exportedPath), "Exported GeoTIFF missing on disk");

    // Verify exact statistics & NoData/NaN exclusion
    RasterStatistics stats;
    check(computeRasterStatistics(rasterPath, &stats, &error),
          "computeRasterStatistics failed: " + error.toStdString());
    check(stats.bands.size() == 3, "Expected 3 band statistics entries");
    check(stats.jointValidCount == 46, "Expected jointValidCount == 46");

    const double n = static_cast<double>(validV1.size());
    const double mean1 = std::accumulate(validV1.begin(), validV1.end(), 0.0) / n;
    double var1 = 0.0;
    for (double v : validV1) {
        var1 += (v - mean1) * (v - mean1);
    }
    var1 /= n;

    check(stats.bands[0].validCount == 46, "Band 1 validCount mismatch");
    checkNear(stats.bands[0].min, 10.0, 1e-9, "Band 1 min");
    checkNear(stats.bands[0].max, 100.0, 1e-9, "Band 1 max");
    checkNear(stats.bands[0].mean, mean1, 1e-9, "Band 1 mean");
    checkNear(stats.bands[0].variance, var1, 1e-9, "Band 1 population variance");

    const std::uint64_t histSum = std::accumulate(
        stats.bands[0].histogram.begin(), stats.bands[0].histogram.end(), std::uint64_t{0});
    check(histSum == 46, "Histogram bucket sum must equal validCount");

    checkNear(stats.bands[1].mean, 3.0 * mean1 + 5.0, 1e-9, "Band 2 mean");
    checkNear(stats.bands[1].variance, 9.0 * var1, 1e-9, "Band 2 variance");
    checkNear(stats.covariance[0][1], 3.0 * var1, 1e-8, "Cov(B1, B2)");
    checkNear(stats.covariance[0][2], -0.5 * var1, 1e-8, "Cov(B1, B3)");
    checkNear(stats.correlation[0][1], 1.0, 1e-12, "Corr(B1, B2)");
    checkNear(stats.correlation[0][2], -1.0, 1e-12, "Corr(B1, B3)");

    return "GeoTIFF I/O, Gray/RGB/Pseudo render, NoData/NaN exclusion & exact cov/corr verified";
}

// ============================================================================
// 2. Band Arithmetic (+, -, *, /, Divide-by-Zero -> NaN) & NormalizedDiff NDVI
// ============================================================================
std::string testBandArithmeticAndIndices() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int w = 12;
    const int h = 12;
    const int n = w * h;
    const double noData = -1.0;
    const std::array<double, 6> gt{480000.0, 2.8, 0.0, 4428000.0, 0.0, -2.8};
    const QString srcPath = tempDir.filePath("arith_4band.tif");

    std::vector<double> blue(n), green(n), red(n), nir(n);
    for (int i = 0; i < n; ++i) {
        blue[i] = 100.0 + (i % 15) * 4.0;
        green[i] = 150.0 + (i % 19) * 5.0;
        red[i] = 80.0 + (i % 23) * 6.0;
        nir[i] = 260.0 + (i % 31) * 8.0;
    }
    // Special edge cases:
    red[0] = 0.0;                  // Divide-by-zero in NIR / Red, valid +1.0 in NormalizedDiff
    red[1] = 0.0; nir[1] = 0.0;    // 0 / 0 denominator in NormalizedDiff -> NaN
    red[2] = noData;               // Source NoData -> NaN propagation

    {
        auto ds = createGeoTiff(srcPath, w, h, 4, GDT_Float32, 32613, gt, true, noData);
        writeBandDoubles(ds.get(), 1, blue);
        writeBandDoubles(ds.get(), 2, green);
        writeBandDoubles(ds.get(), 3, red);
        writeBandDoubles(ds.get(), 4, nir);
    }

    QString summary;
    QString error;

    // Addition: B4 + B3
    ArithmeticOptions addOpt;
    addOpt.op = ArithmeticOperator::Add;
    addOpt.leftBand = 4;
    addOpt.rightBand = 3;
    const QString addOut = tempDir.filePath("add.tif");
    check(computeBandArithmetic(srcPath, addOut, addOpt, &summary, &error),
          "Add failed: " + error.toStdString());
    const auto addVals = readBandDoubles(addOut, 1);
    check(std::isnan(addVals[2]), "NoData pixel must propagate as NaN in Add");
    for (int i = 3; i < n; ++i) {
        checkNear(addVals[i], nir[i] + red[i], 1e-5, "Add value");
    }

    // Subtraction: B4 - B3
    ArithmeticOptions subOpt = addOpt;
    subOpt.op = ArithmeticOperator::Subtract;
    const QString subOut = tempDir.filePath("sub.tif");
    check(computeBandArithmetic(srcPath, subOut, subOpt, &summary, &error),
          "Subtract failed: " + error.toStdString());
    const auto subVals = readBandDoubles(subOut, 1);
    for (int i = 3; i < n; ++i) {
        checkNear(subVals[i], nir[i] - red[i], 1e-5, "Subtract value");
    }

    // Multiplication with constant: B2 * 2.5
    ArithmeticOptions mulOpt;
    mulOpt.op = ArithmeticOperator::Multiply;
    mulOpt.leftSource = ArithmeticOperand::Band;
    mulOpt.leftBand = 2;
    mulOpt.rightSource = ArithmeticOperand::Constant;
    mulOpt.rightConstant = 2.5;
    const QString mulOut = tempDir.filePath("mul.tif");
    check(computeBandArithmetic(srcPath, mulOut, mulOpt, &summary, &error),
          "Multiply failed: " + error.toStdString());
    const auto mulVals = readBandDoubles(mulOut, 1);
    for (int i = 3; i < n; ++i) {
        checkNear(mulVals[i], green[i] * 2.5, 1e-5, "Multiply constant value");
    }

    // Division: B4 / B3 (verify divide-by-zero -> NaN)
    ArithmeticOptions divOpt = addOpt;
    divOpt.op = ArithmeticOperator::Divide;
    const QString divOut = tempDir.filePath("div.tif");
    check(computeBandArithmetic(srcPath, divOut, divOpt, &summary, &error),
          "Divide failed: " + error.toStdString());
    const auto divVals = readBandDoubles(divOut, 1);
    check(std::isnan(divVals[0]), "Divide-by-zero at pixel 0 must yield NaN");
    check(std::isnan(divVals[1]), "0 / 0 at pixel 1 must yield NaN");
    check(std::isnan(divVals[2]), "NoData operand at pixel 2 must yield NaN");
    for (int i = 3; i < n; ++i) {
        checkNear(divVals[i], nir[i] / red[i], 1e-5, "Divide value");
    }

    // Normalized Difference: (B4 - B3) / (B4 + B3) -> analytic NDVI within 1e-6
    ArithmeticOptions ndviOpt = addOpt;
    ndviOpt.op = ArithmeticOperator::NormalizedDiff;
    const QString ndviOut = tempDir.filePath("ndvi.tif");
    check(computeBandArithmetic(srcPath, ndviOut, ndviOpt, &summary, &error),
          "NormalizedDiff failed: " + error.toStdString());
    const auto ndviVals = readBandDoubles(ndviOut, 1);
    checkNear(ndviVals[0], 1.0, 1e-6, "NormalizedDiff when Red==0 and NIR>0");
    check(std::isnan(ndviVals[1]), "NormalizedDiff 0/0 at pixel 1 must yield NaN");
    check(std::isnan(ndviVals[2]), "NormalizedDiff NoData at pixel 2 must yield NaN");
    for (int i = 3; i < n; ++i) {
        const double expectedNdvi = (nir[i] - red[i]) / (nir[i] + red[i]);
        checkNear(ndviVals[i], expectedNdvi, 1e-6, "Analytic NDVI match");
    }

    return "+, -, *, / (div-by-zero -> NaN), and NormalizedDiff NDVI (<1e-6) verified";
}

// ============================================================================
// 3. Spatial/Frequency Enhancement & Radiometric / Topographic Correction
// ============================================================================
std::string testEnhancementAndRadiometry() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int w = 32;
    const int h = 32;
    const int n = w * h;
    const std::array<double, 6> gt{500000.0, 10.0, 0.0, 3400000.0, 0.0, -10.0};
    const QString enhInput = tempDir.filePath("enh_source.tif");

    std::vector<double> signal(n, 0.0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double lowFreq = 100.0 + 3.0 * x + 2.0 * y;
            const double highFreq = ((x + y) % 2 == 0) ? 18.0 : -18.0;
            signal[y * w + x] = lowFreq + highFreq;
        }
    }
    // Inject isolated salt impulse spike at (16, 16) for 3x3 Median filter test
    const int spikeIdx = 16 * w + 16;
    signal[spikeIdx] = 5000.0;

    {
        auto ds = createGeoTiff(enhInput, w, h, 1, GDT_Float32, 32648, gt);
        writeBandDoubles(ds.get(), 1, signal);
    }

    QString summary;
    QString error;

    // 3.1 Linear MinMax stretch -> [0, 255]
    EnhancementOptions minMaxOpt;
    minMaxOpt.method = EnhancementMethod::MinMax;
    const QString minMaxOut = tempDir.filePath("enh_minmax.tif");
    check(enhanceRaster(enhInput, minMaxOut, minMaxOpt, &summary, &error),
          "MinMax stretch failed: " + error.toStdString());
    const auto mmVals = readBandDoubles(minMaxOut, 1);
    const auto [mmMinIt, mmMaxIt] = std::minmax_element(mmVals.begin(), mmVals.end());
    checkNear(*mmMinIt, 0.0, 1e-4, "MinMax lower bound");
    checkNear(*mmMaxIt, 255.0, 1e-4, "MinMax upper bound");

    // 3.2 Percentile stretch (2%..98%) -> clips outlier spike to 255
    EnhancementOptions pctOpt;
    pctOpt.method = EnhancementMethod::Percentile;
    pctOpt.lowerPercent = 2.0;
    pctOpt.upperPercent = 98.0;
    const QString pctOut = tempDir.filePath("enh_pct.tif");
    check(enhanceRaster(enhInput, pctOut, pctOpt, &summary, &error),
          "Percentile stretch failed: " + error.toStdString());
    const auto pctVals = readBandDoubles(pctOut, 1);
    checkNear(pctVals[spikeIdx], 255.0, 1e-4, "Percentile stretch clips salt spike to 255");

    // 3.3 Histogram Equalization
    EnhancementOptions eqOpt;
    eqOpt.method = EnhancementMethod::Equalize;
    const QString eqOut = tempDir.filePath("enh_eq.tif");
    check(enhanceRaster(enhInput, eqOut, eqOpt, &summary, &error),
          "Equalize failed: " + error.toStdString());
    const auto eqVals = readBandDoubles(eqOut, 1);
    const auto [eqMinIt, eqMaxIt] = std::minmax_element(eqVals.begin(), eqVals.end());
    check(*eqMinIt >= 0.0 && *eqMaxIt <= 255.0 && (*eqMaxIt - *eqMinIt) > 220.0,
          "Histogram equalization dynamic range check failed");

    // 3.4 3x3 Median filter -> removes isolated salt spike at (16, 16)
    EnhancementOptions medOpt;
    medOpt.method = EnhancementMethod::Median;
    const QString medOut = tempDir.filePath("enh_median.tif");
    check(enhanceRaster(enhInput, medOut, medOpt, &summary, &error),
          "Median filter failed: " + error.toStdString());
    const auto medVals = readBandDoubles(medOut, 1);
    check(medVals[spikeIdx] < 250.0, "3x3 Median filter must suppress 5000.0 salt spike");

    // 3.5 3x3 Gaussian spatial filter -> smooths checkerboard oscillation on clean image
    const QString cleanFreqInput = tempDir.filePath("clean_freq.tif");
    std::vector<double> cleanSignal = signal;
    cleanSignal[spikeIdx] = 100.0 + 3.0 * 16 + 2.0 * 16 + 18.0;
    {
        auto ds = createGeoTiff(cleanFreqInput, w, h, 1, GDT_Float32, 32648, gt);
        writeBandDoubles(ds.get(), 1, cleanSignal);
    }

    EnhancementOptions gaussOpt;
    gaussOpt.method = EnhancementMethod::Gaussian;
    const QString gaussOut = tempDir.filePath("enh_gauss.tif");
    check(enhanceRaster(cleanFreqInput, gaussOut, gaussOpt, &summary, &error),
          "Gaussian filter failed: " + error.toStdString());
    const auto gaussVals = readBandDoubles(gaussOut, 1);
    // Checkerboard +/-18 vanishes under [1,2,1;2,4,2;1,2,1]/16 on interior linear plane!
    const double expectedPlaneCenter = 100.0 + 3.0 * 16 + 2.0 * 16;
    checkNear(gaussVals[spikeIdx], expectedPlaneCenter, 1e-3, "3x3 Gaussian checkerboard attenuation");

    // 3.6 2D-FFT Gaussian LowPass filter
    EnhancementOptions fftOpt;
    fftOpt.method = EnhancementMethod::LowPass;
    fftOpt.cutoff = 0.12;
    const QString fftOut = tempDir.filePath("enh_fft_lowpass.tif");
    check(enhanceRaster(cleanFreqInput, fftOut, fftOpt, &summary, &error),
          "2D-FFT LowPass failed: " + error.toStdString());
    const auto fftVals = readBandDoubles(fftOut, 1);
    check(std::fabs(fftVals[spikeIdx] - expectedPlaneCenter) < 3.0,
          "2D-FFT LowPass should attenuate Nyquist checkerboard component");

    // 3.7 Radiometric Calibration (L = Gain * DN + Offset), DOS dark-object subtraction & NDVI
    const QString rawDnPath = tempDir.filePath("raw_red_nir.tif");
    std::vector<double> rawRed(64, 0.0), rawNir(64, 0.0);
    // Darkest haze pixel (index 0) has Red DN = 42, NIR DN = 30
    for (int i = 0; i < 64; ++i) {
        rawRed[i] = (i == 0) ? 42.0 : (i < 32 ? 65.0 : 180.0);   // Veg (low red) vs Water/Soil
        rawNir[i] = (i == 0) ? 30.0 : (i < 32 ? 260.0 : 90.0);   // Veg (high NIR) vs Water
    }
    {
        auto ds = createGeoTiff(rawDnPath, 8, 8, 2, GDT_Float32, 32648, gt);
        writeBandDoubles(ds.get(), 1, rawRed);
        writeBandDoubles(ds.get(), 2, rawNir);
    }

    // Linear sensor calibration: L = 0.1 * DN + 1.5
    RadiometryOptions calOpt;
    calOpt.method = RadiometryMethod::Calibration;
    calOpt.band = 0;
    calOpt.gain = 0.1;
    calOpt.offset = 1.5;
    const QString calOut = tempDir.filePath("calibrated.tif");
    check(correctRadiometry(rawDnPath, calOut, calOpt, &summary, &error),
          "Radiometric calibration failed: " + error.toStdString());
    const auto calB1 = readBandDoubles(calOut, 1);
    checkNear(calB1[10], 0.1 * 65.0 + 1.5, 1e-5, "Calibration Gain*DN+Offset");

    // Dark Object Subtraction (DOS1) on Band 1: subtract dark-object haze DN_min = 42.0, scale 0.002
    RadiometryOptions dosRedOpt;
    dosRedOpt.method = RadiometryMethod::Calibration;
    dosRedOpt.band = 1;
    dosRedOpt.gain = 0.002;
    dosRedOpt.offset = -0.002 * 42.0;
    const QString dosRedOut = tempDir.filePath("dos_red.tif");
    check(correctRadiometry(rawDnPath, dosRedOut, dosRedOpt, &summary, &error),
          "DOS calibration failed: " + error.toStdString());
    const auto dosRedVals = readBandDoubles(dosRedOut, 1);
    checkNear(dosRedVals[0], 0.0, 1e-6, "DOS dark object pixel anchored to zero path radiance");
    check(dosRedVals[10] > 0.0, "DOS corrected vegetation reflectance must be positive");

    // NDVI on calibrated 2-band raster
    ArithmeticOptions ndviCalOpt;
    ndviCalOpt.op = ArithmeticOperator::NormalizedDiff;
    ndviCalOpt.leftBand = 2;
    ndviCalOpt.rightBand = 1;
    const QString ndviCalOut = tempDir.filePath("calibrated_ndvi.tif");
    check(computeBandArithmetic(calOut, ndviCalOut, ndviCalOpt, &summary, &error),
          "Calibrated NDVI failed: " + error.toStdString());
    const auto ndviCalVals = readBandDoubles(ndviCalOut, 1);
    check(ndviCalVals[10] > 0.50 && ndviCalVals[45] < -0.25,
          "NDVI must separate high-NIR vegetation (>0.5) from low-NIR targets (<-0.25)");

    // 3.8 Topographic C-Correction on synthetic quadratic DEM slope (well-lit domain cos(i) > 0.4)
    const int demSize = 9;
    const QString demPath = tempDir.filePath("synthetic_dem.tif");
    const QString slopeImgPath = tempDir.filePath("terrain_radiance.tif");
    std::vector<double> demZ(demSize * demSize, 0.0);
    std::vector<double> slopeL(demSize * demSize, 0.0);

    const double sunZenith = 30.0;
    const double sunAzimuth = 135.0;
    const double zRad = sunZenith * kPi / 180.0;
    const double azRad = sunAzimuth * kPi / 180.0;

    for (int y = 0; y < demSize; ++y) {
        for (int x = 0; x < demSize; ++x) {
            demZ[y * demSize + x] = 150.0 + 0.7 * x * x + 0.3 * y * y;
            // Exact partial derivatives on 10m grid (dx = +10m eastward, dy = -10m southward)
            const double dzdx = 0.14 * x;
            const double dzdy = -0.06 * y;
            const double cosI = (std::cos(zRad) -
                                 dzdx * std::sin(zRad) * std::sin(azRad) -
                                 dzdy * std::sin(zRad) * std::cos(azRad)) /
                                std::sqrt(1.0 + dzdx * dzdx + dzdy * dzdy);
            slopeL[y * demSize + x] = 40.0 * cosI + 20.0;  // True C = 20 / 40 = 0.5
        }
    }
    {
        auto demDs = createGeoTiff(demPath, demSize, demSize, 1, GDT_Float64, 32648, gt);
        demDs->GetRasterBand(1)->SetUnitType("m");
        writeBandDoubles(demDs.get(), 1, demZ);

        auto radDs = createGeoTiff(slopeImgPath, demSize, demSize, 1, GDT_Float64, 32648, gt);
        writeBandDoubles(radDs.get(), 1, slopeL);
    }

    RadiometryOptions cOpt;
    cOpt.method = RadiometryMethod::CCorrection;
    cOpt.sunZenith = sunZenith;
    cOpt.sunAzimuth = sunAzimuth;
    cOpt.demPath = demPath;
    const QString cOutPath = tempDir.filePath("c_corrected.tif");
    check(correctRadiometry(slopeImgPath, cOutPath, cOpt, &summary, &error),
          "C-topographic correction failed: " + error.toStdString());
    const auto cVals = readBandDoubles(cOutPath, 1);
    const double flatTarget = 40.0 * std::cos(zRad) + 20.0;
    check(std::isnan(cVals[0]), "DEM boundary pixel must be masked as NaN");
    for (int y = 1; y < demSize - 1; ++y) {
        for (int x = 1; x < demSize - 1; ++x) {
            checkNear(cVals[y * demSize + x], flatTarget, 1e-3, "C-corrected interior radiance");
        }
    }

    return "Stretch, EQ, Median, Gaussian, 2D-FFT, Calibration, DOS, NDVI & C-Correction verified";
}

// ============================================================================
// 4. Geometric Least-Squares GCP Fit, Resampling & Automatic Registration
// ============================================================================
std::string testGeometryRegistration() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    // 4.1 Least-squares affine GCP fit with independent check points
    std::vector<GeometryPoint> gcps;
    const std::array<std::pair<double, double>, 8> coords{{
        {10.0, 12.0}, {120.0, 15.0}, {18.0, 130.0}, {125.0, 128.0},
        {65.0, 42.0}, {82.0, 95.0},  {40.0, 75.0},  {105.0, 58.0}
    }};
    for (std::size_t i = 0; i < coords.size(); ++i) {
        const double sx = coords[i].first;
        const double sy = coords[i].second;
        const double rx = 3.5 + 1.02 * sx - 0.04 * sy;
        const double ry = -2.25 + 0.03 * sx + 0.98 * sy;
        gcps.push_back({sx, sy, rx, ry, i >= 6});  // 6 control points + 2 check points
    }

    AffineGeometry fitted;
    QString error;
    check(fitAffinePoints(gcps, &fitted, &error), "fitAffinePoints failed: " + error.toStdString());
    check(fitted.controlCount == 6 && fitted.checkCount == 2, "Control/check count mismatch");
    check(fitted.controlRmse < 1e-9 && fitted.checkRmse < 1e-9, "Affine fit RMSE should be ~0");
    checkNear(fitted.forward[0], 3.5, 1e-8, "Affine a0");
    checkNear(fitted.forward[1], 1.02, 1e-8, "Affine a1");
    checkNear(fitted.forward[2], -0.04, 1e-8, "Affine a2");
    checkNear(fitted.forward[3], -2.25, 1e-8, "Affine a3");
    checkNear(fitted.forward[4], 0.03, 1e-8, "Affine a4");
    checkNear(fitted.forward[5], 0.98, 1e-8, "Affine a5");

    // 4.2 Bilinear and Bicubic resampling accuracy on analytic sub-pixel shifted plane
    const int rw = 48;
    const int rh = 48;
    const std::array<double, 6> gt{500000.0, 5.0, 0.0, 4400000.0, 0.0, -5.0};
    const QString planeSrc = tempDir.filePath("plane_src.tif");
    const QString planeRef = tempDir.filePath("plane_ref.tif");

    std::vector<double> planeData(rw * rh, 0.0);
    for (int y = 0; y < rh; ++y) {
        for (int x = 0; x < rw; ++x) {
            planeData[y * rw + x] = 25.0 + 1.5 * x + 0.75 * y;
        }
    }
    {
        auto dsSrc = createGeoTiff(planeSrc, rw, rh, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(dsSrc.get(), 1, planeData);
        auto dsRef = createGeoTiff(planeRef, rw, rh, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(dsRef.get(), 1, planeData);
    }

    // Shift model: ref = src + (+2.25, -1.5) => inverse: src = ref + (-2.25, +1.5)
    std::vector<GeometryPoint> shiftPts{
        {10.0, 10.0, 12.25, 8.5, false},
        {35.0, 10.0, 37.25, 8.5, false},
        {10.0, 35.0, 12.25, 33.5, false},
        {35.0, 35.0, 37.25, 33.5, false}
    };
    AffineGeometry shiftModel;
    check(fitAffinePoints(shiftPts, &shiftModel, &error), "Shift fit failed");

    QString summary;
    const QString bilinearOut = tempDir.filePath("resampled_bilinear.tif");
    const QString bicubicOut = tempDir.filePath("resampled_bicubic.tif");
    check(resampleAffineRaster(planeSrc, planeRef, bilinearOut, shiftModel,
                               GeometryResampling::Bilinear, &summary, &error),
          "Bilinear resample failed: " + error.toStdString());
    check(resampleAffineRaster(planeSrc, planeRef, bicubicOut, shiftModel,
                               GeometryResampling::Bicubic, &summary, &error),
          "Bicubic resample failed: " + error.toStdString());

    const auto bilVals = readBandDoubles(bilinearOut, 1);
    const auto bicVals = readBandDoubles(bicubicOut, 1);
    // At reference (20, 20), source coordinate is (17.75, 21.5)
    const double expectedSample = 25.0 + 1.5 * 17.75 + 0.75 * 21.5;
    checkNear(bilVals[20 * rw + 20], expectedSample, 1e-4, "Bilinear sub-pixel plane value");
    checkNear(bicVals[20 * rw + 20], expectedSample, 1e-4, "Bicubic sub-pixel plane value");

    // 4.3 Automatic Registration (Harris + NCC + RANSAC) recovering known pixel/sub-pixel shift
    const int aw = 160;
    const int ah = 160;
    const double shiftX = 4.5;
    const double shiftY = -3.25;

    // Continuous multi-frequency + localized asymmetric corner landmarks so every patch is unique
    auto evalScene = [](double x, double y) -> double {
        double v = 120.0 + 0.22 * x - 0.17 * y
                   + 22.0 * std::sin(0.085 * x) * std::cos(0.073 * y)
                   + 14.0 * std::cos(0.141 * x + 0.059 * y);
        struct Box {
            double x0, y0, x1, y1, amp;
        };
        const std::array<Box, 16> boxes{{
            {18, 18, 34, 31, 95},   {52, 20, 71, 38, -80},  {92, 16, 114, 33, 110}, {126, 22, 142, 41, -90},
            {22, 54, 43, 72, -85},  {60, 50, 83, 69, 105},  {98, 56, 117, 78, -95}, {128, 58, 144, 76, 85},
            {16, 92, 37, 112, 100}, {55, 88, 76, 110, -75}, {89, 94, 113, 115, 115},{124, 92, 143, 114, -100},
            {24, 124, 46, 141, -90},{62, 122, 84, 142, 90}, {96, 125, 118, 143, -85},{40, 36, 50, 48, 70}
        }};
        for (const auto& b : boxes) {
            // Smooth 1.2-pixel erf-like ramp for realistic anti-aliased optical PSF edges
            const double wx = 1.0 / (1.0 + std::exp(-(x - b.x0) * 2.2)) -
                              1.0 / (1.0 + std::exp(-(x - b.x1) * 2.2));
            const double wy = 1.0 / (1.0 + std::exp(-(y - b.y0) * 2.2)) -
                              1.0 / (1.0 + std::exp(-(y - b.y1) * 2.2));
            v += b.amp * wx * wy;
        }
        return v;
    };

    std::vector<double> refImg(aw * ah, 0.0);
    std::vector<double> srcImg(aw * ah, 0.0);
    for (int y = 0; y < ah; ++y) {
        for (int x = 0; x < aw; ++x) {
            refImg[y * aw + x] = evalScene(static_cast<double>(x), static_cast<double>(y));
            // Source pixel (x, y) corresponds to reference pixel (x + shiftX, y + shiftY)
            srcImg[y * aw + x] = evalScene(static_cast<double>(x) + shiftX,
                                           static_cast<double>(y) + shiftY);
        }
    }

    const QString autoSrcPath = tempDir.filePath("auto_src.tif");
    const QString autoRefPath = tempDir.filePath("auto_ref.tif");
    {
        auto dsSrc = createGeoTiff(autoSrcPath, aw, ah, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(dsSrc.get(), 1, srcImg);
        auto dsRef = createGeoTiff(autoRefPath, aw, ah, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(dsRef.get(), 1, refImg);
    }

    std::vector<GeometryPoint> matchedPoints;
    AffineGeometry autoModel;
    GeometryAutoOptions autoOpts;
    autoOpts.maximumPoints = 120;
    autoOpts.searchRadius = 16;
    autoOpts.patchRadius = 5;
    autoOpts.minimumCorrelation = 0.75;
    autoOpts.ransacThreshold = 1.5;

    check(automaticRegistration(autoSrcPath, autoRefPath, &matchedPoints, &autoModel,
                                &summary, &error, {}, autoOpts),
          "automaticRegistration failed: " + error.toStdString());
    check(matchedPoints.size() >= 8, "Expected >= 8 RANSAC inlier tie points");
    // Check recovered shift at image center (80, 80): ref = a0 + a1*80 + a2*80
    const double predRefX = autoModel.forward[0] + autoModel.forward[1] * 80.0 + autoModel.forward[2] * 80.0;
    const double predRefY = autoModel.forward[3] + autoModel.forward[4] * 80.0 + autoModel.forward[5] * 80.0;
    checkNear(predRefX - 80.0, shiftX, 0.85, "Recovered X shift at center");
    checkNear(predRefY - 80.0, shiftY, 0.85, "Recovered Y shift at center");

    return "Affine GCP fit, Bilinear/Bicubic resampling & Harris+NCC+RANSAC registration verified";
}

// ============================================================================
// 5. Six-Method Pansharpening Fusion & Quantitative Evaluation Metrics
// ============================================================================
QMap<QString, double> parseFusionCsvMetrics(const FusionReport& report) {
    const QStringList lines = report.metricsCsv().split('\n', Qt::SkipEmptyParts);
    check(lines.size() >= 2, "FusionReport::metricsCsv() did not produce header + data row");
    const QStringList headers = lines[0].split(',');
    const QStringList values = lines[1].split(',');
    check(headers.size() == values.size(), "CSV header/value column count mismatch");
    QMap<QString, double> map;
    for (int i = 1; i < headers.size(); ++i) {
        bool ok = false;
        const double v = values[i].toDouble(&ok);
        if (ok) {
            map.insert(headers[i].trimmed(), v);
        }
    }
    return map;
}

std::string testImageFusion() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int msW = 64;
    const int msH = 64;
    const int ratio = 4;
    const int panW = msW * ratio;   // 256
    const int panH = msH * ratio;   // 256
    const int bands = 4;

    const std::array<double, 6> msGt{482000.0, 4.0, 0.0, 4428000.0, 0.0, -4.0};
    const std::array<double, 6> panGt{482000.0, 1.0, 0.0, 4428000.0, 0.0, -1.0};

    // Synthesize high-res 256x256x4 truth with linearly independent spectral signatures
    std::vector<std::vector<double>> hiBands(bands, std::vector<double>(panW * panH, 0.0));
    std::vector<double> panData(panW * panH, 0.0);

    for (int y = 0; y < panH; ++y) {
        for (int x = 0; x < panW; ++x) {
            const double nx = static_cast<double>(x) / panW;
            const double ny = static_cast<double>(y) / panH;
            const double edgeGrid = ((x / 16 + y / 16) % 2 == 0) ? 45.0 : -35.0;
            const double fineRoad = (std::abs((x - y)) < 5 || (x % 32 < 3)) ? 90.0 : 0.0;
            const double pond = ((x - 190) * (x - 190) + (y - 180) * (y - 180) < 42 * 42) ? 1.0 : 0.0;
            const double park = (x > 24 && x < 120 && y > 130 && y < 230) ? 1.0 : 0.0;

            const double detail = 32.0 * std::sin(0.18 * x) * std::cos(0.16 * y) + edgeGrid + fineRoad;
            const double b1 = 240.0 + 70.0 * nx + 1.25 * detail - 35.0 * pond - 15.0 * park;
            const double b2 = 320.0 + 95.0 * ny + 1.35 * detail - 45.0 * pond + 40.0 * park;
            const double b3 = 280.0 + 110.0 * (nx * ny) + 1.40 * detail - 60.0 * pond - 30.0 * park;
            const double b4 = 390.0 + 85.0 * std::cos(2.6 * nx) + 1.30 * detail - 95.0 * pond + 110.0 * park;

            const std::size_t idx = static_cast<std::size_t>(y) * panW + x;
            hiBands[0][idx] = std::max(30.0, b1);
            hiBands[1][idx] = std::max(30.0, b2);
            hiBands[2][idx] = std::max(30.0, b3);
            hiBands[3][idx] = std::max(30.0, b4);
            panData[idx] = 0.20 * hiBands[0][idx] + 0.30 * hiBands[1][idx] +
                           0.28 * hiBands[2][idx] + 0.22 * hiBands[3][idx];
        }
    }

    // Box-downsample 4x4 to create 64x64 low-resolution MS
    std::vector<std::vector<double>> loBands(bands, std::vector<double>(msW * msH, 0.0));
    for (int b = 0; b < bands; ++b) {
        for (int my = 0; my < msH; ++my) {
            for (int mx = 0; mx < msW; ++mx) {
                double sum = 0.0;
                for (int dy = 0; dy < ratio; ++dy) {
                    for (int dx = 0; dx < ratio; ++dx) {
                        sum += hiBands[b][(my * ratio + dy) * panW + (mx * ratio + dx)];
                    }
                }
                loBands[b][my * msW + mx] = sum / (ratio * ratio);
            }
        }
    }

    const QString msPath = tempDir.filePath("fusion_ms_64.tif");
    const QString panPath = tempDir.filePath("fusion_pan_256.tif");
    {
        auto msDs = createGeoTiff(msPath, msW, msH, bands, GDT_Float32, 32613, msGt);
        for (int b = 0; b < bands; ++b) {
            writeBandDoubles(msDs.get(), b + 1, loBands[b]);
        }
        auto panDs = createGeoTiff(panPath, panW, panH, 1, GDT_Float32, 32613, panGt);
        writeBandDoubles(panDs.get(), 1, panData);
    }

    const QVector<FusionMethod> methods{
        FusionMethod::Ihs,
        FusionMethod::Brovey,
        FusionMethod::Pca,
        FusionMethod::GramSchmidt,
        FusionMethod::NnDiffuse,
        FusionMethod::Weighted
    };

    QStringList fusedPaths;
    QString error;
    for (int i = 0; i < methods.size(); ++i) {
        FusionOptions opt;
        opt.method = methods[i];
        opt.resampling = FusionResampling::Bilinear;
        opt.redBand = 3;
        opt.greenBand = 2;
        opt.blueBand = 1;
        opt.matchHistogram = true;

        const QString outPath = tempDir.filePath(QStringLiteral("fused_%1.tif").arg(i));
        FusionReport fuseRep;
        check(fuseImages(msPath, panPath, outPath, opt, &fuseRep, &error),
              "fuseImages failed for method " + std::to_string(i) + ": " + error.toStdString());

        int outW = 0, outH = 0, outB = 0;
        (void)readBandDoubles(outPath, 1, &outW, &outH, &outB);
        check(outW == panW && outH == panH && outB == bands,
              "Fused output dimensions/bands mismatch");

        FusionReport evalRep;
        check(evaluateFusion(outPath, msPath, panPath, &evalRep, &error),
              "evaluateFusion failed: " + error.toStdString());
        check(evalRep.metrics.size() >= 10, "Expected full quantitative metric vector");

        const auto csvMap = parseFusionCsvMetrics(evalRep);
        const double ccMs = csvMap.value("R_MS_mean", std::numeric_limits<double>::quiet_NaN());
        const double ccPan = csvMap.value("R_PAN_mean", std::numeric_limits<double>::quiet_NaN());
        const double rmseDown = csvMap.value("RMSE_down_mean", -1.0);
        const double samDeg = csvMap.value("SAM_deg", -1.0);
        const double ergas = csvMap.value("ERGAS", -1.0);

        check(std::isfinite(ccMs) && ccMs > 0.70,
              "Fusion R_MS_mean must be finite and > 0.70 (got " + std::to_string(ccMs) + ")");
        check(std::isfinite(ccPan) && ccPan > 0.70,
              "Fusion R_PAN_mean must be finite and > 0.70 (got " + std::to_string(ccPan) + ")");
        check(std::isfinite(rmseDown) && rmseDown >= 0.0, "Fusion RMSE must be finite >= 0");
        check(std::isfinite(samDeg) && samDeg >= 0.0, "Fusion SAM must be finite >= 0");
        check(std::isfinite(ergas) && ergas >= 0.0, "Fusion ERGAS must be finite >= 0");

        fusedPaths << outPath;
    }

    const QString compareCsv = tempDir.filePath("fusion_comparison.csv");
    QString compareSummary;
    check(compareFusion(msPath, panPath, fusedPaths, methods, compareCsv, &compareSummary, &error),
          "compareFusion failed: " + error.toStdString());
    check(QFileInfo::exists(compareCsv), "Comparison CSV not created");

    return "All 6 pansharpening methods (IHS/Brovey/PCA/GS/NNDiffuse/Weighted) & metrics (CC>0.7, RMSE/SAM/ERGAS) verified";
}

// ============================================================================
// 6. Segmentation, Features (Harris/Canny/Hough), GLCM Texture & CVA Change
// ============================================================================
std::string testSegmentationFeatureTextureChange() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int w = 64;
    const int h = 64;
    const std::array<double, 6> gt{500000.0, 2.0, 0.0, 4400000.0, 0.0, -2.0};
    QString error;

    // 6.1 Otsu Threshold & Marker-Controlled Watershed on bimodal object raster
    const QString segInput = tempDir.filePath("seg_bimodal.tif");
    std::vector<double> bimodal(w * h, 0.0);
    int trueFgCount = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double spread = static_cast<double>((x * 7 + y * 11) % 16);
            if (x >= 16 && x < 48 && y >= 16 && y < 48) {
                bimodal[y * w + x] = 205.0 + spread;  // Foreground mode [205, 220]
                ++trueFgCount;
            } else {
                bimodal[y * w + x] = 35.0 + spread;   // Background mode [35, 50]
            }
        }
    }
    {
        auto ds = createGeoTiff(segInput, w, h, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(ds.get(), 1, bimodal);
    }

    SegmentationOptions otsuOpt;
    otsuOpt.method = SegmentationMethod::Otsu;
    otsuOpt.band = 1;
    SegmentationReport otsuRep;
    const QString otsuOut = tempDir.filePath("seg_otsu.tif");
    check(segmentRaster(segInput, otsuOut, otsuOpt, &otsuRep, &error),
          "Otsu segmentation failed: " + error.toStdString());
    check(otsuRep.threshold >= 50.0 && otsuRep.threshold < 205.0,
          "Otsu threshold out of range: " + std::to_string(otsuRep.threshold));
    check(otsuRep.foregroundPixels == trueFgCount, "Otsu foreground pixel count mismatch");

    SegmentationOptions wsOpt;
    wsOpt.method = SegmentationMethod::Watershed;
    wsOpt.band = 1;
    wsOpt.smoothingIterations = 2;
    SegmentationReport wsRep;
    const QString wsOut = tempDir.filePath("seg_watershed.tif");
    check(segmentRaster(segInput, wsOut, wsOpt, &wsRep, &error),
          "Watershed segmentation failed: " + error.toStdString());
    check(wsRep.regionCount >= 2 && wsRep.foregroundPixels > 0,
          "Watershed should partition background and bright square into >= 2 regions");

    // 6.2 Harris Corner Detection on clean bright 32x32 square [16..47, 16..47]
    const QString cornerInput = tempDir.filePath("corner_square.tif");
    std::vector<double> cornerSquare(w * h, 40.0);
    for (int y = 16; y < 48; ++y) {
        for (int x = 16; x < 48; ++x) {
            cornerSquare[y * w + x] = 220.0;
        }
    }
    {
        auto ds = createGeoTiff(cornerInput, w, h, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(ds.get(), 1, cornerSquare);
    }

    HarrisOptions harrisOpt;
    harrisOpt.band = 1;
    harrisOpt.sigma = 1.0;
    harrisOpt.k = 0.04;
    harrisOpt.thresholdRatio = 0.1;
    harrisOpt.nonMaxRadius = 3;
    HarrisReport harrisRep;
    const QString harrisOut = tempDir.filePath("harris_response.tif");
    check(detectHarrisCorners(cornerInput, harrisOut, harrisOpt, &harrisRep, &error),
          "detectHarrisCorners failed: " + error.toStdString());
    check(harrisRep.corners.size() >= 4, "Expected at least 4 corners on bright square");
    check(QFileInfo::exists(harrisRep.csvPath), "Harris CSV not written");

    const std::array<std::pair<int, int>, 4> expectedCorners{{{16, 16}, {47, 16}, {16, 47}, {47, 47}}};
    for (const auto& [cx, cy] : expectedCorners) {
        bool foundNear = false;
        for (const auto& pt : harrisRep.corners) {
            if (std::hypot(double(pt.x - cx), double(pt.y - cy)) <= 2.5) {
                foundNear = true;
                break;
            }
        }
        check(foundNear, "Harris missed true rectangle corner");
    }

    // 6.3 Canny Edges + Hough Line Detection on crisp diagonal line
    const QString lineInput = tempDir.filePath("line_source.tif");
    std::vector<double> lineRaster(w * h, 25.0);
    for (int y = 4; y < h - 4; ++y) {
        for (int x = 4; x < w - 4; ++x) {
            if (std::abs(x - y) <= 1) {
                lineRaster[y * w + x] = 240.0;
            }
        }
    }
    {
        auto ds = createGeoTiff(lineInput, w, h, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(ds.get(), 1, lineRaster);
    }

    HoughOptions houghOpt;
    houghOpt.band = 1;
    houghOpt.sigma = 1.0;
    houghOpt.voteRatio = 0.4;
    HoughReport houghRep;
    const QString houghOut = tempDir.filePath("hough_lines.tif");
    check(detectHoughLines(lineInput, houghOut, houghOpt, &houghRep, &error),
          "detectHoughLines failed: " + error.toStdString());
    check(houghRep.edgePixels >= 40, "Canny frontend should detect diagonal edge pixels");
    check(!houghRep.detectedLines.empty(), "Hough accumulator should detect diagonal line");
    check(QFileInfo::exists(houghRep.csvPath), "Hough CSV not written");

    // 6.4 Sliding-Window GLCM Texture Features (smooth half vs checkerboard half)
    const QString texInput = tempDir.filePath("glcm_source.tif");
    std::vector<double> texRaster(w * h, 60.0);
    for (int y = 0; y < h; ++y) {
        for (int x = w / 2; x < w; ++x) {
            texRaster[y * w + x] = (((x / 2) + (y / 2)) % 2 == 0) ? 30.0 : 230.0;
        }
    }
    {
        auto ds = createGeoTiff(texInput, w, h, 1, GDT_Float32, 32613, gt);
        writeBandDoubles(ds.get(), 1, texRaster);
    }

    GlcmOptions glcmOpt;
    glcmOpt.band = 1;
    glcmOpt.windowSize = 5;
    glcmOpt.levels = 16;
    glcmOpt.distance = 1;
    GlcmReport glcmRep;
    const QString glcmOut = tempDir.filePath("glcm_4band.tif");
    check(computeGlcmTexture(texInput, glcmOut, glcmOpt, &glcmRep, &error),
          "computeGlcmTexture failed: " + error.toStdString());
    check(glcmRep.computedPixels > 0, "GLCM computedPixels must be positive");

    int texBands = 0;
    const auto asmBand = readBandDoubles(glcmOut, 1, nullptr, nullptr, &texBands);
    const auto conBand = readBandDoubles(glcmOut, 2);
    check(texBands == 4, "GLCM output must contain 4 texture bands (ASM, CON, IDM, ENT)");
    const int smoothIdx = 32 * w + 12;
    const int roughIdx = 32 * w + 50;
    check(asmBand[smoothIdx] > asmBand[roughIdx], "Smooth region must have higher GLCM ASM");
    check(conBand[roughIdx] > conBand[smoothIdx], "Checkerboard region must have higher GLCM Contrast");

    // 6.5 Bi-Temporal Change Vector Analysis (CVA) with Otsu & morphological filtering
    const QString t1Path = tempDir.filePath("cva_t1.tif");
    const QString t2Path = tempDir.filePath("cva_t2.tif");
    std::vector<double> t1B1(w * h, 80.0), t1B2(w * h, 110.0), t1B3(w * h, 70.0);
    for (int i = 0; i < w * h; ++i) {
        const double ripple = (i % 7) * 1.5;
        t1B1[i] += ripple;
        t1B2[i] += ripple;
        t1B3[i] += ripple;
    }
    std::vector<double> t2B1 = t1B1, t2B2 = t1B2, t2B3 = t1B3;
    // True 16x16 change parcel [24..39, 24..39] = 256 pixels + isolated 1-pixel speckle at (6, 6)
    for (int y = 24; y < 40; ++y) {
        for (int x = 24; x < 40; ++x) {
            const int idx = y * w + x;
            t2B1[idx] += 110.0;
            t2B2[idx] -= 65.0;
            t2B3[idx] += 130.0;
        }
    }
    t2B1[6 * w + 6] += 150.0;

    {
        auto ds1 = createGeoTiff(t1Path, w, h, 3, GDT_Float32, 32613, gt);
        writeBandDoubles(ds1.get(), 1, t1B1);
        writeBandDoubles(ds1.get(), 2, t1B2);
        writeBandDoubles(ds1.get(), 3, t1B3);

        auto ds2 = createGeoTiff(t2Path, w, h, 3, GDT_Float32, 32613, gt);
        writeBandDoubles(ds2.get(), 1, t2B1);
        writeBandDoubles(ds2.get(), 2, t2B2);
        writeBandDoubles(ds2.get(), 3, t2B3);
    }

    ChangeDetectionOptions cvaOpt;
    cvaOpt.method = ChangeMethod::Cva;
    cvaOpt.thresholdMode = ChangeThresholdMode::Otsu;
    cvaOpt.openRadius = 1;
    cvaOpt.minimumPatchPixels = 20;
    ChangeDetectionReport cvaRep;
    const QString cvaOut = tempDir.filePath("cva_overlay.tif");
    check(detectChanges(t1Path, t2Path, cvaOut, cvaOpt, &cvaRep, &error),
          "detectChanges CVA failed: " + error.toStdString());
    check(cvaRep.commonBands == 3, "CVA should process all 3 common bands");
    check(cvaRep.changedPixels >= 230 && cvaRep.changedPixels <= 265,
          "CVA changed pixel count should match 16x16=256 parcel after opening");
    const auto ovR = readBandDoubles(cvaOut, 1);
    const auto ovG = readBandDoubles(cvaOut, 2);
    checkNear(ovR[32 * w + 32], 255.0, 1e-6, "Changed parcel R highlight");
    checkNear(ovG[32 * w + 32], 32.0, 1e-6, "Changed parcel G highlight");

    return "Otsu, Watershed, Harris, Canny+Hough, 4-band GLCM & bi-temporal CVA verified";
}

// ============================================================================
// 7. Unsupervised/Supervised Classification, JM Separability & Confusion/Kappa
// ============================================================================
std::string testClassificationAndMetrics() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const int w = 72;
    const int h = 72;
    const int bands = 4;
    const double noData = -9999.0;
    const std::array<double, 6> gt{481000.0, 2.8, 0.0, 4428000.0, 0.0, -2.8};
    const QString clsInput = tempDir.filePath("synthetic_3class.tif");

    // Three well-separated 4-band Gaussian spectral classes arranged in three 24-column strips
    const std::array<std::array<double, 4>, 3> means{{
        {55.0, 85.0, 45.0, 235.0},   // Class 1: Vegetation-like
        {195.0, 75.0, 205.0, 85.0},  // Class 2: Built-up / bright soil
        {75.0, 210.0, 95.0, 105.0}   // Class 3: Turbid water / wetland
    }};

    std::mt19937 rng(20260405);
    std::normal_distribution<double> noise(0.0, 7.5);

    std::vector<std::vector<double>> bandBuf(bands, std::vector<double>(w * h, 0.0));
    std::vector<int> truthClass(w * h, 0);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c = std::min(2, x / 24);  // 0, 1, 2
            const int idx = y * w + x;
            truthClass[idx] = c + 1;
            for (int b = 0; b < bands; ++b) {
                bandBuf[b][idx] = means[c][b] + noise(rng);
            }
        }
    }
    // Mark corner pixel (0, 0) outside ROIs as NoData to verify class 0 NoData encoding
    for (int b = 0; b < bands; ++b) {
        bandBuf[b][0] = noData;
    }
    truthClass[0] = 0;

    {
        auto ds = createGeoTiff(clsInput, w, h, bands, GDT_Float32, 32613, gt, true, noData);
        for (int b = 0; b < bands; ++b) {
            writeBandDoubles(ds.get(), b + 1, bandBuf[b]);
        }
    }

    std::vector<TrainingRegion> rois{
        {1, 4, 20, 16, 24, {}},
        {2, 28, 20, 16, 24, {}},
        {3, 52, 20, 16, 24, {}}
    };

    QString error;

    // 7.1 Unsupervised K-Means (K = 3)
    ClassificationOptions kmOpt;
    kmOpt.method = ClassificationMethod::KMeans;
    kmOpt.bands = {1, 2, 3, 4};
    kmOpt.clusterCount = 3;
    kmOpt.maxIterations = 40;
    ClassificationReport kmRep;
    const QString kmOut = tempDir.filePath("cls_kmeans.tif");
    check(classifyRaster(clsInput, kmOut, kmOpt, &kmRep, &error, {}),
          "K-Means failed: " + error.toStdString());
    check(kmRep.classCount == 3 && kmRep.invalidPixels == 1, "K-Means class/NoData count mismatch");
    const auto kmLabels = readBandDoubles(kmOut, 1);
    checkNear(kmLabels[0], 0.0, 1e-9, "K-Means NoData pixel must be encoded as 0");

    // 7.2 Unsupervised ISODATA
    ClassificationOptions isoOpt = kmOpt;
    isoOpt.method = ClassificationMethod::Isodata;
    isoOpt.minClusters = 2;
    isoOpt.maxClusters = 5;
    isoOpt.minSamplesPerClass = 30;
    isoOpt.splitStdDev = 45.0;
    isoOpt.mergeDistance = 40.0;
    ClassificationReport isoRep;
    const QString isoOut = tempDir.filePath("cls_isodata.tif");
    check(classifyRaster(clsInput, isoOut, isoOpt, &isoRep, &error, {}),
          "ISODATA failed: " + error.toStdString());
    check(isoRep.classCount >= 2 && isoRep.classCount <= 5, "ISODATA final cluster count out of bounds");

    // 7.3 Unsupervised GMM-EM (K = 3)
    ClassificationOptions gmmOpt = kmOpt;
    gmmOpt.method = ClassificationMethod::Gmm;
    gmmOpt.maxIterations = 25;
    ClassificationReport gmmRep;
    const QString gmmOut = tempDir.filePath("cls_gmm.tif");
    check(classifyRaster(clsInput, gmmOut, gmmOpt, &gmmRep, &error, {}),
          "GMM-EM failed: " + error.toStdString());
    check(gmmRep.classCount == 3, "GMM-EM expected 3 components");

    // 7.4 Supervised Maximum Likelihood Classification
    ClassificationOptions mlcOpt = kmOpt;
    mlcOpt.method = ClassificationMethod::MaximumLikelihood;
    mlcOpt.trainingRegions = rois;
    ClassificationReport mlcRep;
    const QString mlcOut = tempDir.filePath("cls_mlc.tif");
    check(classifyRaster(clsInput, mlcOut, mlcOpt, &mlcRep, &error, {}),
          "Maximum Likelihood failed: " + error.toStdString());
    check(mlcRep.classCount == 3, "MLC expected 3 classes");

    const auto mlcLabels = readBandDoubles(mlcOut, 1);
    checkNear(mlcLabels[0], 0.0, 1e-9, "MLC NoData pixel must be 0");
    int correct = 0;
    int evaluated = 0;
    for (int i = 1; i < w * h; ++i) {
        if (static_cast<int>(std::lround(mlcLabels[i])) == truthClass[i]) {
            ++correct;
        }
        ++evaluated;
    }
    const double fullMapAcc = static_cast<double>(correct) / evaluated;
    check(fullMapAcc >= 0.98, "Supervised MLC full-scene accuracy expected >= 98%");

    // 7.5 Training Sample Separability (JM / Bhattacharyya) & LOO-CV Confusion Matrix / Kappa
    ClassificationReport evalRep;
    check(evaluateTrainingSamples(clsInput, mlcOpt, &evalRep, &error, {}),
          "evaluateTrainingSamples failed: " + error.toStdString());
    check(evalRep.separability.size() == 3, "Expected 3x3 JM separability matrix");
    for (int i = 0; i < 3; ++i) {
        checkNear(evalRep.separability[i][i], 0.0, 1e-12, "Diagonal JM separability");
        for (int j = i + 1; j < 3; ++j) {
            checkNear(evalRep.separability[i][j], evalRep.separability[j][i], 1e-12,
                      "JM separability symmetry");
            // JM = sqrt(2 * (1 - exp(-B))) lies in [0, sqrt(2) ~= 1.41421356]
            check(evalRep.separability[i][j] > 1.35 &&
                      evalRep.separability[i][j] <= std::sqrt(2.0) + 1e-9,
                  "Pairwise JM separability expected in (1.35, sqrt(2)] for well-separated Gaussians");
        }
    }
    check(!evalRep.tables.empty(), "Confusion matrix / accuracy tables should not be empty");
    check(evalRep.overallAccuracy >= 0.90 && evalRep.overallAccuracy <= 1.0,
          "Overall accuracy out of expected [0.90, 1.0] range");
    check(evalRep.kappa >= 0.80 && evalRep.kappa <= 1.0,
          "Kappa coefficient must lie in [0.80, 1.0] (got " + std::to_string(evalRep.kappa) + ")");

    return "K-Means, ISODATA, GMM-EM, Maximum Likelihood, JM separability & Kappa (" +
           std::to_string(evalRep.kappa) + ") verified";
}

// ============================================================================
// 8. ONNX Runtime Overlap-Tile Hann-Blended Semantic Segmentation Engine
// ============================================================================
void writeSyntheticOnnx4BandModel(const QString& modelPath) {
    // Verified 301-byte ONNX Opset 13 (IR v8) 4-band -> 4-class dynamic-axis [batch, 4, height, width]
    // 1x1 Conv graph where logit[c] = +8 * input[c] - 2 * sum_{j != c} input[j].
    static constexpr std::array<std::uint8_t, 301> kOnnxBytes{{
        0x08, 0x08, 0x12, 0x0C, 0x4F, 0x70, 0x65, 0x6E, 0x52, 0x53, 0x2D, 0x54, 0x65, 0x73, 0x74, 0x73,
        0x3A, 0x94, 0x02, 0x0A, 0x32, 0x0A, 0x05, 0x69, 0x6E, 0x70, 0x75, 0x74, 0x0A, 0x01, 0x57, 0x0A,
        0x01, 0x42, 0x12, 0x06, 0x6C, 0x6F, 0x67, 0x69, 0x74, 0x73, 0x22, 0x04, 0x43, 0x6F, 0x6E, 0x76,
        0x2A, 0x15, 0x0A, 0x0C, 0x6B, 0x65, 0x72, 0x6E, 0x65, 0x6C, 0x5F, 0x73, 0x68, 0x61, 0x70, 0x65,
        0x40, 0x01, 0x40, 0x01, 0xA0, 0x01, 0x07, 0x12, 0x0F, 0x54, 0x69, 0x6E, 0x79, 0x34, 0x42, 0x61,
        0x6E, 0x64, 0x31, 0x78, 0x31, 0x53, 0x65, 0x67, 0x2A, 0x4F, 0x08, 0x04, 0x08, 0x04, 0x08, 0x01,
        0x08, 0x01, 0x10, 0x01, 0x22, 0x40, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00,
        0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00,
        0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00,
        0x00, 0x41, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00,
        0x00, 0xC0, 0x00, 0x00, 0x00, 0x41, 0x42, 0x01, 0x57, 0x2A, 0x19, 0x08, 0x04, 0x10, 0x01, 0x22,
        0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x42, 0x01, 0x42, 0x5A, 0x2F, 0x0A, 0x05, 0x69, 0x6E, 0x70, 0x75, 0x74, 0x12, 0x26, 0x0A,
        0x24, 0x08, 0x01, 0x12, 0x20, 0x0A, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0A, 0x02,
        0x08, 0x04, 0x0A, 0x08, 0x12, 0x06, 0x68, 0x65, 0x69, 0x67, 0x68, 0x74, 0x0A, 0x07, 0x12, 0x05,
        0x77, 0x69, 0x64, 0x74, 0x68, 0x62, 0x30, 0x0A, 0x06, 0x6C, 0x6F, 0x67, 0x69, 0x74, 0x73, 0x12,
        0x26, 0x0A, 0x24, 0x08, 0x01, 0x12, 0x20, 0x0A, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68,
        0x0A, 0x02, 0x08, 0x04, 0x0A, 0x08, 0x12, 0x06, 0x68, 0x65, 0x69, 0x67, 0x68, 0x74, 0x0A, 0x07,
        0x12, 0x05, 0x77, 0x69, 0x64, 0x74, 0x68, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x0D
    }};
    QFile file(modelPath);
    check(file.open(QIODevice::WriteOnly), "Failed to open temporary ONNX file for writing");
    const qint64 written = file.write(reinterpret_cast<const char*>(kOnnxBytes.data()),
                                      static_cast<qint64>(kOnnxBytes.size()));
    file.close();
    check(written == static_cast<qint64>(kOnnxBytes.size()), "Incomplete ONNX fixture write");
}

std::string testOnnxOverlapTileInference() {
#ifndef OPENRS_HAS_ONNXRUNTIME
    check(!onnxRuntimeAvailable(), "onnxRuntimeAvailable() should be false when disabled");
    return "ONNX Runtime disabled at compile time (fallback guard verified)";
#else
    check(onnxRuntimeAvailable(), "Expected onnxRuntimeAvailable() == true");
    check(!onnxRuntimeVersionString().isEmpty() && onnxRuntimeVersionString() != "Unavailable",
          "Expected valid ONNX Runtime version string");

    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const QString modelPath = tempDir.filePath("synthetic_4band_seg.onnx");
    writeSyntheticOnnx4BandModel(modelPath);

    QString error;
    OnnxModelInfo info;
    check(inspectOnnxModel(modelPath, &info, &error),
          "inspectOnnxModel failed: " + error.toStdString());
    check(info.expectedChannels == 4 && info.numClasses == 4,
          "Expected 4 input channels and 4 output classes");
    check(info.dynamicSpatialAxes, "Expected dynamic H/W spatial axes");

    // Also inspect bundled production 4-band model when running from repo root
    const QString bundledModel = QStringLiteral("samples/models/landcover_4band_seg.onnx");
    if (QFileInfo::exists(bundledModel)) {
        OnnxModelInfo bundledInfo;
        check(inspectOnnxModel(bundledModel, &bundledInfo, &error),
              "Bundled landcover_4band_seg.onnx inspection failed: " + error.toStdString());
        check(bundledInfo.expectedChannels == 4 && bundledInfo.numClasses == 4 &&
                  bundledInfo.dynamicSpatialAxes,
              "Bundled landcover_4band_seg.onnx metadata mismatch");
    }

    // Create 160x160 4-band raster with 4 quadrants crossing 64x64 / overlap-16 tile boundaries
    const int w = 160;
    const int h = 160;
    const double noData = -9999.0;
    const std::array<double, 6> gt{481600.0, 2.8, 0.0, 4428900.0, 0.0, -2.8};
    const QString rasterPath = tempDir.filePath("onnx_input_160.tif");

    std::vector<std::vector<double>> bands(4, std::vector<double>(w * h, 100.0));
    std::vector<int> expectedClass(w * h, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int q = (y >= h / 2 ? 2 : 0) + (x >= w / 2 ? 1 : 0);  // 0..3
            const int idx = y * w + x;
            for (int c = 0; c < 4; ++c) {
                bands[c][idx] = (c == q) ? 900.0 : 120.0;
            }
            expectedClass[idx] = q + 1;  // 1..4
        }
    }
    // Inject explicit NoData at pixel (0, 0)
    for (int c = 0; c < 4; ++c) {
        bands[c][0] = noData;
    }
    expectedClass[0] = 0;

    {
        auto ds = createGeoTiff(rasterPath, w, h, 4, GDT_Float32, 32613, gt, true, noData);
        for (int c = 0; c < 4; ++c) {
            writeBandDoubles(ds.get(), c + 1, bands[c]);
        }
    }

    // Run A: 64x64 sliding tiles with 16-px overlap and 2D Hann window blending + confidence output
    OnnxSegmentationOptions tiledOpt;
    tiledOpt.modelPath = modelPath;
    tiledOpt.bandIndices = {1, 2, 3, 4};
    tiledOpt.tileSize = 64;
    tiledOpt.overlap = 16;
    tiledOpt.useHannBlending = true;
    tiledOpt.normalization = OnnxNormalizationMode::Scale01FromMinMax;
    tiledOpt.classNames = {QStringLiteral("Water"), QStringLiteral("Vegetation"),
                           QStringLiteral("Urban"), QStringLiteral("BareSoil")};
    tiledOpt.confidenceOutputPath = tempDir.filePath("onnx_confidence.tif");

    const QString tiledOut = tempDir.filePath("onnx_tiled_classes.tif");
    OnnxSegmentationReport tiledRep;
    check(runOnnxSemanticSegmentation(rasterPath, tiledOut, tiledOpt, &tiledRep, &error),
          "Tiled ONNX segmentation failed: " + error.toStdString());
    check(tiledRep.tilesProcessed >= 9, "Expected multiple overlapping tiles for 160x160 @ 64/16");
    check(tiledRep.validPixels == w * h - 1 && tiledRep.invalidPixels == 1,
          "ONNX valid/invalid pixel count mismatch");
    check(tiledRep.classes.size() == 4, "Expected 4 class summary entries");
    check(tiledRep.meanConfidence > 0.85 && tiledRep.meanConfidence <= 1.0,
          "Expected high softmax confidence in (0.85, 1.0]");

    // Run B: single full-frame 160x160 tile (zero internal seams) to verify zero-seam invariance
    OnnxSegmentationOptions fullOpt = tiledOpt;
    fullOpt.tileSize = 160;
    fullOpt.overlap = 0;
    fullOpt.useHannBlending = false;
    fullOpt.confidenceOutputPath.clear();
    const QString fullOut = tempDir.filePath("onnx_full_classes.tif");
    OnnxSegmentationReport fullRep;
    check(runOnnxSemanticSegmentation(rasterPath, fullOut, fullOpt, &fullRep, &error),
          "Full-frame ONNX segmentation failed: " + error.toStdString());

    const auto tiledLabels = readBandDoubles(tiledOut, 1);
    const auto fullLabels = readBandDoubles(fullOut, 1);
    const auto confVals = readBandDoubles(tiledOpt.confidenceOutputPath, 1);

    check(std::isnan(confVals[0]), "NoData pixel must be NaN in confidence raster");
    for (int i = 0; i < w * h; ++i) {
        const int clsA = static_cast<int>(std::lround(tiledLabels[i]));
        const int clsB = static_cast<int>(std::lround(fullLabels[i]));
        check(clsA == expectedClass[i], "Predicted ONNX class mismatch");
        check(clsA == clsB, "Zero-seam invariance violated between overlap-tile and full-frame");
        if (i > 0) {
            check(std::isfinite(confVals[i]) && confVals[i] >= 0.85 && confVals[i] <= 1.00001,
                  "Confidence pixel out of [0.85, 1.0] bounds");
        }
    }

    // Verify embedded GDAL color table on thematic output
    {
        UniqueDataset outDs(static_cast<GDALDataset*>(
            GDALOpenEx(tiledOut.toUtf8().constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
                       nullptr, nullptr, nullptr)));
        check(outDs != nullptr && outDs->GetRasterBand(1)->GetColorTable() != nullptr,
              "ONNX thematic GeoTIFF must embed a GDALColorTable");
    }

    return "ONNX Runtime (" + onnxRuntimeVersionString().toStdString() +
           ") inspect, 2D Hann overlap-tile zero-seam invariance & confidence [0,1] verified";
#endif
}

// ============================================================================
// 9. GDAL/OGR Thematic Polygonization (GeoJSON & Shapefile) & Vector Overlay
// ============================================================================
std::string testOgrPolygonizeAndOverlay() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    // 80x80 thematic raster at 10m GSD => 1 pixel = 100.0 m^2 planar area
    const int w = 80;
    const int h = 80;
    const std::array<double, 6> gt{500000.0, 10.0, 0.0, 4400000.0, 0.0, -10.0};
    const QString thematicPath = tempDir.filePath("thematic_classes.tif");

    std::vector<double> raster(w * h, 0.0);
    // Class 1 (Water): [8..27, 8..27] -> 20x20 = 400 px -> 40,000 m^2, perimeter = 800 m
    for (int y = 8; y < 28; ++y) {
        for (int x = 8; x < 28; ++x) {
            raster[y * w + x] = 1.0;
        }
    }
    // Class 2 (Vegetation): [36..65, 12..27] -> 30x16 = 480 px -> 48,000 m^2
    for (int y = 12; y < 28; ++y) {
        for (int x = 36; x < 66; ++x) {
            raster[y * w + x] = 2.0;
        }
    }
    // Class 3 (Urban): [20..43, 44..63] -> 24x20 = 480 px -> 48,000 m^2
    for (int y = 44; y < 64; ++y) {
        for (int x = 20; x < 44; ++x) {
            raster[y * w + x] = 3.0;
        }
    }
    // Inject isolated 2-pixel salt speckle (< minPatchPixels=6) surrounded by background 0
    raster[72 * w + 72] = 3.0;
    raster[72 * w + 73] = 3.0;

    {
        auto ds = createGeoTiff(thematicPath, w, h, 1, GDT_Byte, 32613, gt, true, 0.0);
        writeBandDoubles(ds.get(), 1, raster);
    }

    VectorizeOptions vecOpt;
    vecOpt.bandIndex = 1;
    vecOpt.eightConnected = true;
    vecOpt.minPatchPixels = 6;
    vecOpt.excludeZeroAndNoData = true;
    vecOpt.orderedClassNames = {QStringLiteral("Water"),
                                QStringLiteral("Vegetation"),
                                QStringLiteral("Urban")};

    QString error;
    const QString geojsonPath = tempDir.filePath("polygons.geojson");
    VectorizeReport gjRep;
    check(vectorizeThematicRaster(thematicPath, geojsonPath, vecOpt, &gjRep, &error),
          "GeoJSON vectorizeThematicRaster failed: " + error.toStdString());
    check(QFileInfo::exists(geojsonPath), "GeoJSON file not created");
    check(gjRep.totalPolygons == 3,
          "Expected 3 sieved polygons (got " + std::to_string(gjRep.totalPolygons) + ")");
    check(gjRep.classes.size() == 3, "Expected 3 class summaries in VectorizeReport");
    checkNear(gjRep.totalAreaM2, 136000.0, 1.0, "Total planar polygon area m^2 conservation");

    for (const auto& cls : gjRep.classes) {
        if (cls.classId == 1) {
            check(cls.className == QStringLiteral("Water"), "Class 1 name mismatch");
            checkNear(cls.areaM2, 40000.0, 0.5, "Class 1 planar area m^2");
            checkNear(cls.perimeterM, 800.0, 0.5, "Class 1 planar perimeter m");
        }
    }

    // Export to ESRI Shapefile and verify parity
    const QString shpPath = tempDir.filePath("polygons.shp");
    VectorizeReport shpRep;
    check(vectorizeThematicRaster(thematicPath, shpPath, vecOpt, &shpRep, &error),
          "Shapefile vectorizeThematicRaster failed: " + error.toStdString());
    check(QFileInfo::exists(shpPath) && QFileInfo::exists(tempDir.filePath("polygons.dbf")),
          "ESRI Shapefile components missing");
    check(shpRep.totalPolygons == 3, "Shapefile polygon count mismatch");
    checkNear(shpRep.totalAreaM2, 136000.0, 1.0, "Shapefile total area m^2 conservation");

    // Round-trip readVectorOverlay back into reference raster pixel coordinates
    std::vector<VectorOverlayFeature> features;
    check(readVectorOverlay(geojsonPath, thematicPath, &features, &error),
          "readVectorOverlay failed: " + error.toStdString());
    check(features.size() == 3, "Expected 3 overlay features");

    bool foundWaterRing = false;
    for (const auto& feat : features) {
        if (feat.classId == 1) {
            check(!feat.exteriorRing.isEmpty(), "Exterior ring should not be empty");
            double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
            for (const QPointF& pt : feat.exteriorRing) {
                minX = std::min(minX, pt.x());
                maxX = std::max(maxX, pt.x());
                minY = std::min(minY, pt.y());
                maxY = std::max(maxY, pt.y());
            }
            checkNear(minX, 8.0, 1e-4, "Overlay Class 1 pixel minX");
            checkNear(maxX, 28.0, 1e-4, "Overlay Class 1 pixel maxX");
            checkNear(minY, 8.0, 1e-4, "Overlay Class 1 pixel minY");
            checkNear(maxY, 28.0, 1e-4, "Overlay Class 1 pixel maxY");
            foundWaterRing = true;
        }
    }
    check(foundWaterRing, "Class 1 Water polygon missing in readVectorOverlay");

    return "OGR Sieve+Polygonize (GeoJSON & Shapefile), exact m^2 area & pixel overlay round-trip verified";
}

// ============================================================================
// 10. Declarative JSON Geospatial Pipeline & Batch Directory Engine
// ============================================================================
std::string testJsonPipelineAndBatchEngine() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "Failed to create temporary directory");

    const QStringList supportedOps = supportedPipelineOperations();
    check(supportedOps.contains("band_math") &&
              supportedOps.contains("otsu_threshold") &&
              supportedOps.contains("vectorize"),
          "supportedPipelineOperations() missing required core ops");

    // Verify invalid op rejection
    QString badName;
    int badCount = 0;
    QString error;
    const QString invalidJson = QStringLiteral(
        R"({"name":"Invalid","steps":[{"id":"s1","op":"non_existent_op","input":"${input}","output":"${output_dir}/x.tif"}]})");
    check(!validateJsonPipeline(invalidJson, &badName, &badCount, &error),
          "validateJsonPipeline must reject unknown operation");

    // Write declarative 3-step NDVI -> Otsu -> GeoJSON Vectorize pipeline file
    const QString pipelinePath = tempDir.filePath("ndvi_otsu_vec.json");
    const QByteArray pipelineJson = R"({
  "name": "Automated NDVI Canopy Extraction & Vectorization",
  "description": "Computes NDVI, extracts vegetation mask via Otsu, and polygonizes to GeoJSON.",
  "steps": [
    {
      "id": "ndvi",
      "op": "band_math",
      "input": "${input}",
      "output": "${output_dir}/${stem}_ndvi.tif",
      "params": {
        "operator": "normalized_diff",
        "left_band": 4,
        "right_band": 3
      }
    },
    {
      "id": "mask",
      "op": "otsu_threshold",
      "input": "${step.ndvi.output}",
      "output": "${output_dir}/${stem}_veg_mask.tif",
      "params": {
        "mode": "otsu",
        "band": 1,
        "bins": 256
      }
    },
    {
      "id": "vec",
      "op": "vectorize",
      "input": "${step.mask.output}",
      "output": "${output_dir}/${stem}_veg_polygons.geojson",
      "params": {
        "band": 1,
        "eight_connected": true,
        "min_patch_pixels": 6,
        "exclude_zero": true,
        "format": "GeoJSON",
        "class_names": { "255": "Vegetation" }
      }
    }
  ]
})";
    {
        QFile pf(pipelinePath);
        check(pf.open(QIODevice::WriteOnly) && pf.write(pipelineJson) == pipelineJson.size(),
              "Failed to write test pipeline JSON");
    }

    QString validName;
    int validSteps = 0;
    check(validateJsonPipeline(pipelinePath, &validName, &validSteps, &error),
          "validateJsonPipeline failed: " + error.toStdString());
    check(validSteps == 3, "Expected 3 validated pipeline steps");

    // Helper to synthesize a 64x64 4-band scene (10m GSD) with a crisp vegetation parcel of side `boxSide`
    const std::array<double, 6> gt{500000.0, 10.0, 0.0, 4400000.0, 0.0, -10.0};
    auto createVegScene = [&](const QString& path, int boxSide) {
        const int w = 64;
        const int h = 64;
        std::vector<double> b1(w * h, 120.0), b2(w * h, 130.0), b3(w * h, 180.0), b4(w * h, 90.0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const double jitter = static_cast<double>((x * 3 + y * 5) % 9);
                const int idx = y * w + x;
                if (x >= 16 && x < 16 + boxSide && y >= 16 && y < 16 + boxSide) {
                    b3[idx] = 65.0 + jitter;
                    b4[idx] = 410.0 + jitter;  // High positive NDVI (~ +0.72)
                } else {
                    b3[idx] = 185.0 + jitter;
                    b4[idx] = 95.0 + jitter;   // Negative NDVI (~ -0.32)
                }
            }
        }
        auto ds = createGeoTiff(path, w, h, 4, GDT_Float32, 32613, gt);
        writeBandDoubles(ds.get(), 1, b1);
        writeBandDoubles(ds.get(), 2, b2);
        writeBandDoubles(ds.get(), 3, b3);
        writeBandDoubles(ds.get(), 4, b4);
    };

    // 10.1 Single-file multi-step pipeline execution
    const QString singleIn = tempDir.filePath("tile_single.tif");
    const QString singleOutDir = tempDir.filePath("single_out");
    createVegScene(singleIn, 24);  // 24x24 = 576 px => 57,600 m^2

    PipelineRunContext ctx;
    ctx.inputPath = singleIn;
    ctx.outputDirectory = singleOutDir;
    ctx.workingDirectory = QDir::currentPath();
    ctx.overwriteExisting = true;

    PipelineRunReport singleRep;
    check(runJsonPipeline(pipelinePath, ctx, &singleRep, &error),
          "runJsonPipeline failed: " + error.toStdString());
    check(singleRep.steps.size() == 3, "Expected 3 executed step results");
    for (const auto& st : singleRep.steps) {
        check(QFileInfo::exists(st.outputPath),
              "Step output missing: " + st.outputPath.toStdString());
    }

    std::vector<VectorOverlayFeature> singlePolys;
    check(readVectorOverlay(singleRep.finalOutputPath, singleIn, &singlePolys, &error),
          "readVectorOverlay on pipeline GeoJSON failed: " + error.toStdString());
    check(singlePolys.size() == 1, "Expected 1 extracted vegetation canopy polygon");
    checkNear(singlePolys[0].areaM2, 57600.0, 1.0, "Pipeline polygon area m^2");

    // 10.2 Batch directory pipeline execution across 3 scenes
    const QString batchInDir = tempDir.filePath("batch_in");
    const QString batchOutDir = tempDir.filePath("batch_out");
    check(QDir().mkpath(batchInDir), "Failed to create batch_in directory");
    createVegScene(QDir(batchInDir).filePath("scene_01.tif"), 16);
    createVegScene(QDir(batchInDir).filePath("scene_02.tif"), 20);
    createVegScene(QDir(batchInDir).filePath("scene_03.tif"), 28);

    BatchPipelineReport batchRep;
    check(runBatchJsonPipeline(pipelinePath, batchInDir, batchOutDir, &batchRep, &error),
          "runBatchJsonPipeline failed: " + error.toStdString());
    check(batchRep.totalFiles == 3 && batchRep.succeededFiles == 3 && batchRep.failedFiles == 0,
          "Batch pipeline file counts mismatch");
    check(QFileInfo::exists(QDir(batchOutDir).filePath("scene_01_veg_polygons.geojson")) &&
              QFileInfo::exists(QDir(batchOutDir).filePath("scene_02_veg_polygons.geojson")) &&
              QFileInfo::exists(QDir(batchOutDir).filePath("scene_03_veg_polygons.geojson")),
          "Batch GeoJSON outputs missing");

    return "Declarative 3-step JSON DAG (NDVI->Otsu->GeoJSON) & 3-scene batch folder engine verified";
}

}  // namespace

int main(int argc, char** argv) {
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
    QApplication app(argc, argv);

    CPLSetConfigOption("GDAL_PAM_ENABLED", "NO");
    GDALAllRegister();

    struct SuiteEntry {
        const char* name;
        std::function<std::string()> fn;
    };

    const std::vector<SuiteEntry> suites{
        {"testDocumentAndStatistics", testDocumentAndStatistics},
        {"testBandArithmeticAndIndices", testBandArithmeticAndIndices},
        {"testEnhancementAndRadiometry", testEnhancementAndRadiometry},
        {"testGeometryRegistration", testGeometryRegistration},
        {"testImageFusion", testImageFusion},
        {"testSegmentationFeatureTextureChange", testSegmentationFeatureTextureChange},
        {"testClassificationAndMetrics", testClassificationAndMetrics},
        {"testOnnxOverlapTileInference", testOnnxOverlapTileInference},
        {"testOgrPolygonizeAndOverlay", testOgrPolygonizeAndOverlay},
        {"testJsonPipelineAndBatchEngine", testJsonPipelineAndBatchEngine},
    };

    std::cout << "====================================================================\n";
    std::cout << " OpenRS Studio C++17 Automated Regression Test Suite (" << suites.size() << " suites)\n";
    std::cout << "====================================================================\n";

    int passed = 0;
    int failed = 0;
    const auto totalStart = std::chrono::steady_clock::now();

    for (const auto& suite : suites) {
        const auto start = std::chrono::steady_clock::now();
        try {
            const std::string detail = suite.fn();
            const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();
            std::cout << "[PASS] " << suite.name << " (" << elapsedMs << " ms) - " << detail << "\n";
            ++passed;
        } catch (const std::exception& ex) {
            const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();
            std::cerr << "[FAIL] " << suite.name << " (" << elapsedMs << " ms) - " << ex.what() << "\n";
            ++failed;
        } catch (...) {
            std::cerr << "[FAIL] " << suite.name << " - Unknown exception\n";
            ++failed;
        }
    }

    const auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - totalStart)
                             .count();
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << " Summary: " << passed << "/" << suites.size() << " passed, "
              << failed << " failed (" << totalMs << " ms total)\n";
    std::cout << "====================================================================\n";

    return failed == 0 ? 0 : 1;
}
