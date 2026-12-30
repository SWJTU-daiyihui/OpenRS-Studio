// ============================================================================
// RasterVectorize.cpp — GDAL/OGR Thematic Raster Polygonizer & Vector Overlay
// ============================================================================

#include "RasterVectorize.h"

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QUuid>

#include <cpl_conv.h>
#include <cpl_error.h>
#include <cpl_string.h>
#include <gdal.h>
#include <gdal_alg.h>
#include <gdal_priv.h>
#include <ogr_api.h>
#include <ogr_feature.h>
#include <ogr_geometry.h>
#include <ogr_spatialref.h>
#include <ogrsf_frmts.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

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

struct SrsDeleter {
    void operator()(OGRSpatialReference* srs) const {
        if (srs != nullptr) {
            OGRSpatialReference::DestroySpatialReference(srs);
        }
    }
};
using SrsPtr = std::unique_ptr<OGRSpatialReference, SrsDeleter>;

struct CoordTransformDeleter {
    void operator()(OGRCoordinateTransformation* ct) const {
        if (ct != nullptr) {
            OGRCoordinateTransformation::DestroyCT(ct);
        }
    }
};
using CoordTransformPtr = std::unique_ptr<OGRCoordinateTransformation, CoordTransformDeleter>;

struct FeatureDeleter {
    void operator()(OGRFeature* feat) const {
        if (feat != nullptr) {
            OGRFeature::DestroyFeature(feat);
        }
    }
};
using FeaturePtr = std::unique_ptr<OGRFeature, FeatureDeleter>;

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

struct RgbTriplet {
    int r;
    int g;
    int b;
};

constexpr std::array<RgbTriplet, 16> kThematicPalette = {{
    {37, 99, 235},    // 1: Water (Azure Blue)
    {22, 163, 74},    // 2: Vegetation (Emerald Green)
    {220, 38, 38},    // 3: Urban / Built-up (Crimson)
    {217, 119, 6},    // 4: Bare Soil (Ochre Amber)
    {147, 51, 234},   // 5: Violet
    {8, 145, 178},    // 6: Cyan
    {234, 179, 8},    // 7: Gold
    {236, 72, 153},   // 8: Pink
    {20, 184, 166},   // 9: Teal
    {249, 115, 22},   // 10: Orange
    {99, 102, 241},   // 11: Indigo
    {132, 204, 22},   // 12: Lime
    {168, 85, 247},   // 13: Purple
    {14, 165, 233},   // 14: Sky Blue
    {244, 63, 94},    // 15: Rose
    {120, 113, 108}   // 16: Stone Gray
}};

QMap<int, QString> parseRasterClassNamesMetadata(GDALDataset* dataset, GDALRasterBand* band) {
    QMap<int, QString> map;
    if (dataset != nullptr) {
        const char* meta = dataset->GetMetadataItem("CLASS_NAMES");
        if (meta != nullptr && *meta != '\0') {
            const QString raw = QString::fromUtf8(meta).trimmed();
            if (raw.contains(QLatin1Char('|')) || raw.contains(QLatin1Char(':'))) {
                const QStringList pairs = raw.split(QLatin1Char('|'), Qt::SkipEmptyParts);
                for (const QString& pair : pairs) {
                    const int colon = pair.indexOf(QLatin1Char(':'));
                    if (colon > 0) {
                        bool ok = false;
                        const int id = pair.left(colon).trimmed().toInt(&ok);
                        const QString label = pair.mid(colon + 1).trimmed();
                        if (ok && !label.isEmpty()) {
                            map.insert(id, label);
                        }
                    }
                }
            } else {
                const QStringList items = raw.split(QLatin1Char(','), Qt::SkipEmptyParts);
                for (int i = 0; i < items.size(); ++i) {
                    const QString label = items[i].trimmed();
                    if (!label.isEmpty()) {
                        map.insert(i + 1, label);
                    }
                }
            }
        }
    }
    if (map.isEmpty() && band != nullptr) {
        char** cats = band->GetCategoryNames();
        if (cats != nullptr) {
            for (int i = 0; cats[i] != nullptr; ++i) {
                const QString label = QString::fromUtf8(cats[i]).trimmed();
                if (i > 0 && !label.isEmpty()) {
                    map.insert(i, label);
                }
            }
        }
    }
    return map;
}

QString resolveClassName(int classId,
                         const VectorizeOptions& options,
                         const QMap<int, QString>& metadataNames) {
    auto it = options.classNames.find(classId);
    if (it != options.classNames.end() && !it.value().trimmed().isEmpty()) {
        return it.value().trimmed();
    }
    if (classId >= 1 && classId <= options.orderedClassNames.size()) {
        const QString label = options.orderedClassNames[classId - 1].trimmed();
        if (!label.isEmpty()) {
            return label;
        }
    }
    if (classId == 255 && options.orderedClassNames.size() == 1) {
        const QString label = options.orderedClassNames[0].trimmed();
        if (!label.isEmpty()) {
            return label;
        }
    }
    auto metaIt = metadataNames.find(classId);
    if (metaIt != metadataNames.end() && !metaIt.value().trimmed().isEmpty()) {
        return metaIt.value().trimmed();
    }
    return thematicDefaultClassName(classId);
}

void resolveClassColor(int classId, GDALColorTable* colorTable, int* r, int* g, int* b) {
    if (colorTable != nullptr && classId >= 0 && classId < colorTable->GetColorEntryCount()) {
        const GDALColorEntry* entry = colorTable->GetColorEntry(classId);
        if (entry != nullptr && (entry->c1 != 0 || entry->c2 != 0 || entry->c3 != 0)) {
            *r = entry->c1;
            *g = entry->c2;
            *b = entry->c3;
            return;
        }
    }
    thematicClassDefaultColor(classId, r, g, b);
}

// Computes ring area (m^2) and perimeter (m) handling both projected and geographic CRS.
void accumulateRingMetrics(const OGRLinearRing* ring,
                           bool isGeographic,
                           double linearUnitMeters,
                           double refLatRad,
                           double* outAbsAreaM2,
                           double* outPerimeterM) {
    *outAbsAreaM2 = 0.0;
    *outPerimeterM = 0.0;
    if (ring == nullptr) {
        return;
    }
    const int n = ring->getNumPoints();
    if (n < 3) {
        return;
    }

    double scaleX = linearUnitMeters;
    double scaleY = linearUnitMeters;
    if (isGeographic) {
        // WGS84 ellipsoidal meters per degree at reference latitude refLatRad.
        scaleY = 111132.92 - 559.82 * std::cos(2.0 * refLatRad) + 1.175 * std::cos(4.0 * refLatRad);
        scaleX = std::max(1.0, 111412.84 * std::cos(refLatRad) - 93.5 * std::cos(3.0 * refLatRad));
    }

    const double x0 = ring->getX(0);
    const double y0 = ring->getY(0);
    double twiceArea = 0.0;
    double perim = 0.0;

    for (int i = 0; i < n - 1; ++i) {
        const double ax = (ring->getX(i) - x0) * scaleX;
        const double ay = (ring->getY(i) - y0) * scaleY;
        const double bx = (ring->getX(i + 1) - x0) * scaleX;
        const double by = (ring->getY(i + 1) - y0) * scaleY;
        twiceArea += (ax * by - bx * ay);
        const double dx = bx - ax;
        const double dy = by - ay;
        perim += std::hypot(dx, dy);
    }

    *outAbsAreaM2 = 0.5 * std::abs(twiceArea);
    *outPerimeterM = perim;
}

void computePolygonMetricsM2(const OGRPolygon* poly,
                             bool isGeographic,
                             double linearUnitMeters,
                             double* areaM2,
                             double* perimM) {
    *areaM2 = 0.0;
    *perimM = 0.0;
    if (poly == nullptr || poly->IsEmpty()) {
        return;
    }

    double refLatRad = 0.0;
    if (isGeographic) {
        OGREnvelope env;
        poly->getEnvelope(&env);
        const double midLatDeg = std::clamp(0.5 * (env.MinY + env.MaxY), -89.9, 89.9);
        refLatRad = midLatDeg * (kPi / 180.0);
    }

    double extArea = 0.0;
    double extPerim = 0.0;
    accumulateRingMetrics(poly->getExteriorRing(),
                          isGeographic,
                          linearUnitMeters,
                          refLatRad,
                          &extArea,
                          &extPerim);
    double netArea = extArea;
    double totalPerim = extPerim;

    const int numHoles = poly->getNumInteriorRings();
    for (int h = 0; h < numHoles; ++h) {
        double holeArea = 0.0;
        double holePerim = 0.0;
        accumulateRingMetrics(poly->getInteriorRing(h),
                              isGeographic,
                              linearUnitMeters,
                              refLatRad,
                              &holeArea,
                              &holePerim);
        netArea -= holeArea;
        totalPerim += holePerim;
    }

    *areaM2 = std::max(0.0, netArea);
    *perimM = std::max(0.0, totalPerim);
}

void computeGeometryMetricsM2(const OGRGeometry* geom,
                              bool isGeographic,
                              double linearUnitMeters,
                              double* areaM2,
                              double* perimM) {
    *areaM2 = 0.0;
    *perimM = 0.0;
    if (geom == nullptr || geom->IsEmpty()) {
        return;
    }
    const OGRwkbGeometryType flatType = wkbFlatten(geom->getGeometryType());
    if (flatType == wkbPolygon) {
        computePolygonMetricsM2(geom->toPolygon(), isGeographic, linearUnitMeters, areaM2, perimM);
    } else if (flatType == wkbMultiPolygon) {
        const OGRMultiPolygon* mp = geom->toMultiPolygon();
        for (int i = 0; i < mp->getNumGeometries(); ++i) {
            double a = 0.0;
            double p = 0.0;
            computeGeometryMetricsM2(mp->getGeometryRef(i), isGeographic, linearUnitMeters, &a, &p);
            *areaM2 += a;
            *perimM += p;
        }
    }
}

void removeExistingShapefileOrGeoJson(const QString& targetPath) {
    const QFileInfo info(targetPath);
    if (!info.exists()) {
        return;
    }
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
        QFile::remove(targetPath);
    }
}

QVector<QPointF> ringToPixelCoords(const OGRLinearRing* ring,
                                   OGRCoordinateTransformation* ct,
                                   const double gt[6],
                                   double invDet) {
    QVector<QPointF> pts;
    if (ring == nullptr) {
        return pts;
    }
    const int n = ring->getNumPoints();
    pts.reserve(n);
    for (int i = 0; i < n; ++i) {
        double gx = ring->getX(i);
        double gy = ring->getY(i);
        if (ct != nullptr) {
            if (!ct->Transform(1, &gx, &gy)) {
                continue;
            }
        }
        const double dx = gx - gt[0];
        const double dy = gy - gt[3];
        const double px = (gt[5] * dx - gt[2] * dy) * invDet;
        const double py = (-gt[4] * dx + gt[1] * dy) * invDet;
        pts.push_back(QPointF(px, py));
    }
    return pts;
}

void extractOverlayPolygons(const OGRGeometry* geom,
                            int classId,
                            const QString& className,
                            double areaM2,
                            double perimeterM,
                            int r,
                            int g,
                            int b,
                            OGRCoordinateTransformation* ct,
                            const double gt[6],
                            double invDet,
                            std::vector<VectorOverlayFeature>* out) {
    if (geom == nullptr || geom->IsEmpty()) {
        return;
    }
    const OGRwkbGeometryType flatType = wkbFlatten(geom->getGeometryType());
    if (flatType == wkbPolygon) {
        const OGRPolygon* poly = geom->toPolygon();
        VectorOverlayFeature feat;
        feat.classId = classId;
        feat.className = className;
        feat.areaM2 = areaM2;
        feat.perimeterM = perimeterM;
        feat.colorR = r;
        feat.colorG = g;
        feat.colorB = b;
        feat.exteriorRing = ringToPixelCoords(poly->getExteriorRing(), ct, gt, invDet);
        if (feat.exteriorRing.size() < 3) {
            return;
        }
        const int numHoles = poly->getNumInteriorRings();
        feat.holeRings.reserve(static_cast<std::size_t>(numHoles));
        for (int h = 0; h < numHoles; ++h) {
            QVector<QPointF> hole = ringToPixelCoords(poly->getInteriorRing(h), ct, gt, invDet);
            if (hole.size() >= 3) {
                feat.holeRings.push_back(std::move(hole));
            }
        }
        out->push_back(std::move(feat));
    } else if (flatType == wkbMultiPolygon) {
        const OGRMultiPolygon* mp = geom->toMultiPolygon();
        const int count = mp->getNumGeometries();
        for (int i = 0; i < count; ++i) {
            extractOverlayPolygons(mp->getGeometryRef(i),
                                   classId,
                                   className,
                                   areaM2 / std::max(1, count),
                                   perimeterM / std::max(1, count),
                                   r,
                                   g,
                                   b,
                                   ct,
                                   gt,
                                   invDet,
                                   out);
        }
    }
}

} // namespace

void thematicClassDefaultColor(int classId, int* r, int* g, int* b) {
    int outR = 56;
    int outG = 189;
    int outB = 248;
    if (classId == 255) {
        outR = 22;
        outG = 163;
        outB = 74;
    } else if (classId >= 1) {
        const auto& c = kThematicPalette[static_cast<std::size_t>((classId - 1) %
                                                                  static_cast<int>(kThematicPalette.size()))];
        outR = c.r;
        outG = c.g;
        outB = c.b;
    }
    if (r != nullptr) *r = outR;
    if (g != nullptr) *g = outG;
    if (b != nullptr) *b = outB;
}

QString thematicDefaultClassName(int classId) {
    if (classId == 255) {
        return QStringLiteral("Foreground");
    }
    return QStringLiteral("Class %1").arg(classId);
}

QString VectorizeReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool vectorizeThematicRaster(const QString& inputThematicRaster,
                             const QString& outputVectorPath,
                             const VectorizeOptions& options,
                             VectorizeReport* report,
                             QString* error,
                             std::function<bool(double)> progress) {
    const auto t0 = std::chrono::steady_clock::now();
    if (error != nullptr) {
        error->clear();
    }
    if (report != nullptr) {
        *report = VectorizeReport{};
    }

    ensureGdalRegistered();
    CPLErrorReset();

    if (inputThematicRaster.trimmed().isEmpty() || outputVectorPath.trimmed().isEmpty()) {
        return fail(error, QStringLiteral("Input thematic raster and output vector path are required."));
    }
    const QFileInfo inInfo(inputThematicRaster);
    const QFileInfo outInfo(outputVectorPath);
    if (!inInfo.exists() || !inInfo.isFile()) {
        return fail(error, QStringLiteral("Input thematic raster does not exist: %1").arg(inputThematicRaster));
    }
    if (inInfo.absoluteFilePath().compare(outInfo.absoluteFilePath(), Qt::CaseInsensitive) == 0) {
        return fail(error, QStringLiteral("Output vector path cannot overwrite the input raster."));
    }
    if (!outInfo.dir().exists() && !QDir().mkpath(outInfo.dir().absolutePath())) {
        return fail(error, QStringLiteral("Cannot create output directory: %1").arg(outInfo.dir().absolutePath()));
    }
    if (options.bandIndex < 1) {
        return fail(error, QStringLiteral("Band index must be >= 1."));
    }
    if (options.minPatchPixels < 0) {
        return fail(error, QStringLiteral("Minimum patch size must be non-negative."));
    }
    if (progress && !progress(0.02)) {
        return fail(error, QStringLiteral("Vectorization cancelled."));
    }

    // Determine target OGR driver
    QString driverName;
    if (options.format == VectorExportFormat::GeoJson) {
        driverName = QStringLiteral("GeoJSON");
    } else if (options.format == VectorExportFormat::EsriShapefile) {
        driverName = QStringLiteral("ESRI Shapefile");
    } else {
        const QString ext = outInfo.suffix().toLower();
        if (ext == QStringLiteral("shp")) {
            driverName = QStringLiteral("ESRI Shapefile");
        } else {
            driverName = QStringLiteral("GeoJSON");
        }
    }

    GDALDriver* dstDriver = GetGDALDriverManager()->GetDriverByName(driverName.toUtf8().constData());
    if (dstDriver == nullptr) {
        return fail(error, QStringLiteral("GDAL/OGR driver '%1' is unavailable.").arg(driverName));
    }

    DatasetPtr srcDs(static_cast<GDALDataset*>(
        GDALOpenEx(inputThematicRaster.toUtf8().constData(),
                   GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr,
                   nullptr,
                   nullptr)));
    if (!srcDs) {
        return fail(error, gdalErrorOr(QStringLiteral("Failed to open input thematic raster")));
    }

    const int width = srcDs->GetRasterXSize();
    const int height = srcDs->GetRasterYSize();
    const int bandCount = srcDs->GetRasterCount();
    if (width <= 0 || height <= 0 || options.bandIndex > bandCount) {
        return fail(error, QStringLiteral("Invalid raster dimensions or band index %1 (1..%2).")
                               .arg(options.bandIndex)
                               .arg(bandCount));
    }

    GDALRasterBand* srcBand = srcDs->GetRasterBand(options.bandIndex);
    if (srcBand == nullptr) {
        return fail(error, QStringLiteral("Unable to access thematic band %1.").arg(options.bandIndex));
    }

    const QMap<int, QString> metadataNames = parseRasterClassNamesMetadata(srcDs.get(), srcBand);
    GDALColorTable* srcColorTable = srcBand->GetColorTable();

    const std::size_t pixelCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (pixelCount > 100ULL * 1000ULL * 1000ULL) {
        return fail(error, QStringLiteral("Thematic raster exceeds 100M pixel vectorization limit."));
    }

    std::vector<double> rawPixels(pixelCount, 0.0);
    if (srcBand->RasterIO(GF_Read,
                          0,
                          0,
                          width,
                          height,
                          rawPixels.data(),
                          width,
                          height,
                          GDT_Float64,
                          0,
                          0) != CE_None) {
        return fail(error, gdalErrorOr(QStringLiteral("Failed reading thematic raster band")));
    }

    std::vector<GByte> validFiniteMask(pixelCount, 255);
    const int maskFlags = srcBand->GetMaskFlags();
    if (!(maskFlags & GMF_ALL_VALID)) {
        GDALRasterBand* maskBand = srcBand->GetMaskBand();
        if (maskBand != nullptr) {
            if (maskBand->RasterIO(GF_Read,
                                   0,
                                   0,
                                   width,
                                   height,
                                   validFiniteMask.data(),
                                   width,
                                   height,
                                   GDT_Byte,
                                   0,
                                   0) != CE_None) {
                return fail(error, gdalErrorOr(QStringLiteral("Failed reading thematic mask band")));
            }
        }
    }

    int hasNoData = 0;
    const double noDataValue = srcBand->GetNoDataValue(&hasNoData);

    std::vector<std::int32_t> workClasses(pixelCount, 0);
    for (std::size_t i = 0; i < pixelCount; ++i) {
        const double v = rawPixels[i];
        if (!std::isfinite(v)) {
            validFiniteMask[i] = 0;
            workClasses[i] = 0;
            continue;
        }
        const bool isNoData = (hasNoData != 0) && (std::abs(v - noDataValue) <= 1.0e-9);
        if (isNoData && !(options.excludeZeroAndNoData && std::abs(noDataValue) <= 1.0e-9)) {
            validFiniteMask[i] = 0;
            workClasses[i] = 0;
            continue;
        }
        if (validFiniteMask[i] == 0) {
            // Note: When GDAL exposes NoData=0 via GMF_NODATA mask, keep finite 0 pixels
            // unmasked during sieve filtering so isolated small foreground islands surrounded
            // by class 0 merge cleanly into 0, then mask 0 out before GDALPolygonize.
            if (options.excludeZeroAndNoData && (maskFlags & GMF_NODATA) && std::abs(v) <= 1.0e-9) {
                validFiniteMask[i] = 255;
                workClasses[i] = 0;
                continue;
            }
            workClasses[i] = 0;
            continue;
        }
        workClasses[i] = static_cast<std::int32_t>(std::llround(v));
    }
    std::vector<double>().swap(rawPixels);

    if (progress && !progress(0.20)) {
        return fail(error, QStringLiteral("Vectorization cancelled."));
    }

    GDALDriver* memRasterDriver = GetGDALDriverManager()->GetDriverByName("MEM");
    if (memRasterDriver == nullptr) {
        return fail(error, QStringLiteral("GDAL MEM raster driver is unavailable."));
    }

    // Create 2-band working MEM dataset: Band 1 (Int32 classes), Band 2 (Byte validity mask)
    DatasetPtr memRaster(memRasterDriver->Create("", width, height, 1, GDT_Int32, nullptr));
    DatasetPtr memMaskDs(memRasterDriver->Create("", width, height, 1, GDT_Byte, nullptr));
    if (!memRaster || !memMaskDs) {
        return fail(error, QStringLiteral("Failed creating in-memory polygonization buffers."));
    }

    double gt[6] = {0.0, 1.0, 0.0, 0.0, 0.0, -1.0};
    if (srcDs->GetGeoTransform(gt) == CE_None) {
        memRaster->SetGeoTransform(gt);
    } else {
        memRaster->SetGeoTransform(gt);
    }

    SrsPtr workSrs;
    bool isGeographic = false;
    double linearUnitMeters = 1.0;
    if (const OGRSpatialReference* srcSrs = srcDs->GetSpatialRef()) {
        workSrs.reset(srcSrs->Clone());
        workSrs->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
        memRaster->SetSpatialRef(workSrs.get());
        isGeographic = (workSrs->IsGeographic() != 0);
        if (!isGeographic) {
            const double unit = workSrs->GetLinearUnits();
            if (std::isfinite(unit) && unit > 0.0) {
                linearUnitMeters = unit;
            }
        }
    }

    GDALRasterBand* classBand = memRaster->GetRasterBand(1);
    GDALRasterBand* maskWorkBand = memMaskDs->GetRasterBand(1);
    if (classBand->RasterIO(GF_Write,
                            0,
                            0,
                            width,
                            height,
                            workClasses.data(),
                            width,
                            height,
                            GDT_Int32,
                            0,
                            0) != CE_None ||
        maskWorkBand->RasterIO(GF_Write,
                               0,
                               0,
                               width,
                               height,
                               validFiniteMask.data(),
                               width,
                               height,
                               GDT_Byte,
                               0,
                               0) != CE_None) {
        return fail(error, QStringLiteral("Failed initializing in-memory thematic bands."));
    }

    // Optional speckle removal via GDALSieveFilter
    const int connectedness = options.eightConnected ? 8 : 4;
    if (options.minPatchPixels > 1) {
        if (GDALSieveFilter(GDALRasterBand::ToHandle(classBand),
                            GDALRasterBand::ToHandle(maskWorkBand),
                            GDALRasterBand::ToHandle(classBand),
                            options.minPatchPixels,
                            connectedness,
                            nullptr,
                            nullptr,
                            nullptr) != CE_None) {
            return fail(error, gdalErrorOr(QStringLiteral("GDALSieveFilter failed")));
        }
        if (classBand->RasterIO(GF_Read,
                                0,
                                0,
                                width,
                                height,
                                workClasses.data(),
                                width,
                                height,
                                GDT_Int32,
                                0,
                                0) != CE_None) {
            return fail(error, QStringLiteral("Failed reading sieved thematic buffer."));
        }
    }

    if (options.excludeZeroAndNoData) {
        for (std::size_t i = 0; i < pixelCount; ++i) {
            if (workClasses[i] == 0) {
                validFiniteMask[i] = 0;
            }
        }
        if (maskWorkBand->RasterIO(GF_Write,
                                   0,
                                   0,
                                   width,
                                   height,
                                   validFiniteMask.data(),
                                   width,
                                   height,
                                   GDT_Byte,
                                   0,
                                   0) != CE_None) {
            return fail(error, QStringLiteral("Failed updating polygonize mask buffer."));
        }
    }

    if (progress && !progress(0.45)) {
        return fail(error, QStringLiteral("Vectorization cancelled."));
    }

    // Stage 1: Polygonize into an intermediate vector layer so we can sequentially write
    // enriched features (class_id, class_name, area_m2, perim_m) into append-only drivers like GeoJSON.
    std::unique_ptr<QTemporaryDir> stagingDirPtr = std::make_unique<QTemporaryDir>(
        outInfo.dir().filePath(QStringLiteral(".openrs_vec_XXXXXX")));
    if (!stagingDirPtr->isValid()) {
        stagingDirPtr = std::make_unique<QTemporaryDir>();
    }
    QTemporaryDir& stagingDir = *stagingDirPtr;
    if (!stagingDir.isValid()) {
        return fail(error, QStringLiteral("Failed creating temporary vector staging directory."));
    }

    GDALDriver* memVecDriver = GetGDALDriverManager()->GetDriverByName("MEM");
    if (memVecDriver != nullptr && memVecDriver->GetMetadataItem(GDAL_DCAP_VECTOR) == nullptr) {
        memVecDriver = nullptr;
    }
    if (memVecDriver == nullptr) {
        memVecDriver = GetGDALDriverManager()->GetDriverByName("Memory");
    }

    DatasetPtr rawVecDs;
    if (memVecDriver != nullptr) {
        rawVecDs.reset(memVecDriver->Create("raw_poly", 0, 0, 0, GDT_Unknown, nullptr));
    } else {
        const QString rawPath = QDir(stagingDir.path()).filePath(QStringLiteral("raw_poly.shp"));
        GDALDriver* shpDrv = GetGDALDriverManager()->GetDriverByName("ESRI Shapefile");
        if (shpDrv != nullptr) {
            rawVecDs.reset(shpDrv->Create(rawPath.toUtf8().constData(), 0, 0, 0, GDT_Unknown, nullptr));
        }
    }
    if (!rawVecDs) {
        return fail(error, QStringLiteral("Failed creating intermediate vector layer."));
    }

    OGRLayer* rawLayer = rawVecDs->CreateLayer("raw_polygons", workSrs.get(), wkbPolygon, nullptr);
    if (rawLayer == nullptr) {
        return fail(error, QStringLiteral("Failed creating intermediate polygon layer."));
    }
    OGRFieldDefn rawClassField("class_id", OFTInteger);
    if (rawLayer->CreateField(&rawClassField) != OGRERR_NONE) {
        return fail(error, QStringLiteral("Failed creating intermediate class_id field."));
    }

    char** polyOpts = nullptr;
    if (options.eightConnected) {
        polyOpts = CSLSetNameValue(polyOpts, "8CONNECTED", "8");
    }
    const CPLErr polyErr = GDALPolygonize(GDALRasterBand::ToHandle(classBand),
                                          GDALRasterBand::ToHandle(maskWorkBand),
                                          OGRLayer::ToHandle(rawLayer),
                                          0,
                                          polyOpts,
                                          nullptr,
                                          nullptr);
    CSLDestroy(polyOpts);
    if (polyErr != CE_None) {
        return fail(error, gdalErrorOr(QStringLiteral("GDALPolygonize execution failed")));
    }

    if (progress && !progress(0.75)) {
        return fail(error, QStringLiteral("Vectorization cancelled."));
    }

    // Stage 2: Write enriched polygons into staged destination file, then commit to outputVectorPath.
    const bool isShapefile = (driverName == QStringLiteral("ESRI Shapefile"));
    const QString stagedOutPath = QDir(stagingDir.path()).filePath(
        isShapefile ? QStringLiteral("result.shp") : QStringLiteral("result.geojson"));

    char** layerOpts = nullptr;
    if (isShapefile) {
        layerOpts = CSLSetNameValue(layerOpts, "ENCODING", "UTF-8");
    } else {
        layerOpts = CSLSetNameValue(layerOpts, "RFC7946", "NO");
        layerOpts = CSLSetNameValue(layerOpts, "WRITE_BBOX", "YES");
    }

    DatasetPtr dstVecDs(dstDriver->Create(stagedOutPath.toUtf8().constData(),
                                          0,
                                          0,
                                          0,
                                          GDT_Unknown,
                                          nullptr));
    if (!dstVecDs) {
        CSLDestroy(layerOpts);
        return fail(error, gdalErrorOr(QStringLiteral("Failed creating destination OGR dataset")));
    }

    OGRLayer* dstLayer = dstVecDs->CreateLayer("thematic_polygons", workSrs.get(), wkbPolygon, layerOpts);
    CSLDestroy(layerOpts);
    if (dstLayer == nullptr) {
        return fail(error, gdalErrorOr(QStringLiteral("Failed creating destination polygon layer")));
    }

    OGRFieldDefn fClassId("class_id", OFTInteger);
    OGRFieldDefn fClassName("class_name", OFTString);
    fClassName.SetWidth(64);
    OGRFieldDefn fArea("area_m2", OFTReal);
    OGRFieldDefn fPerim("perim_m", OFTReal);
    if (dstLayer->CreateField(&fClassId) != OGRERR_NONE ||
        dstLayer->CreateField(&fClassName) != OGRERR_NONE ||
        dstLayer->CreateField(&fArea) != OGRERR_NONE ||
        dstLayer->CreateField(&fPerim) != OGRERR_NONE) {
        return fail(error, QStringLiteral("Failed creating attribute schema on vector layer."));
    }

    std::map<int, VectorClassSummary> summaryByClass;
    qint64 totalPolygons = 0;
    double totalAreaM2 = 0.0;
    double totalPerimM = 0.0;

    rawLayer->ResetReading();
    while (OGRFeature* rawFeatPtr = rawLayer->GetNextFeature()) {
        FeaturePtr rawFeat(rawFeatPtr);
        const OGRGeometry* geom = rawFeat->GetGeometryRef();
        if (geom == nullptr || geom->IsEmpty()) {
            continue;
        }
        const int classId = rawFeat->GetFieldAsInteger(0);
        if (options.excludeZeroAndNoData && classId == 0) {
            continue;
        }

        double areaM2 = 0.0;
        double perimM = 0.0;
        computeGeometryMetricsM2(geom, isGeographic, linearUnitMeters, &areaM2, &perimM);

        auto& cls = summaryByClass[classId];
        if (cls.polygonCount == 0) {
            cls.classId = classId;
            cls.className = resolveClassName(classId, options, metadataNames);
            resolveClassColor(classId, srcColorTable, &cls.colorR, &cls.colorG, &cls.colorB);
        }
        ++cls.polygonCount;
        cls.areaM2 += areaM2;
        cls.perimeterM += perimM;

        ++totalPolygons;
        totalAreaM2 += areaM2;
        totalPerimM += perimM;

        FeaturePtr dstFeat(OGRFeature::CreateFeature(dstLayer->GetLayerDefn()));
        dstFeat->SetGeometry(geom);
        dstFeat->SetField("class_id", classId);
        dstFeat->SetField("class_name", cls.className.toUtf8().constData());
        dstFeat->SetField("area_m2", areaM2);
        dstFeat->SetField("perim_m", perimM);
        if (dstLayer->CreateFeature(dstFeat.get()) != OGRERR_NONE) {
            return fail(error, gdalErrorOr(QStringLiteral("Failed writing vector polygon feature")));
        }
    }

    dstVecDs->FlushCache();
    dstVecDs.reset();
    rawVecDs.reset();

    // Commit staged files to final destination
    removeExistingShapefileOrGeoJson(outInfo.absoluteFilePath());
    if (isShapefile) {
        const QString srcBase = QDir(stagingDir.path()).filePath(QStringLiteral("result"));
        const QString dstBase = outInfo.dir().filePath(outInfo.completeBaseName());
        const QStringList exts = {
            QStringLiteral(".shp"), QStringLiteral(".shx"), QStringLiteral(".dbf"),
            QStringLiteral(".prj"), QStringLiteral(".cpg")
        };
        for (const QString& ext : exts) {
            const QString s = srcBase + ext;
            const QString d = dstBase + ext;
            if (QFileInfo::exists(s)) {
                if (!QFile::rename(s, d)) {
                    if (!QFile::copy(s, d)) {
                        return fail(error, QStringLiteral("Failed writing Shapefile component: %1").arg(d));
                    }
                }
            }
        }
    } else {
        if (!QFile::rename(stagedOutPath, outInfo.absoluteFilePath())) {
            if (!QFile::copy(stagedOutPath, outInfo.absoluteFilePath())) {
                return fail(error, QStringLiteral("Failed writing GeoJSON file: %1").arg(outputVectorPath));
            }
        }
    }

    const double elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (report != nullptr) {
        report->outputVectorPath = outInfo.absoluteFilePath();
        report->driverName = driverName;
        report->bandIndex = options.bandIndex;
        report->eightConnected = options.eightConnected;
        report->minPatchPixels = options.minPatchPixels;
        report->totalPolygons = totalPolygons;
        report->totalAreaM2 = totalAreaM2;
        report->totalPerimeterM = totalPerimM;
        report->elapsedMs = elapsedMs;

        for (auto& kv : summaryByClass) {
            VectorClassSummary& s = kv.second;
            s.areaHa = s.areaM2 / 10000.0;
            s.areaPercentage = (totalAreaM2 > 0.0) ? (100.0 * s.areaM2 / totalAreaM2) : 0.0;
            report->classes.push_back(s);
        }

        report->lines << QStringLiteral("矢量导出格式：%1 (%2)")
                             .arg(driverName, outInfo.fileName());
        report->lines << QStringLiteral("连通性与碎图斑过滤：%1 连通，最小图斑 %2 像元")
                             .arg(options.eightConnected ? 8 : 4)
                             .arg(options.minPatchPixels);
        report->lines << QStringLiteral("图斑总数：%1 个，总面积：%2 m² (%3 hm²)，耗时：%4 ms")
                             .arg(totalPolygons)
                             .arg(totalAreaM2, 0, 'f', 2)
                             .arg(totalAreaM2 / 10000.0, 0, 'f', 4)
                             .arg(elapsedMs, 0, 'f', 1);
        for (const auto& s : report->classes) {
            report->lines << QStringLiteral("  - [%1] %2：%3 个图斑，%4 m² (%5%)")
                                 .arg(s.classId)
                                 .arg(s.className)
                                 .arg(s.polygonCount)
                                 .arg(s.areaM2, 0, 'f', 2)
                                 .arg(s.areaPercentage, 0, 'f', 2);
        }
    }

    if (progress) {
        progress(1.0);
    }
    return true;
}

bool readVectorOverlay(const QString& vectorPath,
                       const QString& referenceRasterPath,
                       std::vector<VectorOverlayFeature>* features,
                       QString* error) {
    if (error != nullptr) {
        error->clear();
    }
    if (features == nullptr) {
        return fail(error, QStringLiteral("Output feature container pointer is null."));
    }
    features->clear();

    ensureGdalRegistered();
    CPLErrorReset();

    if (!QFileInfo::exists(vectorPath)) {
        return fail(error, QStringLiteral("Vector dataset does not exist: %1").arg(vectorPath));
    }
    if (!QFileInfo::exists(referenceRasterPath)) {
        return fail(error, QStringLiteral("Reference raster does not exist: %1").arg(referenceRasterPath));
    }

    DatasetPtr vecDs(static_cast<GDALDataset*>(
        GDALOpenEx(vectorPath.toUtf8().constData(),
                   GDAL_OF_VECTOR | GDAL_OF_READONLY,
                   nullptr,
                   nullptr,
                   nullptr)));
    if (!vecDs || vecDs->GetLayerCount() <= 0) {
        return fail(error, gdalErrorOr(QStringLiteral("Failed to open vector dataset")));
    }

    DatasetPtr refDs(static_cast<GDALDataset*>(
        GDALOpenEx(referenceRasterPath.toUtf8().constData(),
                   GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr,
                   nullptr,
                   nullptr)));
    if (!refDs) {
        return fail(error, gdalErrorOr(QStringLiteral("Failed to open reference raster")));
    }

    double gt[6] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    if (refDs->GetGeoTransform(gt) != CE_None) {
        gt[0] = 0.0; gt[1] = 1.0; gt[2] = 0.0;
        gt[3] = 0.0; gt[4] = 0.0; gt[5] = 1.0;
    }
    const double det = gt[1] * gt[5] - gt[2] * gt[4];
    if (std::abs(det) < 1.0e-18) {
        return fail(error, QStringLiteral("Reference raster has a singular affine GeoTransform."));
    }
    const double invDet = 1.0 / det;

    OGRLayer* layer = vecDs->GetLayer(0);
    if (layer == nullptr) {
        return fail(error, QStringLiteral("Vector dataset contains no readable polygon layer."));
    }

    CoordTransformPtr coordTransform;
    const OGRSpatialReference* vecSrs = layer->GetSpatialRef();
    const OGRSpatialReference* rasSrs = refDs->GetSpatialRef();
    if (vecSrs != nullptr && rasSrs != nullptr) {
        SrsPtr vecClone(vecSrs->Clone());
        SrsPtr rasClone(rasSrs->Clone());
        vecClone->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
        rasClone->SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
        if (!vecClone->IsSame(rasClone.get())) {
            coordTransform.reset(OGRCreateCoordinateTransformation(vecClone.get(), rasClone.get()));
        }
    }

    GDALColorTable* refColorTable =
        (refDs->GetRasterCount() >= 1) ? refDs->GetRasterBand(1)->GetColorTable() : nullptr;

    OGRFeatureDefn* defn = layer->GetLayerDefn();
    int idxClassId = defn->GetFieldIndex("class_id");
    if (idxClassId < 0) idxClassId = defn->GetFieldIndex("DN");
    if (idxClassId < 0) idxClassId = defn->GetFieldIndex("value");
    if (idxClassId < 0) idxClassId = defn->GetFieldIndex("id");
    const int idxClassName = defn->GetFieldIndex("class_name");
    const int idxArea = defn->GetFieldIndex("area_m2");
    const int idxPerim = defn->GetFieldIndex("perim_m");

    layer->ResetReading();
    while (OGRFeature* featPtr = layer->GetNextFeature()) {
        FeaturePtr feat(featPtr);
        const OGRGeometry* geom = feat->GetGeometryRef();
        if (geom == nullptr || geom->IsEmpty()) {
            continue;
        }
        const int classId = (idxClassId >= 0) ? feat->GetFieldAsInteger(idxClassId) : 1;
        QString className = (idxClassName >= 0)
            ? QString::fromUtf8(feat->GetFieldAsString(idxClassName)).trimmed()
            : QString();
        if (className.isEmpty()) {
            className = thematicDefaultClassName(classId);
        }
        const double areaM2 = (idxArea >= 0) ? feat->GetFieldAsDouble(idxArea) : 0.0;
        const double perimM = (idxPerim >= 0) ? feat->GetFieldAsDouble(idxPerim) : 0.0;

        int r = 56, g = 189, b = 248;
        resolveClassColor(classId, refColorTable, &r, &g, &b);

        extractOverlayPolygons(geom,
                               classId,
                               className,
                               areaM2,
                               perimM,
                               r,
                               g,
                               b,
                               coordTransform.get(),
                               gt,
                               invDet,
                               features);
    }

    return true;
}
