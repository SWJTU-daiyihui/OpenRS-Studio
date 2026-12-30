#pragma once

// ============================================================================
// RasterVectorize.h — GDAL/OGR Thematic Raster Polygonizer & Vector Overlay
// ----------------------------------------------------------------------------
// Module Responsibilities:
//   1. Converts discrete thematic/classification/mask rasters into standard
//      GIS vector polygon datasets (GeoJSON or ESRI Shapefile) using optional
//      GDALSieveFilter speckle removal followed by GDALPolygonize, writing
//      rich attributes: class_id (Int), class_name (String), area_m2 (Real),
//      and perim_m (Real), with automatic planar metric area computation (and
//      latitude-aware metric conversion for geographic EPSG:4326 datasets).
//   2. Reads external or newly vectorized polygon datasets and projects all
//      exterior/interior rings directly into reference raster pixel coordinates
//      (handling CRS reprojection + inverse affine GeoTransform) so GUI canvases
//      and cartographic composers can render vector boundaries seamlessly.
// ============================================================================

#include <QMap>
#include <QPointF>
#include <QString>
#include <QStringList>
#include <QVector>

#include <cstdint>
#include <functional>
#include <vector>

// Target OGR vector driver selection.
enum class VectorExportFormat {
    Auto,          // Inferred from extension (.geojson / .json -> GeoJSON, .shp -> ESRI Shapefile)
    GeoJson,       // RFC 7946 / OGR GeoJSON
    EsriShapefile  // ESRI Shapefile (.shp / .shx / .dbf / .prj)
};

// Configuration for thematic raster-to-vector polygonization.
struct VectorizeOptions {
    int bandIndex = 1;                  // 1-based thematic band index
    bool eightConnected = true;         // true = 8-connected regions; false = 4-connected
    int minPatchPixels = 4;             // Sieve threshold (> 1 runs GDALSieveFilter before polygonizing)
    bool excludeZeroAndNoData = true;   // Exclude pixel value 0, source NoData, and invalid mask pixels
    VectorExportFormat format = VectorExportFormat::Auto;
    // Explicit class_id -> class_name mapping (e.g. {1: "Water", 255: "Vegetation"}).
    QMap<int, QString> classNames;
    // Optional 1-based ordered names (index 0 -> class 1, etc.; single entry also labels binary 255 masks).
    QStringList orderedClassNames;
};

// Per-class spatial area and polygon count summary.
struct VectorClassSummary {
    int classId = 0;
    QString className;
    int colorR = 0;
    int colorG = 0;
    int colorB = 0;
    qint64 polygonCount = 0;
    double areaM2 = 0.0;                // Total class area in square meters (m^2)
    double areaHa = 0.0;                // Total class area in hectares (hm^2 = m^2 / 10000)
    double perimeterM = 0.0;            // Total class perimeter in meters (m)
    double areaPercentage = 0.0;        // Share of total vectorized polygon area [0, 100]
};

// Execution report returned by vectorizeThematicRaster().
struct VectorizeReport {
    QString outputVectorPath;
    QString driverName;                 // "GeoJSON" or "ESRI Shapefile"
    int bandIndex = 1;
    bool eightConnected = true;
    int minPatchPixels = 0;
    qint64 totalPolygons = 0;
    double totalAreaM2 = 0.0;
    double totalPerimeterM = 0.0;
    double elapsedMs = 0.0;
    std::vector<VectorClassSummary> classes;
    QStringList lines;

    QString summaryText() const;
};

// Single polygon feature transformed into reference raster pixel coordinates (x, y)
// for zero-boilerplate rendering in RasterCanvas and CartographicComposer.
struct VectorOverlayFeature {
    int classId = 0;
    QString className;
    double areaM2 = 0.0;
    double perimeterM = 0.0;
    int colorR = 56;
    int colorG = 189;
    int colorB = 248;
    QVector<QPointF> exteriorRing;              // Closed ring in raster pixel coordinates (col, row)
    std::vector<QVector<QPointF>> holeRings;    // Interior hole rings in raster pixel coordinates
};

// Assigns a deterministic, high-contrast thematic RGB color for classId (1..32, 255).
void thematicClassDefaultColor(int classId, int* r, int* g, int* b);

// Returns a default display label for classId when no explicit name is supplied.
QString thematicDefaultClassName(int classId);

// Polygonizes inputThematicRaster into outputVectorPath (.geojson or .shp) with optional
// GDALSieveFilter speckle removal and writes class_id, class_name, area_m2, and perim_m fields.
bool vectorizeThematicRaster(const QString& inputThematicRaster,
                             const QString& outputVectorPath,
                             const VectorizeOptions& options,
                             VectorizeReport* report,
                             QString* error,
                             std::function<bool(double)> progress = {});

// Reads polygons from vectorPath (.geojson / .shp), reprojects from vector CRS to
// referenceRasterPath CRS when needed, and converts vertices via the inverse affine
// GeoTransform into continuous raster pixel coordinates (0.0 = left/top edge of pixel 0).
bool readVectorOverlay(const QString& vectorPath,
                       const QString& referenceRasterPath,
                       std::vector<VectorOverlayFeature>* features,
                       QString* error);
