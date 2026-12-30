#pragma once

// ============================================================================
// PipelineEngine.h — Declarative JSON Geospatial Processing & Batch Engine
// ----------------------------------------------------------------------------
// Module Responsibilities:
//   Parses and executes declarative JSON multi-step remote sensing workflows
//   on single rasters or batch directories with template variable expansion,
//   step-to-step output chaining, per-step wall-clock telemetry, and safe
//   input overwrite protection.
//
// JSON Schema Overview:
//   {
//     "name": "AI Land-Cover Segmentation & Vectorization",
//     "description": "Optional workflow description",
//     "steps": [
//       {
//         "id": "step1",
//         "op": "onnx_segmentation",
//         "input": "${input}",
//         "output": "${output_dir}/${stem}_classes.tif",
//         "params": { ... }
//       },
//       {
//         "id": "step2",
//         "op": "vectorize",
//         "input": "${step.step1.output}",
//         "output": "${output_dir}/${stem}_polygons.geojson",
//         "params": { ... }
//       }
//     ]
//   }
//
// Supported Template Variables:
//   - ${input}                 : Primary input raster path
//   - ${secondary_input}       : Optional second raster path (also ${after} / ${input_2})
//   - ${output_dir}            : Target output directory
//   - ${input_dir}             : Parent directory of ${input}
//   - ${stem}                  : Base filename of ${input} without extension
//   - ${project_dir}           : Working / repository root directory
//   - ${prev_output}           : Output file path produced by the immediately preceding step
//   - ${step.<id>.output}      : Output file path produced by earlier step <id> (also ${<id>.output})
//
// Supported Operations ("op"):
//   1. "radiometric_calibration" : params { band, gain, offset }
//   2. "stretch"                 : params { mode: "minmax"|"percentile"|"stddev"|"equalize"|"normalize",
//                                           band, lower_percent, upper_percent, sigma }
//   3. "spatial_filter"          : params { mode: "mean"|"gaussian"|"sharpen"|"median"|"custom",
//                                           band, kernel: [...] }
//   4. "band_math"               : (aliases "normalized_diff", "ndvi", "ndwi")
//                                  params { operator: "add"|"subtract"|"multiply"|"divide"|"normalized_diff",
//                                           left_band, right_band, left_constant, right_constant }
//   5. "otsu_threshold"          : params { mode: "otsu"|"iterative"|"watershed", band, bins }
//   6. "kmeans"                  : params { bands: [1,2,3,4], k, max_iterations, tolerance }
//   7. "onnx_segmentation"       : params { model, bands: [1,2,3,4], tile_size, overlap,
//                                           hann_blending, normalization: "minmax_01"|"reflectance_10000"|"zscore"|"raw",
//                                           scale_factor, class_names: [...], confidence_output, threads }
//   8. "cva_change"              : params { after_input, mode: "cva"|"difference"|"ratio",
//                                           threshold_mode: "otsu"|"manual"|"mean_sigma",
//                                           manual_threshold, sigma_factor, open_radius, min_patch_pixels, band }
//   9. "vectorize"               : params { band, eight_connected, min_patch_pixels, exclude_zero,
//                                           format: "auto"|"GeoJSON"|"ESRI Shapefile",
//                                           class_names: [...] or {"1":"Water","255":"Vegetation"} }
// ============================================================================

#include <QMap>
#include <QString>
#include <QStringList>

#include <functional>
#include <vector>

// Runtime bindings passed to runJsonPipeline().
struct PipelineRunContext {
    QString inputPath;                  // Primary input raster (${input})
    QString secondaryInputPath;         // Optional secondary raster (${secondary_input} / ${after})
    QString outputDirectory;            // Output folder (${output_dir}); auto-created if missing
    QString workingDirectory;           // Base directory for relative model/asset paths (${project_dir})
    bool overwriteExisting = true;      // Replace pre-existing target outputs in outputDirectory (never inputs)
    QMap<QString, QString> variables;   // Optional extra ${key} substitutions
};

// Per-step execution telemetry recorded in PipelineRunReport.
struct PipelineStepResult {
    QString id;
    QString op;
    QString inputPath;
    QString outputPath;
    double elapsedMs = 0.0;
    QString summary;
};

// Execution report for a single-input pipeline run.
struct PipelineRunReport {
    QString pipelineName;
    QString pipelineDescription;
    QString primaryInputPath;
    QString outputDirectory;
    QString finalOutputPath;
    double totalElapsedMs = 0.0;
    std::vector<PipelineStepResult> steps;
    QStringList lines;

    QString summaryText() const;
};

// Execution report for a batch folder pipeline run.
struct BatchPipelineReport {
    QString pipelineName;
    QString inputDirectory;
    QString outputDirectory;
    int totalFiles = 0;
    int succeededFiles = 0;
    int failedFiles = 0;
    double totalElapsedMs = 0.0;
    std::vector<PipelineRunReport> fileReports;
    QStringList errors;
    QStringList lines;

    QString summaryText() const;
};

// Returns canonical names of all supported JSON pipeline operations.
QStringList supportedPipelineOperations();

// Parses and validates a JSON pipeline (accepts either a path to a .json file or raw JSON text).
bool validateJsonPipeline(const QString& jsonTextOrFile,
                          QString* pipelineName,
                          int* stepCount,
                          QString* error);

// Executes a JSON pipeline (from a .json file path or raw JSON text) against ctx.
bool runJsonPipeline(const QString& jsonTextOrFile,
                     const PipelineRunContext& ctx,
                     PipelineRunReport* report,
                     QString* error,
                     std::function<bool(double)> progress = {});

// Executes pipelineFile across every GeoTIFF (.tif / .tiff) in inputDirectory, writing
// per-image step outputs into outputDirectory. Returns true when >= 1 raster succeeds and
// failedFiles == 0.
bool runBatchJsonPipeline(const QString& pipelineFile,
                          const QString& inputDirectory,
                          const QString& outputDirectory,
                          BatchPipelineReport* report,
                          QString* error,
                          std::function<bool(double)> progress = {});
