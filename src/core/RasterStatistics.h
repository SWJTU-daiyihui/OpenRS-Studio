#pragma once

/*
 * =========================================================================
 * OpenRS Studio — Multi-Band Raster Statistics & Histogram Engine
 * =========================================================================
 * Module Responsibilities:
 *   Performs streaming read-only scans over multi-band geospatial rasters to
 *   compute per-band valid pixel counts, extrema (min/max), arithmetic mean,
 *   population variance, 256-bin equal-width histograms, and inter-band
 *   population covariance & Pearson correlation matrices.
 *
 * Numerical & API Contracts:
 *   - Source datasets are always opened with GDAL_OF_READONLY.
 *   - Output arrays use 0-based band indexing (bands[i] and covariance[i][j]
 *     correspond to 1-based GDAL bands i + 1 and j + 1).
 *   - Non-finite values (NaN / ±Inf), band-declared NoData sentinels, and
 *     zero-valued GDAL validity mask pixels are excluded from calculations.
 *   - Single-band statistics use all valid pixels of that band, whereas
 *     covariance and correlation matrices are computed strictly over pixels
 *     jointly valid across every band.
 *   - Datasets exceeding 64 bands are rejected to bound O(B²) matrix cost;
 *     on error, the caller's *out structure remains untouched.
 * =========================================================================
 */

#include <QString>

#include <array>
#include <cstdint>
#include <vector>

// Per-band radiometric summary and 256-bin equal-width histogram over [min, max].
struct BandStatistics {
    std::uint64_t validCount = 0;                // Total valid pixels N in this band
    double min = 0.0;                            // Minimum valid value
    double max = 0.0;                            // Maximum valid value
    double mean = 0.0;                           // Arithmetic mean μ = (Σx) / N
    double variance = 0.0;                       // Population variance σ² = (Σx²) / N − μ²
    std::array<std::uint64_t, 256> histogram{};  // 256-bin histogram spanning [min, max]
};

// Dataset-wide per-band statistics and joint-valid inter-band matrices.
struct RasterStatistics {
    std::vector<BandStatistics> bands;           // Per-band summaries (size B)
    std::uint64_t jointValidCount = 0;           // Pixels simultaneously valid across all B bands
    std::vector<std::vector<double>> covariance; // B × B symmetric population covariance matrix
    std::vector<std::vector<double>> correlation;// B × B symmetric Pearson correlation matrix [-1, 1]
};

// Computes per-band statistics, 256-bin histograms, covariance, and correlation via streaming
// row-chunk scans:
//   - Pass 1 accumulates counts, extrema, sums, sums of squares, and joint cross-products;
//     compact integer bands (Byte/Int16/UInt16, and Int32/UInt32 up to 4M pixels) simultaneously
//     populate an exact DN frequency map to build histograms without a second disk pass.
//   - Floating-point or very large 32-bit integer bands execute a second streaming pass to
//     bin valid pixels into [min, max].
bool computeRasterStatistics(const QString& path, RasterStatistics* out,
                             QString* error = nullptr);

// Built-in synthetic regression self-test verifying integer frequency tables, signed DNs,
// NoData exclusion, floating-point two-pass histogramming, and multi-band covariance.
bool statisticsSelfTest(QString* report = nullptr);
