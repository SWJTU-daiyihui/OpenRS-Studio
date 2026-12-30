<div align="center">

# OpenRS Studio

**High-Performance Desktop Workstation & Quantitative Algorithm Suite for Multi-Source Remote Sensing Imagery**  
*Built from the ground up with Modern C++17, Qt 6.8, GDAL 3.x, and OpenMP*

[![Language](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Qt](https://img.shields.io/badge/Qt-6.8-41CD52?logo=qt&logoColor=white)](https://www.qt.io/)
[![GDAL](https://img.shields.io/badge/GDAL-3.x-5CAE58?logo=osgeo&logoColor=white)](https://gdal.org/)
[![OpenMP](https://img.shields.io/badge/OpenMP-Multi--Core-F7931E)](benchmarks/openrs_bench.cpp)
[![CMake](https://img.shields.io/badge/CMake-3.24%2B-064F8C?logo=cmake&logoColor=white)](CMakePresets.json)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[简体中文文档 (README.md)](README.md)** ｜ **English** ｜ **[System Architecture](docs/ARCHITECTURE.md)** ｜ **[Algorithms Reference](docs/ALGORITHMS.md)**

</div>

---

## Overview

**OpenRS Studio** is a native, modular C++17 desktop workstation and quantitative algorithm library engineered for multi-spectral, panchromatic, UAV, and bi-temporal remote sensing workflows. By strictly decoupling asynchronous viewport visualization from pure numerical processing libraries (`openrs_core` and `openrs_alg`), OpenRS Studio delivers responsive large-raster exploration alongside rigorous, self-contained implementations of **40+ core remote sensing algorithms and statistical evaluators**.

### Key Highlights

- **Non-Blocking Asynchronous Tile Engine**: Viewport-adaptive `256 × 256` fixed-grid tiling backed by a dedicated worker thread holding an isolated read-only GDAL dataset handle, center-first priority queue replacement, multi-scale fallback tile placeholders, and a **dual-budget (64 MB / 256-tile) LRU cache**.
- **Modern Workstation UX**: Instant switching between **Pro GIS Dark** and **Engineering Light** themes, a real-time **Pixel Spectral Profile** dock (reading unstretched physical DN/reflectance values with reference curve locking), and synchronized **Dual-Layer Swipe Split-View** comparison.
- **From-Scratch Quantitative Algorithms**: Self-contained C++17 implementations spanning Radix-2 Cooley-Tukey 2D-FFT, DEM-assisted streaming C-topographic correction, standardized Modified Gram-Schmidt QR affine registration, **6 pansharpening methods** (including streaming Gram-matrix orthogonal Gram-Schmidt) paired with **12 full-resolution & Wald-protocol metrics**, 4-orientation Haralick GLCM texture, CVA change detection, Log-Sum-Exp full-covariance GMM-EM, and **Rank-1 Downdated Leave-One-Out Cross-Validation (LOO-CV)** for Maximum Likelihood classification.
- **Lock-Free OpenMP Multi-Core Acceleration**: Strict **I/O–Compute Separation** (sequential GDAL `RasterIO` read $\to$ lock-free OpenMP row-partitioned / thread-local reduction compute $\to$ sequential LZW-compressed tiled GeoTIFF commit), achieving up to **4.26x** end-to-end file-level speedup and **17.85 MPixels/s** classification throughput on a 13th Gen Intel Core i5-13500H.
- **Transactional Geospatial Data Integrity**: Read-only source protection (`GDAL_OF_READONLY`), RAII `OutputGuard` atomic temp-file commit (zero corrupted half-written files upon error or user cancellation), unified three-source invalid pixel propagation (`NaN/Inf`, band `NoData`, and GDAL validity masks), and full CRS / GeoTransform / GCP / RPC preservation.

---

## Visual Workstation Gallery

| Pro GIS Dark Workstation & Real-Time Spectral Profile | Dual-Layer Swipe Split-View (RGB vs NormalizedDiff NDVI) |
| :---: | :---: |
| ![Pro GIS Dark Workstation](docs/images/workstation_dark.png) | ![Dual-Layer Swipe Comparison](docs/images/swipe_comparison.png) |
| **1:4 Streaming Gram-Schmidt Pansharpening Swipe View** | **Engineering Light Theme & Spatial Reference Inspector** |
| ![Gram-Schmidt Pansharpening Swipe](docs/images/fusion_sample.png) | ![Light Theme Metadata Inspector](docs/images/workstation_light.png) |

---

## Feature Matrix

| Domain | Capabilities & Implemented Algorithms |
| :--- | :--- |
| **Interactive Workstation & Rendering**<br/>`src/gui/` · `src/core/RasterDocument` | • Asynchronous `256×256` tile rendering, center-first scheduling, 64 MB / 256-tile LRU cache with active-viewport eviction immunity & flicker-free fallback scaling<br/>• **Dual Theme Engine**: Live toggle between Pro GIS Dark (`#16181D` neutral slate) and Engineering Light themes (`--theme dark\|light`)<br/>• **Real-Time Spectral Profile Dock**: Cursor-driven multi-band raw DN curve with reference pixel locking and $\Delta$ table<br/>• **Dual-Layer Swipe Split-View**: Synchronized affine clipping with vector antialiased draggable divider<br/>• Single-band Grayscale, arbitrary 3-band RGB Composite, and 5-anchor Rainbow Pseudo-Color (`2%–98%` sampled quantile stretch) + external `.ovr` overview builder |
| **Raster Statistics & Spectral Indices**<br/>`RasterStatistics` · `RasterArithmetic` | • Streaming block-row descriptive statistics: single-pass frequency-table histogram for compact integers & two-pass 256-bin histogram for floats, plus joint-valid covariance & Pearson correlation matrices<br/>• Double-precision band math (`+`, `-`, `×`, `÷`) and **`NormalizedDiff` $(A-B)/(A+B)$** with relative $10^{-12}$ denominator guard & one-click **NDVI / NDWI / NDBI** presets |
| **Radiometry & Spatial/Frequency Enhancement**<br/>`RasterRadiometry` · `RasterEnhancement` | • **Linear Radiometric Calibration** ($L = \text{gain}\cdot\text{DN} + \text{offset}$) & **3-Row Streaming DEM Empirical C-Topographic Correction** (ENU surface normal dot-product $\cos i$ + illuminated OLS regression)<br/>• Min-Max, Percentile Clipping, Standard Deviation Stretch, **4096-Bin (12-bit) CDF Histogram Equalization**, and Gaussian Histogram Specification $\mathcal{N}(127.5, 42.5^2)$<br/>• $3\times 3$ Mean, Binomial Gaussian, Laplacian Sharpen, Edge-Preserving Median, and $1\times 1 \sim 15\times 15$ odd-order 2D True Convolution with dynamic valid-neighbor weight renormalization<br/>• Radix-2 Cooley-Tukey **2D-FFT Centered Log-Magnitude Spectrum** & **Frequency-Domain Gaussian Low-Pass Filter** |
| **Geometric Registration & UAV Rectification**<br/>`RasterGeometry` | • Bidirectional 1st-order affine least-squares fitting via coordinate standardization & **Modified Gram-Schmidt QR decomposition** (strict separation of GCPs vs independent Check Points)<br/>• `128×128` tiled inverse-mapping resampling with dynamic source halo: Nearest-Neighbor, Bilinear, and **Bicubic Catmull-Rom ($a = -0.5$)**<br/>• **Automated Registration Pipeline**: Cross-CRS spatial pre-alignment $\to$ Harris corners $\to$ local ZNCC patch matching $\to$ forward-backward consistency check $\to$ Affine RANSAC outlier rejection<br/>• **UAV Single-Image Collinearity Planar Coarse Rectification**: POS parser, WGS84-to-UTM zone projection, $R_z(\kappa)R_y(\phi)R_x(\omega)$ ray-plane intersection & inverse ground-to-sensor resampling |
| **Pansharpening Fusion & 12-Metric Evaluation**<br/>`RasterFusion` | • **6 Pixel-Level Pansharpening Algorithms**: Correlation-Weighted, Brovey, Triangular IHS (extended to arbitrary band counts), Jacobi-PCA, **Streaming Gram-Matrix Orthogonal Gram-Schmidt** ($O((B+1)^2)$ memory footprint), and NNDiffuse anisotropic neighborhood diffusion<br/>• Quantile CDF histogram matching & linear moment matching across `64`-row streaming blocks<br/>• **12 Quantitative Quality Metrics**: Shannon Entropy, 16-level Joint Entropy, Average Gradient (AG), Deviation Index, $CC_{\text{MS}}$, $CC_{\text{PAN}}$, Spectral Angle Mapper (SAM), ERGAS, UIQI, and **Wald Reduced-Resolution** ($r\times r$ box-downsampled against original MS) RMSE / SAM / ERGAS, plus unified-range cross-method CSV comparison |
| **Segmentation, Features, GLCM & Change Detection**<br/>`RasterSegmentation` · `RasterFeature`<br/>`RasterTexture` · `RasterChangeDetection` | • **Segmentation**: Iterative Optimal Threshold, Otsu Thresholding, and **Marker-Controlled Priority-Queue Gradient Watershed**<br/>• **Geometric Features**: Separable-Gaussian structure tensor **Harris Corner Detector** (`.corners.csv`) and 4-direction NMS hysteresis **Canny + Normal-Form Hough Line Detector** (`.lines.csv`)<br/>• **Haralick GLCM Texture**: 4-orientation symmetric sliding-window co-occurrence matrix outputting 4-band Float32 GeoTIFF (`ASM`, `Contrast`, `IDM`, `Entropy`)<br/>• **Bi-Temporal Change Detection**: Algebraic Difference, Ratio, and **Multi-Band Change Vector Analysis (CVA)** + Otsu / Mean-$k\sigma$ / Manual thresholding + morphological opening + 8-connected minimum patch filtering + RGB change overlay |
| **Unsupervised & Supervised Classification**<br/>`RasterClassification` | • **Unsupervised Clustering** (deterministic Max-Min farthest-point initialization & canonical cluster ordering): **K-Means**, **Ball & Hall Dynamic Split/Merge ISODATA**, and **Full-Covariance GMM-EM** (Log-Sum-Exp E-step + shifted-origin cancellation-free single-pass M-step + MAP assignment)<br/>• **Supervised Classification**: Arbitrary polygon Ray-Casting & rectangular ROI sampling + adaptive ridge-regularized **Multivariate Gaussian Maximum Likelihood Classification (MLC)**<br/>• **Separability & Validation**: Pairwise **Bhattacharyya & Jeffries-Matusita (JM) Distance Matrix**, **$O(D^2)$ Rank-1 Downdated Leave-One-Out Cross-Validation (LOO-CV)**, Confusion Matrix, OA, PA, UA, and Cohen's Kappa ($\kappa$) |

---

## System Architecture

OpenRS Studio enforces a clean three-tier CMake target hierarchy so that core geospatial I/O and OpenMP-accelerated scientific algorithms remain 100% independent of Qt desktop widgets. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for full architectural diagrams and concurrency invariants.

```mermaid
flowchart LR
    subgraph Core["openrs_core (src/core)"]
        D["RasterDocument<br/>Read-Only GDAL RAII & Stretch"]
        S["RasterStatistics<br/>Streaming Stats & Covariance"]
        A["RasterArithmetic<br/>Band Math & NormalizedDiff"]
    end

    subgraph Alg["openrs_alg (src/alg + OpenMP)"]
        R1["Radiometry & Enhancement<br/>Calibration / C-Correction / Conv / 2D-FFT"]
        R2["Geometry & Pansharpening<br/>QR Affine / Auto-Reg / 6-Method Fusion + 12 Metrics"]
        R3["Vision & Classification<br/>Watershed / Harris-Hough / GLCM / CVA / GMM / MLC"]
    end

    subgraph Targets["Build Executables"]
        W["OpenRS-Studio<br/>Qt 6.8 Async Tile Workstation"]
        T["openrs_tests<br/>7 Self-Contained CTest Suites"]
        B["openrs_bench<br/>OpenMP Multi-Core Benchmark CLI"]
    end

    Core --> Alg
    Alg --> W
    Alg --> T
    Alg --> B
    Core --> W
```

---

## OpenMP Multi-Core Performance Benchmarks

Measured via the standalone `openrs_bench` CLI using synthetic multi-band GeoTIFF fixtures:

- **Hardware & Toolchain**: 13th Gen Intel(R) Core(TM) i5-13500H (`1` Thread vs `16` Threads) ｜ Windows 11 ｜ MSVC 19.44 (Visual Studio 2022, C++17, `/O2 /openmp`, `_OPENMP=200203`) ｜ GDAL 3.13.3 ｜ Qt 6.8.3
- **Methodology**: Every benchmark times the **complete end-to-end file-level GeoTIFF pipeline**—including sequential GDAL `RasterIO` disk read, in-memory OpenMP numeric computation, and LZW-compressed tiled GeoTIFF atomic disk commit—reporting the median wall-clock latency after warm-up.

| Workload | Synthetic Dataset | 1-Thread (ms) | 16-Threads (ms) | End-to-End Speedup (`T1/TN`) | Throughput (MPixels/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Sliding-Window GLCM Texture (7×7, 32 Levels)** | `1024×1024×1 -> 4 Features` | 1887.2 | 443.2 | **4.26x** | 2.37 |
| **GMM-EM Clustering (K=4, 10 iters)** | `1024×1024×1 (Float32)` | 1202.9 | 305.7 | **3.94x** | 3.43 |
| **K-Means Clustering (K=6, 15 iters)** | `2048×2048×4 (Float32)` | 2253.5 | 696.0 | **3.24x** | 6.03 |
| **Spatial 3×3 Median Filter (All Bands)** | `2048×2048×4 (Float32)` | 3094.3 | 1075.5 | **2.88x** | 3.90 |
| **Pansharpening Fusion (PCA, 1:4)** | `512×512×4 MS + 2048×2048 Pan` | 3095.2 | 1262.0 | **2.45x** | 3.32 |
| **Pansharpening Fusion (Gram-Schmidt, 1:4)** | `512×512×4 MS + 2048×2048 Pan` | 3301.8 | 1367.4 | **2.41x** | 3.07 |
| **Spatial 5×5 Convolution (All Bands)** | `2048×2048×4 (Float32)` | 2002.7 | 877.8 | **2.28x** | 4.78 |
| **Maximum Likelihood (4 Classes, 4 Bands)** | `2048×2048×4 (Float32)` | 465.0 | 235.0 | **1.98x** | **17.85** |
| **CVA Change Detection (Otsu + Morphology)** | `2× 2048×2048×4 (Float32)` | 874.2 | 510.9 | **1.71x** | 8.21 |
| **Fusion Quality Evaluation (12 Metrics)** | `2048×2048×4 Fused vs MS/Pan` | 1226.9 | 754.8 | **1.63x** | 5.56 |

> **Summary**: Including full disk read and LZW GeoTIFF encoding overhead, OpenMP achieves a **4.26x** peak file-level speedup (**2.68x** arithmetic mean across all 10 workloads) and up to **17.85 MPixels/s** end-to-end throughput on 4-band Maximum Likelihood classification.

---

## Quick Start with Bundled `samples/`

OpenRS Studio ships with a lightweight (**1.84 MB** total), standard-compliant LZW-compressed GeoTIFF sample suite under [`samples/`](samples/README.md) for immediate out-of-the-box exploration:

- `samples/multispectral_4band.tif` (`512×512×4`, `UInt16`, `EPSG:32613` UTM 13N): 4-band (Blue, Green, Red, NIR) satellite scene featuring water bodies, vegetation, road networks, and urban roofs—ideal for RGB/CIR composites, live spectral profiles, NDVI/NDWI band math, filtering, segmentation, and classification.
- `samples/fusion_ms.tif` (`128×128×4`, `2.8 m`) & `samples/fusion_pan.tif` (`512×512×1`, `0.7 m`): Spatially co-registered `1:4` multispectral/panchromatic pair for testing all 6 pansharpening methods and 12-metric quantitative evaluation.
- `samples/change_t1.tif` & `samples/change_t2.tif` (`256×256×4`, `EPSG:32720`): Co-registered bi-temporal reflectance pair for Change Vector Analysis (`CVA`) and Swipe Split-View inspection.

```powershell
# 1. Configure & build all Release targets in parallel (auto-detects VS 2022, Qt6, and OSGeo4W GDAL)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Configuration Release

# 2. Launch the Dark GIS workstation with the 4-band multispectral sample & live spectral profile dock
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Spectral -Raster samples/multispectral_4band.tif

# 3. Launch directly in Dual-Layer Swipe Split-View mode
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Raster samples/change_t1.tif -SwipeRaster samples/change_t2.tif
```

---

## Building from Source & Running `CTest`

### Prerequisites
- **C++17 Compiler** with OpenMP support (Windows: **Visual Studio 2022 MSVC x64**; Linux/macOS: GCC 11+ or Clang 14+)
- **CMake** `3.24+`
- **Qt 6** `6.5+` (`Qt6::Widgets`, tested with `Qt 6.8.3`)
- **GDAL** `3.4+` (with `PROJ` spatial reference data, tested with `GDAL 3.13.3` via OSGeo4W / conda-forge / vcpkg)

### Standard CMake Build (OSGeo4W / Conda / vcpkg)

```powershell
# Option A: Windows MSVC 2022 + Qt6 + OSGeo4W GDAL
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/6.8.3/msvc2022_64" `
  -DGDAL_ROOT="C:/OSGeo4W" `
  -DOPENRS_ENABLE_OPENMP=ON

cmake --build build --config Release --parallel

# Option B: CMake Presets (vcpkg / conda-forge toolchain)
cmake --preset windows-msvc -DCMAKE_PREFIX_PATH="<your-qt6-and-gdal-prefix>"
cmake --build --preset windows-release
```

### Automated Regression Testing (`CTest`), Benchmarks & Packaging

`openrs_tests` synthesizes deterministic multi-band GeoTIFFs and analytic DEM surfaces inside a temporary sandbox, enabling **100% self-contained verification in < 2 seconds with zero external dataset dependencies**:

```powershell
# Execute all 7 CTest regression suites
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Test
# Or invoke CTest directly:
ctest --test-dir build -C Release --output-on-failure

# Reproduce the OpenMP 1-Thread vs Multi-Thread benchmark report
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Bench -BenchOutput build/benchmark_results.md

# Run headless offscreen visual smoke test & capture a 1440x900 workstation screenshot
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Smoke -Theme dark -Rgb -Spectral `
  -Raster samples/multispectral_4band.tif -Screenshot build/smoke_dark.png

# Bundle a standalone redistributable Windows release folder (dist/OpenRS-Studio)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\package_release.ps1 -Configuration Release
```

---

## Repository Structure

```text
OpenRS-Studio/
├── CMakeLists.txt                 # Modular CMake build (openrs_core / openrs_alg / GUI / Tests / Bench)
├── CMakePresets.json              # Standard MSVC 2022 & Ninja configure/build/test presets
├── LICENSE                        # MIT License
├── .github/workflows/ci.yml       # GitHub Actions CI workflow (build + CTest verification)
├── src/
│   ├── core/                      # [openrs_core] Read-only GDAL RAII layer, streaming stats, band math & indices
│   ├── alg/                       # [openrs_alg]  9 quantitative remote sensing modules (OpenMP accelerated)
│   └── gui/                       # [OpenRS-Studio] Async tile canvas, dual themes, spectral plot & swipe view
├── tests/
│   └── openrs_tests.cpp           # Self-contained synthetic GeoTIFF CTest suite (7 test domains)
├── benchmarks/
│   └── openrs_bench.cpp           # Standalone OpenMP multi-core throughput & speedup benchmark CLI
├── samples/                       # Lightweight LZW GeoTIFF sample dataset (< 2 MB) & tryout guide
├── scripts/                       # build.ps1 / run.ps1 / package_release.ps1 automation helpers
└── docs/
    ├── ARCHITECTURE.md            # Layered design, async tile + LRU engine, GDAL RAII & OpenMP model
    ├── ALGORITHMS.md              # Mathematical & engineering reference for all 47 algorithms & metrics
    └── images/                    # High-resolution workstation showcase screenshots
```

---

## Documentation

- **[System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)**: Deep dive into the `RasterCanvas` async tile state machine, `64 MB / 256-tile` dual-budget LRU cache, `OutputGuard` atomic file commit protocol, invalid-pixel propagation rules, and OpenMP lock-free reduction patterns.
- **[Algorithms Reference (`docs/ALGORITHMS.md`)](docs/ALGORITHMS.md)**: Complete mathematical formulations, numerical stability safeguards, and complexity notes across all 6 remote sensing domains.
- **[Sample Dataset Guide (`samples/README.md`)](samples/README.md)**: Band specifications, CRS metadata, and quick tryout recipes for the bundled GeoTIFF rasters.

---

## License

Released under the **[MIT License](LICENSE)**. Copyright © 2026 Yihui Dai.
