<div align="center">

# OpenRS Studio v2.0

**High-Performance Desktop Workstation for Quantitative Remote Sensing, Overlap-Tile ONNX AI Inference & Publication GIS Cartography**  
*Engineered from the ground up with Modern C++17, Qt 6.8, GDAL/OGR 3.x, ONNX Runtime C++, and OpenMP*

[![Version](https://img.shields.io/badge/Release-v2.0.0-2563EB)](CMakeLists.txt)
[![Language](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Qt](https://img.shields.io/badge/Qt-6.8-41CD52?logo=qt&logoColor=white)](https://www.qt.io/)
[![GDAL/OGR](https://img.shields.io/badge/GDAL%2FOGR-3.x-5CAE58?logo=osgeo&logoColor=white)](https://gdal.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.20_C%2B%2B-005CED?logo=onnx&logoColor=white)](src/alg/RasterAiInference.h)
[![OpenMP](https://img.shields.io/badge/OpenMP-Multi--Core-F7931E)](benchmarks/openrs_bench.cpp)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[简体中文文档 (README.md)](README.md)** ｜ **English** ｜ **[System Architecture](docs/ARCHITECTURE.md)** ｜ **[Algorithms Reference](docs/ALGORITHMS.md)**

</div>

---

## Overview

**OpenRS Studio v2.0** is a native, modular C++17 desktop workstation and headless batch engine built for multi-spectral, panchromatic, UAV, and bi-temporal remote sensing workflows. By strictly decoupling asynchronous viewport rendering from pure numerical libraries (`openrs_core` and `openrs_alg`), v2.0 unifies **50+ from-scratch physical/statistical remote sensing algorithms**, **seamless C++ ONNX Runtime overlap-tile deep learning segmentation**, **GDAL/OGR raster-to-vector polygonization**, **declarative JSON batch pipelines**, and **300-DPI publication cartography** inside a single cohesive native runtime.

### What's New in v2.0

- **C++ ONNX Runtime Overlap-Tile Hann-Blended AI Engine**: Mirror-padded sliding-window NCHW inference with **2D Separable Hann-Window Softmax probability blending** and a **lock-free checkerboard color-phase parallel schedule**—eliminating tile seam artifacts and thread write contention across large rasters, complete with a bundled 4-band land-cover `.onnx` model and pixel-level confidence raster export.
- **GDAL/OGR Raster-to-Vector Polygonization & 300-DPI Publication Cartography**: Built-in `GDALSieveFilter` speckle removal + `GDALPolygonize` topology extraction to **RFC 7946 GeoJSON / ESRI Shapefile** with planar & latitude-aware geodesic square-meter area attributes (`area_m2`, `perim_m`), live cross-CRS vector contour & legend canvas overlays, and a **300-DPI Publication Cartographic Map Composer** (double-line zebra neatline, UTM/geographic graticule ticks, North Arrow, dynamic metric scale bar, and thematic area legend).
- **Declarative JSON Processing Pipelines & Headless Batch CLI**: Chain multi-step workflows (`onnx_segmentation` $\to$ `vectorize`, `band_math` NDVI $\to$ `otsu_threshold` $\to$ `vectorize`, `cva_change`, etc.) with template variable expansion (`${input}`, `${step.<id>.output}`) interactively in the GUI or headlessly via `--pipeline` / `--batch-dir`.
- **Responsive Large-Raster Workstation & Proven Rigor**: Non-blocking `256 × 256` center-first async tile engine with a **64 MB / 256-tile dual-budget LRU cache**, **Pro GIS Dark / Engineering Light** dual themes, real-time unstretched **Pixel Spectral Profile**, synchronized **Dual-Layer Swipe Split-View**, transactional `OutputGuard` atomic commits, and **10/10 self-contained `CTest` regression suites**.

---

## Visual Showcase

### 300-DPI Publication Thematic Map Export (`CartographicComposer`)
![300-DPI Publication Cartographic Map](docs/images/cartographic_thematic_map.png)

### Interactive Workstation Gallery

| C++ ONNX AI Semantic Segmentation Swipe & Area Legend | Live OGR GeoJSON Polygon Contour Overlay (671 Polygons) |
| :---: | :---: |
| ![ONNX AI Segmentation Swipe](docs/images/ai_onnx_segmentation_swipe.png) | ![Live OGR Vector Overlay](docs/images/vector_overlay_workstation.png) |
| **Pro GIS Dark Workstation & Live Spectral Profile** | **Dual-Layer Swipe Split-View (RGB vs NormalizedDiff NDVI)** |
| ![Pro GIS Dark Workstation](docs/images/workstation_dark.png) | ![NDVI Swipe Comparison](docs/images/swipe_comparison.png) |
| **1:4 Streaming Gram-Schmidt Pansharpening Swipe View** | **Engineering Light Theme & Spatial Reference Inspector** |
| ![Gram-Schmidt Pansharpening Swipe](docs/images/fusion_sample.png) | ![Light Theme Metadata Inspector](docs/images/workstation_light.png) |

---

## Feature Matrix

| Domain | Capabilities & Implemented Engines (52 Algorithms Across 7 Domains) |
| :--- | :--- |
| **ONNX AI Semantic Segmentation (v2.0)**<br/>`RasterAiInference` | • Native **Microsoft ONNX Runtime C++ 1.20** integration with automatic 4D NCHW `[N, C, H, W]` tensor shape/dynamic-axis introspection<br/>• **2D Separable Hann-Window Overlap-Tile Probability Blending** + reflective mirror border padding for zero-seam large-raster segmentation<br/>• **Checkerboard Color-Phase Lock-Free OpenMP Parallelism**, color-mapped `GDT_Byte` output + optional Float32 max-softmax confidence GeoTIFF, bundled `landcover_4band_seg.onnx` model |
| **OGR Vectorization & 300-DPI Cartography (v2.0)**<br/>`RasterVectorize` · `CartographicComposer` | • **`GDALSieveFilter` + `GDALPolygonize`**: Converts thematic rasters to **GeoJSON / ESRI Shapefile** with `class_id`, `class_name`, planar/geodesic `area_m2`, and `perim_m`<br/>• **Cross-CRS Live Vector Overlay**: Pre-projects exterior & hole rings via `OGRCoordinateTransformation` + inverse `GeoTransform` onto `RasterCanvas` with an on-canvas Thematic Legend Card<br/>• **300-DPI Cartographic Composer**: Double-line zebra neatline, 4-side UTM/Lon-Lat graticule ticks, vector North Arrow, auto-rounded metric scale bar, and class area/metadata card (`--export-map`) |
| **Declarative JSON Batch Pipelines (v2.0)**<br/>`PipelineEngine` | • Multi-step JSON DAG orchestration supporting `${input}`, `${output_dir}`, `${stem}`, `${prev_output}`, and `${step.<id>.output}` step chaining<br/>• Visual JSON Pipeline Dialog + headless CLI single-raster (`--pipeline`) and folder-level (`--batch-dir`) execution with per-step wall-clock telemetry |
| **Interactive Workstation & Async Tiling**<br/>`src/gui/` · `RasterDocument` | • Asynchronous `256×256` fixed-grid tile engine, center-first scheduling, 64 MB / 256-tile LRU cache with active-viewport eviction immunity & flicker-free fallback scaling<br/>• **Pro GIS Dark / Engineering Light** live theme engine, real-time **Pixel Spectral Profile** with reference locking, and **Dual-Layer Swipe Split-View** |
| **Raster Statistics & Spectral Indices**<br/>`RasterStatistics` · `RasterArithmetic` | • Streaming block-row descriptive statistics: 1-pass integer frequency-table / 2-pass float 256-bin histograms, joint-valid covariance & Pearson correlation matrices<br/>• Double-precision band math (`+`, `-`, `×`, `÷`) & **`NormalizedDiff` $(A-B)/(A+B)$** with relative $10^{-12}$ zero-denominator guard and **NDVI / NDWI / NDBI** presets |
| **Radiometry & Spatial/Frequency Enhancement**<br/>`RasterRadiometry` · `RasterEnhancement` | • **Linear Radiometric Calibration** & **3-Row Streaming DEM Empirical C-Topographic Correction** (ENU surface normal dot-product $\cos i$ + illuminated OLS regression)<br/>• Min-Max, Percentile, StdDev stretch, **4096-Bin (12-bit) CDF Histogram Equalization**, Gaussian Specification $\mathcal{N}(127.5, 42.5^2)$<br/>• $3\times 3$ Mean/Gaussian/Sharpen/Median, $1\sim 15$ odd-order 2D True Convolution (valid-neighbor weight renormalization), Radix-2 **2D-FFT Spectrum & Gaussian Low-Pass** |
| **Geometric Registration & UAV Rectification**<br/>`RasterGeometry` | • Bidirectional 1st-order affine fit via coordinate standardization & **Modified Gram-Schmidt QR decomposition** (strict GCP vs independent Check Point separation)<br/>• `128×128` tiled inverse-mapping resampling (Nearest / Bilinear / **Bicubic Catmull-Rom**), **CRS Pre-Aligned Harris + ZNCC + RANSAC Auto-Registration**, **UAV Single-Image Collinearity Planar Coarse Rectification** |
| **Pansharpening Fusion & 12-Metric Evaluation**<br/>`RasterFusion` | • **6 Pansharpening Methods**: Correlation-Weighted, Brovey, Triangular IHS, Jacobi-PCA, **Streaming Gram-Matrix Orthogonal Gram-Schmidt** ($O((B+1)^2)$ scalar Gram matrix memory), and NNDiffuse<br/>• **12 Full-Resolution & Wald Reduced-Resolution Metrics**: Entropy, 16-level Joint Entropy, AG, Deviation Index, $CC_{\text{MS}}$, $CC_{\text{PAN}}$, SAM, ERGAS, UIQI, and Wald box-downsampled RMSE/SAM/ERGAS + unified-range CSV comparison |
| **Segmentation, Features, GLCM, Change & Classification**<br/>`Segmentation` · `Feature` · `Texture`<br/>`ChangeDetection` · `Classification` | • Iterative Threshold, Otsu, **Marker-Controlled Priority-Queue Gradient Watershed**; **Harris Corners**, **Canny + Normal-Form Hough Lines**; 4-orientation symmetric **Haralick GLCM** (`ASM`, `Contrast`, `IDM`, `Entropy`)<br/>• Bi-temporal Difference / Ratio / **Multi-Band CVA** + morphological opening + 8-connected minimum patch filter<br/>• Deterministic **K-Means**, **Ball & Hall Dynamic ISODATA**, Log-Sum-Exp full-covariance **GMM-EM**, polygon Ray-Casting ridge-regularized **Maximum Likelihood (MLC)**, **Bhattacharyya/JM Separability**, and **$O(D^2)$ Rank-1 Downdated LOO-CV** Confusion Matrix & Kappa |

---

## System Architecture

OpenRS Studio v2.0 isolates core geospatial I/O and OpenMP/ONNX/OGR numerical engines into standalone CMake static libraries with zero Qt Widget dependencies. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for sequence diagrams and concurrency invariants.

```mermaid
flowchart LR
    subgraph Core["openrs_core (src/core)"]
        D["RasterDocument<br/>Read-Only GDAL RAII & Palette/Quantile Render"]
        S["RasterStatistics<br/>Streaming Stats & Joint Covariance"]
        A["RasterArithmetic<br/>Band Math & NormalizedDiff"]
    end

    subgraph Alg["openrs_alg (src/alg + OpenMP + ONNX + OGR)"]
        R1["Radiometry · Enhancement · Geometry · Fusion<br/>C-Correction / 2D-FFT / QR Affine / 6-Method Fusion + 12 Metrics"]
        R2["Segmentation · Feature · GLCM · CVA · Classification<br/>Watershed / Harris-Hough / GLCM / GMM-EM / Rank-1 LOO-CV MLC"]
        R3["v2.0 AI · Vectorize · JSON Pipeline<br/>ONNX 2D-Hann Overlap-Tile / OGR Sieve+Polygonize / JSON DAG"]
    end

    subgraph Targets["Build Executables"]
        W["OpenRS-Studio v2.0<br/>Qt 6.8 Workstation + 300-DPI Cartography + CLI"]
        T["openrs_tests<br/>10 Self-Contained CTest Suites"]
        B["openrs_bench<br/>12-Workload OpenMP + ONNX + OGR Benchmark"]
    end

    Core --> Alg
    Alg --> W
    Alg --> T
    Alg --> B
    Core --> W
```

---

## Quantitative Multi-Core, ONNX & OGR Benchmarks (v2.0)

Measured via `openrs_bench` on synthetic multi-band GeoTIFF fixtures:

- **Hardware & Runtime**: 13th Gen Intel(R) Core(TM) i5-13500H (`1` Thread vs `16` Threads) ｜ Windows 11 ｜ MSVC 19.44 (Visual Studio 2022, C++17, `/O2 /openmp`) ｜ ONNX Runtime 1.20.1 ｜ GDAL/OGR 3.13.3 ｜ Qt 6.8.3
- **Methodology**: Times the **complete end-to-end file-level pipeline** (sequential GDAL `RasterIO` read + in-memory OpenMP / ONNX Runtime computation + LZW-compressed tiled GeoTIFF or OGR GeoJSON disk commit), reporting the median of timed runs after warm-up.

| Workload | Synthetic Dataset | 1-Thread (ms) | 16-Threads (ms) | End-to-End Speedup (`T1/TN`) | Throughput (MPixels/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Sliding-Window GLCM Texture (7×7, 32 Levels)** | `1024×1024×1 -> 4 Features` | 1569.4 | 341.9 | **4.59x** | 3.07 |
| **GMM-EM Clustering (K=4, 10 iters)** | `1024×1024×1 (Float32)` | 1085.6 | 283.5 | **3.83x** | 3.70 |
| **K-Means Clustering (K=6, 15 iters)** | `2048×2048×4 (Float32)` | 1964.1 | 624.9 | **3.14x** | 6.71 |
| **Spatial 3×3 Median Filter (All Bands)** | `2048×2048×4 (Float32)` | 2370.8 | 876.5 | **2.70x** | 4.79 |
| **ONNX Overlap-Tile AI Segmentation (Hann 128/32)** | `1024×1024×4 -> 4 Classes` | 969.9 | 362.9 | **2.67x** | 2.89 |
| **Spatial 5×5 Convolution (All Bands)** | `2048×2048×4 (Float32)` | 1922.4 | 777.0 | **2.47x** | 5.40 |
| **Pansharpening Fusion (Gram-Schmidt, 1:4)** | `512×512×4 MS + 2048×2048 Pan` | 2627.2 | 1203.2 | **2.18x** | 3.49 |
| **Pansharpening Fusion (PCA, 1:4)** | `512×512×4 MS + 2048×2048 Pan` | 2318.8 | 1109.9 | **2.09x** | 3.78 |
| **Maximum Likelihood (4 Classes, 4 Bands)** | `2048×2048×4 (Float32)` | 399.7 | 209.8 | **1.91x** | **19.99** |
| **CVA Change Detection (Otsu + Morphology)** | `2× 2048×2048×4 (Float32)` | 704.5 | 459.6 | **1.53x** | 9.13 |
| **Fusion Quality Evaluation (12 Metrics)** | `2048×2048×4 Fused vs MS/Pan` | 972.3 | 698.0 | **1.39x** | 6.01 |
| **OGR Sieve + Polygonization (GeoJSON + Area m²)** | `1024×1024×1 Thematic -> Polygons` | 84.1 | 84.1 | OGR C++ | **12.47** |

> **Summary**: Including full GeoTIFF/GeoJSON disk I/O overhead, OpenMP + ONNX multi-threading delivers up to **4.59x** end-to-end speedup (**2.59x** arithmetic mean across 11 parallel workloads), **19.99 MPixels/s** Maximum Likelihood throughput, **12.47 MPixels/s** OGR Sieve + GeoJSON polygonization, and **2.89 MPixels/s** overlap-tile Hann-blended ONNX inference.

---

## Quick Start with Bundled `samples/`

OpenRS Studio v2.0 ships with a compact (**1.95 MB** total) sample asset suite under [`samples/`](samples/README.md):
- **Standard GeoTIFF Rasters**: `multispectral_4band.tif` (`512×512×4` UTM 13N), `fusion_ms.tif` + `fusion_pan.tif` (`1:4` pansharpening pair), and `change_t1.tif` + `change_t2.tif` (bi-temporal reflectance pair).
- **Pre-Trained 4-Band ONNX Model**: `samples/models/landcover_4band_seg.onnx` (Opset 13 dynamic `H, W`, `< 80 KB`, segmenting *Water*, *Vegetation*, *Urban & Roads*, and *Bare Soil & Dry Land*).
- **Declarative JSON Pipelines**: `samples/pipelines/ai_landcover_vectorize.json` (ONNX semantic segmentation $\to$ OGR GeoJSON polygonization with `area_m2` stats) and `samples/pipelines/ndvi_otsu_vectorize.json` (NDVI $\to$ Otsu threshold $\to$ GeoJSON polygons).

```powershell
# 1. Auto-provision ONNX Runtime C++ 1.20.1 & build all Release targets in parallel
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Configuration Release

# 2. Launch the Dark GIS workstation with the 4-band sample & live spectral profile dock
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Spectral -Raster samples/multispectral_4band.tif

# 3. Execute a headless JSON AI + OGR Vectorization pipeline from the CLI
.\build\Release\OpenRS-Studio.exe --pipeline samples/pipelines/ai_landcover_vectorize.json `
  --input samples/multispectral_4band.tif --output-dir build/v2_output

# 4. Export a 300-DPI publication cartographic map with live GeoJSON polygon overlay
.\build\Release\OpenRS-Studio.exe --smoke --rgb --raster samples/multispectral_4band.tif `
  --overlay-vector build/v2_output/multispectral_4band_ai_landcover.geojson `
  --export-map build/v2_output/publication_map.png
```

---

## Building from Source & Running `10/10 CTest` Suites

### Prerequisites
- **C++17 Compiler** with OpenMP support (Windows: **Visual Studio 2022 MSVC x64**; Linux/macOS: GCC 11+ / Clang 14+)
- **CMake** `3.24+`
- **Qt 6** `6.5+` (`Qt6::Widgets`, verified on `Qt 6.8.3`)
- **GDAL / OGR** `3.4+` (with `PROJ` data directory, verified on `GDAL 3.13.3`)
- **ONNX Runtime C++ SDK** `v1.20.1` (automatically fetched via `scripts/setup_onnxruntime.ps1` into git-ignored `third_party/onnxruntime`, or supplied via `-DONNXRUNTIME_ROOT=...`)

```powershell
# Provision Microsoft ONNX Runtime C++ 1.20.1 SDK & configure with standard CMake
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_onnxruntime.ps1

cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/6.8.3/msvc2022_64" `
  -DGDAL_ROOT="C:/OSGeo4W" `
  -DOPENRS_ENABLE_OPENMP=ON `
  -DOPENRS_ENABLE_ONNXRUNTIME=ON

cmake --build build --config Release --parallel

# Run all 10 self-contained CTest regression suites (0 external dataset dependencies, < 2 seconds)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Test

# Reproduce the 12-workload OpenMP + ONNX + OGR benchmark report
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Bench -BenchOutput build/benchmark_results.md

# Bundle a standalone portable Windows distribution (dist/OpenRS-Studio)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\package_release.ps1 -Configuration Release
```

---

## Repository Structure

```text
OpenRS-Studio/
├── CMakeLists.txt                 # Modular CMake build (v2.0.0: core / alg / GUI / Tests / Bench)
├── CMakePresets.json              # Standard MSVC 2022 & Ninja configure/build/test presets
├── LICENSE                        # MIT License
├── .github/workflows/ci.yml       # GitHub Actions CI (auto-provisions ONNX/GDAL/Qt6 + 10/10 CTest)
├── src/
│   ├── core/                      # [openrs_core] Read-only GDAL RAII layer, streaming stats, band math & indices
│   ├── alg/                       # [openrs_alg]  12 quantitative remote sensing, ONNX AI, OGR & JSON pipeline modules
│   └── gui/                       # [OpenRS-Studio] Async tile canvas, themes, spectral plot, vector overlay & 300-DPI cartography
├── tests/
│   └── openrs_tests.cpp           # Self-contained synthetic GeoTIFF/ONNX/OGR CTest suite (10 test domains)
├── benchmarks/
│   └── openrs_bench.cpp           # 12-workload OpenMP + ONNX + OGR throughput & speedup benchmark CLI
├── samples/                       # Lightweight GeoTIFFs, 4-band ONNX model & JSON pipelines (< 2 MB)
├── scripts/                       # build.ps1 / run.ps1 / setup_onnxruntime.ps1 / package_release.ps1
└── docs/
    ├── ARCHITECTURE.md            # v2.0 architecture, async tile + LRU, ONNX color-phase tiling & OGR cartography
    ├── ALGORITHMS.md              # Mathematical & engineering reference for all 52 algorithms & engines
    └── images/                    # High-resolution workstation & 300-DPI publication cartographic visuals
```

---

## Documentation

- **[System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)**: Deep dive into the `RasterCanvas` async tile & vector overlay engine, `64 MB / 256-tile` LRU cache, ONNX checkerboard lock-free overlap-tile inference, `CartographicComposer` 300-DPI pipeline, and `OutputGuard` atomic commits.
- **[Algorithms Reference (`docs/ALGORITHMS.md`)](docs/ALGORITHMS.md)**: Complete mathematical formulations (including 2D Hann window blending, streaming Gram-Schmidt orthogonalization, Rank-1 LOO-CV, and geodesic area scaling) across all 7 domains.
- **[Sample Dataset, ONNX Model & JSON Pipelines (`samples/README.md`)](samples/README.md)**: Band wavelengths, ONNX tensor signatures, and headless pipeline CLI recipes.

---

## License

Released under the **[MIT License](LICENSE)**. Copyright © 2026 Yihui Dai.
