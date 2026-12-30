<div align="center">

# OpenRS Studio v2.0

**高性能多源遥感影像处理、AI 智能解译与出版级专题制图桌面工作站**  
*Modern C++17 Desktop Workstation for Quantitative Remote Sensing, Overlap-Tile ONNX AI Inference & GIS Cartography*

[![Version](https://img.shields.io/badge/Release-v2.0.0-2563EB)](CMakeLists.txt)
[![Language](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Qt](https://img.shields.io/badge/Qt-6.8-41CD52?logo=qt&logoColor=white)](https://www.qt.io/)
[![GDAL/OGR](https://img.shields.io/badge/GDAL%2FOGR-3.x-5CAE58?logo=osgeo&logoColor=white)](https://gdal.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.20_C%2B%2B-005CED?logo=onnx&logoColor=white)](src/alg/RasterAiInference.h)
[![OpenMP](https://img.shields.io/badge/OpenMP-Multi--Core-F7931E)](benchmarks/openrs_bench.cpp)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**简体中文** ｜ **[English Documentation (README_EN.md)](README_EN.md)** ｜ **[系统架构设计](docs/ARCHITECTURE.md)** ｜ **[算法数学参考](docs/ALGORITHMS.md)**

</div>

---

## 项目简介

**OpenRS Studio v2.0** 是一套基于 **C++17、Qt 6.8、GDAL/OGR 3.x、ONNX Runtime C++ SDK 与 OpenMP** 从底层自主构建的开源遥感影像定量分析、深度学习解译与 GIS 制图工作站。系统通过严格的分层静态库架构将异步桌面视图与纯数值计算内核解耦，打通了从**多波段原始影像浏览、辐射地形预处理、几何配准、6 方法全色锐化、C++ 原生重叠滑窗 AI 语义分割，到 OGR 图斑矢量化面积量算与 300-DPI 出版级专题制图**的端到端科研与生产闭环。

### v2.0 核心技术亮点

- **C++ ONNX Runtime 无缝重叠滑窗 AI 推理引擎**：内置镜像边界延拓、二维可分离汉宁窗（2D Hann Window）概率羽化消缝及**棋盘格分相无锁并行调度（Checkerboard Color-Phase Parallelism）**，随附四波段多光谱语义分割模型（`landcover_4band_seg.onnx`），同步输出带调色板专题分类图与像素级 Softmax 置信度栅格。
- **GDAL/OGR 栅格-矢量空间闭环与 300-DPI 出版级制图**：集成 `GDALSieveFilter` 碎斑滤除与 `GDALPolygonize` 拓扑矢量化（导出带平方米/公顷面积与周长属性的 **GeoJSON / Shapefile**），支持主画布实时叠加跨 CRS 矢量图斑轮廓与面积图例卡片，并可一键导出含**双线斑马坐标格网、指北针、动态公制比例尺与专题图例**的 300-DPI 学术出版级地图。
- **声明式 JSON 自动化流水线与无头批处理**：支持以变量模板（`${input}`、`${step.<id>.output}`）串联多步遥感、AI 分割与矢量化算子，既可在 GUI 可视化编排，也可通过 `--pipeline` / `--batch-dir` 在命令行全自动批处理。
- **流畅的大幅面异步瓦片与 50+ 底层定量算子**：`256 × 256` 视口中心优先异步瓦片渲染 + **64 MB / 256 块双预算 LRU 缓存**，支持 **Pro GIS 深色 / 工程浅色** 双主题、实时未拉伸像元光谱剖面仪与双图层卷帘对比（Swipe Split-View）；自实现涵盖流式 DEM 经验 C 地形校正、正交 QR 仿射配准、流式 Gram-Schmidt 全色锐化 + 12 项全分辨/Wald 评价、四方向滑动窗口 GLCM、Log-Sum-Exp 全协方差 GMM-EM 及 $O(D^2)$ 秩一降阶留一交叉验证最大似然分类。

---

## 工作站与出版级制图预览

### 300-DPI 出版级遥感 AI 语义分割与矢量专题地图直出 (`CartographicComposer`)
![300-DPI Publication Cartographic Map](docs/images/cartographic_thematic_map.png)

### 桌面工作站多场景交互画廊

| C++ ONNX 语义分割双图层卷帘对比与面积图例 | OGR GeoJSON 矢量图斑轮廓实时画布叠加（671 图斑） |
| :---: | :---: |
| ![ONNX AI Segmentation Swipe](docs/images/ai_onnx_segmentation_swipe.png) | ![Live OGR Vector Overlay](docs/images/vector_overlay_workstation.png) |
| **Pro GIS 深色工作站与实时像元光谱曲线** | **真彩色 RGB vs 归一化 NDVI 植被指数卷帘对比** |
| ![Pro GIS Dark Workstation](docs/images/workstation_dark.png) | ![NDVI Swipe Comparison](docs/images/swipe_comparison.png) |
| **1:4 流式 Gram-Schmidt 全色锐化前后卷帘对比** | **工程浅色主题与分层空间参考元数据检索** |
| ![Gram-Schmidt Pansharpening Swipe](docs/images/fusion_sample.png) | ![Light Theme Metadata Inspector](docs/images/workstation_light.png) |

---

## 核心功能矩阵

| 模块领域 | 核心技术特性与已实现算子（共 7 大领域 52 项） |
| :--- | :--- |
| **AI 智能语义分割 (v2.0)**<br/>`RasterAiInference` | • 原生集成 **Microsoft ONNX Runtime C++ 1.20**，支持任意 4D NCHW 动态/固定尺寸语义分割模型自动张量内省<br/>• **2D 可分离汉宁窗（Hann Window）重叠滑窗概率融合** + 镜像边界扩边，彻底消除大幅面分块推理拼接缝<br/>• **棋盘格分相无锁多核并行**，输出带 `GDALColorTable` 的分类 GeoTIFF 与可选 Float32 像素级置信度栅格，内置 4 波段地物分割模型 |
| **OGR 矢量化与出版级制图 (v2.0)**<br/>`RasterVectorize` · `CartographicComposer` | • **`GDALSieveFilter` 碎斑归并 + `GDALPolygonize` 拓扑矢量化**：一键导出标准 **GeoJSON / ESRI Shapefile**，自动计算投影平面或地理椭球平方米/公顷面积（`area_m2`）与周长（`perim_m`）<br/>• **跨 CRS 实时矢量叠加**：自动重投影并逆仿射变换至画布连续像元坐标，支持多边形轮廓描边与右下角半透明专题图例卡片<br/>• **300-DPI 出版级专题制图器**：双线黑白斑马图廓、四边 UTM/经纬度坐标格网刻度、矢量指北针、动态公制比例尺与空间元数据图例卡 |
| **JSON 声明式批处理流水线 (v2.0)**<br/>`PipelineEngine` | • 声明式 JSON 多算子拓扑编排，支持 `${input}`、`${output_dir}`、`${stem}`、`${prev_output}` 与跨步引用 `${step.<id>.output}`<br/>• 支持 GUI 可视化流水线编辑器及无头 CLI 单文件/整目录批处理（`--pipeline` / `--batch-dir`），记录分步墙钟耗时遥测 |
| **交互视图与可视化工作站**<br/>`src/gui/` · `RasterDocument` | • `256×256` 异步瓦片渲染、视口中心优先队列替换、64 MB / 256 块 LRU 缓存、多尺度旧瓦片无闪烁降级铺底<br/>• **Pro GIS 深色 / 工程浅色** 双主题实时切换、**实时像元光谱曲线**（支持锁定参考曲线对比 $\Delta$）、**双图层同步卷帘对比** |
| **多波段统计与光谱指数**<br/>`RasterStatistics` · `RasterArithmetic` | • 流式多波段描述统计：紧凑整型频数表单遍直方图 / 浮点双遍 256 级直方图、联合有效协方差阵与 Pearson 相关矩阵<br/>• 双精度波段四则代数（`+`, `-`, `×`, `÷`）与 **归一化差值算子 `NormalizedDiff` $(A-B)/(A+B)$**（NDVI / NDWI / NDBI 一键预设） |
| **辐射处理与空频域增强**<br/>`RasterRadiometry` · `RasterEnhancement` | • **传感器线性辐射定标** 与 **流式 3 行 DEM 经验 C 地形校正**（ENU 地表单位法向量点积求解 $\cos i$ + 受光在线线性回归）<br/>• 最小最大 / 百分比截断 / 标准差拉伸、**4096 箱（12-bit）CDF 直方图均衡化**、高斯直方图规定化 $\mathcal{N}(127.5, 42.5^2)$<br/>• $3\times 3$ 均值/高斯/锐化/中值滤波、$1\sim 15$ 阶奇数二维真卷积（缺测邻域动态重归一化）、基-2 **2D-FFT 频谱与频域高斯低通滤波** |
| **几何配准与无人机粗校正**<br/>`RasterGeometry` | • 控制点（GCP）与独立检查点（Check Points）严格隔离的双向仿射拟合（坐标标准化 + **修正 Gram-Schmidt QR 分解**）<br/>• `128×128` 分块反向映射重采样（最近邻 / 双线性 / **双三次 Catmull-Rom**）、**CRS 预对齐 + Harris + ZNCC + RANSAC 自动配准**、**无人机单像共线方程 UTM 平面粗正射校正** |
| **多源全色锐化与定量评价**<br/>`RasterFusion` | • **6 种像素级全色锐化**：相关系数自适应加权、Brovey、三角 IHS、Jacobi-PCA、**流式 Gram 矩阵正交化 Gram-Schmidt（常数级中间矩阵内存）**、NNDiffuse 各向异性扩散<br/>• **12 项全分辨率 + Wald 降分辨率定量指标**：信息熵、16 级联合熵、AG、偏差指数、$CC_{\text{MS}}$、$CC_{\text{PAN}}$、SAM、ERGAS、UIQI 及 Wald 退化 RMSE/SAM/ERGAS，支持统一量化口径横向对比 CSV 导出 |
| **分割、特征、纹理、变化检测与统计分类**<br/>`Segmentation` · `Feature` · `Texture`<br/>`ChangeDetection` · `Classification` | • 迭代阈值、Otsu、**标记控制优先队列梯度分水岭**；**Harris 角点**、**Canny + 标准法线式 Hough 直线**；四方向对称 **Haralick GLCM 二阶纹理**<br/>• 双时相差值 / 比值 / **CVA 变化向量分析** + 形态学开运算 + 8 连通最小图斑过滤<br/>• 确定性最远点 **K-Means**、动态分裂合并 **ISODATA**、Log-Sum-Exp 全协方差 **GMM-EM**、多边形射线法 ROI 自适应岭正则化 **最大似然分类（MLC）**、**Bhattacharyya/JM 可分离度**与 **$O(D^2)$ 秩一降阶留一交叉验证（LOO-CV）** 混淆矩阵 Kappa 评价 |

---

## 系统分层架构

OpenRS Studio v2.0 采用三层模块化 CMake 静态库设计，底层数据层与算法层零 GUI 控件依赖，详细架构图与并发安全协议请参阅 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

```mermaid
flowchart LR
    subgraph Core["openrs_core (src/core)"]
        D["RasterDocument<br/>只读 GDAL RAII / 调色板与分位数渲染"]
        S["RasterStatistics<br/>流式统计 / 联合协方差矩阵"]
        A["RasterArithmetic<br/>波段代数 / NormalizedDiff"]
    end

    subgraph Alg["openrs_alg (src/alg + OpenMP + ONNX + OGR)"]
        R1["Radiometry · Enhancement · Geometry · Fusion<br/>C 校正 / 2D-FFT / QR 仿射配准 / 6 方法融合 + 12 指标"]
        R2["Segmentation · Feature · GLCM · CVA · Classification<br/>分水岭 / Harris-Hough / GLCM / GMM-EM / 秩一 LOO-CV MLC"]
        R3["v2.0 AI · Vectorize · JSON Pipeline<br/>ONNX 2D-Hann 滑窗推理 / OGR Sieve+Polygonize / JSON 批处理"]
    end

    subgraph Targets["构建产物 (Executables)"]
        W["OpenRS-Studio v2.0<br/>Qt 6.8 工作站 + 300-DPI 制图 + 无头 CLI"]
        T["openrs_tests<br/>10 套自包含合成真值 CTest 回归"]
        B["openrs_bench<br/>12 负载 OpenMP + ONNX + OGR 基准"]
    end

    Core --> Alg
    Alg --> W
    Alg --> T
    Alg --> B
    Core --> W
```

---

## OpenMP 多核与 ONNX / OGR 性能基准 (v2.0)

以下数据由 `openrs_bench` 在真实硬件上实测生成（完整报告结构见 `build/benchmark_results.md`）：

- **测试平台**：13th Gen Intel(R) Core(TM) i5-13500H（`1` Thread vs `16` Threads）｜Windows 11｜MSVC 19.44 (VS 2022, C++17, `/O2 /openmp`)｜ONNX Runtime 1.20.1｜GDAL/OGR 3.13.3｜Qt 6.8.3
- **测试方法**：每项均测量**完整端到端文件级处理管线**（顺序 GDAL `RasterIO` 读盘 + 纯内存 OpenMP / ONNX Runtime 多核计算 + LZW 分块压缩 GeoTIFF 或 OGR GeoJSON 原子落盘），预热后取多次运行墙钟耗时中位数。

| 算法工作负载 (Workload) | 测试数据集规格 | 单线程 1T (ms) | 16 线程 16T (ms) | 端到端加速比 (`T1/TN`) | 端到端吞吐率 (MPixels/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **滑动窗口 GLCM 二阶纹理 (7×7, 32 级)** | `1024×1024×1 -> 4 波段` | 1569.4 | 341.9 | **4.59x** | 3.07 |
| **全协方差 GMM-EM 聚类 (K=4, 10 轮)** | `1024×1024×1 (Float32)` | 1085.6 | 283.5 | **3.83x** | 3.70 |
| **K-Means 非监督聚类 (K=6, 15 轮)** | `2048×2048×4 (Float32)` | 1964.1 | 624.9 | **3.14x** | 6.71 |
| **空域 3×3 中值滤波 (全波段)** | `2048×2048×4 (Float32)` | 2370.8 | 876.5 | **2.70x** | 4.79 |
| **ONNX 重叠滑窗 AI 语义分割 (Hann 128/32)** | `1024×1024×4 -> 4 类` | 969.9 | 362.9 | **2.67x** | 2.89 |
| **空域 5×5 二维真卷积 (全波段)** | `2048×2048×4 (Float32)` | 1922.4 | 777.0 | **2.47x** | 5.40 |
| **Gram-Schmidt 流式正交全色锐化 (1:4)** | `512×512×4 MS + 2048×2048 Pan` | 2627.2 | 1203.2 | **2.18x** | 3.49 |
| **PCA 主成分全色锐化融合 (1:4)** | `512×512×4 MS + 2048×2048 Pan` | 2318.8 | 1109.9 | **2.09x** | 3.78 |
| **高斯最大似然监督分类 (4 类, 4 波段)** | `2048×2048×4 (Float32)` | 399.7 | 209.8 | **1.91x** | **19.99** |
| **CVA 变化向量分析 (Otsu + 形态学滤波)** | `2× 2048×2048×4 (Float32)` | 704.5 | 459.6 | **1.53x** | 9.13 |
| **融合质量定量评价 (12 项全分辨+Wald)** | `2048×2048×4 Fused vs MS/Pan` | 972.3 | 698.0 | **1.39x** | 6.01 |
| **OGR Sieve 滤斑 + GeoJSON 矢量化面积量算** | `1024×1024×1 分类图 -> 多边形` | 84.1 | 84.1 | OGR C++ | **12.47** |

> **性能摘要**：端到端含磁盘 LZW/GeoJSON 读写下，计算密集型算子最高取得 **4.59x** 多核加速（11 项并行算子平均加速 **2.59x**）；4 波段最大似然分类吞吐率达 **19.99 MPixels/s**，OGR 图斑筛滤矢量化吞吐率达 **12.47 MPixels/s**，C++ ONNX 2D-Hann 重叠滑窗推理吞吐率达 **2.89 MPixels/s**。

---

## 快速开始与内置示例资产 (`samples/`)

仓库内置总体积仅 **1.95 MB** 的开箱即用资产包（详见 **[samples/README.md](samples/README.md)**）：
- **标准 GeoTIFF 遥感影像**：`multispectral_4band.tif`（`512×512×4` UTM 13N 多光谱）、`fusion_ms.tif` + `fusion_pan.tif`（`1:4` 全色锐化影像对）、`change_t1.tif` + `change_t2.tif`（双时相反射率变化检测影像对）。
- **四波段地物语义分割 ONNX 模型**：`samples/models/landcover_4band_seg.onnx`（Opset 13 动态空间轴，`< 80 KB`，划分水体 / 植被 / 建筑道路 / 裸地干草四类）。
- **声明式 JSON 自动化流水线模板**：`samples/pipelines/ai_landcover_vectorize.json`（ONNX 语义分割 $\to$ OGR GeoJSON 矢量化与面积统计）及 `samples/pipelines/ndvi_otsu_vectorize.json`（NDVI $\to$ Otsu 植被提取 $\to$ GeoJSON 矢量化）。

```powershell
# 1. 一键自动配置 Microsoft ONNX Runtime C++ SDK 并并行编译 Release 全目标
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Configuration Release

# 2. 启动深色工作站并加载多光谱示例与实时像元光谱曲线面板
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Spectral -Raster samples/multispectral_4band.tif

# 3. 命令行无头执行 JSON 自动化流水线（一键完成 ONNX 语义分割 + 置信度图 + GeoJSON 矢量化面积统计）
.\build\Release\OpenRS-Studio.exe --pipeline samples/pipelines/ai_landcover_vectorize.json `
  --input samples/multispectral_4band.tif --output-dir build/v2_output

# 4. 命令行一键叠加 GeoJSON 矢量图斑并导出 300-DPI 出版级专题地图
.\build\Release\OpenRS-Studio.exe --smoke --rgb --raster samples/multispectral_4band.tif `
  --overlay-vector build/v2_output/multispectral_4band_ai_landcover.geojson `
  --export-map build/v2_output/publication_map.png
```

---

## 编译构建、10 套 `CTest` 回归验证与便携打包

### 环境依赖
- **编译器**：支持 C++17 与 OpenMP（Windows: **Visual Studio 2022 MSVC x64**；Linux/macOS: GCC 11+ / Clang 14+）
- **CMake**：`3.24+`
- **Qt 6**：`Qt 6.5+`（`Qt6::Widgets`，已验证 `Qt 6.8.3`）
- **GDAL / OGR**：`GDAL 3.4+`（含 `PROJ` 数据目录，支持 OSGeo4W / conda-forge / vcpkg）
- **ONNX Runtime C++ SDK**：`v1.20.1`（由 `scripts/setup_onnxruntime.ps1` 自动按需拉取官方 NuGet 原生包至 `third_party/onnxruntime`，亦可通过 `-DONNXRUNTIME_ROOT=...` 指定外部路径或 `-DOPENRS_ENABLE_ONNXRUNTIME=OFF` 关闭）

### 标准 CMake 构建与 10/10 `CTest` 自动化测试

```powershell
# 拉取官方 ONNX Runtime C++ 1.20.1 SDK 并使用标准 CMake 配置构建
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_onnxruntime.ps1

cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/6.8.3/msvc2022_64" `
  -DGDAL_ROOT="C:/OSGeo4W" `
  -DOPENRS_ENABLE_OPENMP=ON `
  -DOPENRS_ENABLE_ONNXRUNTIME=ON

cmake --build build --config Release --parallel

# 运行全部 10 套自包含 CTest 回归套件（零外部数据集依赖，耗时 < 2 秒）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Test

# 运行 12 负载 OpenMP + ONNX + OGR 性能基准测试
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Bench -BenchOutput build/benchmark_results.md

# 生成含 Qt6、GDAL/PROJ、ONNX Runtime、示例模型与流水线的独立免安装发行包 (dist/OpenRS-Studio)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\package_release.ps1 -Configuration Release
```

---

## 仓库目录结构

```text
OpenRS-Studio/
├── CMakeLists.txt                 # 模块化 CMake 构建定义 (v2.0.0: core / alg / GUI / Tests / Bench)
├── CMakePresets.json              # MSVC 2022 与 Ninja 标准构建预设
├── LICENSE                        # MIT 开源许可证
├── .github/workflows/ci.yml       # GitHub Actions 云端自动配置 ONNX/GDAL/Qt6 编译与 10/10 CTest 流水线
├── src/
│   ├── core/                      # [openrs_core] 只读 GDAL RAII 数据层、流式统计、波段代数与光谱指数
│   ├── alg/                       # [openrs_alg]  12 大定量遥感、ONNX AI 推理、OGR 矢量化与 JSON 流水线模块
│   └── gui/                       # [OpenRS-Studio] 异步瓦片画布、双主题、光谱曲线、卷帘、矢量叠加与 300-DPI 制图器
├── tests/
│   └── openrs_tests.cpp           # 自包含合成栅格/ONNX/OGR CTest 回归测试套件 (10 大测试域)
├── benchmarks/
│   └── openrs_bench.cpp           # 12 负载 OpenMP + ONNX + OGR 多核吞吐率与加速比基准测试工具
├── samples/                       # 轻量级 GeoTIFF 数据、四波段 ONNX 模型与 JSON 流水线模板 (< 2 MB)
├── scripts/                       # build.ps1 / run.ps1 / setup_onnxruntime.ps1 / package_release.ps1
└── docs/
    ├── ARCHITECTURE.md            # v2.0 分层架构、异步瓦片 LRU、ONNX 棋盘格滑窗、OGR 制图与数据安全文档
    ├── ALGORITHMS.md              # 全库 7 大领域 52 项遥感/AI/GIS 算子数学公式与工程参考手册
    └── images/                    # 工作站与 300-DPI 出版级专题制图实机渲染截图集
```

---

## 技术文档导航

- **[系统架构设计 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)**：深入了解 `RasterCanvas` 异步瓦片与预投影矢量叠加、`64 MB / 256 块` LRU 缓存、ONNX 棋盘格无锁重叠滑窗推理、`CartographicComposer` 300-DPI 制图管线与 `OutputGuard` 事务级原子提交。
- **[算法数学与工程参考 (`docs/ALGORITHMS.md`)](docs/ALGORITHMS.md)**：查阅全库 7 大领域 52 项算子（含 2D Hann 滑窗融合公式、流式 Gram-Schmidt 正交化、秩一降阶 LOO-CV 与椭球面积换算）的完整数学推导。
- **[示例数据集、模型与流水线手册 (`samples/README.md`)](samples/README.md)**：查看内置多光谱栅格、四波段 ONNX 语义分割模型张量签名及 JSON 批处理模板说明。

---

## 开源许可 (License)

本项目基于 **[MIT License](LICENSE)** 开源发布。Copyright © 2026 Yihui Dai.
