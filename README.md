<div align="center">

# OpenRS Studio

**高性能多源遥感影像处理与定量分析桌面工作站**  
*Modern C++17 Desktop Workstation & Quantitative Algorithm Suite for Multi-Source Remote Sensing Imagery*

[![Language](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Qt](https://img.shields.io/badge/Qt-6.8-41CD52?logo=qt&logoColor=white)](https://www.qt.io/)
[![GDAL](https://img.shields.io/badge/GDAL-3.x-5CAE58?logo=osgeo&logoColor=white)](https://gdal.org/)
[![OpenMP](https://img.shields.io/badge/OpenMP-Multi--Core-F7931E)](benchmarks/openrs_bench.cpp)
[![CMake](https://img.shields.io/badge/CMake-3.24%2B-064F8C?logo=cmake&logoColor=white)](CMakePresets.json)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**简体中文** ｜ **[English Documentation (README_EN.md)](README_EN.md)** ｜ **[系统架构设计](docs/ARCHITECTURE.md)** ｜ **[算法数学参考](docs/ALGORITHMS.md)**

</div>

---

## 项目简介

**OpenRS Studio** 是一套基于 **C++17、Qt 6.8、GDAL 3.x 与 OpenMP** 从底层自主构建的开源遥感影像处理与定量分析工作站。系统将交互式桌面视图与纯数值计算内核彻底解耦，提供从**多波段异步瓦片浏览、实时光谱剖面探针、双图层同步卷帘对比**，到**辐射地形校正、亚像元几何配准、6 方法全色锐化与 12 项定量评价、特征/纹理提取、双时相变化检测及多元统计分类**的完整闭环能力。

- **流畅的大幅面交互引擎**：内置 `256 × 256` 自适应网格切分、单后台独立句柄异步瓦片渲染、视口中心优先队列调度与 **64 MB / 256 块双预算 LRU 缓存**，支持 **Pro GIS 深色 / 工程浅色** 一键切换与双图层卷帘对比（Swipe Split-View）。
- **40+ 底层自实现定量遥感算子**：不依赖重型黑盒视觉库，手写涵盖基-2 2D-FFT、修正 Gram-Schmidt QR 仿射拟合、流式 DEM 经验 C 地形校正、流式 Gram 矩阵正交全色锐化、Wald 一致性定量评价、四方向滑动窗口 GLCM、Log-Sum-Exp 全协方差 GMM-EM 与秩一降阶留一交叉验证（Rank-1 LOO-CV）等核心算法。
- **读写分离的 OpenMP 多核加速**：严格遵循 GDAL 线程安全契约，采用“顺序块 `RasterIO` 读入 $\to$ 纯内存无锁归约 OpenMP 并行计算 $\to$ LZW 分块压缩原子写盘”流水线，在 13 代酷睿 i5-13500H 上实现端到端文件级最高 **4.26x** 加速与 **17.85 MPixels/s** 分类吞吐率。
- **事务级地理数据安全**：全链路只读源保护（`GDAL_OF_READONLY`）、`OutputGuard` RAII 同目录临时文件原子提交（异常或中途取消零半成品残留）、三源缺测掩膜（`NaN` / `NoData` / `GDAL Mask`）一致性传播及 CRS / GeoTransform / RPC 无损继承。

---

## 工作站界面预览

| Pro GIS 深色工作站与实时像元光谱曲线 | 双图层卷帘对比（真彩色 RGB vs 归一化 NDVI 指数） |
| :---: | :---: |
| ![Pro GIS Dark Workstation](docs/images/workstation_dark.png) | ![Dual-Layer Swipe Comparison](docs/images/swipe_comparison.png) |
| **1:4 流式 Gram-Schmidt 全色锐化前后卷帘对比** | **工程浅色主题与分层空间参考元数据检索** |
| ![Gram-Schmidt Pansharpening Swipe](docs/images/fusion_sample.png) | ![Light Theme Metadata Inspector](docs/images/workstation_light.png) |

---

## 核心功能矩阵

| 模块领域 | 核心技术特性与已实现算子 |
| :--- | :--- |
| **交互视图与可视化工作站**<br/>`src/gui/` · `src/core/RasterDocument` | • `256×256` 异步瓦片渲染、视口中心优先队列、64 MB / 256 块 LRU 缓存、多尺度旧瓦片无闪烁降级铺底<br/>• **双主题引擎**：Pro GIS 深色遥感主题（低偏色炭黑视口）与工程浅色主题实时切换<br/>• **实时像元光谱曲线（Spectral Profile）**：读取未拉伸原始物理量 DN，支持锁定参考像元曲线实时对比差值 $\Delta$<br/>• **双图层卷帘对比（Swipe Split-View）**：同步仿射屏幕坐标裁剪，矢量抗锯齿可拖拽分割条<br/>• 灰度 / 任意三波段 RGB 合成 / 5 锚点彩虹伪彩色显示（`2%–98%` 抽样分位数自动拉伸）、外部 `.ovr` 金字塔构建 |
| **多波段统计与光谱指数**<br/>`RasterStatistics` · `RasterArithmetic` | • 逐行流式多波段描述统计：整型频数表单遍直方图 / 浮点双遍 256 级直方图、联合有效协方差阵与 Pearson 相关矩阵<br/>• 双精度波段四则代数（`+`, `-`, `×`, `÷`）与 **归一化差值算子 `NormalizedDiff` $(A-B)/(A+B)$**（内置 NDVI / NDWI / NDBI 一键预设与相对 $10^{-12}$ 零分母保护） |
| **辐射处理与空频域增强**<br/>`RasterRadiometry` · `RasterEnhancement` | • **传感器线性辐射定标**（$L = \text{gain}\cdot\text{DN} + \text{offset}$）与 **流式 3 行 DEM 经验 C 地形校正**（ENU 地表法向量点积求解 $\cos i$ + 受光在线线性回归）<br/>• 最小最大 / 百分比截断 / 标准差拉伸、**4096 箱（12-bit）CDF 直方图均衡化**、高斯直方图规定化 $\mathcal{N}(127.5, 42.5^2)$<br/>• $3\times 3$ 均值、高斯、拉普拉斯锐化、中值滤波、$1\sim 15$ 阶奇数二维真卷积（缺测邻域动态权重重归一化）<br/>• 自实现基-2 Cooley-Tukey **2D-FFT 居中对数幅度谱** 与 **频域高斯低通滤波** |
| **几何配准与无人机粗校正**<br/>`RasterGeometry` | • 控制点（GCP）与独立检查点（Check Points）严格分离的双向一阶仿射拟合（坐标标准化 + **修正 Gram-Schmidt QR 分解**）<br/>• `128×128` 分块反向映射重采样：最近邻、双线性、**双三次 Catmull-Rom（$a=-0.5$）** 插值<br/>• **自动配准流水线**：跨投影 CRS 空间参考预对齐 $\to$ Harris 角点 $\to$ 局部 ZNCC 模板匹配 $\to$ 双向一致性校验 $\to$ 仿射 RANSAC 提纯<br/>• **无人机单像共线方程粗正射校正**：POS 解析、WGS84 自动 UTM 分带投影、$R_z(\kappa)R_y(\phi)R_x(\omega)$ 视线平面反投重采样 |
| **多源全色锐化与定量评价**<br/>`RasterFusion` | • **6 种像素级全色锐化算法**：相关系数自适应加权（Weighted）、Brovey、三角 IHS（支持多波段扩展）、Jacobi-PCA、**流式 Gram 矩阵正交化 Gram-Schmidt（免驻留全图正交分量）**、NNDiffuse 各向异性邻域扩散<br/>• 分位数 CDF 直方图匹配与线性矩分量匹配，`64` 行流式分块融合<br/>• **12 项全分辨率 + Wald 降分辨率定量评价**：信息熵、16 级联合熵、平均梯度（AG）、偏差指数、$CC_{\text{MS}}$、$CC_{\text{PAN}}$、光谱角（SAM）、ERGAS、UIQI，以及 Wald $r\times r$ 块平均退化 RMSE / SAM / ERGAS；支持统一量化口径的多方法横向对比 CSV 导出 |
| **分割、特征、纹理与变化检测**<br/>`RasterSegmentation` · `RasterFeature`<br/>`RasterTexture` · `RasterChangeDetection` | • **图像分割**：迭代最优阈值、Otsu 最大类间方差、**标记控制优先队列梯度分水岭**（自动低梯度种子抑制过分割）<br/>• **几何特征提取**：可分离高斯结构张量 **Harris 角点检测**（`.corners.csv`）、四方向 NMS 双阈值滞后 **Canny + 标准法线式 Hough 直线检测**（`.lines.csv`）<br/>• **局部二阶纹理**：滑动窗口四方向对称化 **Haralick GLCM**（同步输出 ASM、Contrast、IDM、Entropy 四波段 Float32 GeoTIFF）<br/>• **双时相变化检测**：差值法 / 比值法 / **多波段变化向量分析（CVA）** + Otsu/统计/人工阈值 + 二值形态学开运算 + 8 连通最小图斑过滤 + RGB 高亮叠加 |
| **统计分类与交叉验证评价**<br/>`RasterClassification` | • **非监督聚类**（确定性最远点初始化 + 规范化类别排序）：**K-Means**、**Ball & Hall 动态分裂/合并 ISODATA**、**全协方差 GMM-EM**（Log-Sum-Exp E 步 + 移位中心无抵消单遍 M 步 + MAP 划分）<br/>• **监督分类**：任意凸/凹多边形射线法（Ray Casting）与矩形 ROI 采样、自适应对角岭正则化 **高斯最大似然分类（MLC）**<br/>• **样本可分离度与快速精度验证**：两两 **Bhattacharyya 距离与 JM 距离矩阵**、**精确秩一降阶留一交叉验证（Rank-1 Downdated LOO-CV）**、混淆矩阵与 OA / PA / UA / Kappa 报告 |

---

## 系统分层架构

OpenRS Studio 通过三层模块化 CMake 静态库将底层栅格 I/O、多核算法算子与 Qt 桌面交互严格解耦，使得 `openrs_tests` 与 `openrs_bench` 无需依赖任何 GUI 窗口即可独立运行。完整设计细节请参阅 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

```mermaid
flowchart LR
    subgraph Core["openrs_core (src/core)"]
        D["RasterDocument<br/>只读 GDAL RAII / 预览拉伸"]
        S["RasterStatistics<br/>流式统计 / 协方差矩阵"]
        A["RasterArithmetic<br/>波段代数 / NormalizedDiff"]
    end

    subgraph Alg["openrs_alg (src/alg + OpenMP)"]
        R1["Radiometry & Enhancement<br/>定标 / C 校正 / 卷积 / 2D-FFT"]
        R2["Geometry & Pansharpening<br/>QR 仿射 / 自动配准 / 6 方法融合 + 12 指标"]
        R3["Vision & Classification<br/>分水岭 / Harris-Hough / GLCM / CVA / GMM / MLC"]
    end

    subgraph Targets["构建产物 (Executables)"]
        W["OpenRS-Studio<br/>Qt 6.8 异步瓦片工作站"]
        T["openrs_tests<br/>7 套合成真值 CTest 回归"]
        B["openrs_bench<br/>OpenMP 多核吞吐率基准"]
    end

    Core --> Alg
    Alg --> W
    Alg --> T
    Alg --> B
    Core --> W
```

---

## OpenMP 多核并行性能基准

以下数据由内置基准测试程序 `openrs_bench` 在真实硬件上实测生成：

- **测试平台**：13th Gen Intel(R) Core(TM) i5-13500H（`1` Thread vs `16` Threads）｜Windows 11｜MSVC 19.44 (Visual Studio 2022, C++17, `/O2 /openmp`)｜GDAL 3.13.3｜Qt 6.8.3
- **测试方法**：每项负载均测量**完整的端到端文件级 GeoTIFF 处理管线**（包含顺序 GDAL `RasterIO` 磁盘读取、纯内存 OpenMP 多核数值计算以及 LZW 分块压缩 GeoTIFF 原子提交落盘），经预热后取多次运行墙钟耗时中位数。

| 算法工作负载 (Workload) | 测试数据集规格 | 单线程 1T (ms) | 16 线程 16T (ms) | 端到端加速比 (`T1/TN`) | 端到端吞吐率 (MPixels/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **滑动窗口 GLCM 二阶纹理 (7×7, 32 级)** | `1024×1024×1 -> 4 波段` | 1887.2 | 443.2 | **4.26x** | 2.37 |
| **全协方差 GMM-EM 聚类 (K=4, 10 轮)** | `1024×1024×1 (Float32)` | 1202.9 | 305.7 | **3.94x** | 3.43 |
| **K-Means 非监督聚类 (K=6, 15 轮)** | `2048×2048×4 (Float32)` | 2253.5 | 696.0 | **3.24x** | 6.03 |
| **空域 3×3 中值滤波 (全波段)** | `2048×2048×4 (Float32)` | 3094.3 | 1075.5 | **2.88x** | 3.90 |
| **PCA 主成分全色锐化融合 (1:4)** | `512×512×4 MS + 2048×2048 Pan` | 3095.2 | 1262.0 | **2.45x** | 3.32 |
| **Gram-Schmidt 流式正交全色锐化 (1:4)** | `512×512×4 MS + 2048×2048 Pan` | 3301.8 | 1367.4 | **2.41x** | 3.07 |
| **空域 5×5 二维真卷积 (全波段)** | `2048×2048×4 (Float32)` | 2002.7 | 877.8 | **2.28x** | 4.78 |
| **高斯最大似然监督分类 (4 类, 4 波段)** | `2048×2048×4 (Float32)` | 465.0 | 235.0 | **1.98x** | **17.85** |
| **CVA 变化向量分析 (Otsu + 形态学滤波)** | `2× 2048×2048×4 (Float32)` | 874.2 | 510.9 | **1.71x** | 8.21 |
| **融合质量定量评价 (12 项全分辨+Wald)** | `2048×2048×4 Fused vs MS/Pan` | 1226.9 | 754.8 | **1.63x** | 5.56 |

> **性能摘要**：在包含完整 GeoTIFF 解码与 LZW 压缩写盘 I/O 开销的端到端测试中，计算密集型算子最高取得 **4.26x** 加速，10 项全流程平均加速 **2.68x**，4 波段最大似然分类端到端吞吐率高达 **17.85 MPixels/s**。

---

## 快速体验与内置示例数据 (`samples/`)

仓库随附一套总大小仅 **1.84 MB** 的标准 LZW 压缩 GeoTIFF 遥感示例数据集（详见 **[samples/README.md](samples/README.md)**），克隆构建后无需下载外部大文件即可开箱验证全部功能：

- `samples/multispectral_4band.tif`（`512×512×4`，`UInt16`，`EPSG:32613` UTM 13N）：含水体、植被、道路与城区的 4 波段（蓝/绿/红/近红外）多光谱影像，适合测试真假彩色合成、实时像元光谱曲线、NDVI/NDWI 光谱指数、空频域滤波、分割与监督/非监督分类。
- `samples/fusion_ms.tif`（`128×128×4`，`2.8 m`）+ `samples/fusion_pan.tif`（`512×512×1`，`0.7 m`）：严格同地理范围配准的 `1:4` 多光谱与全色影像对，用于体验 6 种全色锐化融合、12 项定量指标横向对比与双图层卷帘检视。
- `samples/change_t1.tif` + `samples/change_t2.tif`（`256×256×4`，`EPSG:32720`）：双时相同名配准地表反射率影像对，用于体验 CVA 变化向量分析、Otsu 自动阈值与最小图斑过滤。

```powershell
# 1. 一键配置并并行编译 Release 版本（自动探测 VS 2022、Qt6 与 OSGeo4W GDAL）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Configuration Release

# 2. 启动深色遥感工作站并默认加载 4 波段多光谱示例与光谱剖面面板
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Spectral -Raster samples/multispectral_4band.tif

# 3. 以双图层卷帘对比模式启动（对比两期影像或融合前后结果）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Theme dark -Rgb -Raster samples/change_t1.tif -SwipeRaster samples/change_t2.tif
```

---

## 编译构建、测试与打包指南

### 环境依赖
- **C++ 编译器**：支持 C++17 与 OpenMP 的现代编译器（Windows 推荐 **MSVC 2022 x64**；Linux/macOS 支持 GCC 11+ / Clang 14+）
- **CMake**：`3.24` 及以上
- **Qt 6**：`Qt 6.5+`（需 `Qt6::Widgets` 模块，推荐 `Qt 6.8`）
- **GDAL**：`GDAL 3.4+`（含 `PROJ` 空间参考数据目录）

### 方式一：使用标准 CMake + OSGeo4W / Conda / vcpkg 构建

```powershell
# 示例 A：Windows MSVC + OSGeo4W GDAL + 本地 Qt6 SDK
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/6.8.3/msvc2022_64" `
  -DGDAL_ROOT="C:/OSGeo4W" `
  -DOPENRS_ENABLE_OPENMP=ON

cmake --build build --config Release --parallel

# 示例 B：使用 CMake Presets 与 vcpkg / conda-forge 工具链
cmake --preset windows-msvc -DCMAKE_PREFIX_PATH="<your-qt6-and-gdal-prefix>"
cmake --build --preset windows-release
```

### 方式二：运行 `CTest` 自动化回归测试与多核性能基准

`openrs_tests` 在临时沙箱中动态合成具有精确解析真值的多波段 GeoTIFF 与 DEM 夹具，**不依赖任何外部数据集**即可在本地或云端 CI 完成 7 大领域算法精度断言：

```powershell
# 运行全部 7 套 CTest 回归测试（文档/统计、波段代数/NDVI、增强/辐射C校正、几何配准、6方法融合、分割/特征/GLCM/CVA、分类/JM/Kappa）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Test

# 或直接使用 CTest 命令
ctest --test-dir build -C Release --output-on-failure

# 运行 OpenMP 单核 vs 多核基准测试并导出 Markdown 报告
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Bench -BenchOutput build/benchmark_results.md

# 无头模式（Offscreen）自动化渲染冒烟自检与 1440x900 截图导出
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Smoke -Theme dark -Rgb -Spectral `
  -Raster samples/multispectral_4band.tif -Screenshot build/smoke_dark.png
```

### 方式三：生成独立可分发桌面发行包

```powershell
# 自动调用 windeployqt 并打包所需 GDAL/PROJ 运行时 DLL 与数据目录至 dist/OpenRS-Studio
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\package_release.ps1 -Configuration Release
```

---

## 仓库目录结构

```text
OpenRS-Studio/
├── CMakeLists.txt                 # 模块化 CMake 构建定义 (openrs_core / openrs_alg / GUI / Tests / Bench)
├── CMakePresets.json              # MSVC 2022 与 Ninja 标准构建预设
├── LICENSE                        # MIT 开源许可证
├── .github/workflows/ci.yml       # GitHub Actions 自动化编译与 CTest 持续集成流水线
├── src/
│   ├── core/                      # [openrs_core] 只读 GDAL 数据层、流式多波段统计、波段代数与光谱指数
│   ├── alg/                       # [openrs_alg]  9 大定量遥感算法模块 (OpenMP 多核并行加速)
│   └── gui/                       # [OpenRS-Studio] Qt 6 异步瓦片画布、双主题引擎、光谱曲线、卷帘对比与对话框
├── tests/
│   └── openrs_tests.cpp           # 自包含合成栅格 CTest 回归测试套件 (7 大测试域)
├── benchmarks/
│   └── openrs_bench.cpp           # OpenMP 单线程 vs 多线程吞吐率与加速比基准测试工具
├── samples/                       # 轻量级标准 GeoTIFF 示例数据集 (< 2 MB) 与体验说明
├── scripts/                       # build.ps1 / run.ps1 / package_release.ps1 自动化工程脚本
└── docs/
    ├── ARCHITECTURE.md            # 分层架构、异步瓦片 + LRU 缓存、GDAL RAII 数据安全与 OpenMP 设计文档
    ├── ALGORITHMS.md              # 全库 47 项遥感算法数学公式、数值稳定性与工程边界参考手册
    └── images/                    # 工作站实机渲染截图集
```

---

## 技术文档导航

- **[系统架构设计 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)**：深入了解 `RasterCanvas` 异步瓦片调度状态机、`64 MB / 256 块` 双预算 LRU 淘汰策略、`OutputGuard` 事务级原子提交、三源缺测像元传播规则及 OpenMP 无锁归约设计。
- **[遥感算法数学与工程参考 (`docs/ALGORITHMS.md`)](docs/ALGORITHMS.md)**：查阅全库 6 大领域全部算子的完整数学推导、矩阵正则化策略与定量评价指标公式。
- **[示例数据集手册 (`samples/README.md`)](samples/README.md)**：查看内置多光谱、全色锐化与双时相变化检测标准 GeoTIFF 数据的波段波长与空间参考说明。

---

## 开源许可 (License)

本项目基于 **[MIT License](LICENSE)** 开源发布。Copyright © 2026 Yihui Dai.
