# OpenRS Studio 系统架构设计 (System Architecture)

本文档阐述 **OpenRS Studio** 的分层软件架构、大尺度栅格异步瓦片渲染与双预算 LRU 缓存机制、GDAL 资源管理与事务级数据安全模型，以及基于读写-计算分离的 OpenMP 多核并行加速策略。

---

## 1. 架构设计哲学

遥感影像处理桌面工作站在工程落地中通常面临三大核心矛盾：

1. **超大栅格磁盘 I/O 与 GUI 帧率响应的矛盾**：多波段卫星或航测 GeoTIFF 动辄数千万至数亿像元，若在主界面线程直接执行全图读取或同步拉伸渲染，将直接冻结事件循环。
2. **底层 C 地理空间库状态机与多线程并发计算的矛盾**：`GDALDataset` 与 `GDALRasterBand` 内部维护非线程安全的块缓存（Block Cache）与 TIFF 条带/瓦片解码状态，跨线程共享句柄并发调用 `RasterIO` 极易引发内存越界或解码损坏。
3. **复杂浮点科学计算与原始地理数据完整性的矛盾**：遥感影像普遍携带 `NoData` 哨兵值、GDAL 掩膜波段、`NaN/Inf` 缺测值以及严格的仿射地理变换（GeoTransform）和空间参考（CRS），任何隐式覆写、半成品残留或缺测值污染都会破坏定量遥感分析链条。

围绕上述挑战，OpenRS Studio 采用 **C++17 + Qt 6.8 + GDAL 3.x + OpenMP** 构建了严格解耦的三层静态库与工作站架构。

```mermaid
flowchart TB
    subgraph Apps["可执行目标层 (Executables)"]
        GUI["OpenRS-Studio<br/>Qt 6.8 桌面工作站 & 无头冒烟截图引擎"]
        TEST["openrs_tests<br/>自包含合成栅格 CTest 回归测试套件"]
        BENCH["openrs_bench<br/>OpenMP 多核吞吐率与加速比基准测试"]
    end

    subgraph GUILayer["交互视图与主题层 (src/gui)"]
        MW["MainWindow<br/>多停靠面板编排 / 异步任务生命周期管理"]
        RC["RasterCanvas<br/>256x256 异步瓦片渲染 / LRU 缓存 / 双图层卷帘对比"]
        SP["SpectralProfileWidget<br/>实时悬停与锁定参考像元光谱曲线"]
        TM["ThemeManager<br/>Pro GIS 深色 / 工程浅色双主题调色板引擎"]
        DLG["模块化参数对话框组<br/>增强 / 辐射 / 配准 / 全色锐化 / 分割特征 / 分类评价"]
    end

    subgraph AlgLayer["定量遥感算法静态库 openrs_alg (src/alg)"]
        RAD["RasterRadiometry<br/>线性辐射定标 / 流式 DEM C 地形校正"]
        ENH["RasterEnhancement<br/>拉伸 / 4096 箱直方图映射 / 空域卷积 / 2D-FFT 频域滤波"]
        GEO["RasterGeometry<br/>正交 QR 仿射拟合 / 分块重采样 / 自动配准 / 无人机共线方程"]
        FUS["RasterFusion<br/>6 方法全色锐化融合 / 12 项全分辨率与 Wald 定量评价"]
        SEG["RasterSegmentation<br/>迭代阈值 / Otsu / 标记控制梯度分水岭"]
        FEA["RasterFeature & RasterTexture<br/>Harris 角点 / Canny-Hough 直线 / 四方向滑动窗口 GLCM"]
        CHG["RasterChangeDetection<br/>差值 / 比值 / CVA 变化向量分析 + 形态学与图斑过滤"]
        CLS["RasterClassification<br/>K-Means / ISODATA / GMM-EM / 最大似然 / JM 可分离度 / 秩一 LOO-CV"]
    end

    subgraph CoreLayer["核心栅格基础静态库 openrs_core (src/core)"]
        DOC["RasterDocument<br/>只读 GDAL RAII 封装 / 512x512 抽样分位数拉伸 / 坐标换算"]
        STA["RasterStatistics<br/>流式分块统计 / 整型单遍与浮点双遍直方图 / 联合有效协方差阵"]
        ARI["RasterArithmetic<br/>双精度波段代数运算 / 归一化差值光谱指数 (NDVI/NDWI/NDBI)"]
    end

    subgraph Deps["工业级基础依赖库 (External Runtime)"]
        QT["Qt 6.8 Core / Gui / Widgets"]
        GDAL["GDAL 3.x / PROJ Spatial Reference"]
        OMP["OpenMP Multi-Core Runtime"]
    end

    GUI --> GUILayer
    GUILayer --> AlgLayer
    GUILayer --> CoreLayer
    TEST --> AlgLayer
    TEST --> CoreLayer
    BENCH --> AlgLayer
    BENCH --> CoreLayer
    AlgLayer --> CoreLayer
    GUILayer --> QT
    AlgLayer --> GDAL
    AlgLayer --> OMP
    CoreLayer --> GDAL
    CoreLayer --> QT
```

---

## 2. 模块分层与职责边界

| 构建目标 | 源码目录 | 依赖边界 | 核心工程职责 |
| :--- | :--- | :--- | :--- |
| `openrs_core` | `src/core/` | `GDAL`, `Qt6::Gui` (`QImage`/`QString`) | 只读栅格数据集生命周期托管、显示与数据分离的预览窗口渲染、流式多波段基础统计与协方差矩阵、波段四则运算与归一化光谱指数（`NormalizedDiff`）。完全不依赖任何 `QWidget` 界面类。 |
| `openrs_alg` | `src/alg/` | `openrs_core`, `GDAL`, `OpenMP` | 9 大正交遥感算法模块（35+ 算法算子与定量评价器）。统一通过纯 C++ 结构体（`*Options`、`*Report`）和协作式进度/取消回调 `std::function<bool(double)>` 暴露接口，可在 CLI、单元测试与后台工作线程中无头运行。 |
| `OpenRS-Studio` | `src/gui/` | `openrs_alg`, `openrs_core`, `Qt6::Widgets` | 现代化遥感桌面工作站主程序：管理多图层会话树、异步瓦片画布、双图层卷帘对比（Swipe Split-View）、实时像元光谱剖面仪、分层元数据检索、统计直方图、融合对比表与分类混淆矩阵面板，并支持 `--smoke` 无头视觉回归截图。 |
| `openrs_tests` | `tests/` | `openrs_alg`, `openrs_core` | 零外部数据依赖的 `CTest` 自动化回归测试程序，在临时目录动态合成带解析真值的多波段 GeoTIFF 与 DEM 夹具，覆盖 7 大领域算法精度与边界防护断言。 |
| `openrs_bench` | `benchmarks/` | `openrs_alg`, `openrs_core`, `OpenMP` | 独立多核性能基准测试工具，对比单线程（1T）与全核多线程（NT）在全色锐化、滑动窗口 GLCM、GMM-EM、K-Means、最大似然分类与空域滤波上的真实墙钟耗时、加速比及吞吐率（MPixels/s）。 |

### 显示与数据严格分离原则

在 `RasterDocument` 中，屏幕预览拉伸与原始科学数据读取走两条完全隔离的通路：
- **预览渲染通路（`RasterDocument::render`）**：首次渲染时在最多 `512 × 512` 的降采样网格上剔除缺测像元，惰性计算 `2% ~ 98%` 分位数拉伸区间（若数据集携带 `DISPLAY_RANGE_MIN` / `DISPLAY_RANGE_MAX` 元数据则优先采用固定显示域），仅将当前请求的源窗口映射为 `QImage::Format_ARGB32`（支持单波段灰度、三波段独立通道 RGB 合成与 5 锚点分段线性彩虹伪彩色）。
- **定量查询与导出通路（`pixelValues` / `exportGeoTiff` / `openrs_alg`）**：状态栏像元探针、实时光谱曲线面板以及所有后端算法均直接读取未经任何显示拉伸的原始 `double` 物理量 / DN 值，确保目视增强绝不篡改定量分析输入。

---

## 3. 异步瓦片渲染引擎与双预算 LRU 缓存 (`RasterCanvas`)

为保证在大幅面多波段遥感影像上缩放、漫游与开启双图层卷帘对比时主界面始终维持流畅帧率，`RasterCanvas` 设计了**固定源格网切分 + 单后台专属渲染线程 + 视口中心优先调度 + 双预算 LRU 缓存 + 多尺度降级占位**的异步显示流水线。

```mermaid
sequenceDiagram
    participant UI as Qt UI 主线程 (RasterCanvas)
    participant Q as 任务队列 (requestMutex_ 保护)
    participant Worker as 后台渲染线程 (renderThread_)
    participant GDAL as 独立只读 RasterDocument 副本

    UI->>UI: paintEvent() / 平移 / 锚点缩放 (zoomAt)
    UI->>UI: currentVisibleTiles() 切分 ~256x256 屏幕像素瓦片
    UI->>UI: 递增 viewSerial_，查询本地 cache_
    UI->>UI: 未命中块先由 bestFallbackScale() 绘制旧缩放级占位图
    UI->>Q: syncQueue() 按距视口中心欧氏距离升序整批替换 pendingTiles_
    Q-->>Worker: condition_variable (requestReady_) 唤醒
    loop 逐块异步读取与拉伸
        Worker->>Q: takeNextRequest() 取出队首 TileRequest 并标记 inFlightTile_
        Worker->>GDAL: 按 path + generation 按需打开/复用独立只读 GDAL 句柄
        GDAL-->>Worker: RasterIO 仅解码并重采样当前瓦片 sourceWindow -> QImage
        Worker->>Q: deliverTile() 持锁检查 stopping_ 标志
        Worker-->>UI: Qt::QueuedConnection 异步投递 receiveTile()
    end
    UI->>UI: 校验 documentGeneration_ / path / bands / mode
    UI->>UI: insertCachedTile() 写入缓存并按 64MB / 256 块上限执行 trimCache()
    UI->>UI: update() 无闪烁覆盖真实高清瓦片
```

### 核心工程机制详解

1. **双向像元中心坐标变换与锚点缩放**：
   - 屏幕坐标与源影像坐标满足线性正逆映射：$\mathbf{p}_{\text{screen}} = \mathbf{p}_{\text{image}} \cdot s + \mathbf{t}$，缩放比例 $s \in [0.01, 64.0]$。
   - 滚轮缩放 `zoomAt(anchor, factor)` 严格保持光标悬停处的影像地理点在屏幕上的像素位置不动（$\mathbf{t}' = \mathbf{a} - (\mathbf{a} - \mathbf{t}) \cdot \frac{s'}{s}$）。
2. **自适应源像元网格分块（`kTargetTileScreenSize = 256.0`）**：
   - `currentVisibleTiles()` 将当前可见视口反算回源影像包围盒，结合当前缩放比 $s$ 计算单块覆盖的固定源像元跨度，使每个瓦片在屏幕上的投影尺寸稳定在 `256 × 256` 像素附近。平移时网格锚定在源影像坐标系上，已渲染瓦片可 100% 命中复用，无需重复读盘。
3. **视口中心优先与有限队列整批替换（`syncQueue`）**：
   - 用户连续快速拖拽或滚轮连滚时，`syncQueue()` 不会让过期的历史请求堆积在后台队列中，而是在 `requestMutex_` 保护下**直接整批替换** `pendingTiles_`，并将当前视口缺失瓦片按距视口中心的距离升序排列（视觉焦点中心优先加载），同时跳过已在 `inFlightTile_` 或 `deliveringTiles_` 中的在途任务以防重复解码。
4. **双代际防串图与安全停机协议**：
   - `documentGeneration_` 在每次切换或重新打开同路径影像时单调递增，彻底杜绝“打开 A $\to$ 切换 B $\to$ 重开新生成 A”时后台在途旧瓦片错误混入新会话。
   - 析构阶段（`~RasterCanvas`），主线程在 `requestMutex_` 锁内将 `stopping_ = true` 并清空队列，随后 `join()` 等待当前单个瓦片 `RasterIO` 结束；由于工作线程的 `deliverTile()` 在同一把互斥锁内检查 `!stopping_` 后才发起 `QMetaObject::invokeMethod`，从根源上消除了向已销毁 `QWidget` 投递悬空回调的竞态风险。
5. **双预算 LRU 缓存与当前视口豁免策略**：
   - 缓存同时受 **内存字节上限（`64 MB`，`kCacheMemoryLimitBytes`）** 与 **条目数量上限（`256 块`，`kCacheTileLimit`）** 双重约束。
   - 每次命中或新插入瓦片时更新单调逻辑时钟 `cacheClock_`；超限时按 `lastUsed` 最早优先淘汰，但**当前视口正在显示的可见瓦片享有淘汰豁免权**，防止超宽超高屏幕下发生缓存抖动（Thrashing）。
   - 对于损坏波段或 I/O 异常瓦片，写入最多 256 条的 `FailedTile` FIFO 负缓存并在画布顶部绘制非阻塞状态横幅，避免同一重绘周期对坏块发起死循环重试。
6. **多尺度旧瓦片降级铺底与双图层卷帘对比（Swipe Split-View）**：
   - 缩放瞬间新级别瓦片尚未就绪时，`bestFallbackScale()` 自动挑选当前缓存中对视口覆盖面积最高的历史缩放级瓦片先行拉伸铺底；待高清瓦片回传后先清空对应矩形底色再绘制（防止透明 `NoData` 区域透出旧底图），实现零白屏无闪烁缩放。
   - 开启卷帘对比时，主图层与对比图层各自维护独立的文档句柄与瓦片流，在同一仿射屏幕变换下分别通过 `QPainter::setClipRect` 裁剪至 `[0, splitX]` 与 `[splitX, width]`，配合可拖拽垂直分割手柄实时比对增强前后、融合前后或分类前后的细节差异。

---

## 4. GDAL RAII 资源模型与事务级数据安全保证

OpenRS Studio 对所有地理栅格数据的读取、处理与落盘执行四项刚性工程契约：

```mermaid
flowchart LR
    SRC["只读源影像 GeoTIFF / IMG<br/>GDAL_OF_READONLY"] --> GUARD["防覆盖规范路径校验<br/>禁覆写源图 / 既有输出 / .aux.xml / .msk"]
    GUARD --> TMP["同目录唯一临时文件<br/>output.tif.{uuid}.tmp (OutputGuard RAII)"]
    TMP --> WRITE["流式 / 分块计算写入<br/>LZW / DEFLATE 压缩 + 分块存储"]
    WRITE --> META["完整复制地理空间上下文<br/>GeoTransform / CRS WKT / GCP / RPC / NoData"]
    META --> FLUSH["FlushCache() 刷盘 + reset() 释放句柄"]
    FLUSH --> RENAME["QFile::rename() 原子提交正式文件<br/>解除 OutputGuard 清理守卫"]
    WRITE -. "异常 / I/O 错误 / 用户点击取消" .-> CLEAN["栈展开触发 ~OutputGuard()<br/>自动删除 .tmp 及附属旁车文件"]
```

### 4.1 RAII 句柄所有权与只读源保护
- 全部模块均使用自定义删除器（`std::unique_ptr<GDALDataset, decltype(&GDALClose)>` 或 `DatasetCloser`）托管 GDAL 数据集指针，并显式 `= delete` 拷贝构造与拷贝赋值运算符，杜绝句柄泄漏与双重关闭。
- 所有输入影像、参考影像及辅助 DEM 均固定以 `GDAL_OF_RASTER | GDAL_OF_READONLY` 打开，且在算法入口处通过 `QFileInfo::absoluteFilePath()` 规范化比对输入与输出路径，拒绝任何原地覆盖源数据或覆写磁盘既有文件的请求。

### 4.2 临时文件 + `OutputGuard` 原子提交协议
- 任何生成新栅格的处理任务均先在目标同级目录下创建带唯一标识的临时 GeoTIFF，并立即注册到栈上 `OutputGuard` 对象。
- 若算法中途遇到参数退化（如矩阵奇异）、磁盘满错误，或用户在进度对话框中点击“取消”（进度回调返回 `false`），栈展开会自动触发 `~OutputGuard()`，将临时栅格连同 GDAL 可能生成的 `.aux.xml`、`.msk` 旁车文件一并清理，绝不在用户目录残留损坏的半幅 GeoTIFF。
- 仅在全部波段写入完毕、执行 `FlushCache()` 刷盘、显式调用 `dataset.reset()` 释放 Windows 文件句柄锁，且 `QFile::rename(tempPath, finalPath)` 原子重命名成功后，才解除 `OutputGuard`。

### 4.3 三源合一的缺测像元传播（Invalid Pixel Propagation）
遥感栅格中存在三种不同形态的无效像元：
1. 非有限 IEEE-754 浮点数（`!std::isfinite(v)`，即 `NaN` 或 `±Inf`）；
2. 像元值等于波段声明的 `GetNoDataValue()`；
3. GDAL 掩膜波段（`GetMaskBand()`，包含外部 `.msk`、Alpha 通道或数据集级掩膜）对应字节为 `0`。

OpenRS Studio 在所有读取游标（`BandReader` / `BandCursor` / `RasterWindow`）入口统一将上述三种来源合并为显式有效性掩膜 `valid`：
- **统计与回归**：缺测像元严格排除在直方图、协方差、PCA/GS 矩阵估计、Otsu 阈值与 C 校正受光回归之外；多波段协方差与分类仅统计所选波段**同时有效**的联合有效像元。
- **邻域与插值保护**：空域平滑/自定义卷积对有效邻域权重动态重归一化，避免边缘或空洞旁的像元被 `0` 或 `-9999` 拉黑；几何重采样（双线性/双三次）与全色锐化采用**严格整像元传播**——只要参与插值或融合的任一波段非零权重邻点缺测，输出像元全波段统一写入 `Float32 NaN`（整型分类/分割输出则设为 `0` NoData 或附加数据集级掩膜波段）。

### 4.4 空间参考与处理溯源元数据继承
所有派生栅格自动继承基准影像的六参数仿射变换（`GeoTransform`）、`OGRSpatialReference` 投影坐标系（无仿射网格时回退继承 `GCPs` 与 `GCPSpatialRef`）、`AREA_OR_POINT` 像元锚点语义以及 `RPC` 有理多项式系数，并写入结构化溯源标签（如 `SOURCE_DATASET`、`PROCESSING_METHOD`、`FUSION_METHOD`、`FUSION_RESAMPLING`、`CLASSIFICATION_BANDS`），确保下游定量评价与第三方 GIS 软件（QGIS / ArcGIS / ENVI）无缝衔接。

---

## 5. OpenMP 多核并行加速架构

`openrs_alg` 针对计算密集型遥感算子实现了确定性、无锁争用的 OpenMP 多核并行加速（由 CMake 选项 `OPENRS_ENABLE_OPENMP` 控制，默认开启）。

### 5.1 严格的“读写—计算分离”模型
由于同一 `GDALDataset` 句柄不支持多线程并发 `RasterIO`，所有并行算法严格划分为三个阶段：
1. **串行顺序块/整波段读入**：主线程通过连续顺序 `RasterIO` 将当前分块（如 `RasterFusion` 的 64 行流式块）或波段平面一次性读入对齐的 `std::vector` 内存缓冲；
2. **纯内存 CPU 多核并行计算**：`#pragma omp parallel for` 工作线程池仅访问纯 C++ 内存数组，与 GDAL I/O 完全解耦；
3. **串行顺序落盘与主线程进度回调**：并行区汇合（Barrier）后，主线程顺序调用 `RasterIO(GF_Write)` 写盘，并在块间安全检查协作式取消回调。

### 5.2 消除数据竞争与缓存行伪共享（False Sharing）
针对不同遥感算子的访存特征，采用三类无锁并行模式：

| 并行计算模式 | 代表模块与算子 | 内存组织与同步策略 |
| :--- | :--- | :--- |
| **行级独立映射与局部栈缓冲** | `RasterTexture`（滑动窗口四方向 GLCM）、`RasterEnhancement`（空域卷积与 $3\times 3$ 中值滤波）、`RasterFusion`（IHS / Brovey / PCA / GS / 加权融合分块）、`RasterChangeDetection`（CVA / 差值 / 比值） | 按输出行 `y` 划分迭代空间（不同线程写入互不重叠的行偏移 `y * width`，天然跨出 64 字节缓存行边界，零伪共享）。GLCM 在每个线程栈帧内部维护独立的局部共生计数阵，全程零堆分配争用、零互斥锁。 |
| **线程私有累加器归约（Thread-Local Reduction）** | `RasterClassification`（K-Means 质心重算、ISODATA 样本指派、GMM-EM 的 E 步责任度与移位中心 M 步均值/二阶矩累加）、`RasterFusion::evaluateFusion`（相关系数/RMSE/SAM/ERGAS 统计归约） | 在 `#pragma omp parallel` 区内为每个硬件线程分配独立的私有累加数组（`localSums`、`localCounts`、`localNk`、`localSecondMoment`），并行遍历千万级像元时完全不使用 `atomic` 或 `critical`；仅在并行循环结束时执行一次极小规模 $O(T \cdot K \cdot D^2)$ 确定性合并，兼顾高线性加速比与浮点精度。 |
| **只读模型广播判别** | `RasterClassification`（高斯最大似然逐像元马氏距离判别、GMM 最终 MAP 硬划分） | 各类别均值向量 $\mu_c$、逆协方差矩阵 $(\Sigma'_c)^{-1}$ 与对数行列式 $\ln|\Sigma'_c|$ 在预处理阶段只读冻结，多核线程共享只读参数并对整图像元并行求解最大后验类别。 |

### 5.3 MSVC OpenMP 2.0 跨编译器兼容规范
为同时兼容 Windows MSVC（`/openmp` 标准模式遵循 OpenMP 2.0 规范）与 GCC/Clang：
- 所有 `#pragma omp parallel for` 循环归纳变量统一使用**有符号整型**（`int` 或 `std::ptrdiff_t`），避免无符号 `std::size_t` 在 MSVC 下编译报错；
- 严禁在 OpenMP 并行区域内部抛出 C++ 异常、执行 `return`/`break` 或调用 Qt GUI 信号槽，一切错误归集与取消检查均收口在并行区外部的主线程同步点。

---

## 6. 像素坐标与波段索引全局约定

为彻底消除多源遥感软件常见的“半像元偏移”与“0/1 下标混用”缺陷，全库严格遵守以下统一规范：

- **波段索引**：所有对外公开结构体（`*Options`）、`RasterDocument` 接口及 UI 控件统一采用与 GDAL 一致的 **1 起始波段号（`1 .. bandCount`）**；仅在算法内部数组寻址或 `RasterStatistics` 结果向量中转换为 0 起始偏移。
- **像元中心坐标系**：画布交互、同名控制点（GCP）、多边形 ROI 射线法采样及几何重采样插值核统一采用 **0 起始像元中心坐标**——左上角首个像元中心为 $(0.0, 0.0)$，其覆盖区间为 $[-0.5, 0.5) \times [-0.5, 0.5)$（或在画布屏幕映射中等价于将整数像元格网左上角置于 $(0,0)$、中心置于 $(x+0.5, y+0.5)$）。由于 GDAL 六参数 `GeoTransform` 定义左上角点为 $(0, 0)$，任何像元中心 $(x, y)$ 与地理坐标 $(X_{\text{geo}}, Y_{\text{geo}})$ 的正向转换均严格补偿 $+0.5$ 偏移：
  $$X_{\text{geo}} = GT_0 + (x + 0.5)\cdot GT_1 + (y + 0.5)\cdot GT_2$$
  $$Y_{\text{geo}} = GT_3 + (x + 0.5)\cdot GT_4 + (y + 0.5)\cdot GT_5$$
  逆变换转回像元中心坐标时对称执行 $-0.5$ 补偿，确保全分辨率栅格、降采样缩略图与多投影矢量/栅格预对齐达到亚像元级几何严密性。
