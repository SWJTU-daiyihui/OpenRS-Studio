# OpenRS Studio v2.0 系统架构设计 (System Architecture)

本文档阐述 **OpenRS Studio v2.0** 的分层软件架构、大尺度栅格异步瓦片渲染与双预算 LRU 缓存机制、C++ ONNX Runtime 棋盘格无锁重叠滑窗 AI 推理引擎、GDAL/OGR 栅格-矢量闭环与 300-DPI 出版级制图管线、声明式 JSON 批处理编排器，以及事务级数据安全与 OpenMP 多核并行加速模型。

---

## 1. 架构设计哲学

现代多源遥感桌面工作站在工程落地中需要同时跨越四大核心壁垒：

1. **超大栅格磁盘 I/O 与 GUI 帧率响应的矛盾**：多波段卫星或航测 GeoTIFF 动辄数千万至数亿像元，若在主界面线程直接执行全图读取、拉伸或矢量重投影，将直接冻结事件循环。
2. **深度学习大图推理显存/内存受限与分块拼接缝（Tile Seams）的矛盾**：整幅遥感影像无法作为单张张量直接送入 CNN/Transformer，而简单网格裁块推理会在块边界产生明显的分类断裂伪影；多线程并发滑窗推理还会引发重叠区写竞争。
3. **底层 C 地理空间库状态机与多核并发计算的矛盾**：`GDALDataset` 与 `GDALRasterBand` 内部维护非线程安全的块缓存（Block Cache）与 TIFF 条带/瓦片解码状态，跨线程共享同一句柄并发调用 `RasterIO` 极易引发内存越界或解码损坏。
4. **复杂浮点科学计算与原始地理数据完整性的矛盾**：遥感影像普遍携带 `NoData` 哨兵值、GDAL 掩膜波段、`NaN/Inf` 缺测值以及严格的仿射地理变换（GeoTransform）和空间参考（CRS），任何隐式覆写、半成品残留或缺测值污染都会破坏定量分析与下游 GIS 矢量化链条。

围绕上述挑战，OpenRS Studio v2.0 采用 **C++17 + Qt 6.8 + GDAL/OGR 3.x + ONNX Runtime 1.20 + OpenMP** 构建了严格解耦的三层静态库与双模（交互式 GUI + 无头 CLI 流水线）工作站架构。

```mermaid
flowchart TB
    subgraph Apps["可执行目标层 (Executables)"]
        GUI["OpenRS-Studio v2.0<br/>Qt 6.8 桌面工作站 & 无头 --pipeline / --export-map / --smoke CLI"]
        TEST["openrs_tests<br/>10 套自包含合成栅格/ONNX/OGR CTest 回归测试套件"]
        BENCH["openrs_bench<br/>12 负载 OpenMP + ONNX + OGR 多核吞吐率基准测试"]
    end

    subgraph GUILayer["交互视图、制图与工作流界面层 (src/gui)"]
        MW["MainWindow<br/>多停靠面板编排 / 异步任务与图层会话管理"]
        RC["RasterCanvas<br/>256x256 异步瓦片 / LRU 缓存 / 双图层卷帘 / 实时 OGR 矢量轮廓与专题图例叠加"]
        CC["CartographicComposer<br/>300-DPI 出版级专题制图 (双线斑马坐标格网 / 指北针 / 公制比例尺 / 面积图例)"]
        SP["SpectralProfileWidget & ThemeManager<br/>实时悬停与锁定参考光谱剖面仪 / Pro GIS 深色与工程浅色双主题引擎"]
        DLG["模块化交互工作流对话框组<br/>AI 智能解译 / 矢量化 / JSON 批处理流水线 / 增强 / 辐射 / 配准 / 全色锐化 / 分类"]
    end

    subgraph AlgLayer["定量遥感、AI 推理与 GIS 引擎库 openrs_alg (src/alg)"]
        AI["RasterAiInference<br/>C++ ONNX Runtime 重叠滑窗 2D Hann 羽化无缝语义分割 + 棋盘格分相无锁并行"]
        VEC["RasterVectorize<br/>GDALSieveFilter 碎斑滤除 + GDALPolygonize 矢量化 + 跨投影像素环叠加投影"]
        PIPE["PipelineEngine<br/>声明式 JSON 多步依赖工作流 & 文件夹级自动化批处理引擎"]
        RADENH["RasterRadiometry & RasterEnhancement<br/>线性定标 / 流式 3 行 DEM C 地形校正 / 4096 箱直方图 / 空域真卷积 / 2D-FFT"]
        GEOFUS["RasterGeometry & RasterFusion<br/>正交 QR 仿射配准 / 自动配准 / 无人机共线方程 / 6 方法全色锐化 + 12 项定量评价"]
        VISCLS["Segmentation · Feature · Texture · Change · Classification<br/>分水岭 / Harris-Hough / 四方向 GLCM / CVA / K-Means / ISODATA / GMM-EM / MLC + 秩一 LOO-CV"]
    end

    subgraph CoreLayer["核心栅格基础静态库 openrs_core (src/core)"]
        DOC["RasterDocument<br/>只读 GDAL RAII 封装 / 512x512 抽样分位数拉伸 / 调色板感知渲染 / 坐标换算"]
        STA["RasterStatistics<br/>流式分块统计 / 整型单遍与浮点双遍直方图 / 联合有效协方差与相关矩阵"]
        ARI["RasterArithmetic<br/>双精度波段代数运算 / 归一化差值光谱指数 (NDVI/NDWI/NDBI)"]
    end

    subgraph Deps["工业级原生运行时依赖 (External Native Runtimes)"]
        QT["Qt 6.8 Core / Gui / Widgets"]
        GDAL["GDAL / OGR 3.x & PROJ"]
        ORT["Microsoft ONNX Runtime C++ 1.20"]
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
    AlgLayer --> ORT
    AlgLayer --> OMP
    CoreLayer --> GDAL
    CoreLayer --> QT
```

---

## 2. 模块分层与职责边界

| 构建目标 | 源码目录 | 依赖边界 | 核心工程职责 |
| :--- | :--- | :--- | :--- |
| `openrs_core` | `src/core/` | `GDAL`, `Qt6::Gui` (`QImage`/`QString`) | 只读栅格数据集生命周期托管、显示与数据分离的预览窗口渲染（支持专题调色板 `GDALColorTable`、灰度、RGB 与 5 锚点彩虹伪彩色）、流式多波段描述统计与协方差矩阵、波段四则运算与归一化光谱指数（`NormalizedDiff`）。零 `QWidget` 耦合。 |
| `openrs_alg` | `src/alg/` | `openrs_core`, `GDAL/OGR`, `ONNX Runtime`, `OpenMP` | 12 大正交算法与工作流模块（50+ 算法算子与定量评价器），涵盖传统物理/统计遥感、C++ ONNX Runtime 大幅面语义分割、OGR 专题图斑矢量化与跨 CRS 像素环转换，以及声明式 JSON 批处理流水线。统一通过纯 C++ 结构体与协作式进度/取消回调 `std::function<bool(double)>` 暴露接口。 |
| `OpenRS-Studio` | `src/gui/` | `openrs_alg`, `openrs_core`, `Qt6::Widgets` | 现代化桌面遥感工作站与 CLI 批处理宿主：集成异步瓦片画布、双图层卷帘对比、实时光谱剖面仪、实时 OGR 矢量边界与面积图例叠加、300-DPI 出版级专题制图器（`CartographicComposer`），并支持 `--pipeline`、`--batch-dir`、`--export-map`、`--overlay-vector` 与 `--smoke` 无头自动化执行。 |
| `openrs_tests` | `tests/` | `openrs_alg`, `openrs_core` | 零外部数据依赖的 `CTest` 自动化回归测试套件（10 大测试域），在临时沙箱内动态合成带解析真值的多波段 GeoTIFF、解析斜面 DEM 与微型动态轴 `.onnx` 模型字节流，秒级完成全链路数值与拓扑断言。 |
| `openrs_bench` | `benchmarks/` | `openrs_alg`, `openrs_core`, `ONNX Runtime`, `OpenMP` | 12 负载多核与 AI 吞吐率基准测试程序，测量端到端文件级单线程（1T）vs 多线程（16T）墙钟耗时、加速比及 `MPixels/s` 吞吐率。 |

---

## 3. 异步瓦片渲染引擎、双预算 LRU 缓存与矢量叠加 (`RasterCanvas`)

为保证在大幅面多波段遥感影像上漫游、卷帘对比及叠加数百至数万个 OGR 矢量多边形图斑时主界面始终维持 60 FPS 流畅响应，`RasterCanvas` 设计了**固定源格网切分 + 单后台独立句柄渲染线程 + 视口中心优先调度 + 双预算 LRU 缓存 + 预投影像素环矢量绘制**流水线。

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
    UI->>UI: 叠加绘制预投影 OGR 矢量多边形内外环轮廓与右下角半透明专题图例卡片
```

### 核心工程机制详解

1. **自适应源像元网格分块（`kTargetTileScreenSize = 256.0`）与锚点缩放**：
   - 屏幕坐标与影像坐标满足 $\mathbf{p}_{\text{screen}} = \mathbf{p}_{\text{image}} \cdot s + \mathbf{t}$（$s \in [0.01, 64.0]$），滚轮缩放 `zoomAt` 保持光标下地理点屏幕位置严格不动。
   - 瓦片网格锚定在源影像像元空间，漫游平移时已缓存图块 100% 直接命中复用。
2. **视口中心优先与有限队列整批替换（`syncQueue`）**：
   - 连续快速拖拽或滚轮缩放时，`syncQueue()` 直接整批替换 `pendingTiles_` 丢弃已滑出视口的过期请求，并将当前视口缺失块按**距视口中心欧氏距离升序**排序，确保视觉中心优先清晰。
3. **双预算 LRU 缓存（`64 MB` / `256 块`）与多尺度无闪烁铺底**：
   - 缓存同时受 **64 MB 字节上限**与 **256 块数量上限**约束，当前视口内可见块享有淘汰豁免权以防超分大屏缓存抖动；缩放瞬间未命中区域自动选取覆盖度最高的历史缩放级旧瓦片拉伸铺底，实现零白屏闪烁过渡。
4. **双代际防串图与析构竞态免疫**：
   - `documentGeneration_` 区分同名文件前后重开会话，`viewSerial_` 拦截过期显示配置；析构时主线程在 `requestMutex_` 锁内置 `stopping_ = true` 后 `join()`，工作线程在同一把锁内校验 `!stopping_` 才投递 `Qt::QueuedConnection`，彻底杜绝悬空回调。
5. **跨 CRS 预投影矢量图斑叠加与双图层卷帘对比**：
   - `readVectorOverlay()` 在加载 `.geojson` / `.shp` 时一次性通过 `OGRCoordinateTransformation` 与逆 `GeoTransform` 将多边形外环与孔洞内环预转换至参考栅格连续像元坐标系；`RasterCanvas` 重绘时仅需执行轻量级线性视口缩放（`screen = pixel * scale + offset`），无需在每帧 `paintEvent` 中重复调用昂贵的 PROJ 坐标变换。

---

## 4. v2.0 三大工业与学术升级引擎架构

### 4.1 C++ ONNX Runtime 棋盘格无锁重叠滑窗 AI 推理引擎 (`RasterAiInference`)

针对大幅面遥感语义分割中的“显存/内存溢出”、“分块边缘拼接缝”与“多线程重叠写竞争”三大工程痛点，`RasterAiInference` 设计了如下全原生 C++ 流水线：

```mermaid
flowchart LR
    IN["只读多波段 GeoTIFF"] --> NORM["全局有效像元归一化<br/>MinMax [0,1] / Z-Score / Reflectance"]
    NORM --> PAD["边界镜像延拓滑窗切分<br/>Tile M×N + Overlap O (如 128/32)"]
    PAD --> PHASE["棋盘格不相交分相调度<br/>periodY × periodX 零重叠锁争用"]
    PHASE --> ORT["OpenMP 并发 Ort::Session::Run<br/>NCHW Float32 张量推理 + Softmax"]
    ORT --> HANN["2D 可分离汉宁窗概率加权累加<br/>W(v,u) = w_M(v)·w_N(u)"]
    HANN --> OUT["原子提交带调色板 GDT_Byte 分类图<br/>+ 可选 Float32 像素级置信度栅格"]
```

- **全局波段归一化保证跨块辐射一致性**：在切块前基于全图有效像元统一计算各波段 `[min, max]` 或 `mean/std`，彻底避免单块局部归一化造成的相邻瓦片亮度跳变。
- **2D 可分离升余弦（Hann）羽化消缝**：对每个 $M \times N$ 滑窗的 Softmax 类别概率分布乘以半采样偏移二维汉宁权重窗 $W(v, u) = w_M(v)\cdot w_N(u)$，越靠近瓦片边缘（感受野上下文截断区）权重平滑衰减至接近 0，越靠近瓦片中心权重趋于 1，在重叠区加权融合后彻底消除分块接缝。
- **棋盘格分相无锁并行调度（Disjoint Checkerboard Color-Phase Schedule）**：由于相邻滑窗存在 `overlap` 像素重叠，若直接对全部滑窗做并行 `for` 累加，多线程会同时读写重叠区内存引发数据竞争。引擎按空间周期 $P_y = \lceil M / S_y \rceil,\; P_x = \lceil N / S_x \rceil$（其中步长 $S = M - O$）将滑窗划分为 $P_y \times P_x$ 个互不相交的“颜色相位”；每个相位内部的所有滑窗在空间上完全隔离，OpenMP 多线程并发调用线程安全的 `Ort::Session::Run` 并直接无锁写入全局概率累加缓冲，**既实现零原子锁开销，又保证任意线程数下浮点加法顺序 100% 位级确定性一致**！
- **Windows 动态库侧载隔离**：`CMakeLists.txt` 与打包脚本将项目集成的 ONNX Runtime `v1.20.1` 动态库直接置于可执行文件同级目录，配合 `ORT_API_MANUAL_INIT` 安全初始化，规避 Windows 11 `System32` 内置旧版 `onnxruntime.dll`（v1.17）的加载器劫持问题。

### 4.2 GDAL/OGR 栅格-矢量空间闭环与 300-DPI 出版级制图 (`RasterVectorize` & `CartographicComposer`)

- **碎斑筛滤 + 拓扑多边形化 + 面积自适应量算**：
  1. 当 `minPatchPixels > 1` 时，先在临时栅格上调用 `GDALSieveFilter` 将面积小于阈值的孤立椒盐碎图斑合并至最大邻接主图斑；
  2. 调用 `GDALPolygonize`（支持 8 连通或 4 连通）提取含内孔拓扑的精确多边形边界，过滤 `0` 与 `NoData` 背景；
  3. 自动判别空间参考类型：若为米制投影坐标系（如 UTM `EPSG:32613`），直接按投影线性因子换算精确平面平方米面积 `area_m2` 与周长 `perim_m`；若为地理经纬度坐标系（如 `EPSG:4326`），则按图斑质心纬度 $\varphi$ 的椭球局部曲率比例因子自动换算近似米制面积，写出标准 **RFC 7946 GeoJSON** 或 **ESRI Shapefile**。
- **300-DPI 出版级专题制图器（`CartographicComposer`）**：
  - 在独立离屏 `1800 × 1250` 高清画布上组合渲染：主/副标题栏、带 OGR 矢量轮廓叠加的遥感底图、**黑白交替双线斑马图廓与四边自适应坐标格网刻度（Graticule）**、经典矢量指北针（`N`）、基于 `GeoTransform` 自动取整（$1 / 2 / 5 \times 10^k\;\text{m}$）的**动态公制比例尺**，以及包含类别色块、公顷面积（$\text{hm}^2$）、面积占比（`%`）与图斑计数的右侧专题图例与空间元数据卡片，并在绘制完成后写入物理 `300 DPI` 打印元数据（`pHYs`）导出至 PNG / JPG / PDF。

### 4.3 声明式 JSON 处理流水线与无头批处理引擎 (`PipelineEngine`)

- 支持将多步遥感算子（辐射定标、拉伸、空域滤波、波段代数/NDVI、Otsu/分水岭分割、K-Means、ONNX 语义分割、CVA 变化检测、OGR 矢量化）编排为可版本化管理的 JSON 工作流文件。
- 内置模板变量解析器（`${input}`、`${secondary_input}`、`${output_dir}`、`${stem}`、`${project_dir}`、`${prev_output}` 以及跨步显式依赖引用 `${step.<id>.output}`），支持在 GUI 对话框可视化编辑运行，或通过 `OpenRS-Studio.exe --pipeline <file.json> --input <in.tif> --output-dir <dir>` / `--batch-dir <folder>` 在服务器与批处理脚本中全自动无头运行，并输出分步耗时遥测报告。

---

## 5. GDAL RAII 资源模型、事务级数据安全与 OpenMP 并行规范

```mermaid
flowchart LR
    SRC["只读源影像 GeoTIFF / IMG<br/>GDAL_OF_READONLY"] --> GUARD["防覆盖规范路径校验<br/>禁覆写源图 / 既有输出 / .aux.xml / .msk"]
    GUARD --> TMP["同目录唯一临时文件<br/>output.tif.{uuid}.tmp (OutputGuard RAII)"]
    TMP --> WRITE["流式 / 分块计算写入<br/>LZW / DEFLATE 压缩 + 分块存储"]
    WRITE --> META["完整复制地理空间上下文<br/>GeoTransform / CRS WKT / GCP / RPC / ColorTable"]
    META --> FLUSH["FlushCache() 刷盘 + reset() 释放句柄"]
    FLUSH --> RENAME["QFile::rename() 原子提交正式文件<br/>解除 OutputGuard 清理守卫"]
    WRITE -. "异常 / I/O 错误 / 用户点击取消" .-> CLEAN["栈展开触发 ~OutputGuard()<br/>自动删除 .tmp 及附属旁车文件"]
```

1. **RAII 句柄托管与只读源保护**：全部栅格与 OGR 矢量/空间参考对象（`GDALDataset`、`OGRSpatialReference`、`OGRCoordinateTransformation`、`OGRFeature`）均通过自定义删除器 `std::unique_ptr` 管理生命周期；源数据一律以只读标志打开并拒绝原地覆盖。
2. **临时文件 + `OutputGuard` 原子提交**：所有派生栅格先写入同目录唯一临时文件，出现异常或用户取消时由析构函数自动清除临时文件与旁车文件；仅在 `FlushCache()` 并释放 Windows 文件锁后原子 `rename` 提交。
3. **三源缺测像元一致性传播**：统一合并 `!std::isfinite(v)`、波段 `NoData` 与 `GetMaskBand() == 0` 为显式掩膜——统计与回归严格剔除缺测，空域卷积对有效邻域动态重归一化防黑边，插值与全色锐化整像元传播 `Float32 NaN`，ONNX 分类与统计分类将缺测位精确编码为 `0`（NoData）且在矢量化时自动排除。
4. **读写-计算分离的 OpenMP 多核并行**：严格在单线程顺序 `RasterIO` 之外的纯内存缓冲区上启动 OpenMP 并行计算；采用行分片局部栈缓冲（GLCM、空域卷积、全色锐化）、线程私有累加器归约（K-Means、GMM-EM、融合评价）以及棋盘格不相交分相调度（ONNX 滑窗羽化），并遵循 MSVC OpenMP 2.0 有符号循环变量与并行区零异常逃逸规范。
