# OpenRS Studio v2.0 遥感算法数学原理与工程实现参考 (Algorithms Reference)

本文档系统梳理 **OpenRS Studio v2.0**（`openrs_core`、`openrs_alg` 与制图引擎）自主实现的 **7 大领域、52 项遥感图像处理算法、深度学习推理引擎、GIS 矢量化制图算子与定量评价模型**，详细给出其数学定义、数值稳定性设计、缺测像元（NoData / Mask / NaN）传播机制及工程复杂度特征。

---

## 算法全景索引

| 领域 | 源码模块 | 涵盖算法、引擎与定量模型（共 52 项） |
| :--- | :--- | :--- |
| **1. 基础统计、波段代数与光谱指数** | `src/core/RasterDocument.*`<br/>`src/core/RasterStatistics.*`<br/>`src/core/RasterArithmetic.*` | (1) 512×512 抽样分位数预览拉伸、调色板渲染与 5 锚点伪彩色映射；(2) 单/双遍混合流式波段统计与 256 级直方图；(3) 联合有效多波段协方差与 Pearson 相关矩阵；(4) 像元中心六参数仿射地理坐标换算；(5) 双精度四则波段代数；(6) 归一化差值光谱指数（NDVI / NDWI / NDBI） |
| **2. 辐射定标、地形校正与空频域增强** | `src/alg/RasterRadiometry.*`<br/>`src/alg/RasterEnhancement.*` | (7) 线性辐射定标；(8) 流式 3 行 DEM 经验 C 地形校正；(9) 最小最大拉伸；(10) 百分比截断拉伸；(11) 标准差拉伸；(12) 4096 箱 CDF 直方图均衡化；(13) 高斯直方图规定化；(14) 3×3 有效重归一均值滤波；(15) 3×3 高斯平滑；(16) 3×3 拉普拉斯锐化；(17) 3×3 保边中值滤波；(18) 1~15 阶任意奇数二维真卷积；(19) 基-2 Cooley-Tukey 2D-FFT 居中对数幅度谱；(20) 2D-FFT 频域高斯低通滤波 |
| **3. 几何配准、重采样与无人机粗校正** | `src/alg/RasterGeometry.*` | (21) 标准化修正 Gram-Schmidt QR 双向仿射最小二乘拟合（GCP / 独立检查点分离）；(22) 最近邻分块反向重采样；(23) 双线性重采样；(24) 双三次 Catmull-Rom 重采样；(25) 空间参考预对齐 + Harris + ZNCC + 双向校验 + RANSAC 自动配准；(26) 无人机单像共线方程固定高程平面粗正射校正 |
| **4. 多源全色锐化融合与 12 项定量评价** | `src/alg/RasterFusion.*` | (27) 相关系数自适应加权融合；(28) Brovey 色彩标准化融合；(29) 三角 IHS 变换融合；(30) Jacobi 协方差特征分解 PCA 融合；(31) 流式 Gram 矩阵正交化 Gram-Schmidt (GS) 融合；(32) NNDiffuse 最近邻各向异性扩散融合；(33) 累积分布分位直方图匹配与线性矩匹配；(34) 12 项全分辨率及 Wald 降分辨率定量评价与统一量化区间横向对比引擎 |
| **5. 图像分割、几何特征、GLCM 纹理与变化检测** | `src/alg/RasterSegmentation.*`<br/>`src/alg/RasterFeature.*`<br/>`src/alg/RasterTexture.*`<br/>`src/alg/RasterChangeDetection.*` | (35) 迭代最优阈值分割；(36) Otsu 最大类间方差分割；(37) 标记控制优先队列梯度分水岭分割；(38) 可分离高斯结构张量 Harris 角点检测；(39) 四方向 NMS 双阈值滞后 Canny 边缘提取；(40) 法线式标准 Hough 直线检测；(41) 四方向对称化滑动窗口 Haralick GLCM 二阶纹理（ASM / CON / IDM / ENT）；(42) 双时相差值 / 比值 / CVA 变化向量分析 + 形态学开运算与 8 连通最小图斑过滤 |
| **6. 非监督/监督统计分类与快速精度验证** | `src/alg/RasterClassification.*` | (43) 确定性最远点 K-Means 硬聚类；(44) Ball & Hall ISODATA 动态分裂/合并聚类；(45) 全协方差 GMM-EM（Log-Sum-Exp + 移位中心单遍 M 步）；(46) 多边形射线法 ROI 采样与自适应岭正则化高斯最大似然分类（MLC）；(47) Bhattacharyya 与 JM 光谱可分离度矩阵；(48) 秩一降阶留一交叉验证（Rank-1 LOO-CV）与混淆矩阵 / Kappa 评价 |
| **7. ONNX AI 语义分割、OGR 矢量化制图与 JSON 流水线 (v2.0)** | `src/alg/RasterAiInference.*`<br/>`src/alg/RasterVectorize.*`<br/>`src/alg/PipelineEngine.*`<br/>`src/gui/CartographicComposer.*` | (49) C++ ONNX Runtime 镜像扩边重叠滑窗 + 2D 汉宁窗概率羽化 + 棋盘格无锁并行语义分割（含像素级最大后验置信度栅格）；(50) `GDALSieveFilter` 碎斑滤除 + `GDALPolygonize` 拓扑矢量化与投影/地理面积量算；(51) 跨 CRS 矢量环逆仿射像元投影与 300-DPI 坐标格网/动态公制比例尺制图算子；(52) 声明式 JSON 跨步依赖模板解析与批处理流水线引擎 |

---

## 1. 基础统计、波段代数与光谱指数 (`src/core/`)

### 1.1 流式多波段统计与混合单/双遍直方图 (`computeRasterStatistics`)
- **单波段统计量**：设第 $b$ 波段有效像元集合为 $\Omega_b$（剔除 `NaN/Inf`、波段 `NoData` 及 GDAL 掩膜为 0 的像元），样本数 $N_b = |\Omega_b|$：
  $$\mu_b = \frac{1}{N_b}\sum_{x \in \Omega_b} x, \qquad \sigma_b^2 = \max\!\left(0,\; \frac{1}{N_b}\sum_{x \in \Omega_b} x^2 - \mu_b^2\right)$$
- **单/双遍自适应 256 桶直方图**：对紧凑整型波段（`Byte`/`Int16`/`UInt16` 及像元数 $\le 4\times 10^6$ 的 32 位整型）在第一遍流式扫描时同步维护频数表并直接聚合 256 桶直方图，免去二次读盘；对浮点波段采用两遍流式分桶。
- **联合有效协方差与 Pearson 相关矩阵**：仅在全部波段同时有效的交集 $\Omega_{\text{joint}} = \bigcap_{b=1}^{B} \Omega_b$ 上累加交叉矩，保证相关矩阵对称半正定。

### 1.2 波段四则代数与归一化差值光谱指数 (`computeBandArithmetic`)
- 支持 `Add`、`Subtract`、`Multiply`、`Divide` 以及 **归一化差值算子（`NormalizedDiff`）**：
  $$I_{\text{norm}} = \frac{A - B}{A + B}, \qquad |A + B| \le 10^{-12}(|A| + |B|) \implies \text{NaN}$$
  内置 **NDVI** $(\text{NIR}-\text{Red})/(\text{NIR}+\text{Red})$、**NDWI** $(\text{Green}-\text{NIR})/(\text{Green}+\text{NIR})$ 与 **NDBI** $(\text{SWIR}-\text{NIR})/(\text{SWIR}+\text{NIR})$ 快速生成。

---

## 2. 辐射定标、地形校正与空频域增强 (`src/alg/RasterRadiometry.*`, `RasterEnhancement.*`)

### 2.1 传感器线性辐射定标与流式 3 行 DEM 经验 C 地形校正
1. **线性辐射定标**：$L = \text{gain} \times \text{DN} + \text{offset}$。
2. **经验 C 地形校正（`CCorrection`）**：
   - 利用 $3\times 3$ 十字邻域中心差分计算东向坡度 $p = \frac{z(y,x+1)-z(y,x-1)}{2\cdot GT_1}$ 与北向坡度 $q = \frac{z(y+1,x)-z(y-1,x)}{2\cdot GT_5}$；
   - 构造地表单位外法向量 $\mathbf{n} = \frac{(-p, -q, 1)}{\sqrt{1+p^2+q^2}}$ 与东北天（ENU）太阳单位向量 $\mathbf{s} = (\sin\theta_z\sin\phi_s, \sin\theta_z\cos\phi_s, \cos\theta_z)$，通过纯代数点积求解局部太阳入射角余弦：
     $$\cos i = \mathbf{n}\cdot\mathbf{s} = \frac{\cos\theta_z - p\sin\theta_z\sin\phi_s - q\sin\theta_z\cos\phi_s}{\sqrt{1 + p^2 + q^2}}$$
     完全等价于传统坡度-坡向公式且规避了平地 $p=q=0$ 处坡向无定义奇点，全程仅驻留 **3 行环形 DEM 缓冲**；
   - 第一遍在受光像元（$\cos i > 10^{-8}$）上在线线性回归 $L = a\cos i + b$ 求天空漫散射补偿因子 $C = b/a$，第二遍执行水平面受光归一化 $L_{\text{corr}} = L \cdot \frac{\cos\theta_z + C}{\cos i + C}$。

### 2.2 灰度拉伸、4096 箱直方图变换、空域真卷积与基-2 2D-FFT
- **色调映射**：最小最大拉伸、百分比截断拉伸、标准差拉伸（$\mu \pm k\sigma$）、适配 11~16 bit 卫星数据的 **4096 箱（12-bit）CDF 直方图均衡化**，以及匹配目标正态分布 $\mathcal{N}(127.5, 42.5^2)$ 的**高斯直方图规定化**。
- **空域滤波与动态权重重归一化卷积**：支持 $3\times 3$ 均值、二项式高斯、拉普拉斯锐化、保边中值滤波，以及 $1\times 1 \sim 15\times 15$ 奇数阶二维真卷积（对平滑核在边界与 `NoData` 邻域按有效核权重和动态重归一化，彻底消除黑框伪影）。
- **二维快速傅里叶变换（2D-FFT）**：有效像元均值填充补齐至 $2^k$ 抑制边界振铃，自实现行列可分离基-2 Cooley-Tukey FFT，支持居中对数幅度谱可视化与高斯低通滤波 $H(u,v) = \exp\!\left(-\frac{D^2(u,v)}{2D_0^2}\right)$（$D_0 \in (0, \sqrt{0.5}]$ cycles/pixel）。

---

## 3. 几何配准、重采样与无人机粗校正 (`src/alg/RasterGeometry.*`)

- **标准化修正 Gram-Schmidt QR 双向仿射拟合**：严格隔离拟合控制点（GCP）与独立检查点（Check Points，无检查点时 `checkRmse = NaN`）；对控制点坐标做零均值单位标准差归一化后执行 Modified Gram-Schmidt QR 分解，防止正规方程条件数平方恶化。
- **128×128 分块反向映射重采样**：支持最近邻、双线性及二阶连续 **Catmull-Rom（$a=-0.5$）双三次卷积核**。
- **CRS 预对齐自动配准**：`OGRCoordinateTransformation` 跨投影缩略图预对齐 $\to$ Harris 角点 $\to$ 局部窗口零均值归一化互相关（ZNCC） $\to$ 双向左右一致性校验 $\to$ 三点最小集仿射 RANSAC 提纯 $\to$ 全局 QR 精化。
- **无人机单像共线方程粗正射校正**：摄站 WGS84 自动投影至对应 UTM 分带，按旋转矩阵 $R = R_z(\kappa)R_y(\phi)R_x(\omega)$ 建立固定地面高程平面 $Z = Z_{\text{ground}}$ 到相机像面的共线反投影网格重采样。

---

## 4. 多源全色锐化融合与 12 项定量评价 (`src/alg/RasterFusion.*`)

### 4.1 六种像素级全色锐化算法
1. **相关系数自适应加权融合（`Weighted`）**：按低分网格相关系数自动定权 $\omega_k = \frac{R_k}{1+R_k}$，$F_k = \omega_k \text{PAN}^*_k + (1-\omega_k)\text{MS}_{0,k}$。
2. **Brovey 色彩标准化融合（`Brovey`）**：$F_k = \text{MS}_{0,k}\cdot\text{PAN}^* / \max((R+G+B)/3, 10^{-6})$。
3. **三角 IHS 变换融合（`Ihs`）**：替换亮度分量 $I$，并对非 RGB 波段按比例调制支持任意多波段协同锐化。
4. **Jacobi-PCA 主成分融合（`Pca`）**：多光谱协方差阵 Jacobi 特征分解，用匹配后全色替换第一主成分 $\text{PC}_1$ 后正交逆变换。
5. **流式 Gram 矩阵正交化 Gram-Schmidt 融合（`GramSchmidt`）**：先在低分网格最小二乘回归拟合模拟全色 $P_{\text{sim}} = b_0 + \sum_{k=1}^B w_k\text{MS}_k \approx \text{PAN}_{\text{low}}$ 使第一分量对齐真实全色光谱响应；随后仅按 64 行流式扫描累加扩展向量 $\mathbf{X} = [P_{\text{sim}}, \text{MS}_{0,1}, \dots, \text{MS}_{0,B}]^T$ 的 **$(B+1)\times(B+1)$ 对称 Gram 内积矩阵 $G = \sum \mathbf{X}\mathbf{X}^T$** 推导全部正交投影系数，**将中间内存复杂度从 $O((B+1)WH)$ 降至常数级 $O((B+1)^2)$**。
6. **NNDiffuse 最近邻各向异性扩散融合（`NnDiffuse`）**：在 $(2r_d+1)^2$ 低分邻域内按全色局部高斯辐射相似度 $w_n = \exp\!\left(-\frac{(\text{PAN} - \text{PAN}_{\text{low}}(n))^2}{2\sigma^2}\right)$ 自适应扩散光谱与参考强度并比例注入细节。

### 4.2 12 项全分辨率与 Wald 降分辨率定量指标体系
单遍带 Halo 流式扫描同步计算：**信息熵（256 级）**、**联合熵（16 级多维直方图）**、**平均梯度（AG）**、**偏差指数（D）**、**$CC_{\text{MS}}$**、**$CC_{\text{PAN}}$**、**光谱角（SAM）**、**相对整体维数误差（ERGAS）**、**通用图像质量指数（UIQI）**，以及将融合结果按 $r\times r$ 块平均退化回原始低分尺度直接对比真实未插值 $\mathbf{MS}$ 的 **Wald 降分辨率 RMSE / SAM / ERGAS**。在 `compareFusion` 横向对比中自动合并所有待评影像的联合 $[\min, \max]$ 统一熵量化区间。

---

## 5. 图像分割、几何特征、GLCM 纹理与变化检测

- **图像分割（`RasterSegmentation`）**：迭代最优阈值法、Otsu 最大类间方差法、以及采用低梯度连通种子抑制过分割的**标记控制最小堆优先队列梯度分水岭（Marker-Controlled Watershed）**。
- **几何特征（`RasterFeature`）**：可分离高斯加权结构张量 **Harris 角点检测**（$R = \det(S) - k\,\text{tr}(S)^2$ + 邻域 NMS + `.corners.csv`）；四方向梯度脊线 NMS 双阈值滞后 **Canny 边缘 + 法线式 $\rho = x\cos\theta + y\sin\theta$ 标准 Hough 直线检测**（`.lines.csv`）。
- **二阶纹理（`RasterTexture`）**：滑动窗口合并 $0^\circ/45^\circ/90^\circ/135^\circ$ 四方向对称化 **Haralick GLCM**（OpenMP 行级局部栈无锁并行），同步输出 **ASM（能量）、Contrast（对比度）、IDM（逆差矩）、Entropy（纹理熵）** 四波段 Float32 GeoTIFF。
- **双时相变化检测（`RasterChangeDetection`）**：差值法 / 比值法 / **多波段变化向量分析（CVA，$D = \|\mathbf{v}_1 - \mathbf{v}_0\|_2$）** + Otsu / $\mu + k\sigma$ / 人工阈值 + 方形形态学开运算 + 8 连通最小图斑面积过滤 + 红色变化高亮叠加成图。

---

## 6. 非监督/监督统计分类与快速精度验证 (`src/alg/RasterClassification.*`)

- **确定性非监督聚类**：统一采用**最远点贪心初始化（Max-Min Farthest-Point）**与前两波段升序**规范化类别重排**，实现带提前距离剪枝的 **K-Means**、支持动态删小类（$\theta_N$）/最大标准差维分裂（$\theta_S$）/加权质心合并（$\theta_C$）的 **Ball & Hall ISODATA**，以及基于 **Log-Sum-Exp 防下溢 E 步 + 移位中心无抵消单遍 M 步（零 $O(KN)$ 责任度矩阵驻留）** 的**全协方差 GMM-EM**。
- **多边形 ROI 采样与自适应岭正则化最大似然分类（MLC）**：水平射线奇偶法（`pointInPolygon`）采样任意多边形 ROI，施加与类别平均方差同量纲的自适应对角岭正则化 $\Sigma'_c = \Sigma_c + \max(\lambda\cdot\text{tr}(\Sigma_c)/D,\; 10^{-9})I$，经列主元 Gauss-Jordan 消元同步求逆矩阵与对数行列式 $\ln|\Sigma'_c|$，并行评估贝叶斯高斯判别函数。
- **Bhattacharyya / JM 可分离度与 $O(D^2)$ 秩一降阶留一交叉验证（Rank-1 Downdated LOO-CV）**：
  - 计算全部类别对的 Bhattacharyya 距离 $B_{ij}$ 与饱和于 $[0, \sqrt{2}]$ 的 **Jeffries-Matusita 距离** $\text{JM}_{ij} = \sqrt{2(1 - e^{-B_{ij}})}$；
  - 利用精确秩一剔除恒等式在 $O(D^2)$ 内由全样本 $(\boldsymbol{\mu}_c, S_c)$ 推导剔除第 $p$ 个样本后的无偏参数：
    $$\boldsymbol{\mu}_{-p} = \frac{N_c \boldsymbol{\mu}_c - \mathbf{x}_p}{N_c - 1}, \qquad S_{-p} = S_c - \frac{N_c}{N_c - 1}(\mathbf{x}_p - \boldsymbol{\mu}_c)(\mathbf{x}_p - \boldsymbol{\mu}_c)^T$$
    将交叉验证单步统计重估复杂度从 $O(N_c D^2)$ 降低一个数量级，输出混淆矩阵、总体精度 OA、PA、UA 与 Cohen's Kappa 系数 $\kappa$。

---

## 7. v2.0 新增：ONNX 重叠滑窗 AI 语义分割、OGR 矢量化制图与 JSON 流水线

### 7.1 C++ ONNX Runtime 重叠滑窗二维汉宁窗无缝语义分割 (`RasterAiInference`)

1. **全局有效像元辐射归一化**：
   在切块前基于全图有效掩膜 $\Omega_{\text{valid}}$ 统一统计各通道参数，支持四种归一化模式：
   - `Scale01FromMinMax`（默认）：$\tilde{x}_{c}(p) = \frac{x_c(p) - \min_{q\in\Omega} x_c(q)}{\max(\max_{q\in\Omega} x_c(q) - \min_{q\in\Omega} x_c(q),\; 10^{-9})}$
   - `Reflectance10000`：$\tilde{x}_c(p) = x_c(p) / 10000.0$（标准地表反射率产品）
   - `PerBandZScore`：$\tilde{x}_c(p) = \frac{x_c(p) - \mu_c}{\max(\sigma_c,\; 10^{-9})}$
   - `Raw`：$\tilde{x}_c(p) = \alpha \cdot x_c(p)$
2. **对称镜像边界延拓与滑窗网格生成**：
   设滑窗尺寸为 $M \times N$（默认 $128 \times 128$），相邻滑窗重叠边距为 $O$（默认 $32$ 像元），步长 $S_y = M - O,\; S_x = N - O$。起始坐标向图像外偏置 $-O/2$ 并对越界坐标采用对称反射镜像映射（`mirrorCoordinate`），保证图像四边像元同样处于卷积感受野中心区域。
3. **二维可分离汉宁窗（2D Separable Hann Window）加权概率融合**：
   对每个滑窗输出的张量 logits $\mathbf{Z}^{(t)} \in \mathbb{R}^{K \times M \times N}$，先逐像元执行减最大值防溢出的 Softmax：
   $$P_k^{(t)}(v, u) = \frac{\exp(Z_k^{(t)}(v,u) - \max_j Z_j^{(t)}(v,u))}{\sum_{j=1}^K \exp(Z_j^{(t)}(v,u) - \max_l Z_l^{(t)}(v,u))}$$
   构造严格正定的二维可分离升余弦（Hann）空间权重窗（标准节点式 $W(v,u) = \frac{1}{4}\left(1 - \cos\frac{2\pi v}{M-1}\right)\left(1 - \cos\frac{2\pi u}{N-1}\right)$，工程实现采用半采样对称中心偏移并设保底下界 $\epsilon = 10^{-4}$ 以确保四角极限边界非零可微）：
   $$w_M(v) = \max\!\left(10^{-4},\; \frac{1}{2}\left[1 - \cos\!\left(\frac{2\pi(v + 0.5)}{M}\right)\right]\right), \qquad W(v, u) = w_M(v)\cdot w_N(u)$$
   将落入有效图像范围内的每个滑窗加权概率累加至全局缓冲并归一化，求得最终无缝语义类别 $\hat{y}(x,y)$ 与像素级最大后验置信度 $C(x,y) \in [0, 1]$：
   $$\bar{P}_k(y, x) = \frac{\sum_{t \ni (y,x)} W(y - y_0^{(t)},\; x - x_0^{(t)})\, P_k^{(t)}(y - y_0^{(t)},\; x - x_0^{(t)})}{\sum_{t \ni (y,x)} W(y - y_0^{(t)},\; x - x_0^{(t)})}$$
   $$\hat{y}(y, x) = \arg\max_{k \in \{1\dots K\}} \bar{P}_k(y, x), \qquad C(y, x) = \max_{k \in \{1\dots K\}} \bar{P}_k(y, x)$$
4. **棋盘格不相交颜色相位无锁并行（Checkerboard Color-Phase Parallelism）**：
   令相位周期 $P_y = \lceil M / S_y \rceil,\; P_x = \lceil N / S_x \rceil$，将二维滑窗索引 $(t_y, t_x)$ 划分为 $P_y \times P_x$ 个同余子集 $\mathcal{T}_{p_y, p_x} = \{(t_y, t_x) \mid t_y \equiv p_y \pmod{P_y},\; t_x \equiv p_x \pmod{P_x}\}$。由于同一相位内任意两个滑窗的起始距离至少为 $P_x S_x \ge N$，其覆盖区域在空间上**严格互不相交**，OpenMP 多核线程并发执行 `Ort::Session::Run` 与 `probAccum` 写入时无需任何互斥锁或原子操作，且在任意线程数下保持位级一致的确定性输出。

### 7.2 GDAL/OGR 碎斑筛滤矢量化与面积量算 (`RasterVectorize`)

1. **连通域碎斑形态学筛滤（`GDALSieveFilter`）**：在多边形化前，对连通像元数小于 `minPatchPixels`（默认 4~8 像元）的椒盐噪点分类图斑自动归并至邻接边界最长的宿主地物类别，显著压缩输出矢量节点数并提升专题制图美观度。
2. **栅格-矢量拓扑多边形提取（`GDALPolygonize`）**：按 8 连通或 4 连通提取精确沿着像元网格边缘闭合的 `OGRPolygon`（含外环与内部岛洞环），自动剔除 `class_id == 0` 与 `NoData` 背景图斑。
3. **投影平面与地理椭球自适应面积/周长量算**：
   - **投影坐标系（`IsProjected()`）**：获取坐标系线性单位转米系数 $u_m = \text{GetLinearUnits()}$，由格林公式平面多边形面积 `OGRPolygon::get_Area()` 直接得精确平方米面积 $A_{m^2} = A_{\text{raw}} \cdot u_m^2$ 及公顷面积 $A_{\text{hm}^2} = A_{m^2} / 10^4$；
   - **地理经纬度坐标系（`IsGeographic()`）**：根据多边形包围盒中心纬度 $\varphi_c$ 计算经度方向米制缩放因子 $k_{\lambda} = \frac{\pi}{180} R_{\oplus} \cos\varphi_c$ 与纬度方向缩放因子 $k_{\varphi} = \frac{\pi}{180} R_{\oplus}$，将度平方多边形顶点局部缩放至切平面计算近似米制面积与周长。
4. **跨 CRS 矢量环逆仿射像元投影（`readVectorOverlay`）**：当外部矢量与当前底图 CRS 不同时，自动构建 `OGRCoordinateTransformation` 将多边形环顶点重投影至底图 CRS，再由六参数 `GeoTransform` 的精确代数逆变换矩阵映射为连续栅格像元坐标 $(x_{\text{px}}, y_{\text{px}})$，供画布与制图器直接高速抗锯齿绘制。

### 7.3 300-DPI 出版级制图比例尺与坐标格网解算 (`CartographicComposer`)
- **动态公制比例尺步长优选**：由 `GeoTransform` 计算图幅水平地面分辨率 $\text{GSD}_x = \sqrt{GT_1^2 + GT_4^2}$（地理坐标按中心纬度换算米制），根据目标比例尺屏幕像素宽度反推实地跨度，自动吸附至最接近的规范制图数系 $\{1, 2, 5\} \times 10^k\;\text{m}$（如 `200 m` / `400 m` 或 `1 km` / `2 km`）。
- **四边地理/投影格网刻度（Graticule）**：自动求解图幅地理包围盒并按规范十进制间隔生成东西向（`E` / `°E`）与南北向（`N` / `°N`）主次刻度，渲染经典双线黑白斑马图廓与图内十字细格网。
