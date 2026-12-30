# OpenRS Studio 遥感算法数学原理与工程实现参考 (Algorithms Reference)

本文档系统梳理 **OpenRS Studio**（`openrs_core` 与 `openrs_alg`）自主实现的 **6 大领域、47 项遥感图像处理算法算子与定量评价模型**，详细给出其数学定义、数值稳定性设计、缺测像元（NoData / Mask / NaN）传播机制及工程复杂度特征。

---

## 算法全景索引

| 领域 | 源码模块 | 涵盖算法与定量模型（共 47 项） |
| :--- | :--- | :--- |
| **1. 基础统计、波段代数与光谱指数** | `src/core/RasterDocument.*`<br/>`src/core/RasterStatistics.*`<br/>`src/core/RasterArithmetic.*` | (1) 512×512 抽样分位数预览拉伸与 5 锚点伪彩色映射；(2) 单/双遍混合流式波段统计与 256 级直方图；(3) 联合有效多波段协方差与 Pearson 相关矩阵；(4) 像元中心六参数仿射地理坐标换算；(5) 双精度四则波段代数；(6) 归一化差值光谱指数（NDVI / NDWI / NDBI） |
| **2. 辐射定标、地形校正与空频域增强** | `src/alg/RasterRadiometry.*`<br/>`src/alg/RasterEnhancement.*` | (7) 线性辐射定标；(8) 流式 3 行 DEM 经验 C 地形校正；(9) 最小最大拉伸；(10) 百分比截断拉伸；(11) 标准差拉伸；(12) 4096 箱 CDF 直方图均衡化；(13) 高斯直方图规定化；(14) 3×3 有效重归一均值滤波；(15) 3×3 高斯平滑；(16) 3×3 拉普拉斯锐化；(17) 3×3 保边中值滤波；(18) 1~15 阶任意奇数二维真卷积；(19) 基-2 Cooley-Tukey 2D-FFT 居中对数幅度谱；(20) 2D-FFT 频域高斯低通滤波 |
| **3. 几何配准、重采样与无人机粗校正** | `src/alg/RasterGeometry.*` | (21) 标准化修正 Gram-Schmidt QR 双向仿射最小二乘拟合（GCP / 独立检查点分离）；(22) 最近邻分块反向重采样；(23) 双线性重采样；(24) 双三次 Catmull-Rom 重采样；(25) 空间参考预对齐 + Harris + ZNCC + 双向校验 + RANSAC 自动配准；(26) 无人机单像共线方程固定高程平面粗正射校正 |
| **4. 多源全色锐化融合与 12 项定量评价** | `src/alg/RasterFusion.*` | (27) 相关系数自适应加权融合；(28) Brovey 色彩标准化融合；(29) 三角 IHS 变换融合；(30) Jacobi 协方差特征分解 PCA 融合；(31) 流式 Gram 矩阵正交化 Gram-Schmidt (GS) 融合；(32) NNDiffuse 最近邻各向异性扩散融合；(33) 累积分布分位直方图匹配与线性矩匹配；(34)~(40) 12 项全分辨率及 Wald 降分辨率定量指标与统一量化跨方法横向评价引擎 |
| **5. 图像分割、几何特征、GLCM 纹理与变化检测** | `src/alg/RasterSegmentation.*`<br/>`src/alg/RasterFeature.*`<br/>`src/alg/RasterTexture.*`<br/>`src/alg/RasterChangeDetection.*` | (41) 迭代最优阈值分割；(42) Otsu 最大类间方差分割；(43) 标记控制优先队列梯度分水岭分割；(44) 可分离高斯结构张量 Harris 角点检测；(45) 四方向 NMS 双阈值滞后 Canny 边缘提取；(46) 法线式标准 Hough 直线检测；(47) 四方向对称化滑动窗口 Haralick GLCM 二阶纹理（ASM / CON / IDM / ENT）；(48) 双时相差值 / 比值 / CVA 变化向量分析 + 形态学开运算与 8 连通最小图斑过滤（注：细分达 48 项核心算子） |
| **6. 非监督/监督分类与统计精度验证** | `src/alg/RasterClassification.*` | 确定性最远点 K-Means 硬聚类；Ball & Hall ISODATA 动态分裂/合并聚类；全协方差 GMM-EM（Log-Sum-Exp + 移位中心单遍 M 步）；多边形射线法/矩形 ROI 采样与岭正则化高斯最大似然分类（MLC）；Bhattacharyya 与 JM 光谱可分离度矩阵；秩一降阶更新留一交叉验证（Rank-1 LOO-CV）与混淆矩阵 / OA / PA / UA / Kappa 评价 |

---

## 1. 基础统计、波段代数与光谱指数 (`src/core/`)

### 1.1 流式多波段统计与混合单/双遍直方图 (`computeRasterStatistics`)
- **单波段统计量**：设第 $b$ 波段有效像元集合为 $\Omega_b$（剔除 `NaN/Inf`、波段 `NoData` 及 GDAL 掩膜为 0 的像元），样本数 $N_b = |\Omega_b|$：
  $$\mu_b = \frac{1}{N_b}\sum_{x \in \Omega_b} x, \qquad \sigma_b^2 = \max\!\left(0,\; \frac{1}{N_b}\sum_{x \in \Omega_b} x^2 - \mu_b^2\right)$$
- **单/双遍自适应 256 桶直方图**：
  - 对紧凑整型波段（`Byte`、`Int16`、`UInt16`，以及总像元数 $\le 4\times 10^6$ 的 `Int32`/`UInt32`），在第一遍逐行分块流式扫描时同步维护精确频数表 `DN -> count`，扫描结束后直接在内存中聚合为覆盖 $[\min_b, \max_b]$ 的 256 级等宽直方图，**免去第二次磁盘读取**。
  - 对连续浮点波段（`Float32`/`Float64`）或超大 32 位整型波段，第一遍获取精确极值 $[\min_b, \max_b]$，第二遍复用同一行缓冲完成线性分桶。
- **联合有效协方差与 Pearson 相关矩阵**：仅在**所有波段同时有效**的共同像元集合 $\Omega_{\text{joint}} = \bigcap_{b=1}^{B} \Omega_b$（计数 $N_{\text{joint}}$）上累加交叉矩：
  $$\text{Cov}(i, j) = \frac{1}{N_{\text{joint}}}\sum_{p \in \Omega_{\text{joint}}} x_{p,i} x_{p,j} - \tilde{\mu}_i \tilde{\mu}_j, \qquad R_{ij} = \text{clamp}\!\left(\frac{\text{Cov}(i, j)}{\sqrt{\text{Cov}(i,i)\cdot\text{Cov}(j,j)}},\; -1,\; 1\right)$$

### 1.2 波段四则代数与归一化差值光谱指数 (`computeBandArithmetic`)
- 在 `double` 精度下逐行执行“波段—波段”或“波段—有限常数”运算，支持：
  - 基础代数：`Add` ($A + B$)、`Subtract` ($A - B$)、`Multiply` ($A \times B$)、`Divide` ($A / B$)。
  - **归一化差值算子（`NormalizedDiff`）**：
    $$I_{\text{norm}} = \frac{A - B}{A + B}$$
    为防止暗背景或互为相反数像元引发浮点奇异，施加相对分母稳定性判据 $|A + B| \le 10^{-12}(|A| + |B|)$，不满足时安全输出 `Float32 NaN`。
- **典型遥感光谱指数映射**：
  - **归一化植被指数（NDVI）**：$(\text{NIR} - \text{Red}) / (\text{NIR} + \text{Red})$
  - **归一化水体指数（NDWI）**：$(\text{Green} - \text{NIR}) / (\text{Green} + \text{NIR})$
  - **归一化建筑指数（NDBI）**：$(\text{SWIR} - \text{NIR}) / (\text{SWIR} + \text{NIR})$

---

## 2. 辐射定标、地形校正与空频域增强 (`src/alg/RasterRadiometry.*`, `RasterEnhancement.*`)

### 2.1 传感器线性辐射定标 (`RadiometryMethod::Calibration`)
将传感器原始数字量化值（DN）按元数据增益 $\text{gain}$ 与偏置 $\text{offset}$ 线性转换为大气顶层（TOA）辐亮度或表观反射率：
$$L = \text{gain} \times \text{DN} + \text{offset}$$

### 2.2 基于流式 DEM 的经验 C 地形校正 (`RadiometryMethod::CCorrection`)
针对山区地形起伏引起的向阳坡增亮与背阳坡变暗效应，严格核验源影像与米制 DEM 的行列尺寸、北向无旋转仿射网格及投影一致性后，采用**仅驻留 3 行 DEM 内存**的流式两遍算法：
1. **向量点积法求解局部太阳入射角余弦 $\cos i$**：
   利用 $3\times 3$ 十字邻域中心差分计算东向无量纲坡度 $p$ 与北向无量纲坡度 $q$（北向网格 $GT_5 < 0$ 自动补偿行方向符号）：
   $$p = \frac{z(y, x+1) - z(y, x-1)}{2\cdot GT_1}, \qquad q = \frac{z(y+1, x) - z(y-1, x)}{2\cdot GT_5}$$
   构造地表单位法向量 $\mathbf{n} = \frac{(-p, -q, 1)}{\sqrt{1 + p^2 + q^2}}$ 与东北天（ENU）太阳单位方向向量 $\mathbf{s} = (\sin\theta_z\sin\phi_s,\; \sin\theta_z\cos\phi_s,\; \cos\theta_z)$，点乘得：
   $$\cos i = \mathbf{n} \cdot \mathbf{s} = \frac{\cos\theta_z - p\sin\theta_z\sin\phi_s - q\sin\theta_z\cos\phi_s}{\sqrt{1 + p^2 + q^2}}$$
   该表达与传统坡度-坡向公式 $\cos\theta_z\cos\alpha + \sin\theta_z\sin\alpha\cos(\phi_s - \beta)$ 严格代数等价，且在平坦地形（$p = q = 0$）处无需调用无定义的 `atan2(0, 0)`，数值连续无奇点。
2. **第一遍受光像元在线线性回归估计经验常数 $C$**：
   筛选有效受光像元（$\cos i > 10^{-8}$），拟合线性模型 $L = a\cdot \cos i + b$，求得天空散射辐射经验补偿因子 $C = b / a$（若地形完全平坦或斜率 $a \le 0$ 导致回归退化则显式拦截报错，防止错误扭曲辐射值）。
3. **第二遍水平面受光归一化**：
   $$L_{\text{corr}} = L \times \frac{\cos\theta_z + C}{\cos i + C}$$
   背光面或分母满足 $\cos i + C \le 10^{-8}$ 的极端掠射像元统一输出 `NaN`。

### 2.3 灰度拉伸与 4096 箱直方图变换 (`toneMap`)
- **最小最大拉伸（`MinMax`）**、**百分比截断拉伸（`Percentile`）**、**标准差拉伸（`StandardDeviation`，区间 $[\mu - k\sigma, \mu + k\sigma]$）**：将源有效值域 $[v_{\text{low}}, v_{\text{high}}]$ 线性映射并截断至 $[0, 255]$，同时写入 `DISPLAY_RANGE_MIN=0` / `DISPLAY_RANGE_MAX=255` 避免画布二次分位数截断。
- **直方图均衡化（`Equalize`）**：采用 **4096 箱（12-bit 精度）** 累积分布函数 $F(b) = \frac{1}{N}\sum_{k=0}^{b} h_k$ 构建查找表，完美适配 11-bit / 12-bit / 16-bit 商业卫星数据，消除传统 256 箱量化带来的灰度断层：
  $$y = 255 \cdot \frac{F(b) - F_{\min}}{1 - F_{\min}}$$
- **高斯直方图规定化（`Normalize`）**：将源影像经验 CDF $F(b)$ 与目标正态分布 $\mathcal{N}(\mu_t = 127.5,\; \sigma_t = 42.5)$（在 $[0, 255]$ 内覆盖 $\mu_t \pm 3\sigma_t$）的离散理论 CDF 进行单调逆映射查表匹配。

### 2.4 空域滤波与二维真卷积 (`spatialFilter`)
- **内置算子**：$3\times 3$ 均值平滑（`Mean`）、$3\times 3$ 二项式高斯平滑（`Gaussian`，核 $\frac{1}{16}[1,2,1;2,4,2;1,2,1]$）、$3\times 3$ 四邻域拉普拉斯锐化（`Sharpen`，核 $[0,-1,0;-1,5,-1;0,-1,0]$）、$3\times 3$ 保边中值滤波（`Median`，仅对窗口内有效像元取中位数）。
- **自定义奇数阶二维真卷积（`CustomConvolution`）**：支持 $1\times 1 \sim 15\times 15$ 任意奇数阶核 $K$，严格按信号处理定义对核做 $180^\circ$ 翻转：
  $$g(x, y) = \sum_{u=-r}^{r}\sum_{v=-r}^{r} K(u, v)\, f(x - u, y - v)$$
  **缺测邻域动态重归一化**：对非零和正值平滑核，当窗口跨越影像边界或包含 `NoData` 邻点时，仅累加有效邻点并按有效核权重和重归一化，彻底消除影像四周与空洞边缘的黑框伪影。

### 2.5 自实现二维快速傅里叶变换与频域低通滤波 (`frequencyFilter`)
- 将单波段尺寸 $(W, H)$ 向上补齐至最小 2 的幂 $(N_x, N_y)$（缺测位置与补齐外延区填充有效像元均值 $\mu$ 以抑制边界阶跃振铃，工作内存受 `512 MiB` 安全上限保护），通过位逆序置换与蝶形运算执行行列可分离基-2 Cooley-Tukey 2D-FFT。
- **居中对数幅度谱（`Spectrum`）**：执行象限中心化（FFT Shift）后输出压缩动态范围的对数谱 $S(u,v) = \ln(1 + |F_{\text{shift}}(u,v)|)$ 并归一化至 $[0, 255]$。
- **频域高斯低通滤波（`LowPass`）**：设归一化空间频率距离 $D(u,v) = \sqrt{(u/N_x)^2 + (v/N_y)^2} \in [0, \sqrt{0.5}]$，传递函数为：
  $$H(u, v) = \exp\!\left(-\frac{D^2(u, v)}{2 D_0^2}\right), \qquad D_0 \in (0, 0.707107]\;\text{cycles/pixel}$$
  频域逐点相乘后经逆 2D-FFT 还原至空域裁剪为 $(W, H)$，原始缺测掩膜位置恢复为 `NaN`。

---

## 3. 几何配准、重采样与无人机粗校正 (`src/alg/RasterGeometry.*`)

### 3.1 标准化修正 Gram-Schmidt QR 双向仿射拟合 (`fitAffinePoints`)
- **控制点与检查点严格隔离**：输入同名点标记 `checkPoint = false`（控制点 GCP，数量 $N_c \ge 3$ 且不共线）与 `checkPoint = true`（独立检查点）。检查点**绝不参与矩阵拟合**，专门用于评估模型泛化定位误差 `checkRmse`（无检查点时记为 `NaN`，绝不以控制点残差冒充独立精度）。
- **坐标标准化与正交 QR 求解**：大范围像元坐标直接构造法方程 $A^TA$ 会使条件数平方恶化（$\kappa(A^TA) = \kappa(A)^2$）。本模块先对输入坐标做零均值单位标准差归一化：
  $$\tilde{x}_i = \frac{x_i - \bar{x}}{s_x}, \qquad \tilde{y}_i = \frac{y_i - \bar{y}}{s_y}$$
  对 $N_c \times 3$ 设计矩阵 $\tilde{A} = [\mathbf{1}, \tilde{\mathbf{x}}, \tilde{\mathbf{y}}]$ 执行**修正 Gram-Schmidt（Modified Gram-Schmidt）QR 分解** $\tilde{A} = Q R$，回代求解归一化参数后再反变换还原一阶仿射模型：
  $$X_{\text{ref}} = a_0 + a_1 x_{\text{src}} + a_2 y_{\text{src}}, \qquad Y_{\text{ref}} = a_3 + a_4 x_{\text{src}} + a_5 y_{\text{src}}$$
- **双向独立拟合**：同时拟合正向模型（源 $\to$ 参考，用于残差统计）与逆向模型（参考 $\to$ 源，供重采样网格反向寻址）。

### 3.2 分块反向映射与三核重采样 (`resampleAffineRaster`)
采用 `128 × 128` 输出瓦片分块反向映射（Inverse Mapping）：对每个输出瓦片四角及内部像元反算源影像包围盒，附加插值核所需的扩边（Halo），通过 `RasterIO` 一次性读取局部源窗口 `RasterWindow`，杜绝正向映射的像素空洞与整图内存占用。
1. **最近邻插值（`Nearest`）**：取 $(\lfloor x + 0.5 \rfloor, \lfloor y + 0.5 \rfloor)$，完全不引入新灰度值，适用于分类标签图重采样。
2. **双线性插值（`Bilinear`）**：$2\times 2$ 邻域双线性加权；任一非零权重邻点无效则输出 `NaN`。
3. **双三次卷积插值（`Bicubic`）**：$4\times 4$ 邻域张量积插值，采用二阶连续的 **Catmull-Rom 样条核（$a = -0.5$）**：
   $$W(t) = \begin{cases} 1.5|t|^3 - 2.5|t|^2 + 1, & 0 \le |t| \le 1 \\ -0.5|t|^3 + 2.5|t|^2 - 4|t| + 2, & 1 < |t| < 2 \\ 0, & |t| \ge 2 \end{cases}$$

### 3.3 空间参考预对齐自动配准流水线 (`automaticRegistration`)
1. **跨坐标系空间参考预对齐**：提取最长边 $\le 1000$ 像元的标准化单波段缩略图，通过 `OGRCoordinateTransformation` 构建“参考像元中心 $\to$ 参考地理坐标 $\to$ 源地理坐标 $\to$ 源像元中心”映射，将源缩略图重采样至参考缩略图网格，消除两景影像间的旋转、分辨率尺度与投影差异。
2. **Harris 显著角点均匀提取**：在参考缩略图上提取局部极大 Harris 角点作为待匹配特征点。
3. **局部零均值归一化互相关（ZNCC）与双向一致性检验**：在预对齐位置半径 `searchRadius` 内搜索 $(2r_p+1)^2$ 模板窗口的最大 ZNCC 响应（要求 $\rho \ge \text{minimumCorrelation}$），并反向从源向参考回搜验证互为最佳匹配，剔除重复纹理歧义点。
4. **RANSAC 鲁棒几何提纯**：随机最小三点采样拟合仿射变换，统计重投影误差低于全分辨率等效阈值的内点集（Inliers），最终在最大一致内点集上重新做全局 QR 最小二乘精化。

### 3.4 无人机单像共线方程平面粗校正 (`correctUavPlane`)
- 将 POS 数据中的摄站 WGS84 经纬度自动投影至所在分带的北/南半球 **UTM 米制平面坐标系** $(X_S, Y_S, Z_S)$，按摄影测量转角顺序构造相机坐标系（光轴指向 $-z$）到地面物方坐标系的旋转矩阵：
  $$R = R_z(\kappa)\, R_y(\phi)\, R_x(\omega)$$
- 由像幅四角光线与固定高程水平面 $Z = Z_{\text{ground}}$ 求交确定地面输出包围盒与默认地面采样距离 $\text{GSD} = \frac{Z_S - Z_{\text{ground}}}{f} \cdot \Delta p$；随后在分块反向映射中由共线方程直接计算任意地面网格点 $(X, Y, Z_{\text{ground}})$ 在传感器像面上的连续像点坐标 $(u, v)$ 完成插值重采样。

---

## 4. 多源全色锐化融合与 12 项定量评价 (`src/alg/RasterFusion.*`)

设已配准的低分辨率多光谱影像为 $\text{MS} \in \mathbb{R}^{H_m \times W_m \times B}$（$B \ge 3$），高分辨率全色影像为 $\text{PAN} \in \mathbb{R}^{(r H_m) \times (r W_m)}$（空间分辨率倍率 $r \in \mathbb{Z}^+$）。按所选插值核（最近邻 / 双线性 / 双三次）将 $\text{MS}$ 流式分块（每次 `kBlockRows = 64` 行）上采样至全色网格记为 $\text{MS}_0$，将 $\text{PAN}$ 按 $r \times r$ 块平均退化至低分网格记为 $\text{PAN}_{\text{low}}$。

### 4.1 六种像素级全色锐化（Pansharpening）算法

1. **相关系数自适应加权融合（`Weighted`）**：
   在低分辨率网格计算第 $k$ 波段与 $\text{PAN}_{\text{low}}$ 的相关系数 $R_k$，自动定权 $\omega_k = \frac{\max(R_k, 0)}{1 + \max(R_k, 0)}$（亦支持手动权重）：
   $$F_k = \omega_k \cdot \text{PAN}^*_k + (1 - \omega_k)\cdot \text{MS}_{0,k}$$
2. **Brovey 色彩标准化变换（`Brovey`）**：
   以所选三波段均值 $S = (\text{MS}_{0,R} + \text{MS}_{0,G} + \text{MS}_{0,B}) / 3$ 归一化光谱比例并注入匹配后全色强度：
   $$F_k = \frac{\text{MS}_{0,k}}{\max(S, 10^{-6})} \cdot \text{PAN}^*$$
3. **三角模型 IHS 变换融合（`Ihs`）**：
   将指定 RGB 三波段转换至亮度分量 $I = (R+G+B)/3$，以匹配到 $I$ 分布的全色 $I' = \text{Match}(\text{PAN}, I)$ 替换后执行加性细节注入 $\Delta = I' - I$（RGB 波段）或比例调制 $F_k = \text{MS}_{0,k} \cdot \frac{I'}{\max(I, 10^{-6})}$（近红外等其余波段，使 $B > 3$ 多波段影像全波段协同锐化）。
4. **PCA 主成分变换融合（`Pca`）**：
   计算多光谱波段均值 $\boldsymbol{\mu}$ 与 $B \times B$ 协方差矩阵 $\Sigma$，经 **Jacobi 特征分解** 得到按特征值降序排列的正交特征向量矩阵 $\Phi$。正变换 $\mathbf{PC} = \Phi^T(\mathbf{MS}_0 - \boldsymbol{\mu})$，用匹配到 $\text{PC}_1$ 分布的全色 $\text{PC}'_1$ 替换第一主成分，再经正交逆变换 $\mathbf{F} = \Phi\,\mathbf{PC}' + \boldsymbol{\mu}$ 还原。
5. **流式 Gram 矩阵正交化 Gram-Schmidt 融合（`GramSchmidt`）**：
   - **低频模拟全色回归**：在低分网格用最小二乘法拟合 $P_{\text{sim}} = b_0 + \sum_{k=1}^B w_k \text{MS}_k \approx \text{PAN}_{\text{low}}$，从而使第一分量精确对齐全色传感器的光谱响应函数（克服 PCA 第一主成分方向偏离全色光谱响应的固有缺陷）。
   - **极低内存流式 Gram 正交化**：由于经典 GS 正交投影系数 $c_{k,i} = \frac{\langle X_k, GS_i \rangle}{\langle GS_i, GS_i \rangle}$ 完全由扩展向量 $\mathbf{X} = [P_{\text{sim}}, \text{MS}_{0,1}, \dots, \text{MS}_{0,B}]^T$ 的 $(B+1)\times(B+1)$ 对称内积矩阵 $G = \sum \mathbf{X}\mathbf{X}^T$ 唯一决定，本工程**仅流式扫描累加 $(B+1)\times(B+1)$ 标量矩阵 $G$** 即可代数推导出全部正交基展开系数与投影系数，**无需在内存中驻留 $B+1$ 个高分辨率正交分量波段**！
   - **分量替换与逆变换**：用匹配到 $P_{\text{sim}}$ 分布的 $G'_1 = \text{Match}(\text{PAN}, P_{\text{sim}})$ 替换 $GS_1$，逐块还原 $F_k = GS_{k+1} + \sum_{i=1}^k c_{k,i} G'_i$（其中 $i \ge 2$ 时 $G'_i = GS_i$）。
6. **NNDiffuse 最近邻各向异性扩散融合（`NnDiffuse`）**：
   对每个高分像元 $(x, y)$，在其所属低分像元为中心的 $(2r_d + 1)^2$ 邻域 $\mathcal{N}$ 内，根据全色局部辐射相似性自适应扩散光谱（尺度 $\sigma$ 默认自适应取邻域 $\text{PAN}_{\text{low}}$ 标准差）：
   $$w_n = \exp\!\left(-\frac{(\text{PAN}(x,y) - \text{PAN}_{\text{low}}(n))^2}{2\sigma^2}\right), \qquad \tilde{w}_n = \frac{w_n}{\sum_{m \in \mathcal{N}} w_m}$$
   $$P_{\text{diff}}(x,y) = \sum_{n \in \mathcal{N}} \tilde{w}_n\,\text{PAN}_{\text{low}}(n), \qquad S_k(x,y) = \sum_{n \in \mathcal{N}} \tilde{w}_n\,\text{MS}_k(n), \qquad F_k(x,y) = S_k(x,y)\cdot\frac{\text{PAN}(x,y)}{\max(P_{\text{diff}}(x,y), 10^{-6})}$$

### 4.2 12 项全分辨率与 Wald 协议定量评价体系 (`evaluateFusion` / `compareFusion`)

单遍流式扫描（底边附带 1 行 Halo 用于纵向前向差分）在融合结果 $\mathbf{F}$、上采样多光谱 $\mathbf{MS}_0$ 与 $\mathbf{PAN}$ 三者共同有效掩膜上同步计算 12 项指标：

| 序号 | 指标名称 | 物理意义与数学定义 | 理想趋势 |
| :---: | :--- | :--- | :---: |
| 1 | **信息熵 (Entropy)** | 逐波段 256 级量化香农熵 $H_k = -\sum_{l=0}^{255} p_l \log_2 p_l$（单位：bit）。`compareFusion` 自动合并所有待对比影像与原始 MS 的联合 $[\min, \max]$ 统一量化口径，杜绝拉伸尺度导致的虚假高熵。 | 信息丰富度 |
| 2 | **联合熵 (Joint Entropy)** | 前 $\le 4$ 个波段 16 级（4-bit，$16^B$ 联合直方图）多维香农联合熵，度量跨波段联合信息容量。 | 越大越丰富 |
| 3 | **平均梯度 (AG)** | 空间清晰度指标：$\text{AG}_k = \frac{1}{N_g}\sum \sqrt{\frac{(\Delta_x F_k)^2 + (\Delta_y F_k)^2}{2}}$。 | 越大越清晰 |
| 4 | **偏差指数 (Deviation Index)** | 相对光谱绝对偏差：$D_k = \frac{1}{N}\sum \frac{|F_k - \text{MS}_{0,k}|}{\max(|\text{MS}_{0,k}|, 10^{-6})}$。 | $\to 0$ |
| 5 | **与多光谱相关系数 ($CC_{\text{MS}}$)** | $\text{Corr}(F_k, \text{MS}_{0,k})$，衡量全局光谱结构保持度。 | $\to 1$ |
| 6 | **与全色相关系数 ($CC_{\text{PAN}}$)** | $\text{Corr}(F_k, \text{PAN})$，衡量高频空间细节注入强度。 | 越高细节越强 |
| 7 | **光谱角制图 (SAM)** | 多维光谱向量夹角均值（度）：$\text{SAM} = \frac{180}{\pi N}\sum \arccos\!\left(\frac{\langle \mathbf{F}, \mathbf{MS}_0 \rangle}{\|\mathbf{F}\|_2 \|\mathbf{MS}_0\|_2}\right)$，对线性亮度缩放不变。 | $\to 0^\circ$ |
| 8 | **相对整体维数误差 (ERGAS)** | $\text{ERGAS} = 100 \cdot \frac{1}{r}\sqrt{\frac{1}{B}\sum_{k=1}^B \left(\frac{\text{RMSE}(F_k, \text{MS}_{0,k})}{\mu(\text{MS}_{0,k})}\right)^2}$。 | $\to 0$ |
| 9 | **通用图像质量指数 (UIQI)** | Wang & Bovik 结构失真指数：$Q_k = \frac{4\sigma_{xy}\bar{x}\bar{y}}{(\sigma_x^2 + \sigma_y^2)(\bar{x}^2 + \bar{y}^2)} \in [-1, 1]$，同时耦合相关损失、亮度畸变与对比度畸变。 | $\to 1$ |
| 10 | **Wald 降分辨率 RMSE** | 按 Wald 一致性协议将融合图 $\mathbf{F}$ 做 $r\times r$ 块平均退化回原始低分辨率网格 $\mathbf{F}_{\downarrow}$，直接与未经插值的**真实原始多光谱 $\mathbf{MS}$** 计算均方根误差。 | $\to 0$ |
| 11 | **Wald 降分辨率光谱角** | 退化融合影像 $\mathbf{F}_{\downarrow}$ 与真实原始 $\mathbf{MS}$ 之间的光谱夹角（度）。 | $\to 0^\circ$ |
| 12 | **Wald 降分辨率 ERGAS** | 退化融合影像 $\mathbf{F}_{\downarrow}$ 相对于真实原始 $\mathbf{MS}$ 的相对整体误差。 | $\to 0$ |

---

## 5. 图像分割、几何特征、GLCM 纹理与变化检测 (`src/alg/RasterSegmentation.*`, `RasterFeature.*`, `RasterTexture.*`, `RasterChangeDetection.*`)

### 5.1 图像分割 (`segmentRaster`)
1. **迭代最优阈值法（`IterativeThreshold`）**：以有效灰度极值中点为初值 $T_0$，反复迭代计算背景均值 $\mu_B(T_t)$ 与前景均值 $\mu_F(T_t)$ 并更新 $T_{t+1} = \frac{1}{2}(\mu_B + \mu_F)$，直至 $|T_{t+1} - T_t| \le \varepsilon$。
2. **最大类间方差法（`Otsu`）**：在等宽直方图上遍历全部候选分割点，最大化类间方差 $\sigma_B^2(T) = \omega_0(T)\omega_1(T)[\mu_0(T) - \mu_1(T)]^2$。
3. **标记控制梯度分水岭分割（`Watershed`）**：
   - 先执行可配置轮次的 $3\times 3$ 有效均值平滑抑制高频噪声，再计算中心差分梯度幅值场 $G(x,y)$；
   - 提取低梯度平坦区（阈值默认由梯度场的 Otsu 自动确定）的 8 连通分量作为内部区域种子标记 `1..N`（从源头克制传统局部极小值分水岭的严重过分割问题）；
   - 基于最小堆优先队列（Min-Heap Priority Queue）按梯度由低到高执行模拟浸没，不同盆地交汇处自动标定为分水岭脊线（`0`）。

### 5.2 几何特征提取 (`detectHarrisCorners` / `detectHoughLines`)
1. **Harris 角点检测**：可分离高斯平滑（尺度 $\sigma$）$\to$ $3\times 3$ Sobel 梯度 $(G_x, G_y)$ $\to$ $3\times 3$ 高斯加权累加二阶结构张量 $S = W * \begin{bmatrix} G_x^2 & G_x G_y \\ G_x G_y & G_y^2 \end{bmatrix}$ $\to$ 计算角点响应：
   $$R = \det(S) - k \cdot (\text{tr}(S))^2, \qquad k \in (0, 0.25]$$
   经相对峰值阈值筛选、方形邻域非极大值抑制（NMS）及 Top-N 降序截断后，同步输出 Float32 响应 GeoTIFF 与 `.corners.csv` 坐标表。
2. **Canny 边缘 + 标准法线式 Hough 直线检测**：
   - **Canny 前端**：高斯平滑 $\to$ Sobel 幅值与方向角量化（$0^\circ / 45^\circ / 90^\circ / 135^\circ$ 四方向梯度脊线非极大值抑制）$\to$ 高低双阈值 8 连通滞后追踪（Hysteresis）。
   - **Hough 参数空间投票**：每个边缘像元按法线极坐标方程 $\rho = x\cos\theta + y\sin\theta$（$\theta \in [0^\circ, 180^\circ)$）向离散累加器投票；采用带邻域清零抑制的贪心峰值提取算法检出显著地物直线，输出三值 Byte GeoTIFF（`255`=检出直线，`128`=其余 Canny 边缘，`0`=背景）及 `.lines.csv`。

### 5.3 滑动窗口四方向对称化 Haralick GLCM 纹理 (`computeGlcmTexture`)
1. **全局线性灰度量化**：将有效灰度区间 $[v_{\min}, v_{\max}]$ 线性均匀量化至离散级数 $L \in [4, 64]$（默认 $16$ 或 $32$ 级）。
2. **四方向对称共生概率阵构建**：在每个奇数滑动窗口 $W \times W$（$3 \le W \le 15$，不含任何缺测像元）内，同时统计步长 $d \in [1, 4]$ 在 $0^\circ\,(d,0)$、$45^\circ\,(d,d)$、$90^\circ\,(0,d)$、$135^\circ\,(-d,d)$ 四个方向上的无向对称像元对 $(i, j)$ 与 $(j, i)$，合并归一化为旋转不敏感的联合概率矩阵 $P(i, j)$。
3. **四波段二阶 Haralick 统计量同步输出**（OpenMP 行级无锁并行）：
   - **Band 1 — 角二阶矩 / 能量（ASM）**：$\sum_{i,j} P(i,j)^2$（度量纹理均匀度）
   - **Band 2 — 对比度（Contrast）**：$\sum_{i,j} (i - j)^2 P(i,j)$（度量局部灰度沟纹深度与边缘锐度）
   - **Band 3 — 逆差矩 / 同质性（IDM）**：$\sum_{i,j} \frac{P(i,j)}{1 + (i - j)^2}$（度量局部纹理规则性）
   - **Band 4 — 纹理信息熵（Entropy）**：$-\sum_{P(i,j) > 0} P(i,j)\log_2 P(i,j)$（度量纹理随机复杂度）

### 5.4 双时相遥感变化检测流水线 (`detectChanges`)
1. **联合掩膜与多算子差异图**：对前后时相共同波段 $b = 1 \dots B$ 构建联合有效掩膜，支持三种差异度量：
   - **差值法（`Difference`）**：$D = \frac{1}{B}\sum_{b=1}^B |v_{1,b} - v_{0,b}|$
   - **比值法（`Ratio`）**：$D = \frac{1}{B}\sum_{b=1}^B \left|\frac{v_{1,b}}{v_{0,b}} - 1\right|$（$|v_{0,b}| < 10^{-6}$ 自动置为无效防数值爆炸）
   - **变化向量分析（`Cva`）**：多维光谱空间欧氏变化幅度 $D = \sqrt{\sum_{b=1}^B (v_{1,b} - v_{0,b})^2}$
2. **自适应/统计阈值切分**：支持 256 级直方图 `Otsu` 自动阈值、统计单峰背景阈值 `MeanSigma`（$T = \mu_D + k\sigma_D$）及人工阈值 `Manual`。
3. **两级空间后处理与叠加成图**：先执行方形结构元**二值形态学开运算**（先腐蚀断开细碎伪变化桥接、再膨胀恢复主体轮廓），再通过 8 连通域广度优先搜索执行**最小图斑面积过滤**（剔除像元数 $< N_{\min}$ 的孤立椒盐噪点），最终以后时相拉伸灰度为底图、红色 `(255, 32, 32)` 高亮叠加变化图斑输出三波段 GeoTIFF。

---

## 6. 非监督/监督分类与统计精度验证 (`src/alg/RasterClassification.*`)

所有非监督聚类均采用**确定性最远点初始化（Max-Min Farthest-Point Initialization）**代替随机数种子，且在收敛后按前两波段聚类中心升序执行**规范化类别重排（Canonical Cluster Ordering）**，保证在任意平台与任意 OpenMP 线程数下结果 100% 可复现。

### 6.1 K-Means 聚类 (`ClassificationMethod::KMeans`)
- **最近邻指派（带提前距离剪枝）**：寻找 $c^* = \arg\min_c \sum_{d=1}^D (x_{id} - \mu_{cd})^2$，内层维度累加一旦超过当前最优距离立即 `break` 剪枝；OpenMP 并行区采用线程私有质心和与计数数组归约。
- **空类自愈与 $L_\infty$ 收敛**：若某簇样本数归零，确定性重定位至当前距所属中心最远的有效像元；当 $\max_{c,d}|\mu_{cd}^{(t+1)} - \mu_{cd}^{(t)}| \le \varepsilon$ 或零标签变更时停止。

### 6.2 Ball & Hall ISODATA 动态自组织聚类 (`ClassificationMethod::Isodata`)
在允许类别区间 $[K_{\min}, K_{\max}]$ 内围绕期望类数 $K_0$ 动态演化拓扑结构：
1. **删过小类**：样本数 $N_c < \theta_N$ 的稀疏簇在不低于 $K_{\min}$ 的前提下自动淘汰并重指派；
2. **沿最大方差维分裂**：在满足分裂轮次条件且 $K < K_{\max}$ 时，若某类最大波段标准差 $\sigma_{c,\max} > \theta_S$、样本数 $N_c \ge 2(\theta_N + 1)$ 且类内平均距离大于全局平均距离（或 $K \le K_0/2$），沿最大方差维度 $d^*$ 分裂为 $\boldsymbol{\mu}_c \pm 0.5\,\sigma_{c,\max}\mathbf{e}_{d^*}$；
3. **按类间欧氏距离加权合并**：在合并轮次对中心距离 $D_{ij} < \theta_C$ 的簇对按距离升序贪心合并至多 $L$ 对互不相交簇，新质心取样本量加权平均 $\frac{N_i\boldsymbol{\mu}_i + N_j\boldsymbol{\mu}_j}{N_i + N_j}$。

### 6.3 全协方差高斯混合模型 EM 聚类 (`ClassificationMethod::Gmm`)
以 15 轮确定性 K-Means 热启动初始化参数 $\{\pi_k, \boldsymbol{\mu}_k, \Sigma_k\}_{k=1}^K$，交替迭代：
- **Log-Sum-Exp 数值稳定 E 步**：令对数分量密度 $\ell_{ik} = \ln\pi_k - \frac{1}{2}\ln|\Sigma'_k| - \frac{1}{2}(\mathbf{x}_i - \boldsymbol{\mu}_k)^T(\Sigma'_k)^{-1}(\mathbf{x}_i - \boldsymbol{\mu}_k) - \frac{D}{2}\ln(2\pi)$，记 $m_i = \max_k \ell_{ik}$，则后验责任度与总对数似然为：
  $$\gamma_{ik} = \frac{\exp(\ell_{ik} - m_i)}{\sum_{j=1}^K \exp(\ell_{ij} - m_i)}, \qquad \ln\mathcal{L} = \sum_{i=1}^{N} \left(m_i + \ln\sum_{j=1}^K \exp(\ell_{ij} - m_i)\right)$$
  彻底消除高维马氏距离较大时 $\exp(\ell_{ik})$ 直接下溢为 `0.0` 导致的 `0 / 0 = NaN` 崩溃。
- **移位中心单遍无抵消 M 步（零 $O(KN)$ 责任度矩阵驻留）**：E 步计算出单像元 $\gamma_{ik}$ 后，立即以旧均值 $\boldsymbol{\mu}_k^{\text{old}}$ 为局部原点，在线程私有缓冲中累加移位偏差 $\boldsymbol{\delta}_i = \mathbf{x}_i - \boldsymbol{\mu}_k^{\text{old}}$ 的一阶加权和与二阶外积，既省去了数百兆的 $N \times K$ 责任度矩阵内存，又避免了 $\mathbb{E}[XX^T] - \mu\mu^T$ 的浮点大数相消：
  $$N_k = \sum_i \gamma_{ik}, \quad \Delta\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_i \gamma_{ik}\boldsymbol{\delta}_i, \quad \boldsymbol{\mu}_k^{\text{new}} = \boldsymbol{\mu}_k^{\text{old}} + \Delta\boldsymbol{\mu}_k$$
  $$\Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_i \gamma_{ik}\boldsymbol{\delta}_i\boldsymbol{\delta}_i^T - \Delta\boldsymbol{\mu}_k\Delta\boldsymbol{\mu}_k^T + \lambda_{\text{reg}} I$$
- 收敛后按最大后验概率（MAP）输出硬划分标签及各类平均最大后验置信度。

### 6.4 多边形 ROI 采样与岭正则化最大似然监督分类 (`MaximumLikelihood`)
- **任意多边形/矩形 ROI 几何采样**：通过经典水平射线奇偶交叉法（Ray Casting，`pointInPolygon`）精确判定像元中心 $(x + 0.5, y + 0.5)$ 是否落在用户绘制的凸/凹多边形内部；在单独执行训练样本评价（`evaluateTrainingSamples`）时，仅按各 ROI 的裁剪外接包围盒直接调用窗口级 `RasterIO`，**无需将整幅大图读入内存**。
- **自适应对角岭正则化与列主元 Gauss-Jordan 求逆**：
  为克服高光谱相关性或窄小地物 ROI 引起的协方差矩阵奇异/病态，采用与类别平均方差同量纲的自适应岭正则化：
  $$\Sigma'_c = \frac{1}{N_c - 1}\sum_{p=1}^{N_c}(\mathbf{x}_p - \boldsymbol{\mu}_c)(\mathbf{x}_p - \boldsymbol{\mu}_c)^T + \max\!\left(\lambda \cdot \max\!\left(\frac{\text{tr}(\Sigma_c)}{D},\; 10^{-12}\right),\; 10^{-9}\right) I$$
  通过列主元高斯-约当消元同步求得逆矩阵 $(\Sigma'_c)^{-1}$ 与对数行列式 $\ln|\Sigma'_c| = \sum_{d=1}^D \ln|\text{pivot}_d|$，逐像元并行评估贝叶斯高斯对数后验判别函数：
  $$g_c(\mathbf{x}) = \ln P(\omega_c) - \frac{1}{2}\ln|\Sigma'_c| - \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_c)^T(\Sigma'_c)^{-1}(\mathbf{x} - \boldsymbol{\mu}_c)$$

### 6.5 Bhattacharyya / JM 可分离度与秩一更新留一交叉验证 (`evaluateTrainingSamples`)
1. **Bhattacharyya 距离与 Jeffries-Matusita (JM) 距离**：
   对任意类别对 $(i, j)$，令平均协方差 $\Sigma_{\text{avg}} = \frac{1}{2}(\Sigma'_i + \Sigma'_j)$：
   $$B_{ij} = \frac{1}{8}(\boldsymbol{\mu}_i - \boldsymbol{\mu}_j)^T \Sigma_{\text{avg}}^{-1}(\boldsymbol{\mu}_i - \boldsymbol{\mu}_j) + \frac{1}{2}\ln\frac{|\Sigma_{\text{avg}}|}{\sqrt{|\Sigma'_i|\cdot|\Sigma'_j|}}$$
   $$\text{JM}_{ij} = \sqrt{2\left(1 - e^{-B_{ij}}\right)} \in [0, \sqrt{2}]$$
   相比无上界的欧氏/马氏距离或线性散度，JM 距离与转换散度（Transformed Divergence, $\text{TD}_{ij} = 2(1 - e^{-D_{ij}/8})$）均引入负指数饱和映射：当两类已充分可分时渐近趋于上界 $\sqrt{2} \approx 1.4142$（或 TD 的 $2.0$），避免某对极远类别在多类平均可分离度中掩盖易混淆类别对的缺陷，且 JM 距离直接给出理论贝叶斯错分率紧上界。
2. **精确秩一降阶留一交叉验证（Rank-1 Downdated LOO-CV）**：
   直接重采样回代评价（Resubstitution）因测试点已参与自身均值和协方差估计，在样本较少时会严重高估分类精度。本模块采用留一交叉验证（每类等步长抽样上限 `2,000` 个代表像元），并利用**精确秩一剔除恒等式**在 $O(D^2)$ 时间内由全样本统计量 $(\boldsymbol{\mu}_c, S_c)$ 直接推导出剔除第 $p$ 个样本 $\mathbf{x}_p$ 后的无偏均值与离差平方和矩阵，彻底省去 $O(N_c D^2)$ 重复遍历：
   $$\boldsymbol{\mu}_{-p} = \frac{N_c \boldsymbol{\mu}_c - \mathbf{x}_p}{N_c - 1}, \qquad S_{-p} = S_c - \frac{N_c}{N_c - 1}(\mathbf{x}_p - \boldsymbol{\mu}_c)(\mathbf{x}_p - \boldsymbol{\mu}_c)^T$$
   $$\Sigma'_{-p} = \frac{S_{-p}}{N_c - 2} + \delta_{\text{reg}, c} I$$
3. **混淆矩阵与 Cohen's Kappa 系数**：
   由预测类别（行）与真实参考类别（列）构成的 $K \times K$ 混淆矩阵 $X = [x_{ij}]$ 导出：
   - **总体精度（OA）**：$\text{OA} = \frac{\sum_{i=1}^K x_{ii}}{N}$
   - **生产者精度（PA，1 - 漏分误差）**：$\text{PA}_c = \frac{x_{cc}}{x_{+c}}$；**用户精度（UA，1 - 错分误差）**：$\text{UA}_c = \frac{x_{cc}}{x_{c+}}$
   - **Kappa 系数**：剔除随机猜测一致性 $P_e = \frac{1}{N^2}\sum_{i=1}^K x_{i+} x_{+i}$ 后的净一致性指标：
     $$\kappa = \frac{\text{OA} - P_e}{1 - P_e}$$
