#pragma once

#include <QString>
#include <QStringList>
#include <QVector>
#include <functional>

// ============================================================================
// RasterFusion.h — 多源遥感影像像素级融合（Pansharpening）与定量质量评价模块
// ----------------------------------------------------------------------------
// 模块职责：
//   输入一景已配准的低分辨率多光谱（MS）影像与一景高分辨率全色（PAN）影像，
//   提供 6 种像素级融合算法（Weighted / Brovey / IHS / PCA / Gram-Schmidt /
//   NNDiffuse）、12 项融合质量定量评价指标与多方法横向对比（导出 CSV），
//   并在多光谱重采样、分量变换、邻域扩散及定量指标归约中支持 OpenMP 并行加速。
//
// 关键约定：
//   - 只读源图：所有输入影像均以 GDAL_OF_READONLY 打开，且禁止覆盖输入文件。
//   - 波段编号：FusionOptions 中的 redBand / greenBand / blueBand 均从 1 起始；
//               内部数组下标统一转换为从 0 起始。
//   - 网格与倍率：要求 PAN 为单波段、MS 波段数 >= 3、宽高均 > 2，且 PAN 宽高能被
//                 MS 宽高整除、横向与纵向分辨率比 ratio 一致。
//   - 无效值规则：任一 MS 波段（含插值非零权重邻点）或 PAN 缺测/NoData/NaN，
//                 输出该像元全部波段统一置 NaN（整像元传播）。
//   - 输出格式：与 PAN 同网格、与 MS 同波段数的分块压缩 Float32 GeoTIFF，
//               通过临时文件 .tmp 写完刷新后再原子改名，写入 FUSION_* 元数据。
// ============================================================================

// 六种像素级遥感影像融合方法枚举。
enum class FusionMethod {
    Weighted,     // 加权融合：按低分辨率全色与各波段相关系数定权后线性组合
    Brovey,       // Brovey 变换（色彩标准化）：按三波段均值归一化后注入全色亮度
    Ihs,          // IHS 变换：RGB→IHS，以匹配后的全色替换亮度分量 I，非 RGB 波段按比例注入
    Pca,          // 主成分变换：以低分辨率 MS 协方差分解，用匹配后的全色替换第一主成分 PC1
    GramSchmidt,  // Gram-Schmidt 变换：最小二乘模拟全色作第一分量正交化后以匹配全色替换
    NnDiffuse     // NNDiffuse 最近邻扩散：按低分辨率邻域全色高斯相似性扩散光谱并比例注入
};

// 多光谱影像上采样插值方式，与几何校正模块的三种重采样核保持一致。
enum class FusionResampling {
    Nearest,   // 最近邻插值：保留原始像元值，不引入新灰度
    Bilinear,  // 双线性插值：2×2 邻域加权平均（默认）
    Bicubic    // 双三次插值：4×4 邻域 Catmull-Rom（a = -0.5）核插值
};

// 界面参数与核心融合算法共用的配置结构。
struct FusionOptions {
    FusionMethod method = FusionMethod::Brovey;               // 所选融合算法（默认 Brovey）
    FusionResampling resampling = FusionResampling::Bilinear; // 多光谱上采样插值核（默认双线性）

    // 加权融合权重配置：autoWeights 为 true 时按低分辨率相关系数 R 自动计算 ω_P = R/(1+R)；
    // 为 false 时优先读取 bandWeights[k]（夹到 [0, 1]），长度不足的波段回落为自动权重。
    bool autoWeights = true;     // 是否根据相关系数自动定权
    QVector<double> bandWeights; // 手动指定的各波段全色权重 ω_P（0 起对应第 1..N 波段）

    // Brovey（计算亮度均值 S）与 IHS（三角模型变换）使用的三波段组合（1 起始编号）；
    // PCA、Gram-Schmidt 与 NNDiffuse 均对多光谱全部波段联合运算。
    int redBand = 1;   // 红波段编号（1 起）
    int greenBand = 2; // 绿波段编号（1 起）
    int blueBand = 3;  // 蓝波段编号（1 起）

    // 分量亮度匹配开关：
    // - true ：Weighted 逐波段直方图匹配到 MS0_k；Brovey 匹配到 S；IHS/PCA/GS 分别
    //          按累积直方图分位匹配到 I / PC1 / GS1；
    // - false：Weighted 与 Brovey 直接注入原始全色 DN；IHS/PCA/GS 退化为线性均值/标准差匹配。
    // （NNDiffuse 始终通过局部扩散全色 P_diff 做比例调制，不构造全局匹配表。）
    bool matchHistogram = true;

    // NNDiffuse 邻域扩散参数：窗口大小为 (2*diffusionRadius + 1)² 个低分辨率像元
    // （内部限幅至 1..8）；diffusionSigma <= 0 时按窗口内全色块均值的标准差自适应。
    int diffusionRadius = 2;     // 低分辨率邻域搜索半径（默认 2，即 5×5 窗口）
    double diffusionSigma = 0.0; // 高斯相似性核尺度 σ（<= 0 表示自适应）

    // 结果写盘前是否按各波段 2%–98% 累积直方图分位线性拉伸到 [0, 255]。
    // 默认 false，保留原始物理量浮点 DN，以便定量评价与反算。
    bool stretchOutput = false;
};

// 单项融合质量定量评价指标。perBand 存逐波段数值，overall 存跨波段综合值。
struct FusionMetric {
    QString name;            // 指标中文名（如 信息熵 / 联合熵 / 平均梯度 / 偏差指数 / 光谱角等）
    QString unit;            // 计量单位（bit / DN / deg；无量纲指标为空串）
    QVector<double> perBand; // 逐波段评价结果（全波段联合指标如联合熵/SAM/ERGAS 此项为空）
    double overall = 0.0;    // 综合值（逐波段指标一般为各波段算术平均）
    QString note;            // 计算公式与量化口径说明
};

// 融合或单景评价的结果汇总结构：包含可读文本行与结构化指标列表。
struct FusionReport {
    QStringList lines;            // 面向界面与日志的摘要文本行
    QVector<FusionMetric> metrics;// 结构化定量指标列表（由 evaluateFusion 填充）
    QString methodName;           // 本次融合方法中文名
    QString detail;               // 权重、特征值、模拟全色参数与直方图匹配等算法明细

    // 导出单行（含表头）CSV 指标字符串，供结果面板保存或 compareFusion 汇总。
    QString metricsCsv() const;
    // 拼接 lines、算法细节 detail 与质量指标 metrics 为多行可读报告文本。
    QString summaryText() const;
};

// 将融合方法枚举转换为统一中文名称，供界面与报告共用。
QString fusionMethodName(FusionMethod method);
// 将重采样方式枚举转换为统一中文名称，供界面与报告共用。
QString fusionResamplingName(FusionResampling resampling);

// 执行遥感影像融合主流程：
// 只读打开 MS 与 PAN → 校验尺寸与倍率 → 预处理与模型估计 → 分块融合 → 写 Float32 GeoTIFF。
// 参数 report 返回本次融合配置与算法细节（不含定量评价，评价请调用 evaluateFusion）；
// 参数 error 在失败或取消时写入可读中文原因；
// progress 接收 [0, 1] 进度，返回 false 表示取消，失败或取消都会清理临时文件。
bool fuseImages(const QString& msPath, const QString& panPath, const QString& output,
                const FusionOptions& options, FusionReport* report, QString* error,
                std::function<bool(double)> progress = {});

// 单景融合结果定量评价：
// 以原始 MS（按元数据 FUSION_RESAMPLING 上采样得 MS0）和原始 PAN 为基准，计算 12 项指标：
// 信息熵、联合熵、平均梯度、偏差指数、与 MS 相关系数、与 PAN 相关系数、光谱角 SAM、
// 相对整体误差 ERGAS、逐波段通用图像质量指数 UIQI 及均值，以及 Wald 降分辨率
// RMSE / SAM / ERGAS。熵量化区间取原始 MS 逐波段 [min, max]。
bool evaluateFusion(const QString& fusedPath, const QString& msPath, const QString& panPath,
                    FusionReport* report, QString* error);

// 多方法融合结果横向对比：
// 先合并原始 MS 与 fusedPaths 中全部结果的共同 [min, max] 作为统一熵量化区间，
// 逐景调用统一指标引擎计算后，原子写入 csvPath，并在 report 中返回可读汇总表。
// methods 仅在融合影像缺少 FUSION_METHOD 元数据时作为方法名兜底。
bool compareFusion(const QString& msPath, const QString& panPath, const QStringList& fusedPaths,
                   const QVector<FusionMethod>& methods, const QString& csvPath,
                   QString* report, QString* error);

// 内置合成数据自检（18 项单元测试）：验证六种融合算法的数值性质、IHS/Brovey 代数关系、
// NoData 整像元传播、元数据与地理参考、倍率整除校验、取消清理及评价指标判别性。
bool fusionSelfTest(QString* report);

// 外部多光谱/全色数据集端到端回归测试：对指定目录下成对影像运行六种融合方法与横向对比评价。
bool fusionCourseDataTest(const QString& datasetRoot, const QString& outputDirectory,
                          QString* report);
