#pragma once

#include <QString>
#include <QStringList>

#include <functional>

// =========================================================================
// RasterChangeDetection.h — 双时相多波段遥感影像变化检测模块
// -------------------------------------------------------------------------
// 模块职责：
//   按「尺寸配准检查 → 代数差异图计算（差值 / 比值 / CVA）→ 阈值二值化 →
//   形态学开运算与最小图斑过滤 → RGB 变化叠加渲染」完整流水线实现双时相
//   遥感变化检测，并支持 OpenMP 多核并行加速。
//
// 关键约定：
//   - 前/后时相源影像均以只读模式（GDAL_OF_READONLY）打开，不能为同一文件，
//     且输出不能覆盖任一输入或已存在的目标/同名辅助文件。
//   - 仅校验两期影像行列尺寸一致（宽×高相同）；默认使用全部共同波段
//     1..min(B_before, B_after)，当 band > 0 时按 1 起始下标仅比较该波段。
//   - 联合有效掩膜：任一期、任一参与波段出现 NoData、GDAL 掩膜为 0 或 NaN/Inf，
//     以及比值法下前时相满足 |v₀| < 1e-6 时，该像元均判为无效并排除出统计。
//   - 输出格式为三波段 GDT_Byte GeoTIFF（LZW 压缩、分块存储，继承后时相地理参考）：
//       * 变化区有效像元：红色 (255, 32, 32)。
//       * 未变化有效像元：后时相展示波段（band > 0 ? band : 1）线性拉伸到 0～255 的灰度。
//       * 联合无效像元  ：黑色 (0, 0, 0)。
// =========================================================================

// 双时相像元级差异度量方法。
enum class ChangeMethod {
    Difference, // 差值法：D = Σ|v₁ - v₀| / B，对绝对亮度变化直观敏感
    Ratio,      // 比值法：D = Σ|v₁ / v₀ - 1| / B，可部分抑制乘性辐射差异（|v₀| < 1e-6 判无效）
    Cva         // 变化向量分析（CVA）：D = √(Σ(v₁ - v₀)²)，刻画多波段光谱变化欧氏幅度
};

// 差异图二值化阈值确定策略（统一按 D > threshold 判为变化）。
enum class ChangeThresholdMode {
    Otsu,      // 在 256 级差异图直方图上求最大类间方差自动阈值
    Manual,    // 直接使用人工指定的非负阈值 manualThreshold
    MeanSigma  // 统计阈值 T = μ + k · σ，适合未变化背景占主体且分布近似单峰的情形
};

// 界面参数与核心变化检测流程共用的配置结构。
struct ChangeDetectionOptions {
    ChangeMethod method = ChangeMethod::Cva;                      // 差异度量方法
    ChangeThresholdMode thresholdMode = ChangeThresholdMode::Otsu; // 阈值求解模式
    int band = 0;                 // 0 表示使用全部共同波段；> 0 表示 1 起始的单波段编号
    double manualThreshold = 0.0; // Manual 模式使用的非负有限差异阈值
    double sigmaFactor = 2.0;     // MeanSigma 模式中的标准差倍数 k，允许范围 (0, 10]
    int openRadius = 1;           // 形态学开运算方形结构元半径（0 表示跳过），范围 0～10
    int minimumPatchPixels = 30;  // 8 连通最小变化图斑像元数（0 表示跳过），范围 0～1000000
};

// 变化检测结果的结构化统计记录与过程摘要。
struct ChangeDetectionReport {
    double threshold = 0;      // 最终用于切分差异图的阈值
    double changeMean = 0;     // 后处理后变化区有效像元的平均差异值
    double noChangeMean = 0;   // 后处理后未变化区有效像元的平均差异值
    qint64 changedPixels = 0;  // 最终判为变化的像元总数
    qint64 totalPixels = 0;    // 影像总像元数（width × height）
    qint64 invalidPixels = 0;  // 联合无效像元数（任一期缺测或比值法分母过小）
    qint64 removedPatches = 0; // 最小图斑过滤剔除的 8 连通域个数
    qint64 removedPixels = 0;  // 最小图斑过滤剔除的像元总数
    double changedRatio = 0;   // 变化像元占有效像元的比例（0～1）
    int commonBands = 0;       // 实际参与差异计算的波段数量（单波段模式下为 1）
    QStringList lines;         // 分行组织的中文过程与结果摘要
    QString summaryText() const; // 将 lines 用换行符拼接为完整摘要字符串
};

// 返回指定差异度量枚举对应的中文展示名称。
QString changeMethodName(ChangeMethod method);

// 返回指定阈值策略枚举对应的中文展示名称。
QString changeThresholdName(ChangeThresholdMode mode);

// 双时相变化检测文件级入口：
// before 为前时相路径，after 为后时相路径，output 为输出三波段 Byte RGB 叠加 GeoTIFF 路径。
// progress 接收 [0, 1] 进度，返回 false 时协作式取消；失败或取消均自动清理临时文件。
bool detectChanges(const QString& before, const QString& after, const QString& output,
                   const ChangeDetectionOptions& options, ChangeDetectionReport* report,
                   QString* error, std::function<bool(double)> progress = {});

// 内置合成数据自检：在已知 20×20 亮度跃变块与单像元噪点上验证手动阈值、
// 开运算去噪、最小图斑过滤、Otsu 自动阈值以及两期尺寸不一致拦截。
bool changeDetectionSelfTest(QString* report);
