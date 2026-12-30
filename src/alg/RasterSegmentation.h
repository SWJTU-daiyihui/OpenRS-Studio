#pragma once

#include <QString>
#include <QStringList>

#include <functional>

// =========================================================================
// RasterSegmentation.h — 单波段遥感影像全局阈值分割与标记控制分水岭模块
// -------------------------------------------------------------------------
// 模块职责：
//   提供单波段遥感影像的迭代阈值分割、最大类间方差法（Otsu）以及标记控制
//   梯度分水岭分割。
//
// 关键约定：
//   - 源影像一律以只读模式（GDAL_OF_READONLY）打开，绝不覆盖输入或已有文件。
//   - 输入波段号 band 为 1 起始（1..bandCount），越界时报错返回。
//   - 无效像元定义：NoData、GDAL 有效掩膜为 0 或 NaN/Inf；一律不参与统计与
//     分割，输出像元写 0；若存在无效像元，则附加数据集级掩膜波段（255=有效，
//     0=无效）以便与背景或分水岭线区分。
//   - 输出格式为单波段 GeoTIFF（LZW 压缩、分块存储）：
//       * 阈值法（IterativeThreshold / Otsu）：GDT_Byte，255=前景（> 阈值），
//         0=背景（<= 阈值）或无效像元。
//       * 分水岭法（Watershed）：GDT_UInt16，1..N=区域编号，0=分水岭线、
//         未淹没孤立像元或无效像元。
// =========================================================================

// 支持的图像分割算法类型。
enum class SegmentationMethod {
    IterativeThreshold, // 迭代阈值：反复取前景与背景均值的中点逼近阈值，直至收敛
    Otsu,               // 最大类间方差（Otsu）：遍历直方图候选阈值，最大化类间方差
    Watershed           // 标记控制分水岭：平滑求梯度并提取低梯度种子，优先队列浸没
};

// 界面参数与核心算法共用的配置结构；未参与当前所选方法的字段会被忽略。
struct SegmentationOptions {
    SegmentationMethod method = SegmentationMethod::Otsu; // 当前选用的分割方法
    int band = 1;                 // 输入波段号（1 起始），超出 1..bandCount 时报错返回
    double tolerance = 0.5;       // 迭代阈值收敛容差（真实灰度单位），须 > 0 且有限
    int maxIterations = 100;      // 迭代阈值最大迭代次数，允许范围 1～10000
    int histogramBins = 256;      // 直方图级数（供阈值法及分水岭自动梯度阈值使用），2～65536
    double markerThreshold = -1.0; // 分水岭内部标记梯度上限；< 0 时自动取梯度图 Otsu 阈值
    int smoothingIterations = 2;  // 分水岭求梯度前 3×3 均值平滑次数（0～10），抑制过分割
};

// 分割结果的结构化统计记录：阈值、两类均值、像元计数、分水岭指标与过程摘要。
struct SegmentationReport {
    double threshold = 0;         // 阈值法为最终分割阈值（真实灰度）；分水岭为梯度标记阈值
    double foregroundMean = 0;    // 前景类（灰度 > threshold）均值；分水岭模式下为 0
    double backgroundMean = 0;    // 背景类（灰度 <= threshold）均值；分水岭模式下为 0
    qint64 foregroundPixels = 0;  // 阈值法为前景像元数；分水岭法为已分区有效像元数（> 0）
    qint64 backgroundPixels = 0;  // 阈值法为背景像元数；分水岭模式下为 0
    qint64 invalidPixels = 0;     // 无效像元数（NoData、掩膜 0 或非有限值），不参与统计
    double foregroundRatio = 0;   // foregroundPixels / (foregroundPixels + backgroundPixels)
    int iterations = 0;           // 迭代阈值实际迭代次数；Otsu 记为 1；分水岭记为 0
    double histogramMinimum = 0;  // 阈值法统计得到的有效像元最小灰度值；分水岭下为 0
    double histogramMaximum = 0;  // 阈值法统计得到的有效像元最大灰度值；分水岭下为 0
    int regionCount = 0;          // 分水岭内部标记区域总数（至少为 1）；阈值法下为 0
    qint64 boundaryPixels = 0;    // 分水岭有效像元中分水岭线及未淹没孤立像元数（不含缺测）
    double gradientThreshold = 0; // 分水岭实际采用的内部标记梯度阈值；阈值法下为 0
    QStringList lines;            // 分行组织的中文过程与结果摘要
    QString summaryText() const;  // 将 lines 用换行符拼接为完整摘要字符串
};

// 返回指定分割算法枚举对应的中文展示名称。
QString segmentationMethodName(SegmentationMethod method);

// 单波段栅格分割文件级入口：
// 校验参数 → 只读读取波段 → 执行阈值分割或分水岭浸没 → 原子写入 GeoTIFF 与可选掩膜。
// progress 接收 [0, 1] 进度，返回 false 时协作式取消；失败或取消均自动清理临时文件。
bool segmentRaster(const QString& input, const QString& output, const SegmentationOptions& options,
                   SegmentationReport* report, QString* error,
                   std::function<bool(double)> progress = {});

// 内置合成数据自检：验证双峰影像上的 Otsu、迭代阈值与分水岭分割、NoData 排除、
// 已存在输出文件的覆盖保护以及纯色退化影像处理。
bool segmentationSelfTest(QString* report);
