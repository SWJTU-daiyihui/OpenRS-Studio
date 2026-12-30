#pragma once

// =========================================================================
// RasterTexture.h — 遥感影像灰度共生矩阵（GLCM）局部纹理特征提取模块
// -------------------------------------------------------------------------
// 模块职责：
//   基于单波段遥感影像在滑动窗口内构建四方向对称化灰度共生矩阵（GLCM），
//   提取 4 个经典 Haralick 二阶纹理统计量（ASM / CON / IDM / ENT），
//   并通过线程私有共生矩阵缓冲支持 OpenMP 多核并行加速。
//
// 关键约定：
//   - 源影像以只读方式（GDAL_OF_READONLY）打开，拒绝覆盖输入或已有文件；
//   - 输入波段号 band 为 1 起始（与 GDAL GetRasterBand 一致）；
//   - 影像像元总数上限为 4000 万，不支持复数波段；
//   - 窗口内将 4 个方向偏移 (d,0)、(d,d)、(0,d)、(-d,d) 的对称化计数合并
//     后再按总像元对数归一化（等价于按各方向像元对数加权平均）；
//   - 输出四波段 Float32 GeoTIFF：1=ASM、2=CON、3=IDM、4=ENT，外圈边界与
//     跳过像元均写入 NaN。
// =========================================================================

#include <QString>
#include <QStringList>

#include <functional>

// GLCM 支持输出的四个二阶纹理统计量枚举。
enum class GlcmMetric {
    Asm,      // 角二阶矩（能量）：Σ P(i,j)²，纹理越均匀值越大
    Contrast, // 对比度：Σ (i - j)² · P(i,j)，灰度反差/沟纹越深值越大
    Idm,      // 逆差矩（局部同质性）：Σ P(i,j) / (1 + (i - j)²)，纹理越规则值越大
    Entropy   // 熵：-Σ P(i,j) · log₂P(i,j)（仅统计 P > 0），纹理越复杂值越大
};

// GLCM 滑动窗口纹理提取参数。
struct GlcmOptions {
    int band = 1;       // 输入波段号（1 起始）
    int windowSize = 5; // 滑动窗口边长（像元），须为 3～15 之间的奇数
    int levels = 16;    // 线性灰度量化级数，范围 4～64；级数越大越精细但矩阵越稀疏
    int distance = 1;   // 共生像元偏移距离 d（像元），范围 1～4
};

// GLCM 纹理提取结果统计报告。
struct GlcmReport {
    double asmMean = 0;             // 所有已统计像元的 ASM 算术均值
    double contrastMean = 0;        // 所有已统计像元的 CON 算术均值
    double idmMean = 0;             // 所有已统计像元的 IDM 算术均值
    double entropyMean = 0;         // 所有已统计像元的 ENT 算术均值
    qint64 computedPixels = 0;      // 成功完成 GLCM 统计的内部像元数
    qint64 skippedPixels = 0;       // 内部窗口含缺测像元或有效对数为 0 而跳过的像元数
                                    // （距边缘不足 windowSize/2 的外圈像元不计入此项，输出为 NaN）
    double quantizationMinimum = 0; // 线性量化下界（全图有效像元最小值）
    double quantizationMaximum = 0; // 线性量化上界（纯色图退化为 minimum + 1.0）
    QStringList lines;              // 供界面展示的多行中文摘要
    QString summaryText() const;    // 将 lines 以换行符拼接为完整摘要字符串
};

// 返回 GLCM 纹理统计量对应的中文名称与缩写。
QString glcmMetricName(GlcmMetric metric);

// GLCM 纹理提取入口：输出四波段 Float32 GeoTIFF（1=ASM、2=CON、3=IDM、4=ENT，缺测为 NaN）。
// progress 回调返回 false 时中止计算并自动清理临时输出文件。
bool computeGlcmTexture(const QString& input,
                        const QString& output,
                        const GlcmOptions& options,
                        GlcmReport* report,
                        QString* error,
                        std::function<bool(double)> progress = {});

// 合成数据自检：对比平滑常量区与 2×2 棋盘区的输出，验证棋盘区对比度显著更高、角二阶矩更低。
bool textureSelfTest(QString* report);
