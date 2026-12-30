#pragma once

// =========================================================================
// RasterEnhancement.h — 遥感影像显示增强、空间域滤波与频域滤波模块
// -------------------------------------------------------------------------
// 模块职责：
//   提供遥感影像灰度拉伸、直方图变换、空间域滤波（均值、高斯、锐化、3×3 中值、
//   自定义奇数阶卷积）以及基于二维基-2 Cooley-Tukey FFT 的频域频谱显示与
//   高斯低通滤波，并在空间滤波与频域变换中支持 OpenMP 多核并行加速。
//
// 关键约定：
//   - 源影像严格以只读方式打开，拒绝覆盖源文件或已存在的同名输出/辅助文件。
//   - 波段下标：band == 0 表示逐波段处理全部波段；band >= 1 表示从 1 起算的
//     单波段号，输出为单波段影像。
//   - 有效像元规则：有限值 && 源掩膜非 0 && 不等于源 NoData；无效像元在输出中
//     统一编码为 NaN NoData。
//   - 输出类型与数值范围：统一写出 Float32 GeoTIFF。前 5 种色调映射方法与
//     Spectrum 频谱显示映射至 [0, 255] 显示区间（写入 DISPLAY_RANGE_* 元数据）；
//     空间滤波与 LowPass 频域低通保留真实浮点运算值。
//   - 内存预算：整波段工作内存预估上限为 512 MiB（FFT 含补齐至 2 的幂网格）。
// =========================================================================

#include <QString>
#include <functional>
#include <vector>

// 影像增强方法枚举：前 5 项与 Spectrum 映射至 [0, 255] 显示灰度，
// 空间滤波与 LowPass 频域滤波输出真实浮点运算值。
enum class EnhancementMethod {
    MinMax,            // 最小最大线性拉伸（映射至 [0, 255]）
    Percentile,        // 百分比截断线性拉伸（映射至 [0, 255]）
    StandardDeviation, // 标准差线性拉伸（映射至 [0, 255]）
    Equalize,          // 4096 箱 CDF 直方图均衡化（映射至 [0, 255]）
    Normalize,         // 高斯直方图规定化，目标 N(127.5, 42.5²)
    Mean,              // 3×3 均值平滑滤波（忽略无效邻域并重归一化）
    Gaussian,          // 3×3 高斯平滑滤波（[1,2,1;2,4,2;1,2,1]/16）
    Sharpen,           // 3×3 拉普拉斯锐化滤波（[0,-1,0;-1,5,-1;0,-1,0]）
    Median,            // 3×3 中值滤波（剔除孤立噪点且保边）
    CustomConvolution, // 自定义 1×1 ~ 15×15 奇数阶二维真卷积
    Spectrum,          // 二维 FFT 居中对数幅度谱显示（[0, 255]）
    LowPass            // 二维 FFT 高斯低通滤波（输出真实空域值）
};

// 影像增强参数配置；未参与当前方法的字段会被忽略。
struct EnhancementOptions {
    EnhancementMethod method = EnhancementMethod::MinMax; // 当前选用的增强算法
    int band = 0;                // 波段选择：0 为全部波段；>= 1 为从 1 起始的单波段号
    double lowerPercent = 2.0;   // 截断拉伸下百分位（单位 %，非 0~1 概率）
    double upperPercent = 98.0;  // 截断拉伸上百分位（单位 %，须严格大于 lowerPercent）
    double sigma = 2.0;          // 标准差拉伸倍数（空间高斯滤波使用固定 3×3 核）
    double cutoff = 0.1;         // 高斯低通截止参数 D0（单位：cycles/pixel，范围 (0, 0.707107]）
    std::vector<double> kernel;  // 自定义卷积核行主序权重：1~15 阶奇数正方形
};

// 执行文件级影像增强：读取只读源影像 input，按 options 逐波段处理并写入全新 Float32
// GeoTIFF 文件 output。summary 返回处理摘要（可为空），error 返回失败原因（可为空）。
// 地理参考、元数据与源波段溯源信息同步写入结果；progress(0..1) 返回 false 时取消
// 处理，任何失败或取消都会清理本次创建的结果文件，不影响已有文件。
bool enhanceRaster(const QString& input, const QString& output,
                   const EnhancementOptions& options, QString* summary,
                   QString* error, std::function<bool(double)> progress = {});

// 运行内置确定性自测（数值精度、NoData/掩膜、输出防覆盖、取消清理与空间参考）。
// 若提供 datasetRoot 指向有效栅格文件，还会读取其第 1 波段左上 128×128 窗口验证全部 12 种方法。
bool enhancementSelfTest(QString* report, const QString& datasetRoot = {});
