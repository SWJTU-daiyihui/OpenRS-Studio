#pragma once

// =========================================================================
// RasterFeature.h — 遥感影像几何特征提取（Harris 角点与 Canny-Hough 直线）模块
// -------------------------------------------------------------------------
// 模块职责：
//   提供基于单波段遥感影像的 Harris 角点检测与以 Canny 边缘为前端的标准
//   Hough 直线检测。
//
// 关键约定：
//   - 源影像一律以只读方式（GDAL_OF_READONLY）打开，绝不修改或覆盖原图；
//   - 输入波段号 band 为 1 起始（与 GDAL GetRasterBand 一致）；
//   - 非有限值（NaN/Inf）、NoData 与 GDAL 无效掩膜像元均视为缺测；
//   - 影像像元总数上限为 2 亿，不支持复数波段；
//   - Harris 输出单波段 Float32 响应图（缺测写入 NaN）及 .corners.csv；
//   - Hough 输出单波段 Byte 掩膜（255=直线，128=其余 Canny 边缘，0=背景）
//     及 .lines.csv。
// =========================================================================

#include <QString>
#include <QStringList>

#include <functional>
#include <vector>

// 几何特征检测方法类型。
enum class FeatureMethod {
    Harris, // Harris 角点检测：3×3 高斯加权结构张量 + 响应 R = det(S) - k·trace(S)²
    Hough   // Hough 直线检测：Canny 边缘前端 + (ρ, θ) 参数空间投票取峰
};

// Harris 角点检测参数：角点判定 = 阈值筛候选 + 邻域非极大值抑制 + 数量截断。
struct HarrisOptions {
    int band = 1;                 // 输入波段号（1 起始）
    double sigma = 1.0;           // 前置可分离高斯平滑标准差，范围 (0, 10]
    double k = 0.04;              // Harris 响应经验系数，范围 (0, 0.25)，常用 0.04～0.06
    double thresholdRatio = 0.02; // 相对阈值比例，范围 (0, 1]，阈值 = 比例 × 最大响应
    int nonMaxRadius = 1;         // 方形邻域非极大值抑制半径（像元），范围 1～10
    int maxCorners = 500;         // 保留角点数量上限，范围 1～100000，按响应降序截断
};

// 检测到的单个 Harris 角点记录。
struct CornerPoint {
    int x = 0;           // 角点列号（像元坐标，0 起始，左上为原点）
    int y = 0;           // 角点行号（像元坐标，0 起始，向下为正）
    double response = 0; // 该位置计算得到的 Harris 响应值 R
};

// Harris 角点检测统计报告。
struct HarrisReport {
    std::vector<CornerPoint> corners; // 非极大值抑制并截断后的角点列表（按响应降序）
    double responseMaximum = 0;       // 全图有效响应的最大值（下限为 0）
    double threshold = 0;             // 实际使用的绝对响应阈值
    qint64 candidatePixels = 0;       // 严格大于阈值、尚未做非极大值抑制的候选像元数
    QString csvPath;                  // 输出的角点坐标表文件路径（<output>.corners.csv）
    QStringList lines;                // 供界面展示的多行中文摘要
    QString summaryText() const;      // 将 lines 以换行符拼接为完整摘要字符串
};

// Hough 直线检测参数（含内置 Canny 边缘提取参数）。
// 边缘前端流程：高斯平滑 → 3×3 Sobel 梯度 → 四方向非极大值抑制 → 双阈值 8 连通滞后连接。
struct HoughOptions {
    int band = 1;                    // 输入波段号（1 起始）
    double sigma = 1.4;              // Canny 前置高斯平滑标准差，范围 (0, 10]
    double highThresholdRatio = 0.2; // Canny 高阈值比例，范围 (0, 1]，高阈值 = 比例 × 最大梯度
    double lowThresholdRatio = 0.4;  // Canny 低阈值比例，范围 (0, 1)，低阈值 = 比例 × 高阈值
    double thetaStep = 1.0;          // 极角 θ 离散步长（度），范围 0.1～10，常用 1 度
    double rhoStep = 1.0;            // 极径 ρ 离散步长（像元），范围 0.1～10
    double voteRatio = 0.35;         // 累加器峰值阈值比例，范围 (0, 1]，阈值 = 比例 × 最大票数
    int neighborSuppress = 4;        // 峰值提取后的累加器抑制半径（格），范围 1～30
    int maxLines = 12;               // 最多提取的直线条数，范围 1～200
};

// 标准 Hough 变换检出的单条直线参数（法线式 ρ = x·cosθ + y·sinθ）。
struct HoughLine {
    double rho = 0;          // 极径（像元），原点位于左上像元 (0, 0)
    double thetaDegrees = 0; // 极角（度），离散取值于 [0, 180)
    int votes = 0;           // 该 (ρ, θ) 累加器格获得的边缘像元投票数
};

// Hough 直线检测统计报告（含前端 Canny 边缘统计）。
struct HoughReport {
    std::vector<HoughLine> detectedLines; // 按投票数从高到低排列的直线参数列表
    qint64 edgePixels = 0;                // Canny 最终保留的边缘像元总数
    double gradientMaximum = 0;           // Canny 梯度幅值最大值
    double thresholdHigh = 0;             // Canny 实际高阈值
    double thresholdLow = 0;              // Canny 实际低阈值
    QString csvPath;                      // 输出的直线参数表文件路径（<output>.lines.csv）
    QStringList lines;                    // 供界面展示的多行中文摘要
    QString summaryText() const;          // 将 lines 以换行符拼接为完整摘要字符串
};

// 返回特征检测方法对应的中文名称。
QString featureMethodName(FeatureMethod method);

// Harris 角点检测入口：输出单波段 Float32 响应图（缺测为 NaN），并将角点写入同名 .corners.csv。
// 若提供 progress 回调且其返回 false，则中止处理并清理临时文件。
bool detectHarrisCorners(const QString& input,
                         const QString& responseOutput,
                         const HarrisOptions& options,
                         HarrisReport* report,
                         QString* error,
                         std::function<bool(double)> progress = {});

// Hough 直线检测入口：输出单波段 Byte 掩膜（255=检测到的直线，128=其余 Canny 边缘，0=背景），
// 并将直线参数写入同名 .lines.csv。progress 返回 false 时取消并清理半成品。
bool detectHoughLines(const QString& input,
                      const QString& lineOutput,
                      const HoughOptions& options,
                      HoughReport* report,
                      QString* error,
                      std::function<bool(double)> progress = {});

// 合成数据自检：验证 64×64 亮方块四角（±2 像元内）检出、对角亮斜线极角（接近 135° 或 45°
// 且 |ρ| ≤ 5）以及已存在输出文件的覆盖保护。
bool featureSelfTest(QString* report);
