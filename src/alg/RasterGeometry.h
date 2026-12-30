#pragma once

// ============================================================================
// RasterGeometry.h — 遥感影像几何校正、自动配准与无人机共线平面投影模块
// ----------------------------------------------------------------------------
// 模块职责：
//   提供遥感影像一阶仿射几何模型拟合、分块反向映射重采样（最近邻 / 双线性 /
//   双三次 Catmull-Rom）、基于空间参考预对齐的 Harris + NCC + RANSAC 自动配准，
//   以及无人机单像共线方程固定高程平面投影校正。
//
// 关键约定：
//   - 只读保护：源影像与参考影像一律以只读方式打开，绝不覆盖已有输出或输入。
//   - 坐标体系：同名点表、仿射模型与插值器统一采用 0 起始像元中心坐标，即左上角
//     第一像元中心为 (0, 0)；GDAL 地理变换以该像元左上角点为 (0, 0)，因此送入
//     地理变换前加 0.5，反变换回像元坐标后减 0.5。
//   - 无效值与输出类型：重采样输出浮点 GeoTIFF（Float64 源保持 Float64，其余
//     输出 Float32），越界、源 NoData 与无效掩膜统一输出浮点 NaN。
//   - 进度与取消：GeometryProgress 回调接收 [0, 1] 进度，返回 false 请求取消，
//     取消后自动清理临时文件，不残留半幅结果。
// ============================================================================

#include <QString>
#include <array>
#include <functional>
#include <vector>

// 一组同名点（0 起始像元中心坐标：第一像元中心为 (0, 0)）。
struct GeometryPoint {
    double sourceX = 0;      // 源影像列坐标（像元中心）
    double sourceY = 0;      // 源影像行坐标（像元中心）
    double referenceX = 0;   // 参考影像列坐标（像元中心）
    double referenceY = 0;   // 参考影像行坐标（像元中心）
    bool checkPoint = false; // 检查点只参与误差评价，不能混入控制点拟合
};

// 单个同名点的正向预测残差：定义为“模型预测参考坐标 - 实测参考坐标”。
// 分量与长度单位均为参考影像像元。
struct GeometryResidual {
    double dx = 0;           // 列方向残差（预测参考列 - 实测参考列）
    double dy = 0;           // 行方向残差（预测参考行 - 实测参考行）
    double length = 0;       // 平面残差欧氏长度 sqrt(dx² + dy²)
    bool checkPoint = false; // 标记该点是否为独立检查点
};

// 双向一阶仿射几何模型及其精度统计。
struct AffineGeometry {
    std::array<double, 6> forward{}; // 正向模型：参考列 = a0 + a1*源列 + a2*源行；
                                     //          参考行 = a3 + a4*源列 + a5*源行
    std::array<double, 6> inverse{}; // 逆向模型：单独最小二乘拟合“源 = f(参考)”，
                                     //          供输出网格反向查找源像元
    std::vector<GeometryResidual> residuals; // 与输入点一一对应的正向残差列表
    double controlRmse = 0;                  // 控制点正向均方根误差（参考像元）
    double checkRmse = 0;                    // 独立检查点正向均方根误差（无检查点时为 NaN）
    double inverseControlRmse = 0;           // 控制点逆向均方根误差（源像元）
    int controlCount = 0;                    // 参与拟合的控制点数量
    int checkCount = 0;                      // 仅用于独立检验的检查点数量
};

// 几何重采样插值核类型。
enum class GeometryResampling {
    Nearest,  // 最近邻插值（1×1 邻域，保持原始 DN 不变）
    Bilinear, // 双线性插值（2×2 邻域，连续平滑）
    Bicubic   // 双三次卷积插值（4×4 邻域，Catmull-Rom 核，a = -0.5）
};

// 协作式进度回调：参数范围为 0～1；返回 false 表示请求取消当前处理。
using GeometryProgress = std::function<bool(double)>;

// 拟合双向一阶仿射模型（仅使用控制点）。
// 无检查点时 checkRmse 置为 NaN，不以控制点拟合残差冒充独立定位精度。
bool fitAffinePoints(const std::vector<GeometryPoint>& points, AffineGeometry* model,
                     QString* error = nullptr);

// 生成仿射模型的中文精度与系数摘要文本，用于界面显示及输出元数据记录。
QString affineGeometrySummary(const AffineGeometry& model);

// 按参考影像的尺寸、地理变换与坐标系，对源影像执行分块反向映射仿射重采样。
bool resampleAffineRaster(const QString& sourcePath, const QString& referencePath,
                          const QString& outputPath, const AffineGeometry& model,
                          GeometryResampling interpolation, QString* summary,
                          QString* error = nullptr, GeometryProgress progress = {});

// Harris + NCC + RANSAC 自动配准控制参数。
struct GeometryAutoOptions {
    int maximumPoints = 120;          // 在参考缩略图上提取的最大 Harris 角点数（6～1000）
    int searchRadius = 24;            // 空间参考预对齐后的局部搜索半径（缩略图像元，1～128）
    int patchRadius = 4;              // NCC 相关窗口半径，边长为 2*半径 + 1（2～12）
    double minimumCorrelation = 0.75; // 接受候选匹配的最低归一化互相关系数（0.5～1.0）
    double ransacThreshold = 1.5;     // RANSAC 内点残差阈值（缩略图像元，内部换算至全分辨率）
};

// 自动配准入口：空间参考预对齐 → Harris 角点 → NCC 局部匹配 → 双向检查 → RANSAC 剔除。
// 依赖两幅影像具有真实空间参考与可逆地理变换以提供初始重叠关系。
bool automaticRegistration(const QString& sourcePath, const QString& referencePath,
                           std::vector<GeometryPoint>* points, AffineGeometry* model,
                           QString* summary, QString* error = nullptr,
                           GeometryProgress progress = {}, GeometryAutoOptions options = {});

// 无人机单像共线方程固定高程平面粗校正参数。
// 姿态角约定为 Rz(κ)Ry(φ)Rx(ω)，相机光轴指向 -z；不同设备的 POS 定义需先换算。
// 经纬度采用 WGS84（度）；相机与地面高程单位为米且须同一垂直基准；像面尺寸单位为毫米。
struct UavPlaneParameters {
    double longitude = 105.1847654; // 摄站经度（WGS84，度）
    double latitude = 30.6137365;   // 摄站纬度（WGS84，度）
    double cameraHeight = 823.136;  // 相机海拔高程（米，必须高于 groundHeight）
    double groundHeight = 500;      // 假设平坦地面的平均高程（米）
    double omegaDegrees = -2.4;     // 绕 X 轴翻滚角 ω（度）
    double phiDegrees = -5;         // 绕 Y 轴俯仰角 φ（度）
    double kappaDegrees = 0.9;      // 绕 Z 轴偏航角 κ（度）
    double sensorWidthMm = 36;      // 传感器像面宽度（毫米）
    double sensorHeightMm = 24;     // 传感器像面高度（毫米）
    double focalLengthMm = 35;      // 相机镜头焦距（毫米）
    double outputResolution = 0;    // 输出地面分辨率（米）；0 表示按航高与像元尺寸自动估算 GSD
};

// 按影像文件名末尾数字编号从 POS 文本中读取对应行的经纬度、航高与 ω/φ/κ 姿态角。
bool loadUavPos(const QString& path, const QString& imagePath, UavPlaneParameters* params,
                QString* error = nullptr);

// 利用共线方程将无人机照片投影到固定高程 UTM 平面（仅作平面粗校正）。
// 未使用 DEM 高程起伏与镜头畸变模型，不能替代严格正射校正。
bool correctUavPlane(const QString& sourcePath, const QString& outputPath,
                     const UavPlaneParameters& parameters, GeometryResampling interpolation,
                     QString* summary, QString* error = nullptr, GeometryProgress progress = {});

// 合成数据内置自检：验证仿射拟合、三种插值解析值、NoData 传播、取消清理与粗校正流程。
bool geometrySelfTest(QString* report);

// 外部栅格数据端到端验证：另存结果到新目录并如实记录输入范围与精度评价结果。
bool geometryCourseDataTest(const QString& datasetRoot, const QString& outputDirectory,
                            QString* report);
