#pragma once

// =========================================================================
// RasterRadiometry.h — 遥感传感器辐射定标与地形辐射校正模块
// -------------------------------------------------------------------------
// 模块职责：
//   提供传感器线性辐射定标（DN 转表观辐亮度）以及基于同网格米制 DEM 的
//   地形经验 C 校正。
//
// 关键约定：
//   - 源影像与 DEM 均严格以只读方式打开，拒绝覆盖源文件或已存在的同名输出。
//   - 波段下标：band == 0 表示处理全部输入波段；band >= 1 表示从 1 起算的单
//     波段号，输出为单波段影像。
//   - DEM 约定：固定读取第 1 波段，要求与源影像行列数相同、仿射网格一致、
//     北向无旋转、同一米制投影坐标系，且高程单位为米（或空串按米解释）。
//   - 角度约定：太阳天顶角 sunZenith ∈ [0, 90) 度（相对竖直向上）；太阳方位角
//     sunAzimuth ∈ [0, 360) 度（自正北顺时针量取）。
//   - 有效值与输出：统一新建 Float32 GeoTIFF；无效源像元、影像边缘、无效 DEM
//     十字邻域、背光像元及不稳定分母位置统一输出 NaN NoData。
//   - 原子写入：先写入同目录唯一临时文件，完整刷盘关闭后再重命名提交；失败或
//     取消自动删除临时文件及辅助文件。
// =========================================================================

#include <QString>
#include <functional>

// 辐射处理方法枚举：传感器增益偏置定标与基于 DEM 的 C 地形校正。
enum class RadiometryMethod {
    Calibration, // 线性辐射定标：L = gain × DN + offset
    CCorrection  // 地形 C 校正：L_corr = L × (cos(z) + C) / (cos(i) + C)
};

// 两种辐射处理方法共用的参数结构体；各方法仅读取与自身相关的字段。
struct RadiometryOptions {
    RadiometryMethod method = RadiometryMethod::Calibration; // 当前选用的辐射处理方法
    int band = 0;               // 波段选择：0 为全部输入波段；>= 1 为从 1 起始的单波段号
    double gain = 1.0;          // 辐射定标增益系数（应由传感器元数据提供）
    double offset = 0.0;        // 辐射定标偏置系数（L = gain × DN + offset）
    double sunZenith = 30.0;    // 太阳天顶角 z：相对竖直向上方向，单位为度，范围 [0, 90)
    double sunAzimuth = 135.0;  // 太阳方位角 az_s：自正北顺时针量取，单位为度，范围 [0, 360)
    QString demPath;            // DEM 路径（取第 1 波段；米制高程与投影，须与源网格一致）
};

// 执行文件级辐射定标或 C 地形校正：读取只读 input（及 C 校正所需的 demPath），按行
// 写出至同目录唯一临时 Float32 GeoTIFF，成功后重命名为 output。summary 返回处理依据
// 与回归统计（可为空），error 返回失败原因（可为空）；progress(0..1) 返回 false 可取消。
bool correctRadiometry(const QString& input, const QString& output,
                       const RadiometryOptions& options, QString* summary, QString* error,
                       std::function<bool(double)> progress = {});

// 使用固定合成栅格与解析曲面 DEM 验证定标公式、C 校正精度、掩膜传播、取消清理、
// 平地退化回归拒绝与错位 DEM 拒绝。
bool radiometrySelfTest(QString* report);
