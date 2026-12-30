#pragma once

#include <QColor>
#include <QImage>
#include <QPolygonF>
#include <QRect>
#include <QSize>
#include <QString>

#include <vector>

// 专题分类/解译图例条目：供主画布专题图例卡片与 300-DPI 出版级专题制图引擎共用。
struct ThematicClassEntry {
    int classId = 0;
    QString className;
    QColor color;
    double areaM2 = -1.0;     // >= 0 时展示空间面积（m² / hm²）
    double percentage = -1.0; // >= 0 时展示面积占比（%）
    int featureCount = -1;    // >= 0 时展示矢量多边形图斑数量
};

// 已映射至参考影像连续像元坐标系 (x, y) 的矢量多边形要素（支持带内孔环的多边形）。
struct CanvasVectorPolygon {
    int classId = 0;
    QString className;
    double areaM2 = 0.0;
    QColor color;
    QPolygonF exteriorRing;
    std::vector<QPolygonF> interiorRings;
};

// 标准遥感地物分类配色表（1=水体蓝, 2=植被绿, 3=建筑与道路红橙, 4=裸地琥珀黄, 其余高辨识度色板）。
QColor defaultThematicClassColor(int classId);

// 格式化面积数值（自动根据量级选择 m² / hm² / km²）。
QString formatAreaMetric(double areaM2);

// 从单波段专题分类栅格读取颜色表（GDALColorTable）、类别名称（CLASS_NAMES）及各类面积占比。
bool inspectThematicRasterLegend(const QString& rasterPath,
                                 std::vector<ThematicClassEntry>* entries,
                                 bool* hasEmbeddedColorTable = nullptr);

// 若单波段专题栅格内嵌有效 GDALColorTable，则按最近邻采样与颜色表直接渲染清晰离散分类预览图。
bool renderPalettedThematicWindow(const QString& rasterPath,
                                  const QRect& sourceWindow,
                                  const QSize& outputSize,
                                  QImage* image);
