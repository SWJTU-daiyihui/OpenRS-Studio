#pragma once

#include "RasterDocument.h"
#include "ThematicOverlayTypes.h"

#include <QImage>
#include <QString>

#include <array>
#include <vector>

class QWidget;

// 300-DPI 出版级专题遥感制图配置选项。
struct CartographicMapOptions {
    QString title;                                         // 地图主标题（空则自动根据图层生成）
    QString subtitle;                                      // 副标题（空则自动填充 CRS 与地面分辨率）
    int pageWidth = 1800;                                  // 输出图像宽度（像素）
    int pageHeight = 1250;                                 // 输出图像高度（像素）
    int dpi = 300;                                         // 物理打印分辨率（DPI）
    DisplayMode displayMode = DisplayMode::Rgb;            // 底图渲染模式
    std::array<int, 3> displayBands{3, 2, 1};              // 底图 1 起始显示波段
    bool showGraticule = true;                             // 绘制双线斑马图廓与四边地理/投影坐标格网
    bool showInnerGrid = true;                             // 绘制图内半透明坐标十字丝细格网
    bool showNorthArrow = true;                            // 绘制经典矢量指北针 (N)
    bool showScaleBar = true;                              // 绘制动态公制黑白交替比例尺
    bool showVectorOverlay = true;                         // 叠加绘制矢量多边形图斑轮廓
    bool fillVectorPolygons = false;                       // 矢量图斑内部是否填充半透明类别色
    bool showLegendCard = true;                            // 绘制右侧专题图例与空间元数据卡片
    std::vector<CanvasVectorPolygon> vectorPolygons;       // 可选矢量图斑叠加层
    std::vector<ThematicClassEntry> legendEntries;         // 可选外部传入的专题图例条目
};

// 渲染出版级专题遥感地图为高清 300-DPI QImage。
bool composePublicationMap(const RasterDocument& document,
                           const CartographicMapOptions& options,
                           QImage* outImage,
                           QString* error = nullptr);

// 直接将出版级专题遥感地图渲染并导出至 PNG / JPG / PDF 文件。
bool exportPublicationMap(const RasterDocument& document,
                          const QString& outputPath,
                          const CartographicMapOptions& options,
                          QString* error = nullptr);

// 打开交互式出版级专题制图预览与导出对话框。
QString showCartographicComposerDialog(const RasterDocument& document,
                                       const CartographicMapOptions& initialOptions,
                                       QWidget* parent = nullptr);
