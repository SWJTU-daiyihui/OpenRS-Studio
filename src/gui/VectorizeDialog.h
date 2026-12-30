#pragma once

#include "RasterVectorize.h"

#include <QString>

class QWidget;

// 栅格图斑一键矢量化对话框返回结果。
struct VectorizeDialogResult {
    bool succeeded = false;
    QString inputRasterPath;
    QString outputVectorPath;
    bool overlayOnCanvas = true;
    VectorizeReport report;
};

// 打开专题栅格矢量化（GDALSieveFilter + GDALPolygonize -> GeoJSON / Shapefile）配置与执行对话框。
VectorizeDialogResult showVectorizeDialog(const QString& defaultRasterPath,
                                          int bandCount,
                                          QWidget* parent = nullptr);
