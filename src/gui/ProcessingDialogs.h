#pragma once

#include <QString>

class QWidget;

// 遥感影像辐射与空频域增强参数对话框：界面线程收集参数，后台工作线程只读处理源影像。
QString showEnhancementDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                              int initialMethod = 0);

// 传感器辐射定标与 DEM 地形辐射校正参数对话框。
QString showRadiometryDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                             int initialMethod = 0);

// 多波段四则运算与归一化光谱指数（NDVI / NDWI / NDBI）计算对话框。
QString showArithmeticDialog(const QString& input, int bands, QWidget* parent, QString* summary);
