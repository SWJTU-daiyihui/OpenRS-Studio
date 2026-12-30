#pragma once

#include <QString>

class QWidget;

// 遥感影像分割、几何特征提取、GLCM 纹理特征及双时相变化检测参数对话框。
QString showSegmentationDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                               int initialMethod = 0);
QString showHarrisDialog(const QString& input, int bands, QWidget* parent, QString* summary);
QString showHoughDialog(const QString& input, int bands, QWidget* parent, QString* summary);
QString showGlcmDialog(const QString& input, int bands, QWidget* parent, QString* summary);
// 双时相变化检测：input 作为默认前时相，后时相由对话框指定。
// initialMethod：0 = 差值法，1 = 比值法，2 = 变化向量分析 CVA（默认 2）。
QString showChangeDetectionDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                                  int initialMethod = 2);
