#pragma once

#include <QColor>
#include <QPalette>
#include <QString>

class QApplication;

// 工作站界面主题枚举：支持浅色工程主题与深色遥感工作站主题。
enum class ThemeMode {
    Light,
    Dark
};

// 自定义绘制控件（直方图、光谱曲线、遥感视口覆盖层）共用的语义配色令牌。
struct ThemeColors {
    QColor windowBg;
    QColor baseBg;
    QColor altBaseBg;
    QColor border;
    QColor subtleGrid;
    QColor primaryText;
    QColor secondaryText;
    QColor disabledText;
    QColor accent;
    QColor accentHover;
    QColor accentPressed;
    QColor referenceCurve;
    QColor selectionBg;
    QColor canvasBackdrop;
};

// 全局双主题管理器：同步 Qt QPalette 与 QSS 样式表，并通知所有顶层窗口即时重绘。
class ThemeManager final {
public:
    static ThemeMode currentMode();
    static ThemeMode parseMode(const QString& text, ThemeMode fallback = ThemeMode::Dark);
    static QString modeId(ThemeMode mode);
    static QString modeDisplayName(ThemeMode mode);

    static ThemeColors colors(ThemeMode mode);
    static ThemeColors colorsForPalette(const QPalette& palette);

    static QPalette buildPalette(ThemeMode mode);
    static QString buildStyleSheet(ThemeMode mode);

    static void apply(QApplication& app, ThemeMode mode);
    static void apply(ThemeMode mode);
};
