#include "ThemeManager.h"

#include <QApplication>
#include <QStyle>
#include <QWidget>

namespace {

ThemeMode g_currentThemeMode = ThemeMode::Dark;

QString lightStyleSheet() {
    return QStringLiteral(
        "QMainWindow, QDialog { background-color: #F5F5F7; color: #1D1D1F; }"
        "QMainWindow::separator { background-color: #D2D2D7; width: 1px; height: 1px; }"
        "QMainWindow::separator:hover { background-color: #AEAEB2; }"
        "QSplitter::handle { background-color: transparent; }"
        "QSplitter::handle:horizontal { width: 6px; }"
        "QSplitter::handle:vertical { height: 6px; }"
        "QSplitter::handle:hover { background-color: #E5E5EA; }"
        "QMenuBar { background-color: #F5F5F7; color: #1D1D1F; border-bottom: 1px solid #D2D2D7; padding: 2px 6px; }"
        "QMenuBar::item { padding: 5px 10px; background: transparent; border-radius: 5px; }"
        "QMenuBar::item:selected { background-color: #E8F2FC; color: #1D1D1F; }"
        "QMenu { background-color: #FFFFFF; color: #1D1D1F; border: 1px solid #D2D2D7; border-radius: 6px; padding: 4px 0; }"
        "QMenu::item { padding: 6px 26px 6px 14px; border-radius: 4px; margin: 1px 4px; }"
        "QMenu::item:selected { background-color: #E8F2FC; color: #1D1D1F; }"
        "QMenu::item:disabled { color: #86868B; }"
        "QMenu::separator { height: 1px; background-color: #E5E5EA; margin: 4px 10px; }"
        "QToolBar { background-color: #F5F5F7; border: none; border-bottom: 1px solid #D2D2D7; spacing: 6px; padding: 5px 10px; }"
        "QToolBar::separator { width: 1px; background-color: #D2D2D7; margin: 4px 4px; }"
        "QToolButton { background-color: transparent; color: #1D1D1F; border: 1px solid transparent;"
        "  border-radius: 6px; padding: 4px 9px; min-height: 20px; }"
        "QToolButton:hover { background-color: #E8E8ED; }"
        "QToolButton:pressed { background-color: #DCDCE2; }"
        "QToolButton:checked { background-color: #E8F2FC; border-color: #0066CC; color: #0066CC; font-weight: 600; }"
        "QToolButton:disabled { color: #86868B; }"
        "QLabel[role=\"toolbarLabel\"] { color: #515154; padding-left: 4px; padding-right: 2px; }"
        "QLabel[role=\"hint\"] { color: #515154; }"
        "QLabel[role=\"sectionTitle\"] { color: #1D1D1F; font-weight: 600; }"
        "QDockWidget { color: #1D1D1F; }"
        "QDockWidget::title { background-color: #F5F5F7; color: #1D1D1F; padding: 7px 12px;"
        "  border-bottom: 1px solid #E5E5EA; font-weight: 600; text-align: left; }"
        "QTreeWidget, QTableWidget, QTextEdit, QPlainTextEdit {"
        "  background-color: #FFFFFF; alternate-background-color: #F9F9FB; color: #1D1D1F;"
        "  border: 1px solid #D2D2D7; border-radius: 6px; gridline-color: #E5E5EA;"
        "  selection-background-color: #E8F2FC; selection-color: #1D1D1F; }"
        "QTreeWidget::item { padding: 3px 4px; min-height: 22px; }"
        "QTreeWidget::item:hover, QTableWidget::item:hover { background-color: #F2F6FC; }"
        "QTreeWidget::item:selected, QTableWidget::item:selected { background-color: #E8F2FC; color: #1D1D1F; }"
        "QTableCornerButton::section, QHeaderView::section { background-color: #F5F5F7; color: #515154; padding: 6px 8px;"
        "  border: none; border-right: 1px solid #E5E5EA; border-bottom: 1px solid #D2D2D7; font-weight: 600; }"
        "QPushButton { background-color: #FFFFFF; color: #1D1D1F; border: 1px solid #D2D2D7;"
        "  border-radius: 6px; padding: 5px 12px; min-height: 20px; }"
        "QPushButton:hover { background-color: #F5F5F7; border-color: #AEAEB2; }"
        "QPushButton:pressed { background-color: #E8E8ED; border-color: #86868B; }"
        "QPushButton:focus { border: 1.5px solid #0066CC; }"
        "QPushButton:disabled { background-color: #F5F5F7; color: #86868B; border-color: #E5E5EA; }"
        "QPushButton[primary=\"true\"] { background-color: #0066CC; color: #FFFFFF; border: 1px solid #005BB5; font-weight: 600; }"
        "QPushButton[primary=\"true\"]:hover { background-color: #0055B3; border-color: #004A9E; }"
        "QPushButton[primary=\"true\"]:pressed { background-color: #004494; border-color: #003A7D; }"
        "QPushButton[primary=\"true\"]:disabled { background-color: #B8D4F0; color: #FFFFFF; border-color: #B8D4F0; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {"
        "  background-color: #FFFFFF; color: #1D1D1F; border: 1px solid #D2D2D7;"
        "  border-radius: 6px; padding: 4px 8px; min-height: 20px; }"
        "QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #AEAEB2; }"
        "QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 1.5px solid #0066CC; }"
        "QLineEdit:read-only { background-color: #F5F5F7; color: #515154; border-color: #E5E5EA; }"
        "QComboBox::drop-down { border: none; width: 22px; }"
        "QComboBox QAbstractItemView { background-color: #FFFFFF; color: #1D1D1F; border: 1px solid #D2D2D7;"
        "  selection-background-color: #E8F2FC; selection-color: #1D1D1F; outline: none; }"
        "QCheckBox { spacing: 6px; color: #1D1D1F; min-height: 22px; }"
        "QGroupBox { border: 1px solid #D2D2D7; border-radius: 6px; margin-top: 8px; padding-top: 8px; color: #1D1D1F; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; font-weight: 600; }"
        "QTabWidget::pane { border: 1px solid #D2D2D7; border-radius: 6px; background-color: #FFFFFF; }"
        "QTabBar::tab { background-color: #F5F5F7; color: #515154; padding: 6px 12px;"
        "  border: 1px solid #D2D2D7; margin-right: 2px; }"
        "QTabBar::tab:hover { background-color: #EBEBF0; color: #1D1D1F; }"
        "QTabBar::tab:top { border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; }"
        "QTabBar::tab:bottom { border-top: none; border-bottom-left-radius: 6px; border-bottom-right-radius: 6px; }"
        "QTabBar::tab:top:selected { background-color: #FFFFFF; color: #1D1D1F; font-weight: 600; border-top: 2px solid #0066CC; }"
        "QTabBar::tab:bottom:selected { background-color: #FFFFFF; color: #1D1D1F; font-weight: 600; border-bottom: 2px solid #0066CC; }"
        "QProgressBar { border: 1px solid #D2D2D7; border-radius: 5px; background-color: #E5E5EA;"
        "  color: #1D1D1F; text-align: center; min-height: 16px; }"
        "QProgressBar::chunk { background-color: #0066CC; border-radius: 4px; }"
        "QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }"
        "QScrollBar::handle:vertical { background: #C7C7CC; border-radius: 4px; min-height: 28px; }"
        "QScrollBar::handle:vertical:hover { background: #AEAEB2; }"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        "QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }"
        "QScrollBar::handle:horizontal { background: #C7C7CC; border-radius: 4px; min-width: 28px; }"
        "QScrollBar::handle:horizontal:hover { background: #AEAEB2; }"
        "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }"
        "QStatusBar { background-color: #F5F5F7; border-top: 1px solid #D2D2D7; color: #515154; padding: 2px 8px; }"
        "QStatusBar::item { border: none; }"
        "QDialogButtonBox { dialogbuttonbox-buttons-have-icons: 0; }"
        "QMessageBox { background-color: #F5F5F7; }"
        "QMessageBox QLabel { color: #1D1D1F; min-width: 260px; }"
        "QMessageBox QPushButton { min-width: 76px; }"
        "QProgressDialog { background-color: #F5F5F7; min-width: 340px; }"
        "QProgressDialog QLabel { color: #1D1D1F; padding-bottom: 4px; }"
    );
}

QString darkStyleSheet() {
    return QStringLiteral(
        "QMainWindow, QDialog { background-color: #16181D; color: #E6EDF3; }"
        "QMainWindow::separator { background-color: #323846; width: 1px; height: 1px; }"
        "QMainWindow::separator:hover { background-color: #3B82F6; }"
        "QSplitter::handle { background-color: transparent; }"
        "QSplitter::handle:horizontal { width: 6px; }"
        "QSplitter::handle:vertical { height: 6px; }"
        "QSplitter::handle:hover { background-color: #323846; }"
        "QMenuBar { background-color: #16181D; color: #E6EDF3; border-bottom: 1px solid #323846; padding: 2px 6px; }"
        "QMenuBar::item { padding: 5px 10px; background: transparent; border-radius: 5px; }"
        "QMenuBar::item:selected { background-color: #252A34; color: #E6EDF3; }"
        "QMenu { background-color: #1E222A; color: #E6EDF3; border: 1px solid #323846; border-radius: 6px; padding: 4px 0; }"
        "QMenu::item { padding: 6px 26px 6px 14px; border-radius: 4px; margin: 1px 4px; }"
        "QMenu::item:selected { background-color: #1E3A5F; color: #E6EDF3; }"
        "QMenu::item:disabled { color: #646D7A; }"
        "QMenu::separator { height: 1px; background-color: #323846; margin: 4px 10px; }"
        "QToolBar { background-color: #16181D; border: none; border-bottom: 1px solid #323846; spacing: 6px; padding: 5px 10px; }"
        "QToolBar::separator { width: 1px; background-color: #323846; margin: 4px 4px; }"
        "QToolButton { background-color: transparent; color: #E6EDF3; border: 1px solid transparent;"
        "  border-radius: 6px; padding: 4px 9px; min-height: 20px; }"
        "QToolButton:hover { background-color: #252A34; border-color: #323846; }"
        "QToolButton:pressed { background-color: #1E3A5F; }"
        "QToolButton:checked { background-color: #1E3A5F; border-color: #3B82F6; color: #E6EDF3; font-weight: 600; }"
        "QToolButton:disabled { color: #646D7A; }"
        "QLabel { color: #E6EDF3; }"
        "QLabel[role=\"toolbarLabel\"] { color: #9CA3AF; padding-left: 4px; padding-right: 2px; }"
        "QLabel[role=\"hint\"] { color: #9CA3AF; }"
        "QLabel[role=\"sectionTitle\"] { color: #E6EDF3; font-weight: 600; }"
        "QDockWidget { color: #E6EDF3; }"
        "QDockWidget::title { background-color: #16181D; color: #E6EDF3; padding: 7px 12px;"
        "  border-bottom: 1px solid #323846; font-weight: 600; text-align: left; }"
        "QTreeWidget, QTableWidget, QTextEdit, QPlainTextEdit {"
        "  background-color: #1E222A; alternate-background-color: #252A34; color: #E6EDF3;"
        "  border: 1px solid #323846; border-radius: 6px; gridline-color: #2A303C;"
        "  selection-background-color: #1E3A5F; selection-color: #E6EDF3; }"
        "QTreeWidget::item { padding: 3px 4px; min-height: 22px; }"
        "QTreeWidget::item:hover, QTableWidget::item:hover { background-color: #272D38; }"
        "QTreeWidget::item:selected, QTableWidget::item:selected { background-color: #1E3A5F; color: #E6EDF3; }"
        "QTableCornerButton::section, QHeaderView::section { background-color: #16181D; color: #9CA3AF; padding: 6px 8px;"
        "  border: none; border-right: 1px solid #2A303C; border-bottom: 1px solid #323846; font-weight: 600; }"
        "QPushButton { background-color: #1E222A; color: #E6EDF3; border: 1px solid #323846;"
        "  border-radius: 6px; padding: 5px 12px; min-height: 20px; }"
        "QPushButton:hover { background-color: #252A34; border-color: #4B5563; }"
        "QPushButton:pressed { background-color: #2D3442; border-color: #3B82F6; }"
        "QPushButton:focus { border: 1.5px solid #3B82F6; }"
        "QPushButton:disabled { background-color: #16181D; color: #646D7A; border-color: #252A34; }"
        "QPushButton[primary=\"true\"] { background-color: #3B82F6; color: #FFFFFF; border: 1px solid #2563EB; font-weight: 600; }"
        "QPushButton[primary=\"true\"]:hover { background-color: #2563EB; border-color: #1D4ED8; }"
        "QPushButton[primary=\"true\"]:pressed { background-color: #1D4ED8; border-color: #1E40AF; }"
        "QPushButton[primary=\"true\"]:disabled { background-color: #1E3A5F; color: #9CA3AF; border-color: #1E3A5F; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {"
        "  background-color: #1E222A; color: #E6EDF3; border: 1px solid #323846;"
        "  border-radius: 6px; padding: 4px 8px; min-height: 20px; }"
        "QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #4B5563; }"
        "QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 1.5px solid #3B82F6; }"
        "QLineEdit:read-only { background-color: #16181D; color: #9CA3AF; border-color: #252A34; }"
        "QComboBox::drop-down { border: none; width: 22px; }"
        "QComboBox QAbstractItemView { background-color: #1E222A; color: #E6EDF3; border: 1px solid #323846;"
        "  selection-background-color: #1E3A5F; selection-color: #E6EDF3; outline: none; }"
        "QCheckBox { spacing: 6px; color: #E6EDF3; min-height: 22px; }"
        "QGroupBox { border: 1px solid #323846; border-radius: 6px; margin-top: 8px; padding-top: 8px; color: #E6EDF3; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; font-weight: 600; }"
        "QTabWidget::pane { border: 1px solid #323846; border-radius: 6px; background-color: #1E222A; }"
        "QTabBar::tab { background-color: #16181D; color: #9CA3AF; padding: 6px 12px;"
        "  border: 1px solid #323846; margin-right: 2px; }"
        "QTabBar::tab:hover { background-color: #252A34; color: #E6EDF3; }"
        "QTabBar::tab:top { border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; }"
        "QTabBar::tab:bottom { border-top: none; border-bottom-left-radius: 6px; border-bottom-right-radius: 6px; }"
        "QTabBar::tab:top:selected { background-color: #1E222A; color: #E6EDF3; font-weight: 600; border-top: 2px solid #3B82F6; }"
        "QTabBar::tab:bottom:selected { background-color: #1E222A; color: #E6EDF3; font-weight: 600; border-bottom: 2px solid #3B82F6; }"
        "QProgressBar { border: 1px solid #323846; border-radius: 5px; background-color: #16181D;"
        "  color: #E6EDF3; text-align: center; min-height: 16px; }"
        "QProgressBar::chunk { background-color: #3B82F6; border-radius: 4px; }"
        "QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }"
        "QScrollBar::handle:vertical { background: #384152; border-radius: 4px; min-height: 28px; }"
        "QScrollBar::handle:vertical:hover { background: #4B5563; }"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        "QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }"
        "QScrollBar::handle:horizontal { background: #384152; border-radius: 4px; min-width: 28px; }"
        "QScrollBar::handle:horizontal:hover { background: #4B5563; }"
        "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }"
        "QStatusBar { background-color: #16181D; border-top: 1px solid #323846; color: #9CA3AF; padding: 2px 8px; }"
        "QStatusBar::item { border: none; }"
        "QDialogButtonBox { dialogbuttonbox-buttons-have-icons: 0; }"
        "QMessageBox { background-color: #16181D; }"
        "QMessageBox QLabel { color: #E6EDF3; min-width: 260px; }"
        "QMessageBox QPushButton { min-width: 76px; }"
        "QProgressDialog { background-color: #16181D; min-width: 340px; }"
        "QProgressDialog QLabel { color: #E6EDF3; padding-bottom: 4px; }"
    );
}

} // namespace

ThemeMode ThemeManager::currentMode() {
    return g_currentThemeMode;
}

ThemeMode ThemeManager::parseMode(const QString& text, ThemeMode fallback) {
    const QString clean = text.trimmed().toLower();
    if (clean == QStringLiteral("light") || clean == QStringLiteral("浅色")) {
        return ThemeMode::Light;
    }
    if (clean == QStringLiteral("dark") || clean == QStringLiteral("深色")) {
        return ThemeMode::Dark;
    }
    return fallback;
}

QString ThemeManager::modeId(ThemeMode mode) {
    return mode == ThemeMode::Dark ? QStringLiteral("dark") : QStringLiteral("light");
}

QString ThemeManager::modeDisplayName(ThemeMode mode) {
    return mode == ThemeMode::Dark ? QStringLiteral("深色遥感主题") : QStringLiteral("浅色工程主题");
}

ThemeColors ThemeManager::colors(ThemeMode mode) {
    if (mode == ThemeMode::Dark) {
        return {
            QColor("#16181D"), // windowBg
            QColor("#1E222A"), // baseBg
            QColor("#252A34"), // altBaseBg
            QColor("#323846"), // border
            QColor("#282E3A"), // subtleGrid
            QColor("#E6EDF3"), // primaryText (>= 11:1 contrast)
            QColor("#9CA3AF"), // secondaryText (>= 7.2:1 contrast)
            QColor("#646D7A"), // disabledText
            QColor("#3B82F6"), // accent
            QColor("#2563EB"), // accentHover
            QColor("#1D4ED8"), // accentPressed
            QColor("#F59E0B"), // referenceCurve
            QColor("#1E3A5F"), // selectionBg
            QColor("#0D0F13")  // canvasBackdrop
        };
    }
    return {
        QColor("#F5F5F7"), // windowBg
        QColor("#FFFFFF"), // baseBg
        QColor("#F9F9FB"), // altBaseBg
        QColor("#D2D2D7"), // border
        QColor("#ECECF0"), // subtleGrid
        QColor("#1D1D1F"), // primaryText
        QColor("#515154"), // secondaryText
        QColor("#86868B"), // disabledText
        QColor("#0066CC"), // accent
        QColor("#0055B3"), // accentHover
        QColor("#004494"), // accentPressed
        QColor("#D97706"), // referenceCurve
        QColor("#E8F2FC"), // selectionBg
        QColor("#E2E5EB")  // canvasBackdrop
    };
}

ThemeColors ThemeManager::colorsForPalette(const QPalette& palette) {
    const bool isDark = palette.color(QPalette::Window).lightness() < 128;
    ThemeColors tokens = colors(isDark ? ThemeMode::Dark : ThemeMode::Light);
    tokens.windowBg = palette.color(QPalette::Window);
    tokens.baseBg = palette.color(QPalette::Base);
    tokens.altBaseBg = palette.color(QPalette::AlternateBase);
    tokens.border = palette.color(QPalette::Mid);
    tokens.primaryText = palette.color(QPalette::Text);
    tokens.secondaryText = palette.color(QPalette::PlaceholderText);
    tokens.accent = palette.color(QPalette::Highlight);
    return tokens;
}

QPalette ThemeManager::buildPalette(ThemeMode mode) {
    const ThemeColors c = colors(mode);
    QPalette palette;
    palette.setColor(QPalette::Window, c.windowBg);
    palette.setColor(QPalette::WindowText, c.primaryText);
    palette.setColor(QPalette::Base, c.baseBg);
    palette.setColor(QPalette::AlternateBase, c.altBaseBg);
    palette.setColor(QPalette::ToolTipBase, c.baseBg);
    palette.setColor(QPalette::ToolTipText, c.primaryText);
    palette.setColor(QPalette::Text, c.primaryText);
    palette.setColor(QPalette::PlaceholderText, c.secondaryText);
    palette.setColor(QPalette::Button, c.baseBg);
    palette.setColor(QPalette::ButtonText, c.primaryText);
    palette.setColor(QPalette::BrightText, QColor("#FFFFFF"));
    palette.setColor(QPalette::Mid, c.border);
    palette.setColor(QPalette::Dark, c.canvasBackdrop);
    palette.setColor(QPalette::Highlight, c.accent);
    palette.setColor(QPalette::HighlightedText, QColor("#FFFFFF"));
    palette.setColor(QPalette::Link, c.accent);
    palette.setColor(QPalette::Accent, c.accent);
    palette.setColor(QPalette::Disabled, QPalette::Text, c.disabledText);
    palette.setColor(QPalette::Disabled, QPalette::ButtonText, c.disabledText);
    palette.setColor(QPalette::Disabled, QPalette::WindowText, c.disabledText);
    return palette;
}

QString ThemeManager::buildStyleSheet(ThemeMode mode) {
    return mode == ThemeMode::Dark ? darkStyleSheet() : lightStyleSheet();
}

void ThemeManager::apply(QApplication& app, ThemeMode mode) {
    g_currentThemeMode = mode;
    app.setStyle(QStringLiteral("Fusion"));
    const QPalette pal = buildPalette(mode);
    app.setPalette(pal);
    app.setStyleSheet(buildStyleSheet(mode));

    for (QWidget* topLevel : QApplication::topLevelWidgets()) {
        if (!topLevel) continue;
        topLevel->setPalette(pal);
        if (topLevel->style()) {
            topLevel->style()->unpolish(topLevel);
            topLevel->style()->polish(topLevel);
        }
        topLevel->update();
        const QList<QWidget*> children = topLevel->findChildren<QWidget*>();
        for (QWidget* child : children) {
            if (!child) continue;
            child->setPalette(pal);
            child->update();
        }
    }
}

void ThemeManager::apply(ThemeMode mode) {
    if (auto* app = qobject_cast<QApplication*>(QApplication::instance())) {
        apply(*app, mode);
    }
}
