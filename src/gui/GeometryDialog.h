#pragma once

#include <QDialog>
#include <QString>
#include <memory>

// 几何配准与重采样工作台对话框：支持人工/自动同名控制点仿射配准与无人机共线方程平面粗校正。
// initialTab：0 = 人工/自动同名点配准，1 = 无人机平面粗校正。
class GeometryDialog final : public QDialog {
public:
    explicit GeometryDialog(const QString& sourcePath, QWidget* parent = nullptr, int initialTab = 0);
    ~GeometryDialog() override;

    QString outputPath() const;
    QString resultSummary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
