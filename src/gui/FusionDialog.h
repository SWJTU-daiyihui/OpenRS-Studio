#pragma once

#include "RasterFusion.h"

#include <QDialog>
#include <QString>
#include <QStringList>
#include <QVector>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLineEdit;
class QPushButton;
class QSpinBox;
class QWidget;

// 多源全色锐化融合输入检查：校验多光谱与全色影像可读性、波段数与空间分辨率倍率关系。
bool validateFusionInputs(const QString& msPath, const QString& panPath, QString* error);

// 六方法全色锐化融合对比的固定方法序列与目标文件名约定。
QVector<FusionMethod> fusionComparisonMethods();
QStringList fusionComparisonTargets(const QString& msPath, const QString& outputDirectory);
QString fusionComparisonCsvPath(const QString& outputDirectory);

// 标准算法默认直方图匹配约定：
// 加权融合与 Brovey 变换采用经典原始定义直接注入全色分量；
// IHS、PCA、Gram-Schmidt、NNDiffuse 在分量替换前先将全色直方图匹配到对应亮度基准。
bool fusionDefaultHistogramMatch(FusionMethod method);

// 单次多源融合参数配置对话框。
class FusionDialog final : public QDialog {
public:
    explicit FusionDialog(const QString& msPath, QWidget* parent = nullptr);

    FusionOptions options() const;
    QString msPath() const;
    QString panPath() const;
    QString outputPath() const;
    QString parameterSummary() const;
    bool validate(QString* error) const;

private:
    void reloadMsBands();
    void applyMethodDefaults();
    void updateParameterVisibility();
    void confirm();

    QFormLayout* form_ = nullptr;
    QLineEdit* msEdit_ = nullptr;
    QLineEdit* panEdit_ = nullptr;
    QLineEdit* outputEdit_ = nullptr;
    QComboBox* method_ = nullptr;
    QComboBox* resampling_ = nullptr;
    QComboBox* redBand_ = nullptr;
    QComboBox* greenBand_ = nullptr;
    QComboBox* blueBand_ = nullptr;
    QComboBox* weightMode_ = nullptr;
    QLineEdit* weightsEdit_ = nullptr;
    QWidget* bandRow_ = nullptr;
    QCheckBox* histogramMatch_ = nullptr;
    QSpinBox* radius_ = nullptr;
    QDoubleSpinBox* sigma_ = nullptr;
    QCheckBox* stretch_ = nullptr;
    int msBandCount_ = 0;
};

// 六方法全色锐化批量对比配置对话框。
class FusionCompareDialog final : public QDialog {
public:
    explicit FusionCompareDialog(const QString& msPath, QWidget* parent = nullptr);

    QString msPath() const;
    QString panPath() const;
    QString outputDirectory() const;
    bool validate(QString* error) const;

private:
    void confirm();

    QLineEdit* msEdit_ = nullptr;
    QLineEdit* panEdit_ = nullptr;
    QLineEdit* directoryEdit_ = nullptr;
};
