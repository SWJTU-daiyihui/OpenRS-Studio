#pragma once

#include "RasterClassification.h"
#include "RasterDocument.h"

#include <QColor>
#include <QDialog>
#include <QImage>
#include <QPoint>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

#include <array>
#include <functional>
#include <vector>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFocusEvent;
class QKeyEvent;
class QLabel;
class QLineEdit;
class QMouseEvent;
class QPaintEvent;
class QPushButton;
class QResizeEvent;
class QSpinBox;
class QTableWidget;
class QTimer;
class QWheelEvent;

// ROI 训练样本绘制模式：支持任意多边形与轴对齐矩形。
enum class RoiDrawMode {
    Polygon,
    Rectangle
};

// 监督分类训练样本交互画布：支持多波段 RGB/灰度预览、局部高清重绘以及多边形/矩形 ROI 勾绘。
class TrainingCanvas : public QWidget {
    Q_OBJECT
public:
    explicit TrainingCanvas(QWidget* parent = nullptr);

    void setDocument(const RasterDocument* document);
    void setBand(int band);
    void setPreviewRgb(int redBand, int greenBand, int blueBand);
    void setDrawMode(RoiDrawMode mode);
    RoiDrawMode drawMode() const { return drawMode_; }
    void setClassCount(int classCount);
    void setCurrentClass(int classIndex);

    void zoomIn();
    void zoomOut();
    void resetView();
    double zoomFactor() const { return zoom_; }

    const std::vector<TrainingRegion>& regions() const { return regions_; }
    void addRegion(const TrainingRegion& region);
    void addRegion(int classIndex, int x, int y, int width, int height);
    void addPolygonRegion(int classIndex, const std::vector<QPointF>& vertices);
    bool finishDraftPolygon();
    void undoDraftVertex();
    void cancelDraft();
    int draftVertexCount() const { return static_cast<int>(draftVertices_.size()); }
    void selectRegion(int index);
    void clearRegions();
    void removeSelectedRegion();
    int selectedRegion() const { return selected_; }

    static QColor classColor(int classIndex);
    QSize sizeHint() const override;

signals:
    void regionsChanged();
    void draftChanged();
    void zoomChanged(double zoom);
    void pixelHovered(int x, int y);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;
    void focusOutEvent(QFocusEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    double fitScale() const;
    double viewScale() const;
    void clampView();
    void zoomAt(double factor, const QPointF& widgetPivot);
    void scheduleDetailRender();
    void rebuildDetailImage();
    void updateCursor();
    QRectF imageRectF() const;
    QPointF imageToWidgetF(const QPointF& point) const;
    QPointF widgetToImage(const QPoint& point) const;
    QPointF clampImagePoint(const QPointF& point) const;
    QRect normalizedDragRect() const;
    bool isNearDraftStart(const QPoint& widgetPoint) const;
    void rebuildImage();
    int regionAt(const QPointF& imagePoint) const;
    void notifyChanged();

    const RasterDocument* document_ = nullptr;
    QImage image_;
    QImage detailImage_;
    QRect detailSrcRect_;
    QTimer* detailTimer_ = nullptr;
    DisplayMode previewMode_ = DisplayMode::Gray;
    std::array<int, 3> previewBands_{1, 1, 1};
    RoiDrawMode drawMode_ = RoiDrawMode::Polygon;
    double zoom_ = 1.0;
    QPointF centerImage_{0.0, 0.0};
    int classCount_ = 3;
    int currentClass_ = 1;
    std::vector<TrainingRegion> regions_;
    std::vector<QPointF> draftVertices_;
    int selected_ = -1;
    bool dragging_ = false;
    bool panning_ = false;
    bool spaceHeld_ = false;
    bool hasHover_ = false;
    QPoint origin_;
    QPoint current_;
    QPoint panLastPos_;
    QPointF hoverImagePos_;
};

// ROI 训练样本编辑面板：类别管理、采样步长、预览通道切换、图斑列表与有效样本数估算。
class TrainingEditor : public QWidget {
    Q_OBJECT
public:
    TrainingEditor(const RasterDocument* document, int bandCount, int initialClassCount,
                   QWidget* parent = nullptr);

    TrainingCanvas* canvas() const { return canvas_; }
    std::vector<TrainingRegion> regions() const;
    int classCount() const;
    int sampleStride() const;
    int previewBand() const;
    QVector<int> sampleCounts() const;
    QString validationError() const;

    void setClassCount(int classCount);

signals:
    void regionsChanged();

private:
    void refreshClassCombo();
    void refreshRegionTable();
    void refreshCounts();
    void refreshDraftButtons();
    void applyPreviewSelection(int comboIndex);

    const RasterDocument* document_ = nullptr;
    int bandCount_ = 1;
    bool refreshing_ = false;
    QSpinBox* classSpin_ = nullptr;
    QComboBox* classCombo_ = nullptr;
    QComboBox* drawModeCombo_ = nullptr;
    QSpinBox* strideSpin_ = nullptr;
    QComboBox* bandCombo_ = nullptr;
    QTableWidget* regionTable_ = nullptr;
    QPushButton* finishPolyButton_ = nullptr;
    QPushButton* undoVertexButton_ = nullptr;
    QLabel* zoomLabel_ = nullptr;
    QLabel* countLabel_ = nullptr;
    TrainingCanvas* canvas_ = nullptr;
};

// 非监督聚类（K-Means / ISODATA / GMM-EM）参数配置对话框。
class ClassificationDialog : public QDialog {
    Q_OBJECT
public:
    ClassificationDialog(const QString& input, int bandCount, ClassificationMethod method,
                         QWidget* parent = nullptr);

    QString outputPath() const { return outputPath_; }
    QString summary() const { return summary_; }
    ClassificationReport report() const { return report_; }

public slots:
    void accept() override;

private:
    QString parameters() const;
    QStringList selectedBands() const;
    ClassificationOptions options() const;

    QString input_;
    ClassificationMethod method_;
    int bandCount_ = 1;
    QVector<QCheckBox*> bandChecks_;
    QSpinBox* clusterSpin_ = nullptr;
    QSpinBox* iterationsSpin_ = nullptr;
    QDoubleSpinBox* toleranceSpin_ = nullptr;
    QLineEdit* outputEdit_ = nullptr;
    QString outputPath_;
    QString summary_;
    ClassificationReport report_;
};

// 最大似然监督分类参数与 ROI 样本采集对话框。
class MaximumLikelihoodDialog : public QDialog {
    Q_OBJECT
public:
    MaximumLikelihoodDialog(const QString& input, int bandCount, QWidget* parent = nullptr);

    QString outputPath() const { return outputPath_; }
    QString summary() const { return summary_; }
    ClassificationReport report() const { return report_; }

public slots:
    void accept() override;

private:
    QString parameters() const;
    QStringList selectedBands() const;
    ClassificationOptions options() const;

    QString input_;
    int bandCount_ = 1;
    RasterDocument document_;
    TrainingEditor* editor_ = nullptr;
    QVector<QCheckBox*> bandChecks_;
    QDoubleSpinBox* regularizationSpin_ = nullptr;
    QLineEdit* outputEdit_ = nullptr;
    QString outputPath_;
    QString summary_;
    ClassificationReport report_;
};

// 训练样本 JM 可分离度与交叉验证混淆矩阵评价对话框。
class SampleEvaluationDialog : public QDialog {
    Q_OBJECT
public:
    SampleEvaluationDialog(const QString& input, int bandCount, QWidget* parent = nullptr);

    QString reportPath() const { return reportPath_; }
    ClassificationReport report() const { return report_; }
    QString summary() const { return summary_; }

public slots:
    void accept() override;

private:
    QString parameters() const;
    QStringList selectedBands() const;
    ClassificationOptions options() const;

    QString input_;
    int bandCount_ = 1;
    RasterDocument document_;
    TrainingEditor* editor_ = nullptr;
    QVector<QCheckBox*> bandChecks_;
    QDoubleSpinBox* regularizationSpin_ = nullptr;
    QLineEdit* reportEdit_ = nullptr;
    QString reportPath_;
    QString summary_;
    ClassificationReport report_;
};

QString showUnsupervisedClassificationDialog(const QString& input, int bandCount,
                                             ClassificationMethod method, QWidget* parent,
                                             QString* summary, ClassificationReport* report);

QString showMaximumLikelihoodDialog(const QString& input, int bandCount, QWidget* parent,
                                    QString* summary, ClassificationReport* report);

QString showSampleEvaluationDialog(const QString& input, int bandCount, QWidget* parent,
                                   ClassificationReport* report, QString* summary);
