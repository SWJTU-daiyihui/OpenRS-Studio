#pragma once

#include <QPoint>
#include <QPointF>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <functional>
#include <vector>

class QEvent;
class QMouseEvent;
class QPaintEvent;

// 实时像元光谱曲线绘图控件：使用 QPainter 抗锯齿绘制全波段光谱折线、
// 参考像元对比曲线、Y 轴动态网格线、波段刻度与交互悬停数值浮窗。
class SpectralProfileWidget final : public QWidget {
public:
    explicit SpectralProfileWidget(QWidget* parent = nullptr);

    void setLiveProfile(int x, int y, const std::vector<double>& values,
                        const QStringList& bandLabels = {}, bool autoSampled = false);
    void clearAll();

    bool lockCurrentAsReference();
    void clearReference();

    bool hasLiveProfile() const { return hasLive_; }
    bool hasReferenceProfile() const { return hasRef_; }
    bool isAutoSampled() const { return autoSampled_; }
    QPoint livePixel() const { return livePixel_; }
    QPoint referencePixel() const { return refPixel_; }
    const std::vector<double>& liveValues() const { return liveValues_; }
    const std::vector<double>& referenceValues() const { return refValues_; }

    std::function<void()> onStateChanged;

protected:
    void paintEvent(QPaintEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;

private:
    QRectF plotRect() const;
    int nearestBandIndex(const QPointF& pos) const;

    bool hasLive_ = false;
    bool autoSampled_ = false;
    QPoint livePixel_{-1, -1};
    std::vector<double> liveValues_;
    QStringList bandLabels_;

    bool hasRef_ = false;
    QPoint refPixel_{-1, -1};
    std::vector<double> refValues_;

    int hoveredBand_ = -1;
};
