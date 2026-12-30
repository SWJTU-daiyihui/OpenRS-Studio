#include "SpectralProfileWidget.h"
#include "ThemeManager.h"

#include <QFontMetrics>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

QString formatAxisValue(double value) {
    if (!std::isfinite(value)) return QStringLiteral("NaN");
    const double absVal = std::abs(value);
    if (absVal == 0.0) return QStringLiteral("0");
    if (absVal >= 10000.0 || absVal < 0.01) {
        return QString::number(value, 'g', 4);
    }
    if (absVal >= 100.0) {
        return QString::number(value, 'f', 0);
    }
    if (absVal >= 10.0) {
        return QString::number(value, 'f', 1);
    }
    return QString::number(value, 'f', 3);
}

QString formatBadgeValue(double value) {
    if (!std::isfinite(value)) return QStringLiteral("无数据");
    return QString::number(value, 'g', 6);
}

} // namespace

SpectralProfileWidget::SpectralProfileWidget(QWidget* parent) : QWidget(parent) {
    setMinimumHeight(235);
    setMouseTracking(true);
}

void SpectralProfileWidget::setLiveProfile(int x, int y, const std::vector<double>& values,
                                           const QStringList& bandLabels, bool autoSampled) {
    if (values.empty()) {
        return;
    }
    // 切换影像导致波段数变化时自动清除旧尺寸的参考曲线，防止不同波段数错位叠加。
    if (hasRef_ && refValues_.size() != values.size()) {
        hasRef_ = false;
        refValues_.clear();
        refPixel_ = {-1, -1};
    }
    hasLive_ = true;
    autoSampled_ = autoSampled;
    livePixel_ = {x, y};
    liveValues_ = values;
    bandLabels_ = bandLabels;
    if (hoveredBand_ >= static_cast<int>(liveValues_.size())) {
        hoveredBand_ = -1;
    }
    if (onStateChanged) {
        onStateChanged();
    }
    update();
}

void SpectralProfileWidget::clearAll() {
    hasLive_ = false;
    autoSampled_ = false;
    livePixel_ = {-1, -1};
    liveValues_.clear();
    bandLabels_.clear();
    hasRef_ = false;
    refPixel_ = {-1, -1};
    refValues_.clear();
    hoveredBand_ = -1;
    if (onStateChanged) {
        onStateChanged();
    }
    update();
}

bool SpectralProfileWidget::lockCurrentAsReference() {
    if (!hasLive_ || liveValues_.empty()) {
        return false;
    }
    hasRef_ = true;
    refPixel_ = livePixel_;
    refValues_ = liveValues_;
    if (onStateChanged) {
        onStateChanged();
    }
    update();
    return true;
}

void SpectralProfileWidget::clearReference() {
    if (!hasRef_) {
        return;
    }
    hasRef_ = false;
    refPixel_ = {-1, -1};
    refValues_.clear();
    if (onStateChanged) {
        onStateChanged();
    }
    update();
}

QRectF SpectralProfileWidget::plotRect() const {
    const double left = 58.0;
    const double top = 38.0;
    const double rightMargin = 20.0;
    const double bottomMargin = 32.0;
    return QRectF(left, top,
                  std::max(40.0, width() - left - rightMargin),
                  std::max(50.0, height() - top - bottomMargin));
}

int SpectralProfileWidget::nearestBandIndex(const QPointF& pos) const {
    if (!hasLive_ || liveValues_.empty()) {
        return -1;
    }
    const QRectF plot = plotRect();
    if (!plot.adjusted(-12.0, -10.0, 12.0, 14.0).contains(pos)) {
        return -1;
    }
    const int n = static_cast<int>(liveValues_.size());
    if (n == 1) {
        return 0;
    }
    const double ratio = std::clamp((pos.x() - plot.left()) / plot.width(), 0.0, 1.0);
    return std::clamp(static_cast<int>(std::round(ratio * (n - 1))), 0, n - 1);
}

void SpectralProfileWidget::mouseMoveEvent(QMouseEvent* event) {
    const int next = nearestBandIndex(event->position());
    if (next != hoveredBand_) {
        hoveredBand_ = next;
        update();
    }
    QWidget::mouseMoveEvent(event);
}

void SpectralProfileWidget::leaveEvent(QEvent* event) {
    if (hoveredBand_ != -1) {
        hoveredBand_ = -1;
        update();
    }
    QWidget::leaveEvent(event);
}

void SpectralProfileWidget::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    const QRectF card = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
    painter.setPen(QPen(tc.border, 1.0));
    painter.setBrush(tc.baseBg);
    painter.drawRoundedRect(card, 6.0, 6.0);

    if (!hasLive_ || liveValues_.empty()) {
        painter.setPen(tc.secondaryText);
        painter.drawText(rect().adjusted(20, 0, -20, 0), Qt::AlignCenter | Qt::TextWordWrap,
                         QStringLiteral("打开多波段遥感影像后，移动光标即可实时观测像元光谱曲线"));
        return;
    }

    // 1. 顶部图例栏
    QFont legendFont = painter.font();
    legendFont.setPointSizeF(std::max(8.5, legendFont.pointSizeF() - 0.8));
    legendFont.setWeight(QFont::DemiBold);
    painter.setFont(legendFont);

    double legendX = 14.0;
    const double legendY = 18.0;
    painter.setPen(QPen(tc.accent, 2.2));
    painter.drawLine(QPointF(legendX, legendY), QPointF(legendX + 16.0, legendY));
    painter.setPen(QPen(tc.baseBg, 1.2));
    painter.setBrush(tc.accent);
    painter.drawEllipse(QPointF(legendX + 8.0, legendY), 3.2, 3.2);
    legendX += 22.0;

    const QString liveTag = autoSampled_
        ? QStringLiteral("中心采样 (%1, %2)").arg(livePixel_.x()).arg(livePixel_.y())
        : QStringLiteral("当前像元 (%1, %2)").arg(livePixel_.x()).arg(livePixel_.y());
    painter.setPen(tc.primaryText);
    painter.drawText(QPointF(legendX, legendY + 4.0), liveTag);
    legendX += painter.fontMetrics().horizontalAdvance(liveTag) + 18.0;

    if (hasRef_ && refValues_.size() == liveValues_.size()) {
        QPen refLegendPen(tc.referenceCurve, 2.0, Qt::DashLine);
        painter.setPen(refLegendPen);
        painter.drawLine(QPointF(legendX, legendY), QPointF(legendX + 16.0, legendY));
        painter.setPen(QPen(tc.baseBg, 1.2));
        painter.setBrush(tc.referenceCurve);
        painter.drawEllipse(QPointF(legendX + 8.0, legendY), 3.2, 3.2);
        legendX += 22.0;
        const QString refTag = QStringLiteral("参考 (%1, %2)").arg(refPixel_.x()).arg(refPixel_.y());
        painter.setPen(tc.secondaryText);
        painter.drawText(QPointF(legendX, legendY + 4.0), refTag);
    }

    // 2. 统计有限值的纵轴动态范围
    double minVal = std::numeric_limits<double>::infinity();
    double maxVal = -std::numeric_limits<double>::infinity();
    const auto accumulateRange = [&](const std::vector<double>& series) {
        for (double v : series) {
            if (std::isfinite(v)) {
                minVal = std::min(minVal, v);
                maxVal = std::max(maxVal, v);
            }
        }
    };
    accumulateRange(liveValues_);
    if (hasRef_ && refValues_.size() == liveValues_.size()) {
        accumulateRange(refValues_);
    }
    if (!std::isfinite(minVal) || !std::isfinite(maxVal)) {
        painter.setPen(tc.secondaryText);
        painter.drawText(plotRect(), Qt::AlignCenter, QStringLiteral("当前像元为无效值（NoData / NaN）"));
        return;
    }

    double yLow = minVal;
    double yHigh = maxVal;
    if (std::abs(yHigh - yLow) < 1e-9) {
        const double pad = std::max(1.0, std::abs(yHigh) * 0.1);
        yLow -= pad;
        yHigh += pad;
    } else {
        const double span = yHigh - yLow;
        yHigh += span * 0.14;
        if (yLow >= 0.0 && yLow < yHigh * 0.25) {
            yLow = 0.0;
        } else {
            yLow -= span * 0.10;
        }
    }

    const QRectF plot = plotRect();
    const int n = static_cast<int>(liveValues_.size());
    const auto bandToX = [&](int index) -> double {
        if (n <= 1) return plot.center().x();
        return plot.left() + (double(index) / double(n - 1)) * plot.width();
    };
    const auto valueToY = [&](double val) -> double {
        const double norm = std::clamp((val - yLow) / (yHigh - yLow), 0.0, 1.0);
        return plot.bottom() - norm * plot.height();
    };

    // 3. 绘制 Y 轴水平网格线与数值刻度
    QFont axisFont = painter.font();
    axisFont.setWeight(QFont::Normal);
    axisFont.setPointSizeF(std::max(8.0, axisFont.pointSizeF() - 1.2));
    painter.setFont(axisFont);

    constexpr int kGridSteps = 4;
    for (int step = 0; step <= kGridSteps; ++step) {
        const double frac = double(step) / double(kGridSteps);
        const double gy = plot.bottom() - frac * plot.height();
        const double gval = yLow + frac * (yHigh - yLow);

        painter.setRenderHint(QPainter::Antialiasing, false);
        painter.setPen(QPen(step == 0 ? tc.border : tc.subtleGrid, 1.0));
        painter.drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy));

        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setPen(tc.secondaryText);
        painter.drawText(QRectF(4.0, gy - 9.0, plot.left() - 10.0, 18.0),
                         Qt::AlignRight | Qt::AlignVCenter, formatAxisValue(gval));
    }

    // 4. 绘制 X 轴波段刻度线与 B1..Bn 标签
    const int labelStride = n <= 10 ? 1 : std::max(1, (n + 7) / 8);
    for (int i = 0; i < n; ++i) {
        const double bx = bandToX(i);
        painter.setRenderHint(QPainter::Antialiasing, false);
        if (i == hoveredBand_) {
            QColor guide = tc.accent;
            guide.setAlpha(130);
            painter.setPen(QPen(guide, 1.0, Qt::DashLine));
        } else {
            painter.setPen(QPen(tc.subtleGrid, 1.0));
        }
        painter.drawLine(QPointF(bx, plot.top()), QPointF(bx, plot.bottom()));

        if (i % labelStride == 0 || i == n - 1) {
            painter.setRenderHint(QPainter::Antialiasing, true);
            painter.setPen(i == hoveredBand_ ? tc.accent : tc.secondaryText);
            const QString tick = QStringLiteral("B%1").arg(i + 1);
            painter.drawText(QRectF(bx - 22.0, plot.bottom() + 5.0, 44.0, 20.0),
                             Qt::AlignHCenter | Qt::AlignTop, tick);
        }
    }
    painter.setRenderHint(QPainter::Antialiasing, true);

    // 5. 绘制参考像元虚线折线（若已锁定）
    if (hasRef_ && refValues_.size() == liveValues_.size()) {
        QPainterPath refPath;
        bool started = false;
        std::vector<QPointF> refPts;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(refValues_[i])) {
                started = false;
                continue;
            }
            const QPointF pt(bandToX(i), valueToY(refValues_[i]));
            refPts.push_back(pt);
            if (!started) {
                refPath.moveTo(pt);
                started = true;
            } else {
                refPath.lineTo(pt);
            }
        }
        QPen refPen(tc.referenceCurve, 1.9, Qt::DashLine, Qt::RoundCap, Qt::RoundJoin);
        painter.setPen(refPen);
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(refPath);

        for (const QPointF& pt : refPts) {
            painter.setPen(QPen(tc.referenceCurve, 1.6));
            painter.setBrush(tc.baseBg);
            painter.drawEllipse(pt, 3.3, 3.3);
        }
    }

    // 6. 绘制当前像元光谱曲线下方半透明渐变填充 + 抗锯齿实线折线
    std::vector<std::pair<int, QPointF>> validLivePts;
    validLivePts.reserve(static_cast<std::size_t>(n));
    QPainterPath linePath;
    bool lineStarted = false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(liveValues_[i])) {
            lineStarted = false;
            continue;
        }
        const QPointF pt(bandToX(i), valueToY(liveValues_[i]));
        validLivePts.emplace_back(i, pt);
        if (!lineStarted) {
            linePath.moveTo(pt);
            lineStarted = true;
        } else {
            linePath.lineTo(pt);
        }
    }

    if (validLivePts.size() >= 2 && static_cast<int>(validLivePts.size()) == n) {
        QPainterPath areaPath = linePath;
        areaPath.lineTo(QPointF(validLivePts.back().second.x(), plot.bottom()));
        areaPath.lineTo(QPointF(validLivePts.front().second.x(), plot.bottom()));
        areaPath.closeSubpath();

        QLinearGradient grad(0.0, plot.top(), 0.0, plot.bottom());
        QColor topFill = tc.accent;
        topFill.setAlpha(56);
        QColor bottomFill = tc.accent;
        bottomFill.setAlpha(4);
        grad.setColorAt(0.0, topFill);
        grad.setColorAt(1.0, bottomFill);
        painter.setPen(Qt::NoPen);
        painter.setBrush(grad);
        painter.drawPath(areaPath);
    }

    painter.setPen(QPen(tc.accent, 2.3, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.setBrush(Qt::NoBrush);
    painter.drawPath(linePath);

    // 7. 绘制各波段节点圆点及静态数值标注（波段数 <= 8 且未悬停时直接显示节点读数）
    for (const auto& [bandIdx, pt] : validLivePts) {
        const bool isHover = (bandIdx == hoveredBand_);
        const double radius = isHover ? 5.2 : 3.8;
        painter.setPen(QPen(tc.baseBg, 1.6));
        painter.setBrush(tc.accent);
        painter.drawEllipse(pt, radius, radius);

        if (hoveredBand_ < 0 && n <= 8) {
            const QString valText = formatAxisValue(liveValues_[bandIdx]);
            const int tw = painter.fontMetrics().horizontalAdvance(valText) + 10;
            double bx = std::clamp(pt.x() - tw * 0.5, plot.left() - 4.0, plot.right() - tw + 4.0);
            double by = pt.y() - 21.0;
            if (by < plot.top() - 4.0) {
                by = pt.y() + 7.0;
            }
            QColor pillBg = tc.altBaseBg;
            pillBg.setAlpha(220);
            const QRectF badge(bx, by, double(tw), 16.0);
            painter.setPen(QPen(tc.border, 0.8));
            painter.setBrush(pillBg);
            painter.drawRoundedRect(badge, 4.0, 4.0);
            painter.setPen(tc.primaryText);
            painter.drawText(badge, Qt::AlignCenter, valText);
        }
    }

    // 8. 鼠标悬停在图表上时绘制高对比度数值提示浮窗
    if (hoveredBand_ >= 0 && hoveredBand_ < n) {
        const double curVal = liveValues_[hoveredBand_];
        QStringList lines;
        const QString bandTitle = (hoveredBand_ < bandLabels_.size() && !bandLabels_[hoveredBand_].isEmpty())
            ? QStringLiteral("B%1 (%2)").arg(hoveredBand_ + 1).arg(bandLabels_[hoveredBand_])
            : QStringLiteral("波段 B%1").arg(hoveredBand_ + 1);
        lines << bandTitle;
        lines << QStringLiteral("当前值：%1").arg(formatBadgeValue(curVal));
        if (hasRef_ && hoveredBand_ < static_cast<int>(refValues_.size())) {
            const double refVal = refValues_[hoveredBand_];
            lines << QStringLiteral("参考值：%1").arg(formatBadgeValue(refVal));
            if (std::isfinite(curVal) && std::isfinite(refVal)) {
                const double diff = curVal - refVal;
                lines << QStringLiteral("差值 Δ：%1%2")
                             .arg(diff >= 0.0 ? QStringLiteral("+") : QString())
                             .arg(QString::number(diff, 'g', 5));
            }
        }

        int maxLineW = 0;
        for (const QString& line : lines) {
            maxLineW = std::max(maxLineW, painter.fontMetrics().horizontalAdvance(line));
        }
        const double boxW = maxLineW + 20.0;
        const double lineH = painter.fontMetrics().height() + 2.0;
        const double boxH = lines.size() * lineH + 12.0;
        const double anchorX = bandToX(hoveredBand_);
        const double anchorY = std::isfinite(curVal) ? valueToY(curVal) : plot.center().y();

        double boxX = anchorX + 12.0;
        if (boxX + boxW > width() - 10.0) {
            boxX = anchorX - boxW - 12.0;
        }
        boxX = std::clamp(boxX, 8.0, std::max(8.0, width() - boxW - 8.0));
        const double boxY = std::clamp(anchorY - boxH * 0.5, plot.top(),
                                       std::max(plot.top(), plot.bottom() - boxH));

        const QRectF tooltipRect(boxX, boxY, boxW, boxH);
        QColor tipBg = tc.baseBg;
        tipBg.setAlpha(244);
        painter.setPen(QPen(tc.accent, 1.2));
        painter.setBrush(tipBg);
        painter.drawRoundedRect(tooltipRect, 6.0, 6.0);

        for (int i = 0; i < lines.size(); ++i) {
            QFont lineFont = axisFont;
            lineFont.setWeight(i == 0 ? QFont::DemiBold : QFont::Normal);
            painter.setFont(lineFont);
            painter.setPen(i == 0 ? tc.accent : tc.primaryText);
            painter.drawText(QRectF(boxX + 10.0, boxY + 6.0 + i * lineH, maxLineW + 4.0, lineH),
                             Qt::AlignLeft | Qt::AlignVCenter, lines[i]);
        }
    }
}
