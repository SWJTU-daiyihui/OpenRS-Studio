#include "CartographicComposer.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLinearGradient>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPdfWriter>
#include <QPixmap>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>

#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace {

using DatasetPtr = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct GeoMetadata {
    bool hasGeoTransform = false;
    bool isGeographic = false;
    double gt[6]{0.0, 1.0, 0.0, 0.0, 0.0, -1.0};
    double minX = 0.0;
    double maxX = 1.0;
    double minY = 0.0;
    double maxY = 1.0;
    double gsdMetersX = -1.0;
    double gsdMetersY = -1.0;
    QString crsLabel = QStringLiteral("未定义空间参考 (Pixel Space)");
    QString epsgCode;
};

GeoMetadata extractGeoMetadata(const QString& path, int width, int height) {
    GeoMetadata meta;
    meta.minX = 0.0;
    meta.maxX = std::max(1, width);
    meta.minY = 0.0;
    meta.maxY = std::max(1, height);

    GDALAllRegister();
    DatasetPtr ds(static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr, nullptr, nullptr)), GDALClose);
    if (!ds) return meta;

    if (ds->GetGeoTransform(meta.gt) == CE_None) {
        meta.hasGeoTransform = true;
        const std::array<std::pair<double, double>, 4> corners{{
            {0.0, 0.0},
            {double(width), 0.0},
            {0.0, double(height)},
            {double(width), double(height)}
        }};
        double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
        for (const auto& [px, py] : corners) {
            const double gx = meta.gt[0] + px * meta.gt[1] + py * meta.gt[2];
            const double gy = meta.gt[3] + px * meta.gt[4] + py * meta.gt[5];
            x0 = std::min(x0, gx);
            x1 = std::max(x1, gx);
            y0 = std::min(y0, gy);
            y1 = std::max(y1, gy);
        }
        meta.minX = x0;
        meta.maxX = x1;
        meta.minY = y0;
        meta.maxY = y1;
    }

    const OGRSpatialReference* srs = ds->GetSpatialRef();
    if (srs && !srs->IsEmpty()) {
        meta.isGeographic = srs->IsGeographic();
        const char* authName = srs->GetAuthorityName(nullptr);
        const char* authCode = srs->GetAuthorityCode(nullptr);
        if (authName && authCode) {
            meta.epsgCode = QStringLiteral("%1:%2")
                                .arg(QString::fromUtf8(authName), QString::fromUtf8(authCode));
        }
        const char* projName = meta.isGeographic ? srs->GetAttrValue("GEOGCS")
                                                 : srs->GetAttrValue("PROJCS");
        if (projName && *projName) {
            meta.crsLabel = QString::fromUtf8(projName);
            if (!meta.epsgCode.isEmpty() && !meta.crsLabel.contains(meta.epsgCode)) {
                meta.crsLabel += QStringLiteral(" (%1)").arg(meta.epsgCode);
            }
        } else if (!meta.epsgCode.isEmpty()) {
            meta.crsLabel = meta.epsgCode;
        }
    }

    if (meta.hasGeoTransform) {
        const double rawDx = std::hypot(meta.gt[1], meta.gt[4]);
        const double rawDy = std::hypot(meta.gt[2], meta.gt[5]);
        if (meta.isGeographic || (std::abs(meta.maxX) <= 360.0 && std::abs(meta.maxY) <= 90.0 && rawDx < 1.0)) {
            meta.isGeographic = true;
            const double midLat = 0.5 * (meta.minY + meta.maxY);
            const double rad = std::clamp(midLat, -89.5, 89.5) * (3.14159265358979323846 / 180.0);
            meta.gsdMetersX = rawDx * 111412.84 * std::cos(rad);
            meta.gsdMetersY = rawDy * (111132.92 - 559.82 * std::cos(2.0 * rad));
        } else {
            double unitScale = 1.0;
            if (srs && !srs->IsEmpty()) {
                const double u = srs->GetLinearUnits();
                if (std::isfinite(u) && u > 0.0) unitScale = u;
            }
            meta.gsdMetersX = rawDx * unitScale;
            meta.gsdMetersY = rawDy * unitScale;
        }
    }
    return meta;
}

double niceInterval(double span, int targetTicks = 4) {
    if (!std::isfinite(span) || span <= 0.0) return 1.0;
    const double rough = span / std::max(1, targetTicks);
    const double exponent = std::floor(std::log10(rough));
    const double base = std::pow(10.0, exponent);
    const double fraction = rough / base;
    double niceFrac = 1.0;
    if (fraction < 1.5) niceFrac = 1.0;
    else if (fraction < 3.5) niceFrac = 2.0;
    else if (fraction < 7.5) niceFrac = 5.0;
    else niceFrac = 10.0;
    return niceFrac * base;
}

QString formatCoordinateLabel(double value, bool isGeographic, bool isXAxis,
                              bool hasGeoTransform, double step) {
    if (!hasGeoTransform) {
        return QStringLiteral("%1 px").arg(int(std::lround(value)));
    }
    if (isGeographic) {
        const int decimals = std::clamp(int(std::ceil(-std::log10(std::max(step, 1e-7)))) + 1, 2, 5);
        const QString hemi = isXAxis
            ? (value >= 0.0 ? QStringLiteral("E") : QStringLiteral("W"))
            : (value >= 0.0 ? QStringLiteral("N") : QStringLiteral("S"));
        return QStringLiteral("%1°%2").arg(std::abs(value), 0, 'f', decimals).arg(hemi);
    }
    const int decimals = (step < 1.0) ? 2 : 0;
    const QString suffix = isXAxis ? QStringLiteral(" E") : QStringLiteral(" N");
    return QString::number(value, 'f', decimals) + suffix;
}

void drawZebraNeatlineAndGraticule(QPainter& painter, const QRectF& mapRect,
                                   const GeoMetadata& geo, bool showInnerGrid) {
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    const double zebraThickness = 8.0;
    const QRectF outerNeat = mapRect.adjusted(-zebraThickness, -zebraThickness,
                                              zebraThickness, zebraThickness);

    const double spanX = std::max(1e-9, geo.maxX - geo.minX);
    const double spanY = std::max(1e-9, geo.maxY - geo.minY);
    const double stepX = niceInterval(spanX, 4);
    const double stepY = niceInterval(spanY, 4);

    auto buildBreaks = [](double minV, double maxV, double step) {
        std::vector<double> ticks;
        ticks.push_back(minV);
        const double first = std::ceil(minV / step) * step;
        for (double v = first; v < maxV - step * 0.02; v += step) {
            if (v > minV + step * 0.02) {
                ticks.push_back(v);
            }
        }
        ticks.push_back(maxV);
        return ticks;
    };

    const std::vector<double> breaksX = buildBreaks(geo.minX, geo.maxX, stepX);
    const std::vector<double> breaksY = buildBreaks(geo.minY, geo.maxY, stepY);

    const QColor darkBar("#1E293B");
    const QColor lightBar("#FFFFFF");

    // 水平顶边与底边黑白斑马图廓
    for (std::size_t i = 0; i + 1 < breaksX.size(); ++i) {
        const double x0 = mapRect.left() + ((breaksX[i] - geo.minX) / spanX) * mapRect.width();
        const double x1 = mapRect.left() + ((breaksX[i + 1] - geo.minX) / spanX) * mapRect.width();
        const QColor fill = (i % 2 == 0) ? darkBar : lightBar;
        painter.fillRect(QRectF(x0, outerNeat.top(), x1 - x0, zebraThickness), fill);
        painter.fillRect(QRectF(x0, mapRect.bottom(), x1 - x0, zebraThickness), fill);
    }

    // 垂直左边与右边黑白斑马图廓（Y 轴北向上，因此 maxY 在 top，minY 在 bottom）
    for (std::size_t i = 0; i + 1 < breaksY.size(); ++i) {
        const double yBottom = mapRect.bottom() - ((breaksY[i] - geo.minY) / spanY) * mapRect.height();
        const double yTop = mapRect.bottom() - ((breaksY[i + 1] - geo.minY) / spanY) * mapRect.height();
        const QColor fill = (i % 2 == 0) ? darkBar : lightBar;
        painter.fillRect(QRectF(outerNeat.left(), yTop, zebraThickness, yBottom - yTop), fill);
        painter.fillRect(QRectF(mapRect.right(), yTop, zebraThickness, yBottom - yTop), fill);
    }

    // 四角方块闭合
    painter.fillRect(QRectF(outerNeat.left(), outerNeat.top(), zebraThickness, zebraThickness), darkBar);
    painter.fillRect(QRectF(mapRect.right(), outerNeat.top(), zebraThickness, zebraThickness), darkBar);
    painter.fillRect(QRectF(outerNeat.left(), mapRect.bottom(), zebraThickness, zebraThickness), darkBar);
    painter.fillRect(QRectF(mapRect.right(), mapRect.bottom(), zebraThickness, zebraThickness), darkBar);

    painter.setPen(QPen(QColor("#0F172A"), 1.6));
    painter.setBrush(Qt::NoBrush);
    painter.drawRect(mapRect);
    painter.drawRect(outerNeat);

    // 坐标刻度线、内部细格网与四边坐标标注
    QFont tickFont(painter.font());
    tickFont.setPointSizeF(9.0);
    tickFont.setWeight(QFont::Medium);
    painter.setFont(tickFont);

    for (std::size_t i = 1; i + 1 < breaksX.size(); ++i) {
        const double v = breaksX[i];
        const double sx = mapRect.left() + ((v - geo.minX) / spanX) * mapRect.width();
        if (showInnerGrid) {
            painter.setPen(QPen(QColor(255, 255, 255, 78), 0.9, Qt::DashLine));
            painter.drawLine(QPointF(sx, mapRect.top()), QPointF(sx, mapRect.bottom()));
        }
        painter.setPen(QPen(QColor("#0F172A"), 1.3));
        painter.drawLine(QPointF(sx, outerNeat.top()), QPointF(sx, outerNeat.top() - 6.0));
        painter.drawLine(QPointF(sx, outerNeat.bottom()), QPointF(sx, outerNeat.bottom() + 6.0));

        const QString label = formatCoordinateLabel(v, geo.isGeographic, true, geo.hasGeoTransform, stepX);
        painter.setPen(QColor("#1E293B"));
        painter.drawText(QRectF(sx - 80.0, outerNeat.top() - 26.0, 160.0, 18.0),
                         Qt::AlignHCenter | Qt::AlignBottom, label);
        painter.drawText(QRectF(sx - 80.0, outerNeat.bottom() + 8.0, 160.0, 18.0),
                         Qt::AlignHCenter | Qt::AlignTop, label);
    }

    for (std::size_t i = 1; i + 1 < breaksY.size(); ++i) {
        const double v = breaksY[i];
        const double sy = mapRect.bottom() - ((v - geo.minY) / spanY) * mapRect.height();
        if (showInnerGrid) {
            painter.setPen(QPen(QColor(255, 255, 255, 78), 0.9, Qt::DashLine));
            painter.drawLine(QPointF(mapRect.left(), sy), QPointF(mapRect.right(), sy));
        }
        painter.setPen(QPen(QColor("#0F172A"), 1.3));
        painter.drawLine(QPointF(outerNeat.left(), sy), QPointF(outerNeat.left() - 6.0, sy));
        painter.drawLine(QPointF(outerNeat.right(), sy), QPointF(outerNeat.right() + 6.0, sy));

        const QString label = formatCoordinateLabel(v, geo.isGeographic, false, geo.hasGeoTransform, stepY);
        painter.setPen(QColor("#1E293B"));

        // 左侧垂直旋转标注
        painter.save();
        painter.translate(outerNeat.left() - 12.0, sy);
        painter.rotate(-90.0);
        painter.drawText(QRectF(-80.0, -18.0, 160.0, 18.0), Qt::AlignHCenter | Qt::AlignBottom, label);
        painter.restore();

        // 右侧垂直旋转标注
        painter.save();
        painter.translate(outerNeat.right() + 12.0, sy);
        painter.rotate(90.0);
        painter.drawText(QRectF(-80.0, -18.0, 160.0, 18.0), Qt::AlignHCenter | Qt::AlignBottom, label);
        painter.restore();
    }

    painter.restore();
}

void drawNorthArrow(QPainter& painter, const QRectF& mapRect) {
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    const QRectF badge(mapRect.right() - 78.0, mapRect.top() + 18.0, 60.0, 82.0);
    painter.setPen(QPen(QColor(15, 23, 42, 65), 1.0));
    painter.setBrush(QColor(255, 255, 255, 224));
    painter.drawRoundedRect(badge, 8.0, 8.0);

    const double cx = badge.center().x();
    QFont nFont = painter.font();
    nFont.setPointSizeF(11.5);
    nFont.setWeight(QFont::Bold);
    painter.setFont(nFont);
    painter.setPen(QColor("#0F172A"));
    painter.drawText(QRectF(badge.left(), badge.top() + 5.0, badge.width(), 18.0),
                     Qt::AlignCenter, QStringLiteral("N"));

    const double topY = badge.top() + 26.0;
    const double midY = badge.bottom() - 19.0;
    const double botY = badge.bottom() - 9.0;
    const double halfW = 13.0;

    QPolygonF leftWing;
    leftWing << QPointF(cx, topY)
             << QPointF(cx - halfW, botY)
             << QPointF(cx, midY);

    QPolygonF rightWing;
    rightWing << QPointF(cx, topY)
              << QPointF(cx + halfW, botY)
              << QPointF(cx, midY);

    painter.setPen(QPen(QColor("#0F172A"), 1.3, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.setBrush(QColor("#0F172A"));
    painter.drawPolygon(leftWing);

    painter.setBrush(QColor("#FFFFFF"));
    painter.drawPolygon(rightWing);
    painter.restore();
}

void drawDynamicScaleBar(QPainter& painter, const QRectF& mapRect,
                         int rasterWidthPx, const GeoMetadata& geo) {
    if (rasterWidthPx <= 0 || mapRect.width() <= 0.0) return;

    const bool metricAvailable = (geo.gsdMetersX > 0.0 && std::isfinite(geo.gsdMetersX));
    const double unitsPerMapPixel = metricAvailable
        ? (geo.gsdMetersX * double(rasterWidthPx) / mapRect.width())
        : (double(rasterWidthPx) / mapRect.width());

    const double targetScreenPx = std::min(240.0, mapRect.width() * 0.28);
    const double rawTotalUnits = targetScreenPx * unitsPerMapPixel;
    const double stepUnits = niceInterval(rawTotalUnits, 2);
    const double totalUnits = stepUnits * 2.0;
    const double barWidthPx = totalUnits / unitsPerMapPixel;

    QString unitSuffix = metricAvailable ? QStringLiteral("m") : QStringLiteral("px");
    double displayScale = 1.0;
    if (metricAvailable && totalUnits >= 2000.0) {
        unitSuffix = QStringLiteral("km");
        displayScale = 0.001;
    }

    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    const double boxW = std::max(180.0, barWidthPx + 44.0);
    const QRectF plaque(mapRect.left() + 18.0, mapRect.bottom() - 68.0, boxW, 50.0);
    painter.setPen(QPen(QColor(15, 23, 42, 70), 1.0));
    painter.setBrush(QColor(255, 255, 255, 230));
    painter.drawRoundedRect(plaque, 7.0, 7.0);

    const double barX = plaque.left() + (plaque.width() - barWidthPx) * 0.5;
    const double barY = plaque.top() + 26.0;
    const double barH = 8.0;
    const int segments = 4;
    const double segW = barWidthPx / double(segments);

    for (int i = 0; i < segments; ++i) {
        const QRectF seg(barX + i * segW, barY, segW, barH);
        painter.setPen(QPen(QColor("#0F172A"), 1.1));
        painter.setBrush((i % 2 == 0) ? QColor("#0F172A") : QColor("#FFFFFF"));
        painter.drawRect(seg);
    }

    QFont scaleFont = painter.font();
    scaleFont.setPointSizeF(8.5);
    scaleFont.setWeight(QFont::DemiBold);
    painter.setFont(scaleFont);
    painter.setPen(QColor("#0F172A"));

    auto fmtVal = [&](double val) {
        const double scaled = val * displayScale;
        if (std::abs(scaled - std::round(scaled)) < 1e-4) {
            return QString::number(int(std::lround(scaled)));
        }
        return QString::number(scaled, 'g', 4);
    };

    painter.drawText(QRectF(barX - 24.0, plaque.top() + 5.0, 48.0, 18.0),
                     Qt::AlignCenter, QStringLiteral("0"));
    painter.drawText(QRectF(barX + barWidthPx * 0.5 - 36.0, plaque.top() + 5.0, 72.0, 18.0),
                     Qt::AlignCenter, fmtVal(stepUnits));
    painter.drawText(QRectF(barX + barWidthPx - 44.0, plaque.top() + 5.0, 88.0, 18.0),
                     Qt::AlignCenter, QStringLiteral("%1 %2").arg(fmtVal(totalUnits), unitSuffix));

    painter.restore();
}

void drawVectorPolygonsOnMap(QPainter& painter, const QRectF& mapRect,
                             int rasterW, int rasterH,
                             const std::vector<CanvasVectorPolygon>& polygons,
                             bool fillPolygons) {
    if (polygons.empty() || rasterW <= 0 || rasterH <= 0) return;

    const double sx = mapRect.width() / double(rasterW);
    const double sy = mapRect.height() / double(rasterH);
    const auto toScreen = [&](const QPolygonF& ring) {
        QPolygonF out;
        out.reserve(ring.size());
        for (const QPointF& pt : ring) {
            out << QPointF(mapRect.left() + pt.x() * sx,
                           mapRect.top() + pt.y() * sy);
        }
        return out;
    };

    painter.save();
    painter.setClipRect(mapRect);
    painter.setRenderHint(QPainter::Antialiasing, true);

    for (const CanvasVectorPolygon& poly : polygons) {
        if (poly.exteriorRing.size() < 3) continue;
        QPainterPath path;
        path.setFillRule(Qt::OddEvenFill);
        path.addPolygon(toScreen(poly.exteriorRing));
        path.closeSubpath();
        for (const QPolygonF& hole : poly.interiorRings) {
            if (hole.size() >= 3) {
                path.addPolygon(toScreen(hole));
                path.closeSubpath();
            }
        }

        const QColor stroke = poly.color.isValid() ? poly.color : defaultThematicClassColor(poly.classId);
        if (fillPolygons) {
            QColor fill = stroke;
            fill.setAlpha(62);
            painter.fillPath(path, fill);
        }
        painter.setPen(QPen(QColor(0, 0, 0, 115), 2.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);

        painter.setPen(QPen(stroke, 1.7, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.drawPath(path);
    }
    painter.restore();
}

void drawLegendAndMetadataCard(QPainter& painter, const QRectF& cardRect,
                               const RasterDocument& document,
                               const CartographicMapOptions& options,
                               const GeoMetadata& geo,
                               const std::vector<ThematicClassEntry>& entries) {
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    painter.setPen(QPen(QColor("#CBD5E1"), 1.5));
    painter.setBrush(QColor("#F8FAFC"));
    painter.drawRoundedRect(cardRect, 10.0, 10.0);

    double cursorY = cardRect.top() + 20.0;
    const double leftX = cardRect.left() + 22.0;
    const double innerW = cardRect.width() - 44.0;

    // 区块 1：专题图例 / 波段通道映射
    QFont sectionFont = painter.font();
    sectionFont.setPointSizeF(12.5);
    sectionFont.setWeight(QFont::Bold);
    painter.setFont(sectionFont);
    painter.setPen(QColor("#0F172A"));
    painter.drawText(QRectF(leftX, cursorY, innerW, 24.0), Qt::AlignLeft | Qt::AlignVCenter,
                     entries.empty() ? QStringLiteral("影像合成图例 (Band Mapping)")
                                     : QStringLiteral("专题分类图例 (Thematic Legend)"));
    cursorY += 28.0;

    painter.setPen(QPen(QColor("#E2E8F0"), 1.2));
    painter.drawLine(QPointF(leftX, cursorY), QPointF(leftX + innerW, cursorY));
    cursorY += 14.0;

    QFont itemFont = painter.font();
    itemFont.setPointSizeF(9.8);
    itemFont.setWeight(QFont::DemiBold);

    QFont subItemFont = painter.font();
    subItemFont.setPointSizeF(8.8);
    subItemFont.setWeight(QFont::Normal);

    if (!entries.empty()) {
        const std::size_t maxShown = std::min<std::size_t>(entries.size(), 10);
        for (std::size_t i = 0; i < maxShown; ++i) {
            const ThematicClassEntry& item = entries[i];
            const QRectF swatch(leftX, cursorY + 2.0, 26.0, 18.0);
            painter.setPen(QPen(QColor("#1E293B"), 1.1));
            painter.setBrush(item.color.isValid() ? item.color : defaultThematicClassColor(item.classId));
            painter.drawRoundedRect(swatch, 3.5, 3.5);

            painter.setFont(itemFont);
            painter.setPen(QColor("#0F172A"));
            const QString label = painter.fontMetrics().elidedText(
                item.className, Qt::ElideRight, int(innerW - 36.0));
            painter.drawText(QRectF(leftX + 36.0, cursorY, innerW - 36.0, 20.0),
                             Qt::AlignLeft | Qt::AlignVCenter, label);
            cursorY += 21.0;

            QStringList metrics;
            if (item.areaM2 >= 0.0) metrics << formatAreaMetric(item.areaM2);
            if (item.percentage >= 0.0) metrics << QStringLiteral("%1%").arg(item.percentage, 0, 'f', 1);
            if (item.featureCount >= 0) metrics << QStringLiteral("%1 图斑").arg(item.featureCount);
            if (!metrics.isEmpty()) {
                painter.setFont(subItemFont);
                painter.setPen(QColor("#475569"));
                painter.drawText(QRectF(leftX + 36.0, cursorY - 2.0, innerW - 36.0, 17.0),
                                 Qt::AlignLeft | Qt::AlignVCenter, metrics.join(QStringLiteral("  ·  ")));
                cursorY += 19.0;
            } else {
                cursorY += 6.0;
            }
        }
    } else {
        // 连续影像 RGB / 灰度 / 伪彩色图例
        painter.setFont(itemFont);
        if (options.displayMode == DisplayMode::Rgb && document.bandCount() >= 3) {
            const std::array<std::pair<QString, QColor>, 3> channels{{
                {QStringLiteral("红通道 (Red) — 波段 B%1").arg(options.displayBands[0]), QColor("#DC2626")},
                {QStringLiteral("绿通道 (Green) — 波段 B%1").arg(options.displayBands[1]), QColor("#16A34A")},
                {QStringLiteral("蓝通道 (Blue) — 波段 B%1").arg(options.displayBands[2]), QColor("#2563EB")}
            }};
            for (const auto& [text, col] : channels) {
                painter.setPen(QPen(QColor("#1E293B"), 1.0));
                painter.setBrush(col);
                painter.drawRoundedRect(QRectF(leftX, cursorY + 3.0, 22.0, 15.0), 3.0, 3.0);
                painter.setPen(QColor("#1E293B"));
                painter.drawText(QRectF(leftX + 32.0, cursorY, innerW - 32.0, 22.0),
                                 Qt::AlignLeft | Qt::AlignVCenter, text);
                cursorY += 28.0;
            }
        } else {
            const QString modeText = (options.displayMode == DisplayMode::PseudoColor)
                ? QStringLiteral("伪彩色密度分割 — 波段 B%1").arg(options.displayBands[0])
                : QStringLiteral("单波段灰度线性拉伸 — 波段 B%1").arg(options.displayBands[0]);
            painter.setPen(QColor("#1E293B"));
            painter.drawText(QRectF(leftX, cursorY, innerW, 22.0),
                             Qt::AlignLeft | Qt::AlignVCenter, modeText);
            cursorY += 28.0;

            const QRectF bar(leftX, cursorY, innerW, 16.0);
            QLinearGradient grad(bar.left(), 0.0, bar.right(), 0.0);
            if (options.displayMode == DisplayMode::PseudoColor) {
                grad.setColorAt(0.0, QColor(0, 0, 255));
                grad.setColorAt(0.25, QColor(0, 255, 255));
                grad.setColorAt(0.5, QColor(0, 255, 0));
                grad.setColorAt(0.75, QColor(255, 255, 0));
                grad.setColorAt(1.0, QColor(255, 0, 0));
            } else {
                grad.setColorAt(0.0, QColor("#0F172A"));
                grad.setColorAt(1.0, QColor("#F8FAFC"));
            }
            painter.setPen(QPen(QColor("#334155"), 1.0));
            painter.setBrush(grad);
            painter.drawRoundedRect(bar, 3.0, 3.0);
            cursorY += 22.0;

            painter.setFont(subItemFont);
            painter.setPen(QColor("#475569"));
            painter.drawText(QRectF(leftX, cursorY, innerW * 0.5, 16.0), Qt::AlignLeft, QStringLiteral("低值 (2%)"));
            painter.drawText(QRectF(leftX + innerW * 0.5, cursorY, innerW * 0.5, 16.0), Qt::AlignRight, QStringLiteral("高值 (98%)"));
            cursorY += 24.0;
        }
    }

    // 区块 2：空间参考与制图参数元数据
    cursorY = std::max(cursorY + 18.0, cardRect.bottom() - 320.0);
    painter.setFont(sectionFont);
    painter.setPen(QColor("#0F172A"));
    painter.drawText(QRectF(leftX, cursorY, innerW, 24.0), Qt::AlignLeft | Qt::AlignVCenter,
                     QStringLiteral("空间参考与元数据 (Metadata)"));
    cursorY += 28.0;

    painter.setPen(QPen(QColor("#E2E8F0"), 1.2));
    painter.drawLine(QPointF(leftX, cursorY), QPointF(leftX + innerW, cursorY));
    cursorY += 12.0;

    QString gsdText = QStringLiteral("未定义地理变换");
    if (geo.gsdMetersX > 0.0 && geo.gsdMetersY > 0.0) {
        gsdText = QStringLiteral("%1 m × %2 m / px")
                      .arg(geo.gsdMetersX, 0, 'f', 2)
                      .arg(geo.gsdMetersY, 0, 'f', 2);
    }

    const QString extentText = geo.hasGeoTransform
        ? QStringLiteral("[%1, %2] × [%3, %4]")
              .arg(geo.minX, 0, 'f', geo.isGeographic ? 4 : 1)
              .arg(geo.maxX, 0, 'f', geo.isGeographic ? 4 : 1)
              .arg(geo.minY, 0, 'f', geo.isGeographic ? 4 : 1)
              .arg(geo.maxY, 0, 'f', geo.isGeographic ? 4 : 1)
        : QStringLiteral("0..%1 × 0..%2 px").arg(document.width()).arg(document.height());

    const std::vector<std::pair<QString, QString>> metaRows{
        {QStringLiteral("数据源文件"), QFileInfo(document.path()).fileName()},
        {QStringLiteral("坐标参考系"), geo.crsLabel},
        {QStringLiteral("栅格维度"), QStringLiteral("%1 × %2 × %3 波段")
                                        .arg(document.width()).arg(document.height()).arg(document.bandCount())},
        {QStringLiteral("地面分辨率"), gsdText},
        {QStringLiteral("空间范围"), extentText},
        {QStringLiteral("出图日期"), QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm"))},
        {QStringLiteral("制图标准"), QStringLiteral("OpenRS Studio v2.0 · %1 DPI").arg(options.dpi)}
    };

    for (const auto& [key, val] : metaRows) {
        if (cursorY + 34.0 > cardRect.bottom() - 10.0) break;
        painter.setFont(subItemFont);
        painter.setPen(QColor("#64748B"));
        painter.drawText(QRectF(leftX, cursorY, innerW, 15.0), Qt::AlignLeft | Qt::AlignVCenter, key);
        cursorY += 15.0;

        painter.setFont(itemFont);
        painter.setPen(QColor("#1E293B"));
        const QString elidedVal = painter.fontMetrics().elidedText(val, Qt::ElideMiddle, int(innerW));
        painter.drawText(QRectF(leftX, cursorY, innerW, 19.0), Qt::AlignLeft | Qt::AlignVCenter, elidedVal);
        cursorY += 22.0;
    }

    painter.restore();
}

} // namespace

bool composePublicationMap(const RasterDocument& document,
                           const CartographicMapOptions& options,
                           QImage* outImage,
                           QString* error) {
    if (!outImage) return false;
    if (!document.isOpen() || document.width() <= 0 || document.height() <= 0) {
        if (error) *error = QStringLiteral("当前未打开有效栅格影像，无法生成专题地图。");
        return false;
    }

    const int pageW = std::clamp(options.pageWidth, 900, 4800);
    const int pageH = std::clamp(options.pageHeight, 650, 3600);
    QImage page(pageW, pageH, QImage::Format_ARGB32_Premultiplied);
    page.fill(QColor("#FFFFFF"));

    QPainter painter(&page);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);

    // 外层整饰双框线
    const QRectF outerBorder(18.0, 18.0, pageW - 36.0, pageH - 36.0);
    painter.setPen(QPen(QColor("#0F172A"), 2.0));
    painter.setBrush(Qt::NoBrush);
    painter.drawRect(outerBorder);
    painter.setPen(QPen(QColor("#94A3B8"), 0.9));
    painter.drawRect(outerBorder.adjusted(5.0, 5.0, -5.0, -5.0));

    const GeoMetadata geo = extractGeoMetadata(document.path(), document.width(), document.height());

    // 顶部主副标题区
    const QString mapTitle = !options.title.trimmed().isEmpty()
        ? options.title.trimmed()
        : QStringLiteral("%1 — 遥感定量解译与专题制图").arg(QFileInfo(document.path()).completeBaseName());

    QString mapSubtitle = options.subtitle.trimmed();
    if (mapSubtitle.isEmpty()) {
        QStringList subParts;
        subParts << QStringLiteral("空间参考：%1").arg(geo.crsLabel);
        if (geo.gsdMetersX > 0.0) {
            subParts << QStringLiteral("地面采样间隔 GSD：%1 m").arg(geo.gsdMetersX, 0, 'f', 2);
        }
        subParts << QStringLiteral("像元网格：%1 × %2").arg(document.width()).arg(document.height());
        mapSubtitle = subParts.join(QStringLiteral("    |    "));
    }

    QFont titleFont(QStringLiteral("Microsoft YaHei UI"), 20, QFont::Bold);
    painter.setFont(titleFont);
    painter.setPen(QColor("#0F172A"));
    painter.drawText(QRectF(48.0, 36.0, pageW - 96.0, 42.0), Qt::AlignCenter, mapTitle);

    QFont subFont(QStringLiteral("Microsoft YaHei UI"), 10, QFont::Normal);
    painter.setFont(subFont);
    painter.setPen(QColor("#475569"));
    painter.drawText(QRectF(48.0, 78.0, pageW - 96.0, 24.0), Qt::AlignCenter, mapSubtitle);

    // 计算主图框与右侧图例卡片布局
    const double legendWidth = options.showLegendCard ? std::min(430.0, pageW * 0.255) : 0.0;
    const double mapAreaLeft = 96.0;
    const double mapAreaTop = 148.0;
    const double mapAreaRight = options.showLegendCard ? (pageW - legendWidth - 88.0) : (pageW - 96.0);
    const double mapAreaBottom = pageH - 88.0;
    const QRectF availableMap(mapAreaLeft, mapAreaTop,
                              std::max(300.0, mapAreaRight - mapAreaLeft),
                              std::max(300.0, mapAreaBottom - mapAreaTop));

    const double aspect = double(document.width()) / double(document.height());
    double mapW = availableMap.width();
    double mapH = mapW / aspect;
    if (mapH > availableMap.height()) {
        mapH = availableMap.height();
        mapW = mapH * aspect;
    }
    const QRectF mapRect(availableMap.center().x() - mapW * 0.5,
                         availableMap.center().y() - mapH * 0.5,
                         mapW, mapH);

    // 渲染高清底图（若单波段带内嵌颜色表则按离散调色板渲染，否则走 RasterDocument::render）
    const QSize renderSize(std::clamp(int(std::lround(mapW)), 1, std::max(document.width(), 1600)),
                           std::clamp(int(std::lround(mapH)), 1, std::max(document.height(), 1600)));
    QImage rasterImg;
    bool rendered = false;
    if (document.bandCount() == 1 && options.displayMode != DisplayMode::Gray) {
        rendered = renderPalettedThematicWindow(
            document.path(), QRect(0, 0, document.width(), document.height()),
            renderSize, &rasterImg);
    }
    if (!rendered) {
        DisplayMode mode = options.displayMode;
        std::array<int, 3> bands = options.displayBands;
        if (mode == DisplayMode::Rgb && document.bandCount() < 3) {
            mode = DisplayMode::PseudoColor;
            bands = {1, 1, 1};
        }
        for (int& b : bands) {
            b = std::clamp(b, 1, std::max(1, document.bandCount()));
        }
        QString renderErr;
        if (!document.render(QRect(0, 0, document.width(), document.height()),
                             renderSize, bands, mode, &rasterImg, &renderErr)) {
            if (error) *error = renderErr;
            return false;
        }
    }

    painter.fillRect(mapRect, QColor("#F1F5F9"));
    painter.setRenderHint(QPainter::SmoothPixmapTransform, document.bandCount() >= 3);
    painter.drawImage(mapRect, rasterImg);
    painter.setRenderHint(QPainter::SmoothPixmapTransform, false);

    // 叠加矢量多边形边界
    if (options.showVectorOverlay && !options.vectorPolygons.empty()) {
        drawVectorPolygonsOnMap(painter, mapRect, document.width(), document.height(),
                                options.vectorPolygons, options.fillVectorPolygons);
    }

    // 绘制双线斑马坐标格网图廓、指北针与动态公制比例尺
    if (options.showGraticule) {
        drawZebraNeatlineAndGraticule(painter, mapRect, geo, options.showInnerGrid);
    } else {
        painter.setPen(QPen(QColor("#0F172A"), 1.6));
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(mapRect);
    }
    if (options.showNorthArrow) {
        drawNorthArrow(painter, mapRect);
    }
    if (options.showScaleBar) {
        drawDynamicScaleBar(painter, mapRect, document.width(), geo);
    }

    // 右侧图例与空间元数据卡片
    if (options.showLegendCard) {
        std::vector<ThematicClassEntry> legend = options.legendEntries;
        if (legend.empty() && document.bandCount() == 1) {
            inspectThematicRasterLegend(document.path(), &legend);
        }
        const QRectF cardRect(pageW - legendWidth - 46.0, 140.0, legendWidth, pageH - 220.0);
        drawLegendAndMetadataCard(painter, cardRect, document, options, geo, legend);
    }

    // 底部制图注记栏
    painter.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 8));
    painter.setPen(QColor("#64748B"));
    painter.drawText(QRectF(48.0, pageH - 46.0, pageW - 96.0, 20.0),
                     Qt::AlignRight | Qt::AlignVCenter,
                     QStringLiteral("Produced by OpenRS Studio v2.0 Quantitative Remote Sensing Workstation"));

    painter.end();
    // 绘制结束后再写入 300-DPI 物理分辨率元数据，避免 QPainter 按 300/96 倍放大点阵字号。
    const int dotsPerMeter = int(std::lround(std::max(72, options.dpi) / 0.0254));
    page.setDotsPerMeterX(dotsPerMeter);
    page.setDotsPerMeterY(dotsPerMeter);
    *outImage = std::move(page);
    return true;
}

bool exportPublicationMap(const RasterDocument& document,
                          const QString& outputPath,
                          const CartographicMapOptions& options,
                          QString* error) {
    const QString cleanPath = outputPath.trimmed();
    if (cleanPath.isEmpty()) {
        if (error) *error = QStringLiteral("请指定专题制图输出路径。");
        return false;
    }

    QImage mapImage;
    if (!composePublicationMap(document, options, &mapImage, error)) {
        return false;
    }

    QFileInfo outInfo(cleanPath);
    outInfo.absoluteDir().mkpath(QStringLiteral("."));

    if (cleanPath.endsWith(QStringLiteral(".pdf"), Qt::CaseInsensitive)) {
        QPdfWriter pdf(cleanPath);
        pdf.setResolution(std::max(150, options.dpi));
        pdf.setPageOrientation(QPageLayout::Landscape);
        QPainter pdfPainter(&pdf);
        if (!pdfPainter.isActive()) {
            if (error) *error = QStringLiteral("无法创建 PDF 输出文件：%1").arg(cleanPath);
            return false;
        }
        const QRect pageRect = pdfPainter.viewport();
        QSize scaled = mapImage.size();
        scaled.scale(pageRect.size(), Qt::KeepAspectRatio);
        const QRect target((pageRect.width() - scaled.width()) / 2,
                           (pageRect.height() - scaled.height()) / 2,
                           scaled.width(), scaled.height());
        pdfPainter.drawImage(target, mapImage);
        pdfPainter.end();
        return true;
    }

    if (!mapImage.save(cleanPath)) {
        if (error) *error = QStringLiteral("无法写入专题地图图像文件：%1").arg(cleanPath);
        return false;
    }
    return true;
}

QString showCartographicComposerDialog(const RasterDocument& document,
                                       const CartographicMapOptions& initialOptions,
                                       QWidget* parent) {
    QDialog dialog(parent);
    dialog.setObjectName(QStringLiteral("cartographicComposerDialog"));
    dialog.setWindowTitle(QStringLiteral("出版级专题遥感制图（300 DPI）"));
    dialog.resize(1080, 740);

    auto* rootLayout = new QHBoxLayout(&dialog);
    rootLayout->setContentsMargins(18, 16, 18, 16);
    rootLayout->setSpacing(16);

    // 左侧制图参数面板
    auto* leftPanel = new QWidget;
    leftPanel->setMinimumWidth(340);
    leftPanel->setMaximumWidth(380);
    auto* leftLayout = new QVBoxLayout(leftPanel);
    leftLayout->setContentsMargins(0, 0, 0, 0);
    leftLayout->setSpacing(10);

    auto* hint = new QLabel(QStringLiteral(
        "自动提取 GDAL 空间参考与地面分辨率，生成带双线斑马坐标格网、矢量指北针、"
        "动态公制比例尺与专题图例的 300-DPI 出版级遥感专题图。"));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    leftLayout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(12);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);

    const QString defaultTitle = !initialOptions.title.isEmpty()
        ? initialOptions.title
        : QStringLiteral("%1 — 遥感专题制图").arg(QFileInfo(document.path()).completeBaseName());
    auto* titleEdit = new QLineEdit(defaultTitle);
    form->addRow(QStringLiteral("地图主标题"), titleEdit);

    auto* subtitleEdit = new QLineEdit(initialOptions.subtitle);
    subtitleEdit->setPlaceholderText(QStringLiteral("留空则自动生成空间参考与分辨率摘要"));
    form->addRow(QStringLiteral("地图副标题"), subtitleEdit);

    auto* resolutionCombo = new QComboBox;
    resolutionCombo->addItem(QStringLiteral("标准出版级 (1800 × 1250 · 300 DPI)"), QSize(1800, 1250));
    resolutionCombo->addItem(QStringLiteral("高清学术海报 (2400 × 1660 · 300 DPI)"), QSize(2400, 1660));
    form->addRow(QStringLiteral("版面尺寸"), resolutionCombo);

    auto* graticuleCheck = new QCheckBox(QStringLiteral("双线斑马图廓与四边地理/投影坐标刻度"));
    graticuleCheck->setChecked(initialOptions.showGraticule);
    form->addRow(QStringLiteral("坐标格网"), graticuleCheck);

    auto* innerGridCheck = new QCheckBox(QStringLiteral("图内半透明经纬/公里辅助虚线网"));
    innerGridCheck->setChecked(initialOptions.showInnerGrid);
    form->addRow(QString(), innerGridCheck);

    auto* northCheck = new QCheckBox(QStringLiteral("经典双色矢量指北针 (N)"));
    northCheck->setChecked(initialOptions.showNorthArrow);
    form->addRow(QStringLiteral("制图要素"), northCheck);

    auto* scaleCheck = new QCheckBox(QStringLiteral("动态公制分段比例尺"));
    scaleCheck->setChecked(initialOptions.showScaleBar);
    form->addRow(QString(), scaleCheck);

    auto* legendCheck = new QCheckBox(QStringLiteral("右侧专题分类图例与元数据卡片"));
    legendCheck->setChecked(initialOptions.showLegendCard);
    form->addRow(QString(), legendCheck);

    auto* vectorCheck = new QCheckBox(QStringLiteral("叠加当前已加载的矢量多边形边界"));
    vectorCheck->setChecked(initialOptions.showVectorOverlay && !initialOptions.vectorPolygons.empty());
    vectorCheck->setEnabled(!initialOptions.vectorPolygons.empty());
    form->addRow(QStringLiteral("矢量叠加"), vectorCheck);

    QDir resultsDir(QDir::current().filePath(QStringLiteral("results")));
    resultsDir.mkpath(QStringLiteral("."));
    const QString defaultOut = resultsDir.filePath(
        QFileInfo(document.path()).completeBaseName() + QStringLiteral("_专题制图_") +
        QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")) + QStringLiteral(".png"));
    auto* outEdit = new QLineEdit(defaultOut);
    auto* outRow = new QWidget;
    auto* outRowLayout = new QHBoxLayout(outRow);
    outRowLayout->setContentsMargins(0, 0, 0, 0);
    outRowLayout->addWidget(outEdit, 1);
    auto* browseBtn = new QPushButton(QStringLiteral("浏览…"));
    outRowLayout->addWidget(browseBtn);
    QObject::connect(browseBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getSaveFileName(
            &dialog, QStringLiteral("导出出版级专题图"), outEdit->text(),
            QStringLiteral("PNG 图像 (*.png);;PDF 矢量文档 (*.pdf);;JPEG 图像 (*.jpg)"));
        if (!p.isEmpty()) outEdit->setText(p);
    });
    form->addRow(QStringLiteral("导出路径"), outRow);

    leftLayout->addLayout(form);
    leftLayout->addStretch(1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* exportBtn = buttons->button(QDialogButtonBox::Ok);
    exportBtn->setText(QStringLiteral("导出专题图"));
    exportBtn->setProperty("primary", true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("关闭"));
    leftLayout->addWidget(buttons);

    // 右侧实时制图版面预览区
    auto* previewLabel = new QLabel;
    previewLabel->setAlignment(Qt::AlignCenter);
    previewLabel->setMinimumSize(640, 460);
    previewLabel->setStyleSheet(QStringLiteral(
        "QLabel { background-color: #0D0F13; border: 1px solid #323846; border-radius: 8px; padding: 8px; }"));

    rootLayout->addWidget(leftPanel, 0);
    rootLayout->addWidget(previewLabel, 1);

    auto buildCurrentOptions = [&](bool previewScale) {
        CartographicMapOptions opts = initialOptions;
        opts.title = titleEdit->text();
        opts.subtitle = subtitleEdit->text();
        const QSize pageSz = resolutionCombo->currentData().toSize();
        opts.pageWidth = previewScale ? 1350 : pageSz.width();
        opts.pageHeight = previewScale ? 938 : pageSz.height();
        opts.showGraticule = graticuleCheck->isChecked();
        opts.showInnerGrid = innerGridCheck->isChecked();
        opts.showNorthArrow = northCheck->isChecked();
        opts.showScaleBar = scaleCheck->isChecked();
        opts.showLegendCard = legendCheck->isChecked();
        opts.showVectorOverlay = vectorCheck->isChecked();
        return opts;
    };

    auto refreshPreview = [&] {
        QImage preview;
        QString err;
        if (composePublicationMap(document, buildCurrentOptions(true), &preview, &err)) {
            previewLabel->setPixmap(QPixmap::fromImage(preview).scaled(
                previewLabel->size() - QSize(20, 20), Qt::KeepAspectRatio, Qt::SmoothTransformation));
        } else {
            previewLabel->setText(err);
        }
    };

    QObject::connect(titleEdit, &QLineEdit::editingFinished, &dialog, refreshPreview);
    QObject::connect(subtitleEdit, &QLineEdit::editingFinished, &dialog, refreshPreview);
    QObject::connect(resolutionCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [&](int) { refreshPreview(); });
    for (QCheckBox* cb : {graticuleCheck, innerGridCheck, northCheck, scaleCheck, legendCheck, vectorCheck}) {
        QObject::connect(cb, &QCheckBox::toggled, &dialog, [&](bool) { refreshPreview(); });
    }

    QString exportedFile;
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&] {
        QString err;
        const QString target = outEdit->text().trimmed();
        QApplication::setOverrideCursor(Qt::WaitCursor);
        const bool ok = exportPublicationMap(document, target, buildCurrentOptions(false), &err);
        QApplication::restoreOverrideCursor();
        if (!ok) {
            QMessageBox::warning(&dialog, QStringLiteral("专题制图导出失败"), err);
            return;
        }
        exportedFile = target;
        dialog.accept();
    });
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);

    QTimer::singleShot(0, &dialog, refreshPreview);
    if (dialog.exec() != QDialog::Accepted) {
        return {};
    }
    return exportedFile;
}
