#include "ThematicOverlayTypes.h"
#include "RasterVectorize.h"

#include <QFileInfo>
#include <QMap>
#include <QRegularExpression>
#include <QStringList>

#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

namespace {

using DatasetPtr = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

DatasetPtr openReadOnly(const QString& path) {
    GDALAllRegister();
    return DatasetPtr(static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(), GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr, nullptr, nullptr)), GDALClose);
}

QRgb rainbowPseudoColor(int byte) {
    const int level = std::clamp(byte, 0, 255);
    int r = 0, g = 0, b = 0;
    if (level < 64) {
        b = 255;
        g = level * 4;
    } else if (level < 128) {
        b = 255 - (level - 64) * 4;
        g = 255;
    } else if (level < 192) {
        r = (level - 128) * 4;
        g = 255;
    } else {
        r = 255;
        g = 255 - (level - 192) * 4;
    }
    return qRgba(r, g, b, 255);
}

double computePixelAreaM2(GDALDataset* ds) {
    if (!ds) return -1.0;
    double gt[6]{};
    if (ds->GetGeoTransform(gt) != CE_None) {
        return -1.0;
    }
    const double dx = std::hypot(gt[1], gt[4]);
    const double dy = std::hypot(gt[2], gt[5]);
    if (dx <= 0.0 || dy <= 0.0) {
        return -1.0;
    }
    const OGRSpatialReference* srs = ds->GetSpatialRef();
    if (srs && srs->IsGeographic()) {
        const double centerLatDeg = gt[3] + 0.5 * ds->GetRasterXSize() * gt[4]
                                          + 0.5 * ds->GetRasterYSize() * gt[5];
        const double latRad = std::clamp(centerLatDeg, -89.5, 89.5) * (3.14159265358979323846 / 180.0);
        const double metersPerDegLat = 111132.92 - 559.82 * std::cos(2.0 * latRad);
        const double metersPerDegLon = 111412.84 * std::cos(latRad);
        return std::abs(dx * metersPerDegLon * dy * metersPerDegLat);
    }
    double linearUnit = 1.0;
    if (srs) {
        const double u = srs->GetLinearUnits();
        if (std::isfinite(u) && u > 0.0) linearUnit = u;
    }
    return std::abs(gt[1] * gt[5] - gt[2] * gt[4]) * linearUnit * linearUnit;
}

QMap<int, QString> parseClassNamesMetadata(GDALDataset* ds, GDALRasterBand* band) {
    QMap<int, QString> names;
    auto parseRawList = [&](const char* raw) {
        if (!raw || !*raw) return;
        const QString text = QString::fromUtf8(raw).trimmed();
        if (text.isEmpty()) return;
        const QStringList parts = text.split(QRegularExpression(QStringLiteral("[,;|\\n]+")),
                                             Qt::SkipEmptyParts);
        bool hasExplicitKeys = false;
        for (const QString& part : parts) {
            const QString token = part.trimmed();
            const int colon = token.indexOf(QRegularExpression(QStringLiteral("[:=]")));
            if (colon > 0) {
                bool ok = false;
                const int key = token.left(colon).trimmed().toInt(&ok);
                if (ok) {
                    names[key] = token.mid(colon + 1).trimmed();
                    hasExplicitKeys = true;
                }
            }
        }
        if (!hasExplicitKeys) {
            // 若首项是背景/NoData/Background，则从 0 起编号；否则从 1 起对应类别 1..K。
            const QString firstLower = parts.first().trimmed().toLower();
            const bool startsAtZero = firstLower == QStringLiteral("0") ||
                                      firstLower.contains(QStringLiteral("nodata")) ||
                                      firstLower.contains(QStringLiteral("background")) ||
                                      firstLower.contains(QStringLiteral("背景")) ||
                                      firstLower.contains(QStringLiteral("无效"));
            for (int i = 0; i < parts.size(); ++i) {
                const int cid = startsAtZero ? i : (i + 1);
                if (cid > 0) {
                    names[cid] = parts[i].trimmed();
                }
            }
        }
    };

    if (ds) {
        parseRawList(ds->GetMetadataItem("CLASS_NAMES"));
        for (int c = 1; c <= 32; ++c) {
            const QByteArray key = QStringLiteral("CLASS_%1_NAME").arg(c).toUtf8();
            if (const char* v = ds->GetMetadataItem(key.constData())) {
                names[c] = QString::fromUtf8(v).trimmed();
            }
        }
    }
    if (band) {
        if (names.isEmpty()) {
            parseRawList(band->GetMetadataItem("CLASS_NAMES"));
        }
        char** catNames = band->GetCategoryNames();
        if (catNames) {
            for (int idx = 0; catNames[idx] != nullptr; ++idx) {
                const QString cname = QString::fromUtf8(catNames[idx]).trimmed();
                if (idx > 0 && !cname.isEmpty() && !names.contains(idx)) {
                    names[idx] = cname;
                }
            }
        }
    }
    return names;
}

bool hasNonTrivialColorTable(GDALRasterBand* band) {
    if (!band) return false;
    GDALColorTable* ct = band->GetColorTable();
    if (!ct || ct->GetColorEntryCount() <= 1) return false;
    const int limit = std::min(ct->GetColorEntryCount(), 256);
    for (int i = 1; i < limit; ++i) {
        const GDALColorEntry* e = ct->GetColorEntry(i);
        if (e && (e->c1 > 0 || e->c2 > 0 || e->c3 > 0) && e->c4 > 0) {
            return true;
        }
    }
    return false;
}

} // namespace

QColor defaultThematicClassColor(int classId) {
    if (classId <= 0) return QColor(128, 128, 128);
    int r = 56, g = 189, b = 248;
    thematicClassDefaultColor(classId, &r, &g, &b);
    return QColor(r, g, b);
}

QString formatAreaMetric(double areaM2) {
    if (!std::isfinite(areaM2) || areaM2 < 0.0) {
        return QStringLiteral("—");
    }
    if (areaM2 >= 1.0e6) {
        return QStringLiteral("%1 km²").arg(areaM2 / 1.0e6, 0, 'f', 3);
    }
    if (areaM2 >= 1.0e4) {
        return QStringLiteral("%1 hm²").arg(areaM2 / 1.0e4, 0, 'f', 2);
    }
    return QStringLiteral("%1 m²").arg(areaM2, 0, 'f', 1);
}

bool inspectThematicRasterLegend(const QString& rasterPath,
                                 std::vector<ThematicClassEntry>* entries,
                                 bool* hasEmbeddedColorTable) {
    if (!entries) return false;
    entries->clear();
    if (hasEmbeddedColorTable) *hasEmbeddedColorTable = false;
    if (rasterPath.trimmed().isEmpty()) return false;

    DatasetPtr ds = openReadOnly(rasterPath);
    if (!ds || ds->GetRasterCount() != 1) {
        return false;
    }
    GDALRasterBand* band = ds->GetRasterBand(1);
    if (!band) return false;

    const GDALDataType dt = band->GetRasterDataType();
    const bool isIntegerBand = (dt == GDT_Byte || dt == GDT_UInt16 ||
                                dt == GDT_Int16 || dt == GDT_Int32);
    if (!isIntegerBand) {
        return false;
    }

    const bool hasCt = hasNonTrivialColorTable(band);
    if (hasEmbeddedColorTable) *hasEmbeddedColorTable = hasCt;

    const int w = ds->GetRasterXSize();
    const int h = ds->GetRasterYSize();
    if (w <= 0 || h <= 0) return false;

    const int sampleW = std::min(w, 1024);
    const int sampleH = std::min(h, 1024);
    std::vector<std::int32_t> buffer(static_cast<std::size_t>(sampleW) * sampleH, 0);
    if (band->RasterIO(GF_Read, 0, 0, w, h, buffer.data(), sampleW, sampleH,
                       GDT_Int32, 0, 0) != CE_None) {
        return false;
    }

    int hasNoData = 0;
    const double noDataVal = band->GetNoDataValue(&hasNoData);
    QMap<int, std::uint64_t> counts;
    std::uint64_t totalValid = 0;
    int minClass = 1000000;
    int maxClass = -1000000;

    for (std::int32_t val : buffer) {
        if (val <= 0) continue;
        if (hasNoData && std::abs(double(val) - noDataVal) < 1e-6) continue;
        if (val > 256) {
            // 超过 256 个离散值通常为连续辐射 DN 图而非专题分类图。
            return false;
        }
        counts[val] += 1;
        ++totalValid;
        minClass = std::min(minClass, int(val));
        maxClass = std::max(maxClass, int(val));
    }

    if (counts.isEmpty() || counts.size() > 32) {
        return false;
    }

    const QMap<int, QString> nameMap = parseClassNamesMetadata(ds.get(), band);
    const double pixelArea = computePixelAreaM2(ds.get());
    const double scaleRatio = (double(w) * double(h)) / (double(sampleW) * double(sampleH));
    GDALColorTable* ct = hasCt ? band->GetColorTable() : nullptr;

    for (auto it = counts.cbegin(); it != counts.cend(); ++it) {
        const int cid = it.key();
        const std::uint64_t cnt = it.value();

        ThematicClassEntry entry;
        entry.classId = cid;
        if (nameMap.contains(cid) && !nameMap.value(cid).isEmpty()) {
            entry.className = nameMap.value(cid);
        } else if (cid == 255 && counts.size() == 1) {
            entry.className = QStringLiteral("前景目标掩膜 (255)");
        } else {
            entry.className = QStringLiteral("类别 %1").arg(cid);
        }

        if (ct && cid < ct->GetColorEntryCount()) {
            const GDALColorEntry* ce = ct->GetColorEntry(cid);
            if (ce && ce->c4 > 0) {
                entry.color = QColor(ce->c1, ce->c2, ce->c3, ce->c4);
            } else {
                entry.color = defaultThematicClassColor(cid);
            }
        } else {
            // 无内嵌颜色表时，与 RasterDocument 伪彩色线性映射完全一致，确保图例色块与画面像素 1:1 匹配。
            int byteLevel = 128;
            if (maxClass > minClass) {
                byteLevel = std::clamp(
                    int(std::lround((double(cid - minClass) / double(maxClass - minClass)) * 255.0)),
                    0, 255);
            }
            entry.color = QColor::fromRgba(rainbowPseudoColor(byteLevel));
        }

        if (totalValid > 0) {
            entry.percentage = 100.0 * double(cnt) / double(totalValid);
        }
        if (pixelArea > 0.0) {
            entry.areaM2 = double(cnt) * scaleRatio * pixelArea;
        }
        entries->push_back(std::move(entry));
    }
    return !entries->empty();
}

bool renderPalettedThematicWindow(const QString& rasterPath,
                                  const QRect& sourceWindow,
                                  const QSize& outputSize,
                                  QImage* image) {
    if (!image || rasterPath.isEmpty() || sourceWindow.isEmpty() || outputSize.isEmpty()) {
        return false;
    }
    DatasetPtr ds = openReadOnly(rasterPath);
    if (!ds || ds->GetRasterCount() != 1) {
        return false;
    }
    GDALRasterBand* band = ds->GetRasterBand(1);
    if (!band || !hasNonTrivialColorTable(band)) {
        return false;
    }

    GDALColorTable* ct = band->GetColorTable();
    const int outW = outputSize.width();
    const int outH = outputSize.height();
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(outW) * outH, 0);

    GDALRasterIOExtraArg extra{};
    INIT_RASTERIO_EXTRA_ARG(extra);
    extra.eResampleAlg = GRIORA_NearestNeighbour;

    if (band->RasterIO(GF_Read,
                       sourceWindow.x(), sourceWindow.y(),
                       sourceWindow.width(), sourceWindow.height(),
                       buf.data(), outW, outH, GDT_Byte,
                       0, 0, &extra) != CE_None) {
        return false;
    }

    int hasNoData = 0;
    const double noDataVal = band->GetNoDataValue(&hasNoData);
    const int ctCount = ct->GetColorEntryCount();
    std::array<QRgb, 256> lut{};
    lut.fill(qRgba(0, 0, 0, 0));
    for (int i = 0; i < 256; ++i) {
        if (i == 0 || (hasNoData && std::abs(double(i) - noDataVal) < 1e-6)) {
            lut[static_cast<std::size_t>(i)] = qRgba(0, 0, 0, 0);
            continue;
        }
        if (i < ctCount) {
            const GDALColorEntry* ce = ct->GetColorEntry(i);
            if (ce && ce->c4 > 0) {
                lut[static_cast<std::size_t>(i)] = qRgba(ce->c1, ce->c2, ce->c3, ce->c4);
                continue;
            }
        }
        const QColor fallback = defaultThematicClassColor(i);
        lut[static_cast<std::size_t>(i)] = fallback.rgba();
    }

    QImage rendered(outputSize, QImage::Format_ARGB32);
    rendered.fill(Qt::transparent);
    for (int y = 0; y < outH; ++y) {
        auto* row = reinterpret_cast<QRgb*>(rendered.scanLine(y));
        const std::size_t rowOffset = static_cast<std::size_t>(y) * outW;
        for (int x = 0; x < outW; ++x) {
            row[x] = lut[buf[rowOffset + static_cast<std::size_t>(x)]];
        }
    }
    *image = std::move(rendered);
    return true;
}
