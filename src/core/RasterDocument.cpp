/*
 * =========================================================================
 * OpenRS Studio — Core Raster Data Layer (RasterDocument.cpp)
 * =========================================================================
 * Implementation Overview:
 *   1. Lifecycle & Atomic Open: Opens candidate datasets with
 *      GDAL_OF_RASTER | GDAL_OF_READONLY and swaps state only after
 *      validating positive raster dimensions and band count.
 *   2. Lazy Display Stretch Estimation: Subsamples bands to at most 512×512
 *      pixels, filters masks / NoData / non-finite values, computes 2%–98%
 *      quantile bounds, and honors explicit DISPLAY_RANGE_MIN / MAX tags.
 *   3. Metadata Formatting: Builds plain-text summaries and four-level
 *      metadata trees (Overview, Spatial Reference, Bands, Raw Domains).
 *   4. Windowed Rendering: Reads and resamples only the requested viewport
 *      sourceWindow into QImage::Format_ARGB32 without mutating source DNs.
 *   5. Pixel Inspection, Georeferencing & Export: Queries 1×1 raw double DNs,
 *      evaluates 6-parameter affine transforms at pixel centers (+0.5), and
 *      exports strict GeoTIFF copies with canonical overwrite protection.
 * =========================================================================
 */

#include "RasterDocument.h"

#include <QDir>
#include <QFileInfo>
#include <QStringList>
#include <QtGlobal>

#include <cpl_error.h>
#include <cpl_string.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <utility>

namespace {

// =========================================================================
// 1. Constants & Display Mapping Parameters
// =========================================================================

// Maximum single-axis sampling extent (512×512) for fast display quantile estimation.
constexpr int kSampleGridMaxExtent = 512;
// Default quantile bounds (2%–98%) used to suppress extreme dark/bright outliers in previews.
constexpr double kStretchLowQuantile = 0.02;
constexpr double kStretchHighQuantile = 0.98;
// Mid-gray fallback byte when stretch bounds collapse on constant-valued bands.
constexpr int kConstantBandDisplayByte = 127;
constexpr int kMaxDisplayByte = 255;
constexpr int kOpaqueAlpha = 255;
// 5-anchor rainbow pseudo-color LUT parameters (4 linear segments of width 64, slope 4).
constexpr int kPseudoColorSegmentSize = 64;
constexpr int kPseudoColorSlope = 4;

// =========================================================================
// 2. Internal Helper Utilities
// =========================================================================

bool fail(QString* error, const QString& message) {
    if (error) {
        *error = message;
    }
    return false;
}

QString lastGdalError(const QString& fallback) {
    const char* message = CPLGetLastErrorMsg();
    return (message && *message) ? QString::fromUtf8(message) : fallback;
}

bool isValidSample(double value, bool hasNoData, double noData) {
    return std::isfinite(value) && !(hasNoData && value == noData);
}

// Linearly maps a radiometric value into 8-bit display space [0, 255].
int displayByte(double value, double minimum, double maximum) {
    if (!(maximum > minimum)) {
        return kConstantBandDisplayByte;
    }
    const double scaled = (value - minimum) * 255.0 / (maximum - minimum);
    return static_cast<int>(std::lround(std::clamp(scaled, 0.0, 255.0)));
}

// Maps an 8-bit grayscale value onto a 5-anchor rainbow gradient:
// Blue (0,0,255) -> Cyan (0,255,255) -> Green (0,255,0) -> Yellow (255,255,0) -> Red (255,0,0).
QRgb pseudoColor(int byte) {
    const int level = std::clamp(byte, 0, kMaxDisplayByte);
    int red = 0;
    int green = 0;
    int blue = 0;
    if (level < kPseudoColorSegmentSize) {
        blue = kMaxDisplayByte;
        green = level * kPseudoColorSlope;
    } else if (level < kPseudoColorSegmentSize * 2) {
        blue = kMaxDisplayByte - (level - kPseudoColorSegmentSize) * kPseudoColorSlope;
        green = kMaxDisplayByte;
    } else if (level < kPseudoColorSegmentSize * 3) {
        red = (level - kPseudoColorSegmentSize * 2) * kPseudoColorSlope;
        green = kMaxDisplayByte;
    } else {
        red = kMaxDisplayByte;
        green = kMaxDisplayByte - (level - kPseudoColorSegmentSize * 3) * kPseudoColorSlope;
    }
    return qRgba(red, green, blue, kOpaqueAlpha);
}

QString maskDescription(int flags) {
    if (flags & GMF_ALL_VALID) {
        return QStringLiteral("全部有效");
    }
    QStringList parts;
    if (flags & GMF_PER_DATASET) {
        parts << QStringLiteral("数据集共用");
    }
    if (flags & GMF_ALPHA) {
        parts << QStringLiteral("透明度");
    }
    if (flags & GMF_NODATA) {
        parts << QStringLiteral("无效值掩膜");
    }
    return parts.isEmpty() ? QStringLiteral("波段独立") : parts.join(QStringLiteral("，"));
}

QString colorDescription(GDALColorInterp color) {
    switch (color) {
    case GCI_Undefined:
        return QStringLiteral("未指定");
    case GCI_GrayIndex:
        return QStringLiteral("灰度");
    case GCI_PaletteIndex:
        return QStringLiteral("调色板");
    case GCI_RedBand:
        return QStringLiteral("红色");
    case GCI_GreenBand:
        return QStringLiteral("绿色");
    case GCI_BlueBand:
        return QStringLiteral("蓝色");
    case GCI_AlphaBand:
        return QStringLiteral("透明度");
    case GCI_HueBand:
        return QStringLiteral("色相");
    case GCI_SaturationBand:
        return QStringLiteral("饱和度");
    case GCI_LightnessBand:
        return QStringLiteral("亮度");
    case GCI_CyanBand:
        return QStringLiteral("青色");
    case GCI_MagentaBand:
        return QStringLiteral("品红");
    case GCI_YellowBand:
        return QStringLiteral("黄色");
    case GCI_BlackBand:
        return QStringLiteral("黑色");
    default:
        return QString::fromUtf8(GDALGetColorInterpretationName(color));
    }
}

QString numeric(double value) {
    return QString::number(value, 'g', 17);
}

MetadataNode metadataValue(const QString& name, const QString& value) {
    return {name, value, {}};
}

void appendMetadataItems(MetadataNode* domain, CSLConstList items) {
    if (!domain || !items) {
        return;
    }
    for (int index = 0; items[index]; ++index) {
        const QString item = QString::fromUtf8(items[index]);
        const qsizetype separator = item.indexOf(QLatin1Char('='));
        if (separator > 0) {
            domain->children.push_back(metadataValue(item.left(separator),
                                                     item.mid(separator + 1)));
        } else {
            domain->children.push_back(metadataValue(
                QStringLiteral("条目 %1").arg(index + 1), item));
        }
    }
}

void appendRawMetadata(MetadataNode* node, GDALMajorObject* source) {
    if (!node || !source) {
        return;
    }
    MetadataNode defaultDomain{QStringLiteral("默认域"), {}, {}};
    appendMetadataItems(&defaultDomain, source->GetMetadata());
    if (!defaultDomain.children.empty()) {
        node->children.push_back(std::move(defaultDomain));
    }

    char** domains = source->GetMetadataDomainList();
    if (domains) {
        for (int index = 0; domains[index]; ++index) {
            if (!*domains[index]) {
                continue;
            }
            MetadataNode domain{QString::fromUtf8(domains[index]), {}, {}};
            appendMetadataItems(&domain, source->GetMetadata(domains[index]));
            if (!domain.children.empty()) {
                node->children.push_back(std::move(domain));
            }
        }
        CSLDestroy(domains);
    }
    node->value = node->children.empty()
                      ? QStringLiteral("无")
                      : QStringLiteral("%1 个元数据域")
                            .arg(static_cast<qulonglong>(node->children.size()));
}

QString projectionSummary(GDALDataset* dataset, const QString& wkt) {
    if (wkt.isEmpty()) {
        return QStringLiteral("无投影");
    }
    QString name;
    QString authority;
    if (const OGRSpatialReference* spatialRef = dataset->GetSpatialRef()) {
        if (const char* rawName = spatialRef->GetName()) {
            name = QString::fromUtf8(rawName);
        }
        const char* authorityName = spatialRef->GetAuthorityName(nullptr);
        const char* authorityCode = spatialRef->GetAuthorityCode(nullptr);
        if (authorityName && *authorityName && authorityCode && *authorityCode) {
            authority = QStringLiteral("%1:%2")
                            .arg(QString::fromUtf8(authorityName),
                                 QString::fromUtf8(authorityCode));
        }
    }
    if (name.isEmpty()) {
        const qsizetype firstQuote = wkt.indexOf(QLatin1Char('"'));
        const qsizetype secondQuote = (firstQuote < 0)
                                          ? -1
                                          : wkt.indexOf(QLatin1Char('"'), firstQuote + 1);
        if (secondQuote > firstQuote) {
            name = wkt.mid(firstQuote + 1, secondQuote - firstQuote - 1);
        }
    }
    if (name.isEmpty()) {
        name = QStringLiteral("已定义（见完整 WKT）");
    }
    if (!authority.isEmpty()) {
        name += QStringLiteral(" (%1)").arg(authority);
    }
    return name;
}

bool sampleIsVisible(const std::vector<double>& samples, const std::vector<std::uint8_t>& mask,
                     std::size_t position, bool hasNoData, double noData) {
    return isValidSample(samples[position], hasNoData, noData) &&
           (mask.empty() || mask[position] != 0);
}

int maskAlpha(const std::vector<std::uint8_t>& mask, int maskFlags, std::size_t position) {
    return (mask.empty() || !(maskFlags & GMF_ALPHA))
               ? kOpaqueAlpha
               : static_cast<int>(mask[position]);
}

QString pixelSizeText(int width, int height) {
    return QStringLiteral("%1 × %2 像元").arg(width).arg(height);
}

QString noDataValueText(GDALRasterBand* band) {
    int hasNoData = FALSE;
    const double noData = band->GetNoDataValue(&hasNoData);
    return hasNoData ? numeric(noData) : QStringLiteral("无");
}

} // namespace

// =========================================================================
// 3. Dataset Lifecycle & Dimension Queries
// =========================================================================

void RasterDocument::DatasetCloser::operator()(GDALDataset* dataset) const noexcept {
    if (dataset) {
        GDALClose(dataset);
    }
}

RasterDocument::~RasterDocument() = default;

bool RasterDocument::open(const QString& path, QString* error) {
    if (path.isEmpty()) {
        return fail(error, QStringLiteral("影像路径为空。"));
    }

    GDALAllRegister();
    CPLErrorReset();
    const QByteArray encodedPath = path.toUtf8();
    std::unique_ptr<GDALDataset, DatasetCloser> candidate(
        static_cast<GDALDataset*>(GDALOpenEx(encodedPath.constData(),
                                             GDAL_OF_RASTER | GDAL_OF_READONLY,
                                             nullptr, nullptr, nullptr)));
    if (!candidate) {
        return fail(error, lastGdalError(QStringLiteral("无法打开影像。")));
    }

    if (candidate->GetRasterXSize() <= 0 || candidate->GetRasterYSize() <= 0 ||
        candidate->GetRasterCount() <= 0) {
        return fail(error, QStringLiteral("文件不包含可读取的栅格波段。"));
    }

    const int count = candidate->GetRasterCount();
    dataset_ = std::move(candidate);
    path_ = path;
    statistics_.assign(static_cast<std::size_t>(count), BandStatistics{});
    if (error) {
        error->clear();
    }
    return true;
}

void RasterDocument::close() {
    dataset_.reset();
    path_.clear();
    statistics_.clear();
}

bool RasterDocument::isOpen() const {
    return static_cast<bool>(dataset_);
}

QString RasterDocument::path() const {
    return path_;
}

int RasterDocument::width() const {
    return dataset_ ? dataset_->GetRasterXSize() : 0;
}

int RasterDocument::height() const {
    return dataset_ ? dataset_->GetRasterYSize() : 0;
}

int RasterDocument::bandCount() const {
    return dataset_ ? dataset_->GetRasterCount() : 0;
}

QString RasterDocument::bandDescription(int oneBased) const {
    if (!dataset_ || oneBased < 1 || oneBased > bandCount()) {
        return {};
    }
    GDALRasterBand* band = dataset_->GetRasterBand(oneBased);
    if (!band) {
        return {};
    }
    const QString description = QString::fromUtf8(band->GetDescription()).trimmed();
    const QString type = QString::fromUtf8(GDALGetDataTypeName(band->GetRasterDataType()));
    const QString color = colorDescription(band->GetColorInterpretation());
    QString label = QStringLiteral("波段 %1").arg(oneBased);
    if (!description.isEmpty()) {
        label += QStringLiteral(" — ") + description;
    }
    label += QStringLiteral(" (%1, %2)").arg(type, color);
    return label;
}

// =========================================================================
// 4. Display Stretch Sampling & Metadata Extraction
// =========================================================================

bool RasterDocument::ensureBandStatistics(int oneBased, QString* error) const {
    if (!dataset_ || oneBased < 1 || oneBased > bandCount()) {
        return fail(error, QStringLiteral("无效的波段编号。"));
    }

    BandStatistics& stats = statistics_[static_cast<std::size_t>(oneBased - 1)];
    if (stats.ready) {
        if (error) {
            error->clear();
        }
        return true;
    }

    GDALRasterBand* band = dataset_->GetRasterBand(oneBased);
    if (!band) {
        return fail(error, QStringLiteral("无法读取指定波段。"));
    }
    try {
        BandStatistics computed;
        if (!computeBandStatistics(band, &computed, error)) {
            return false;
        }
        stats = computed;
    } catch (const std::bad_alloc&) {
        return fail(error, QStringLiteral("内存不足，无法计算波段显示范围。"));
    }
    if (error) {
        error->clear();
    }
    return true;
}

bool RasterDocument::computeBandStatistics(GDALRasterBand* band, BandStatistics* computed,
                                           QString* error) const {
    std::vector<double> samples;
    std::vector<std::uint8_t> mask;
    if (!readSampleGrid(band, &samples, &mask, error)) {
        return false;
    }

    int noDataPresent = FALSE;
    const double noData = band->GetNoDataValue(&noDataPresent);
    std::vector<double> valid;
    valid.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if ((!mask.empty() && mask[i] == 0) ||
            !isValidSample(samples[i], noDataPresent != FALSE, noData)) {
            continue;
        }
        valid.push_back(samples[i]);
    }

    computed->ready = true;
    computed->validSampleCount = valid.size();
    updateSampleRange(computed, valid);
    applyFixedDisplayRange(computed);
    return true;
}

bool RasterDocument::readSampleGrid(GDALRasterBand* band, std::vector<double>* samples,
                                    std::vector<std::uint8_t>* mask, QString* error) const {
    const int sampleWidth = std::min(width(), kSampleGridMaxExtent);
    const int sampleHeight = std::min(height(), kSampleGridMaxExtent);
    const std::size_t count = static_cast<std::size_t>(sampleWidth) * sampleHeight;
    samples->resize(count);
    CPLErrorReset();
    if (band->RasterIO(GF_Read, 0, 0, width(), height(), samples->data(),
                       sampleWidth, sampleHeight, GDT_Float64, 0, 0) != CE_None) {
        return fail(error, lastGdalError(QStringLiteral("读取波段统计采样失败。")));
    }

    const int maskFlags = band->GetMaskFlags();
    mask->clear();
    if (!(maskFlags & GMF_ALL_VALID)) {
        GDALRasterBand* maskBand = band->GetMaskBand();
        if (!maskBand) {
            return fail(error, QStringLiteral("无法读取波段掩膜。"));
        }
        mask->resize(count);
        CPLErrorReset();
        if (maskBand->RasterIO(GF_Read, 0, 0, width(), height(), mask->data(),
                               sampleWidth, sampleHeight, GDT_Byte, 0, 0) != CE_None) {
            return fail(error, lastGdalError(QStringLiteral("读取波段掩膜失败。")));
        }
    }
    return true;
}

void RasterDocument::updateSampleRange(BandStatistics* computed, std::vector<double>& valid) const {
    if (valid.empty()) {
        return;
    }
    std::sort(valid.begin(), valid.end());
    computed->hasValidValues = true;
    computed->sampleMinimum = valid.front();
    computed->sampleMaximum = valid.back();
    const std::size_t last = valid.size() - 1;
    computed->stretchMinimum = valid[static_cast<std::size_t>(last * kStretchLowQuantile)];
    computed->stretchMaximum = valid[static_cast<std::size_t>(last * kStretchHighQuantile)];
    if (!(computed->stretchMaximum > computed->stretchMinimum)) {
        computed->stretchMinimum = computed->sampleMinimum;
        computed->stretchMaximum = computed->sampleMaximum;
    }
}

void RasterDocument::applyFixedDisplayRange(BandStatistics* computed) const {
    const char* displayLow = dataset_->GetMetadataItem("DISPLAY_RANGE_MIN");
    const char* displayHigh = dataset_->GetMetadataItem("DISPLAY_RANGE_MAX");
    if (!displayLow || !displayHigh) {
        return;
    }
    bool lowOk = false;
    bool highOk = false;
    const double low = QString::fromUtf8(displayLow).toDouble(&lowOk);
    const double high = QString::fromUtf8(displayHigh).toDouble(&highOk);
    if (lowOk && highOk && std::isfinite(low) && std::isfinite(high) && high > low) {
        computed->stretchMinimum = low;
        computed->stretchMaximum = high;
        computed->fixedDisplayRange = true;
    }
}

QString RasterDocument::metadataText() const {
    if (!dataset_) {
        return {};
    }
    QStringList lines;
    lines << overviewTextLines();
    lines << georeferenceTextLines();
    lines << datasetMetadataTextLines();
    for (int index = 1; index <= bandCount(); ++index) {
        GDALRasterBand* band = dataset_->GetRasterBand(index);
        if (!band) {
            continue;
        }
        lines << QStringLiteral("") << bandDescription(index);
        lines << bandDetailTextLines(index, band);
    }
    return lines.join(QLatin1Char('\n'));
}

QStringList RasterDocument::overviewTextLines() const {
    return {QStringLiteral("路径：%1").arg(path_),
            QStringLiteral("驱动：%1 — %2")
                .arg(QString::fromUtf8(dataset_->GetDriver()->GetDescription()), driverLongName()),
            QStringLiteral("尺寸：%1 × %2；波段数：%3")
                .arg(width()).arg(height()).arg(bandCount())};
}

QStringList RasterDocument::georeferenceTextLines() const {
    QStringList lines;
    double transform[6]{};
    if (dataset_->GetGeoTransform(transform) == CE_None) {
        QStringList terms;
        for (double value : transform) {
            terms << numeric(value);
        }
        lines << QStringLiteral("GeoTransform：[%1]").arg(terms.join(QStringLiteral(", ")));
    } else {
        lines << QStringLiteral("GeoTransform：无");
    }
    const char* projection = dataset_->GetProjectionRef();
    lines << QStringLiteral("投影：%1")
                 .arg((projection && *projection) ? QString::fromUtf8(projection)
                                                  : QStringLiteral("无"));
    return lines;
}

QStringList RasterDocument::datasetMetadataTextLines() const {
    QStringList lines;
    const auto metadata = dataset_->GetMetadata();
    if (metadata && *metadata) {
        lines << QStringLiteral("数据集元数据：");
        for (int i = 0; metadata[i]; ++i) {
            lines << QStringLiteral("  %1").arg(QString::fromUtf8(metadata[i]));
        }
    }
    return lines;
}

QStringList RasterDocument::bandDetailTextLines(int oneBased, GDALRasterBand* band) const {
    QStringList lines;
    lines << QStringLiteral("  尺寸：%1 × %2；数据类型：%3；颜色解释：%4")
                 .arg(band->GetXSize()).arg(band->GetYSize())
                 .arg(QString::fromUtf8(GDALGetDataTypeName(band->GetRasterDataType())),
                      colorDescription(band->GetColorInterpretation()));
    lines << QStringLiteral("  NoData：%1；Mask：%2；Overview：%3")
                 .arg(noDataValueText(band), maskDescription(band->GetMaskFlags()))
                 .arg(band->GetOverviewCount());

    QString samplingError;
    if (ensureBandStatistics(oneBased, &samplingError)) {
        const BandStatistics& stats = statistics_[static_cast<std::size_t>(oneBased - 1)];
        if (stats.hasValidValues) {
            lines << QStringLiteral("  采样 Min/Max：%1 / %2；显示范围：%3 / %4（有效样本 %5）")
                         .arg(numeric(stats.sampleMinimum), numeric(stats.sampleMaximum),
                              numeric(stats.stretchMinimum), numeric(stats.stretchMaximum))
                         .arg(static_cast<qulonglong>(stats.validSampleCount));
        } else {
            lines << QStringLiteral("  采样 Min/Max：无有效样本");
        }
    } else {
        lines << QStringLiteral("  采样 Min/Max：读取失败（%1）").arg(samplingError);
    }
    const auto bandMetadata = band->GetMetadata();
    if (bandMetadata && *bandMetadata) {
        for (int i = 0; bandMetadata[i]; ++i) {
            lines << QStringLiteral("  %1").arg(QString::fromUtf8(bandMetadata[i]));
        }
    }
    return lines;
}

QString RasterDocument::driverLongName() const {
    GDALDriver* driver = dataset_ ? dataset_->GetDriver() : nullptr;
    if (!driver) {
        return {};
    }
    const char* longName = driver->GetMetadataItem(GDAL_DMD_LONGNAME);
    return longName ? QString::fromUtf8(longName) : QString();
}

std::vector<MetadataNode> RasterDocument::metadataTree() const {
    if (!dataset_) {
        return {};
    }
    return {overviewNode(), spatialReferenceNode(), bandsNode(), rawMetadataNode()};
}

MetadataNode RasterDocument::overviewNode() const {
    MetadataNode overview{QStringLiteral("概览"), {}, {}};
    const QFileInfo fileInfo(path_);
    overview.children.push_back(metadataValue(QStringLiteral("文件名"), fileInfo.fileName()));
    overview.children.push_back(metadataValue(
        QStringLiteral("路径"), QDir::toNativeSeparators(fileInfo.absoluteFilePath())));
    GDALDriver* driver = dataset_->GetDriver();
    QString driverName = driver
                             ? QString::fromUtf8(driver->GetDescription())
                             : QStringLiteral("未知");
    if (driver) {
        const QString longName = driverLongName();
        if (!longName.isEmpty()) {
            driverName += QStringLiteral(" — %1").arg(longName);
        }
    }
    overview.children.push_back(metadataValue(QStringLiteral("驱动"), driverName));
    overview.children.push_back(metadataValue(QStringLiteral("尺寸"),
                                              pixelSizeText(width(), height())));
    overview.children.push_back(metadataValue(QStringLiteral("波段数"),
                                              QString::number(bandCount())));
    return overview;
}

MetadataNode RasterDocument::spatialReferenceNode() const {
    MetadataNode spatial{QStringLiteral("空间参考"), {}, {}};
    const char* projection = dataset_->GetProjectionRef();
    const QString wkt = projection ? QString::fromUtf8(projection).trimmed() : QString();
    MetadataNode projectionNode{QStringLiteral("投影"), projectionSummary(dataset_.get(), wkt), {}};
    if (!wkt.isEmpty()) {
        MetadataNode wktNode{QStringLiteral("完整 WKT"), {}, {}};
        wktNode.children.push_back(metadataValue(QStringLiteral("内容"), wkt));
        projectionNode.children.push_back(std::move(wktNode));
    }
    spatial.children.push_back(std::move(projectionNode));
    spatial.children.push_back(geotransformNode());
    return spatial;
}

MetadataNode RasterDocument::geotransformNode() const {
    double transform[6]{};
    MetadataNode transformNode{QStringLiteral("地理变换"), {}, {}};
    if (dataset_->GetGeoTransform(transform) == CE_None) {
        transformNode.value = QStringLiteral("六参数");
        const QStringList names = {
            QStringLiteral("GT(0) 左上角 X"), QStringLiteral("GT(1) 列方向 X 步长"),
            QStringLiteral("GT(2) 行方向 X 偏移"), QStringLiteral("GT(3) 左上角 Y"),
            QStringLiteral("GT(4) 列方向 Y 偏移"), QStringLiteral("GT(5) 行方向 Y 步长")};
        for (int index = 0; index < 6; ++index) {
            transformNode.children.push_back(metadataValue(names[index], numeric(transform[index])));
        }
    } else {
        transformNode.value = QStringLiteral("无地理变换");
    }
    return transformNode;
}

MetadataNode RasterDocument::bandsNode() const {
    MetadataNode bands{QStringLiteral("波段"), QStringLiteral("%1 个").arg(bandCount()), {}};
    for (int index = 1; index <= bandCount(); ++index) {
        GDALRasterBand* band = dataset_->GetRasterBand(index);
        if (!band) {
            continue;
        }
        bands.children.push_back(bandNode(index, band));
    }
    return bands;
}

MetadataNode RasterDocument::bandNode(int oneBased, GDALRasterBand* band) const {
    MetadataNode node{QStringLiteral("波段 %1").arg(oneBased),
                      QString::fromUtf8(band->GetDescription()).trimmed(), {}};
    node.children.push_back(metadataValue(
        QStringLiteral("尺寸"), pixelSizeText(band->GetXSize(), band->GetYSize())));
    node.children.push_back(metadataValue(
        QStringLiteral("数据类型"),
        QString::fromUtf8(GDALGetDataTypeName(band->GetRasterDataType()))));
    node.children.push_back(metadataValue(
        QStringLiteral("颜色解释"),
        colorDescription(band->GetColorInterpretation())));
    node.children.push_back(metadataValue(QStringLiteral("NoData"), noDataValueText(band)));
    node.children.push_back(metadataValue(QStringLiteral("Mask"),
                                          maskDescription(band->GetMaskFlags())));
    MetadataNode overviews{QStringLiteral("Overview"),
                           QStringLiteral("%1 个").arg(band->GetOverviewCount()), {}};
    for (int overviewIndex = 0; overviewIndex < band->GetOverviewCount(); ++overviewIndex) {
        if (GDALRasterBand* reduced = band->GetOverview(overviewIndex)) {
            overviews.children.push_back(metadataValue(
                QStringLiteral("第 %1 级").arg(overviewIndex + 1),
                pixelSizeText(reduced->GetXSize(), reduced->GetYSize())));
        }
    }
    node.children.push_back(std::move(overviews));
    node.children.push_back(samplingNode(oneBased));
    return node;
}

MetadataNode RasterDocument::samplingNode(int oneBased) const {
    MetadataNode sampling{QStringLiteral("采样统计"), {}, {}};
    QString samplingError;
    if (ensureBandStatistics(oneBased, &samplingError)) {
        const BandStatistics& stats = statistics_[static_cast<std::size_t>(oneBased - 1)];
        sampling.children.push_back(metadataValue(
            QStringLiteral("有效样本数"),
            QString::number(static_cast<qulonglong>(stats.validSampleCount))));
        if (stats.hasValidValues) {
            const QString lowLabel = stats.fixedDisplayRange
                                         ? QStringLiteral("固定显示下限")
                                         : QStringLiteral("拉伸下限 (2%)");
            const QString highLabel = stats.fixedDisplayRange
                                          ? QStringLiteral("固定显示上限")
                                          : QStringLiteral("拉伸上限 (98%)");
            sampling.children.push_back(metadataValue(QStringLiteral("采样 Min"),
                                                      numeric(stats.sampleMinimum)));
            sampling.children.push_back(metadataValue(QStringLiteral("采样 Max"),
                                                      numeric(stats.sampleMaximum)));
            sampling.children.push_back(metadataValue(lowLabel, numeric(stats.stretchMinimum)));
            sampling.children.push_back(metadataValue(highLabel, numeric(stats.stretchMaximum)));
        } else {
            sampling.value = QStringLiteral("无有效像元");
        }
    } else {
        sampling.value = QStringLiteral("读取失败：%1").arg(samplingError);
    }
    return sampling;
}

MetadataNode RasterDocument::rawMetadataNode() const {
    MetadataNode raw{QStringLiteral("原始元数据"), {}, {}};
    MetadataNode datasetMetadata{QStringLiteral("Dataset"), {}, {}};
    appendRawMetadata(&datasetMetadata, dataset_.get());
    raw.children.push_back(std::move(datasetMetadata));
    for (int index = 1; index <= bandCount(); ++index) {
        MetadataNode bandMetadata{QStringLiteral("Band %1").arg(index), {}, {}};
        appendRawMetadata(&bandMetadata, dataset_->GetRasterBand(index));
        raw.children.push_back(std::move(bandMetadata));
    }
    return raw;
}

// =========================================================================
// 5. Windowed Viewport Rendering
// =========================================================================

bool RasterDocument::render(const QRect& sourceWindow, const QSize& outputSize,
                            const std::array<int, 3>& oneBasedBands, DisplayMode mode,
                            QImage* image, QString* error) const {
    if (!image) {
        return fail(error, QStringLiteral("图像输出参数为空。"));
    }
    *image = QImage();
    if (!dataset_) {
        return fail(error, QStringLiteral("尚未打开影像。"));
    }
    if (sourceWindow.width() <= 0 || sourceWindow.height() <= 0 ||
        sourceWindow.x() < 0 || sourceWindow.y() < 0 ||
        static_cast<std::int64_t>(sourceWindow.x()) + sourceWindow.width() > width() ||
        static_cast<std::int64_t>(sourceWindow.y()) + sourceWindow.height() > height() ||
        outputSize.width() <= 0 || outputSize.height() <= 0) {
        return fail(error, QStringLiteral("显示窗口或输出尺寸无效。"));
    }

    const bool isRgb = (mode == DisplayMode::Rgb);
    const int channelCount = isRgb ? 3 : 1;
    if (!prepareRenderBands(oneBasedBands, channelCount, error)) {
        return false;
    }

    QImage result(outputSize, QImage::Format_ARGB32);
    if (result.isNull()) {
        return fail(error, QStringLiteral("无法分配显示图像内存。"));
    }
    result.fill(Qt::transparent);

    const int outWidth = outputSize.width();
    const int outHeight = outputSize.height();
    const std::size_t pixelCount = static_cast<std::size_t>(outWidth) * outHeight;
    try {
        std::vector<double> samples;
        std::vector<std::uint8_t> mask;
        std::vector<std::uint8_t> rgbValid;
        if (isRgb) {
            rgbValid.assign(pixelCount, 1);
        }
        for (int channel = 0; channel < channelCount; ++channel) {
            const int bandNumber = oneBasedBands[static_cast<std::size_t>(channel)];
            GDALRasterBand* band = dataset_->GetRasterBand(bandNumber);
            if (!readWindow(band, sourceWindow, outputSize, &samples, error)) {
                return false;
            }
            const int maskFlags = band->GetMaskFlags();
            if (!readMask(band, maskFlags, sourceWindow, outputSize, &mask, error)) {
                return false;
            }

            int hasNoData = FALSE;
            const double noData = band->GetNoDataValue(&hasNoData);
            const BandStatistics& stats = statistics_[static_cast<std::size_t>(bandNumber - 1)];
            if (mode == DisplayMode::PseudoColor) {
                drawPseudoColor(result, samples, mask, maskFlags, stats,
                                hasNoData != FALSE, noData);
            } else if (isRgb) {
                drawRgbChannel(result, samples, mask, maskFlags, stats,
                               hasNoData != FALSE, noData, channel, &rgbValid);
            } else {
                drawGray(result, samples, mask, maskFlags, stats, hasNoData != FALSE, noData);
            }
        }
    } catch (const std::bad_alloc&) {
        return fail(error, QStringLiteral("内存不足，无法生成显示图像。"));
    }

    *image = std::move(result);
    if (error) {
        error->clear();
    }
    return true;
}

bool RasterDocument::prepareRenderBands(const std::array<int, 3>& oneBasedBands, int channelCount,
                                        QString* error) const {
    for (int channel = 0; channel < channelCount; ++channel) {
        const int bandNumber = oneBasedBands[static_cast<std::size_t>(channel)];
        if (bandNumber < 1 || bandNumber > bandCount()) {
            return fail(error, QStringLiteral("RGB/灰度/伪彩色波段编号超出范围。"));
        }
        if (!ensureBandStatistics(bandNumber, error)) {
            return false;
        }
    }
    return true;
}

bool RasterDocument::readWindow(GDALRasterBand* band, const QRect& sourceWindow,
                                const QSize& outputSize, std::vector<double>* samples,
                                QString* error) const {
    samples->resize(static_cast<std::size_t>(outputSize.width()) * outputSize.height());
    CPLErrorReset();
    if (band->RasterIO(GF_Read, sourceWindow.x(), sourceWindow.y(),
                       sourceWindow.width(), sourceWindow.height(), samples->data(),
                       outputSize.width(), outputSize.height(), GDT_Float64, 0, 0) != CE_None) {
        return fail(error, lastGdalError(QStringLiteral("读取影像显示窗口失败。")));
    }
    return true;
}

bool RasterDocument::readMask(GDALRasterBand* band, int maskFlags, const QRect& sourceWindow,
                              const QSize& outputSize, std::vector<std::uint8_t>* mask,
                              QString* error) const {
    if (maskFlags & GMF_ALL_VALID) {
        mask->clear();
        return true;
    }
    GDALRasterBand* maskBand = band->GetMaskBand();
    if (!maskBand) {
        return fail(error, QStringLiteral("无法读取波段掩膜。"));
    }
    mask->resize(static_cast<std::size_t>(outputSize.width()) * outputSize.height());
    CPLErrorReset();
    if (maskBand->RasterIO(GF_Read, sourceWindow.x(), sourceWindow.y(),
                           sourceWindow.width(), sourceWindow.height(), mask->data(),
                           outputSize.width(), outputSize.height(), GDT_Byte, 0, 0) != CE_None) {
        return fail(error, lastGdalError(QStringLiteral("读取显示掩膜失败。")));
    }
    return true;
}

void RasterDocument::drawGray(QImage& image, const std::vector<double>& samples,
                              const std::vector<std::uint8_t>& mask, int maskFlags,
                              const BandStatistics& stats, bool hasNoData, double noData) const {
    const int outWidth = image.width();
    const int outHeight = image.height();
    for (int y = 0; y < outHeight; ++y) {
        auto* row = reinterpret_cast<QRgb*>(image.scanLine(y));
        const std::size_t offset = static_cast<std::size_t>(y) * outWidth;
        for (int x = 0; x < outWidth; ++x) {
            const std::size_t position = offset + static_cast<std::size_t>(x);
            if (!sampleIsVisible(samples, mask, position, hasNoData, noData)) {
                continue;
            }
            const int byte = displayByte(samples[position],
                                         stats.stretchMinimum, stats.stretchMaximum);
            const int alpha = maskAlpha(mask, maskFlags, position);
            row[x] = qRgba(byte, byte, byte, alpha);
        }
    }
}

void RasterDocument::drawPseudoColor(QImage& image, const std::vector<double>& samples,
                                     const std::vector<std::uint8_t>& mask, int maskFlags,
                                     const BandStatistics& stats, bool hasNoData,
                                     double noData) const {
    const int outWidth = image.width();
    const int outHeight = image.height();
    for (int y = 0; y < outHeight; ++y) {
        auto* row = reinterpret_cast<QRgb*>(image.scanLine(y));
        const std::size_t offset = static_cast<std::size_t>(y) * outWidth;
        for (int x = 0; x < outWidth; ++x) {
            const std::size_t position = offset + static_cast<std::size_t>(x);
            if (!sampleIsVisible(samples, mask, position, hasNoData, noData)) {
                continue;
            }
            const int byte = displayByte(samples[position],
                                         stats.stretchMinimum, stats.stretchMaximum);
            const int alpha = maskAlpha(mask, maskFlags, position);
            const QRgb color = pseudoColor(byte);
            row[x] = qRgba(qRed(color), qGreen(color), qBlue(color), alpha);
        }
    }
}

void RasterDocument::drawRgbChannel(QImage& image, const std::vector<double>& samples,
                                    const std::vector<std::uint8_t>& mask, int maskFlags,
                                    const BandStatistics& stats, bool hasNoData, double noData,
                                    int channel, std::vector<std::uint8_t>* rgbValid) const {
    const int outWidth = image.width();
    const int outHeight = image.height();
    for (int y = 0; y < outHeight; ++y) {
        auto* row = reinterpret_cast<QRgb*>(image.scanLine(y));
        const std::size_t offset = static_cast<std::size_t>(y) * outWidth;
        for (int x = 0; x < outWidth; ++x) {
            const std::size_t position = offset + static_cast<std::size_t>(x);
            if (!sampleIsVisible(samples, mask, position, hasNoData, noData)) {
                (*rgbValid)[position] = 0;
                row[x] = qRgba(0, 0, 0, 0);
                continue;
            }
            if (!(*rgbValid)[position]) {
                continue;
            }
            const int byte = displayByte(samples[position],
                                         stats.stretchMinimum, stats.stretchMaximum);
            const int alpha = maskAlpha(mask, maskFlags, position);
            const QRgb before = row[x];
            const int red = (channel == 0) ? byte : qRed(before);
            const int green = (channel == 1) ? byte : qGreen(before);
            const int blue = (channel == 2) ? byte : qBlue(before);
            const int mergedAlpha = (channel == 0) ? alpha : std::min(qAlpha(before), alpha);
            row[x] = qRgba(red, green, blue, mergedAlpha);
        }
    }
}

// =========================================================================
// 6. Raw Pixel Inspection, Georeferencing & GeoTIFF Export
// =========================================================================

bool RasterDocument::pixelValues(int x, int y, std::vector<double>* values, QString* error) const {
    if (!values) {
        return fail(error, QStringLiteral("像元输出参数为空。"));
    }
    values->clear();
    if (!dataset_) {
        return fail(error, QStringLiteral("尚未打开影像。"));
    }
    if (x < 0 || y < 0 || x >= width() || y >= height()) {
        return fail(error, QStringLiteral("像元坐标超出影像范围。"));
    }

    try {
        std::vector<double> result(static_cast<std::size_t>(bandCount()));
        for (int index = 1; index <= bandCount(); ++index) {
            GDALRasterBand* band = dataset_->GetRasterBand(index);
            CPLErrorReset();
            if (!band || band->RasterIO(GF_Read, x, y, 1, 1,
                                        &result[static_cast<std::size_t>(index - 1)],
                                        1, 1, GDT_Float64, 0, 0) != CE_None) {
                return fail(error, lastGdalError(QStringLiteral("读取原始像元值失败。")));
            }
        }
        *values = std::move(result);
    } catch (const std::bad_alloc&) {
        return fail(error, QStringLiteral("内存不足，无法读取像元值。"));
    }
    if (error) {
        error->clear();
    }
    return true;
}

bool RasterDocument::geoCoordinate(int x, int y, double* gx, double* gy) const {
    if (!dataset_ || !gx || !gy || x < 0 || y < 0 || x >= width() || y >= height()) {
        return false;
    }
    double transform[6]{};
    if (dataset_->GetGeoTransform(transform) != CE_None) {
        return false;
    }
    // GDAL GeoTransform origin is at the top-left corner of pixel (0, 0); add 0.5 for pixel center.
    const double pixelCenterX = static_cast<double>(x) + 0.5;
    const double pixelCenterY = static_cast<double>(y) + 0.5;
    *gx = transform[0] + pixelCenterX * transform[1] + pixelCenterY * transform[2];
    *gy = transform[3] + pixelCenterX * transform[4] + pixelCenterY * transform[5];
    return true;
}

bool RasterDocument::exportGeoTiff(const QString& path, QString* error) const {
    if (!dataset_) {
        return fail(error, QStringLiteral("尚未打开影像。"));
    }
    if (path.isEmpty()) {
        return fail(error, QStringLiteral("导出路径为空。"));
    }

    const QFileInfo inputInfo(path_);
    const QFileInfo outputInfo(path);
    const QString inputPath = QDir::cleanPath(inputInfo.absoluteFilePath());
    const QString outputPath = QDir::cleanPath(outputInfo.absoluteFilePath());
    if (inputPath.compare(outputPath, Qt::CaseInsensitive) == 0) {
        return fail(error, QStringLiteral("导出路径不能与正在读取的源文件相同。"));
    }

    GDALDriver* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!driver) {
        return fail(error, QStringLiteral("未找到 GDAL GeoTIFF 驱动。"));
    }
    const QByteArray encodedPath = path.toUtf8();
    CPLErrorReset();
    std::unique_ptr<GDALDataset, DatasetCloser> copy(
        driver->CreateCopy(encodedPath.constData(), dataset_.get(), TRUE,
                           nullptr, nullptr, nullptr));
    if (!copy) {
        return fail(error, lastGdalError(QStringLiteral("导出 GeoTIFF 失败。")));
    }
    copy.reset();
    if (error) {
        error->clear();
    }
    return true;
}
