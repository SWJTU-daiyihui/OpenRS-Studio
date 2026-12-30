#include "RasterCanvas.h"
#include "RasterDocument.h"
#include "ThemeManager.h"

#include <QFileInfo>
#include <QFontMetrics>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QResizeEvent>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

namespace {

constexpr int kMinCanvasWidth = 320;
constexpr int kMinCanvasHeight = 240;
constexpr int kUnsetPixelCoord = -2;

constexpr double kMinZoomScale = 0.01;
constexpr double kMaxZoomScale = 64.0;
constexpr double kZoomInFactor = 1.25;
constexpr double kZoomOutFactor = 0.8;
constexpr double kWheelStepDelta = 120.0;

constexpr double kTargetTileScreenSize = 256.0;

constexpr std::size_t kCacheMemoryLimitBytes = 64u * 1024u * 1024u;
constexpr std::size_t kCacheTileLimit = 256;
constexpr std::size_t kFailedTileLimit = 256;

constexpr double kMinSwipeRatio = 0.05;
constexpr double kMaxSwipeRatio = 0.95;
constexpr double kSwipeHitTolerancePx = 9.0;

QRectF tileTargetRect(const QRect& sourceRect, double offsetX, double offsetY,
                      double scaleX, double scaleY) {
    return QRectF(offsetX + sourceRect.x() * scaleX,
                  offsetY + sourceRect.y() * scaleY,
                  sourceRect.width() * scaleX,
                  sourceRect.height() * scaleY);
}

std::array<int, 3> inferNaturalRgbBands(const RasterDocument* doc) {
    const int count = doc ? doc->bandCount() : 0;
    if (count < 3) {
        return {1, 1, 1};
    }
    int red = 0;
    int green = 0;
    int blue = 0;
    for (int b = 1; b <= count; ++b) {
        const QString desc = doc->bandDescription(b).toLower();
        if (red == 0 && (desc.contains(QStringLiteral("红色")) || desc.contains(QStringLiteral("red")))) {
            red = b;
        }
        if (green == 0 && (desc.contains(QStringLiteral("绿色")) || desc.contains(QStringLiteral("green")))) {
            green = b;
        }
        if (blue == 0 && (desc.contains(QStringLiteral("蓝色")) || desc.contains(QStringLiteral("blue")))) {
            blue = b;
        }
    }
    if (red > 0 && green > 0 && blue > 0) {
        return {red, green, blue};
    }
    if (count >= 4) {
        return {3, 2, 1};
    }
    return {1, 2, 3};
}

} // namespace

RasterCanvas::RasterCanvas(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(kMinCanvasWidth, kMinCanvasHeight);
    setCursor(Qt::CrossCursor);
    renderThread_ = std::thread([this] { renderLoop(); });
}

RasterCanvas::~RasterCanvas() {
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        stopping_ = true;
        pendingTiles_.clear();
    }
    requestReady_.notify_one();
    if (renderThread_.joinable()) {
        renderThread_.join();
    }
}

void RasterCanvas::setDocument(RasterDocument* document) {
    document_ = document;
    ++documentGeneration_;
    ++viewSerial_;
    cache_.clear();
    cacheBytes_ = 0;
    failedTiles_.clear();
    visibleTiles_.clear();
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        pendingTiles_.clear();
        deliveringTiles_.clear();
    }
    lastPixel_ = {kUnsetPixelCoord, kUnsetPixelCoord};
    dragging_ = false;
    draggingSwipe_ = false;
    hoveringSwipe_ = false;
    setCursor(Qt::CrossCursor);
    if (onPixelHovered) {
        onPixelHovered(-1, -1);
    }
    fitToWindow();
}

void RasterCanvas::setSwipeDocument(RasterDocument* swipeDocument) {
    swipeDocument_ = swipeDocument;
    ++swipeGeneration_;
    ++viewSerial_;
    for (auto it = cache_.begin(); it != cache_.end();) {
        if (it->key.layerIndex == 1) {
            cacheBytes_ -= it->bytes;
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
    failedTiles_.erase(
        std::remove_if(failedTiles_.begin(), failedTiles_.end(),
                       [](const FailedTile& item) { return item.key.layerIndex == 1; }),
        failedTiles_.end());
    visibleTiles_.clear();
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        pendingTiles_.clear();
    }
    draggingSwipe_ = false;
    hoveringSwipe_ = false;
    setCursor(Qt::CrossCursor);
    update();
}

bool RasterCanvas::isSwipeActive() const {
    return document_ && document_->isOpen() &&
           swipeDocument_ && swipeDocument_->isOpen();
}

void RasterCanvas::setSwipeRatio(double ratio) {
    const double clamped = std::clamp(ratio, kMinSwipeRatio, kMaxSwipeRatio);
    if (std::abs(clamped - swipeRatio_) < 1e-6) {
        return;
    }
    swipeRatio_ = clamped;
    if (onSwipeRatioChanged) {
        onSwipeRatioChanged(swipeRatio_);
    }
    update();
}

void RasterCanvas::setDisplay(DisplayMode display, const std::array<int, 3>& bands) {
    if (display_ == display && bands_ == bands) {
        return;
    }
    display_ = display;
    bands_ = bands;
    ++viewSerial_;
    cache_.clear();
    cacheBytes_ = 0;
    failedTiles_.clear();
    visibleTiles_.clear();
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        pendingTiles_.clear();
        deliveringTiles_.clear();
    }
    update();
}

void RasterCanvas::setVectorOverlay(std::vector<CanvasVectorPolygon> polygons,
                                    const QString& layerName) {
    vectorPolygons_ = std::move(polygons);
    vectorLayerName_ = layerName;
    update();
}

void RasterCanvas::clearVectorOverlay() {
    if (vectorPolygons_.empty() && vectorLayerName_.isEmpty()) return;
    vectorPolygons_.clear();
    vectorLayerName_.clear();
    update();
}

void RasterCanvas::setVectorFillEnabled(bool enabled) {
    if (fillVectorPolygons_ == enabled) return;
    fillVectorPolygons_ = enabled;
    update();
}

void RasterCanvas::setThematicLegend(std::vector<ThematicClassEntry> entries,
                                     const QString& title) {
    legendEntries_ = std::move(entries);
    legendTitle_ = title;
    update();
}

void RasterCanvas::clearThematicLegend() {
    legendEntries_.clear();
    legendTitle_.clear();
    update();
}

void RasterCanvas::setLegendVisible(bool visible) {
    if (showLegendCard_ == visible) return;
    showLegendCard_ = visible;
    update();
}

void RasterCanvas::fitToWindow() {
    fitMode_ = true;
    if (!document_ || !document_->isOpen() || width() <= 0 || height() <= 0) {
        update();
        return;
    }
    const double scaleX = double(width()) / document_->width();
    const double scaleY = double(height()) / document_->height();
    scale_ = std::min(scaleX, scaleY);
    offsetX_ = (width() - document_->width() * scale_) / 2.0;
    offsetY_ = (height() - document_->height() * scale_) / 2.0;
    update();
}

void RasterCanvas::actualSize() {
    if (!document_ || !document_->isOpen()) {
        return;
    }
    zoomAt(QPointF(width() / 2.0, height() / 2.0), 1.0 / scale_);
}

void RasterCanvas::zoomIn() {
    zoomAt(QPointF(width() / 2.0, height() / 2.0), kZoomInFactor);
}

void RasterCanvas::zoomOut() {
    zoomAt(QPointF(width() / 2.0, height() / 2.0), kZoomOutFactor);
}

bool RasterCanvas::isCurrentViewComplete() const {
    const std::vector<TileKey> visible = currentVisibleTiles();
    if (visible.empty()) {
        return false;
    }
    for (const TileKey& key : visible) {
        const bool ready = std::any_of(
            cache_.begin(), cache_.end(),
            [&key](const CachedTile& tile) { return sameTile(tile.key, key); });
        if (!ready) {
            return false;
        }
    }
    return true;
}

void RasterCanvas::zoomAt(const QPointF& anchor, double factor) {
    if (!document_ || !document_->isOpen()) {
        return;
    }
    const double previousScale = scale_;
    scale_ = std::clamp(scale_ * factor, kMinZoomScale, kMaxZoomScale);
    const double ratio = scale_ / previousScale;
    offsetX_ = anchor.x() - (anchor.x() - offsetX_) * ratio;
    offsetY_ = anchor.y() - (anchor.y() - offsetY_) * ratio;
    fitMode_ = false;
    clampOffsets();
    update();
}

void RasterCanvas::clampOffsets() {
    if (!document_ || !document_->isOpen()) {
        return;
    }
    const double scaledWidth = document_->width() * scale_;
    const double scaledHeight = document_->height() * scale_;
    if (scaledWidth <= width()) {
        offsetX_ = (width() - scaledWidth) / 2.0;
    } else {
        offsetX_ = std::clamp(offsetX_, double(width()) - scaledWidth, 0.0);
    }
    if (scaledHeight <= height()) {
        offsetY_ = (height() - scaledHeight) / 2.0;
    } else {
        offsetY_ = std::clamp(offsetY_, double(height()) - scaledHeight, 0.0);
    }
}

bool RasterCanvas::sameTile(const TileKey& left, const TileKey& right) {
    return left.layerIndex == right.layerIndex &&
           left.generation == right.generation &&
           left.path == right.path &&
           left.source == right.source &&
           left.output == right.output &&
           left.bands == right.bands &&
           left.display == right.display &&
           std::abs(left.scaleX - right.scaleX) <= 1e-12 &&
           std::abs(left.scaleY - right.scaleY) <= 1e-12;
}

bool RasterCanvas::sameTileList(const std::vector<TileKey>& left,
                                const std::vector<TileKey>& right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (!sameTile(left[index], right[index])) {
            return false;
        }
    }
    return true;
}

std::pair<DisplayMode, std::array<int, 3>> RasterCanvas::effectiveLayerDisplay(int layerIndex) const {
    if (layerIndex == 0) {
        return {display_, bands_};
    }
    if (!swipeDocument_ || !swipeDocument_->isOpen()) {
        return {DisplayMode::Gray, {1, 1, 1}};
    }
    const int count = swipeDocument_->bandCount();
    if (count <= 0) {
        return {DisplayMode::Gray, {1, 1, 1}};
    }
    if (display_ == DisplayMode::Rgb) {
        if (count >= 3) {
            if (document_ && document_->bandCount() == count) {
                return {DisplayMode::Rgb,
                        {std::clamp(bands_[0], 1, count),
                         std::clamp(bands_[1], 1, count),
                         std::clamp(bands_[2], 1, count)}};
            }
            return {DisplayMode::Rgb, inferNaturalRgbBands(swipeDocument_)};
        }
        return {DisplayMode::PseudoColor, {1, 1, 1}};
    }
    const int b = std::clamp(bands_[0], 1, count);
    return {display_, {b, b, b}};
}

void RasterCanvas::layerScales(int layerIndex, double* scaleX, double* scaleY) const {
    if (layerIndex == 0 || !document_ || !document_->isOpen() ||
        !swipeDocument_ || !swipeDocument_->isOpen()) {
        *scaleX = scale_;
        *scaleY = scale_;
        return;
    }
    *scaleX = scale_ * double(document_->width()) / double(std::max(1, swipeDocument_->width()));
    *scaleY = scale_ * double(document_->height()) / double(std::max(1, swipeDocument_->height()));
}

std::vector<RasterCanvas::TileKey> RasterCanvas::visibleTilesForLayer(int layerIndex) const {
    std::vector<TileKey> tiles;
    const RasterDocument* doc = (layerIndex == 0) ? document_ : swipeDocument_;
    if (!doc || !doc->isOpen() || scale_ <= 0.0) {
        return tiles;
    }
    if (layerIndex == 1 && !isSwipeActive()) {
        return tiles;
    }

    double sx = scale_;
    double sy = scale_;
    layerScales(layerIndex, &sx, &sy);
    if (sx <= 0.0 || sy <= 0.0) {
        return tiles;
    }

    const int imageWidth = doc->width();
    const int imageHeight = doc->height();
    const int x0 = std::clamp(int(std::floor(-offsetX_ / sx)), 0, imageWidth);
    const int y0 = std::clamp(int(std::floor(-offsetY_ / sy)), 0, imageHeight);
    const int x1 = std::clamp(int(std::ceil((width() - offsetX_) / sx)), 0, imageWidth);
    const int y1 = std::clamp(int(std::ceil((height() - offsetY_) / sy)), 0, imageHeight);
    if (x1 <= x0 || y1 <= y0) {
        return tiles;
    }

    const double meanScale = 0.5 * (sx + sy);
    const double rawSpan = std::round(kTargetTileScreenSize / meanScale);
    const int tileSpan = static_cast<int>(std::clamp(
        rawSpan, 1.0, double(std::max(imageWidth, imageHeight))));
    const int firstX = x0 / tileSpan;
    const int lastX = (x1 - 1) / tileSpan;
    const int firstY = y0 / tileSpan;
    const int lastY = (y1 - 1) / tileSpan;

    const auto [layerDisplay, layerBands] = effectiveLayerDisplay(layerIndex);
    const std::uint64_t generation = (layerIndex == 0) ? documentGeneration_ : swipeGeneration_;
    const QString path = doc->path();

    tiles.reserve(static_cast<std::size_t>(lastX - firstX + 1) * (lastY - firstY + 1));
    for (int tileY = firstY; tileY <= lastY; ++tileY) {
        const int sourceY = tileY * tileSpan;
        const int sourceHeight = std::min(tileSpan, imageHeight - sourceY);
        for (int tileX = firstX; tileX <= lastX; ++tileX) {
            const int sourceX = tileX * tileSpan;
            const int sourceWidth = std::min(tileSpan, imageWidth - sourceX);
            TileKey key;
            key.layerIndex = layerIndex;
            key.path = path;
            key.source = QRect(sourceX, sourceY, sourceWidth, sourceHeight);
            key.output = QSize(std::max(1, int(std::ceil(sourceWidth * sx))),
                               std::max(1, int(std::ceil(sourceHeight * sy))));
            key.bands = layerBands;
            key.display = layerDisplay;
            key.scaleX = sx;
            key.scaleY = sy;
            key.generation = generation;
            tiles.push_back(std::move(key));
        }
    }
    return tiles;
}

std::vector<RasterCanvas::TileKey> RasterCanvas::currentVisibleTiles() const {
    std::vector<TileKey> tiles = visibleTilesForLayer(0);
    if (isSwipeActive()) {
        std::vector<TileKey> swipeTiles = visibleTilesForLayer(1);
        tiles.insert(tiles.end(),
                     std::make_move_iterator(swipeTiles.begin()),
                     std::make_move_iterator(swipeTiles.end()));
    }
    return tiles;
}

RasterCanvas::CachedTile* RasterCanvas::findCachedTile(const TileKey& key) {
    for (CachedTile& tile : cache_) {
        if (sameTile(tile.key, key)) {
            return &tile;
        }
    }
    return nullptr;
}

const RasterCanvas::FailedTile* RasterCanvas::findFailedTile(const TileKey& key) const {
    for (const FailedTile& tile : failedTiles_) {
        if (sameTile(tile.key, key)) {
            return &tile;
        }
    }
    return nullptr;
}

bool RasterCanvas::isVisibleTile(const TileKey& key) const {
    return std::any_of(visibleTiles_.begin(), visibleTiles_.end(),
                       [&key](const TileKey& visible) { return sameTile(visible, key); });
}

void RasterCanvas::syncQueue() {
    std::vector<TileRequest> missing;
    for (const TileKey& key : visibleTiles_) {
        if (!findCachedTile(key) && !findFailedTile(key)) {
            missing.push_back({key, viewSerial_});
        }
    }

    const double screenCenterX = width() / 2.0;
    const double screenCenterY = height() / 2.0;
    std::stable_sort(
        missing.begin(), missing.end(),
        [this, screenCenterX, screenCenterY](const TileRequest& first, const TileRequest& second) {
            const QRectF r1 = tileTargetRect(first.key.source, offsetX_, offsetY_,
                                             first.key.scaleX, first.key.scaleY);
            const QRectF r2 = tileTargetRect(second.key.source, offsetX_, offsetY_,
                                             second.key.scaleX, second.key.scaleY);
            const double dx1 = r1.center().x() - screenCenterX;
            const double dy1 = r1.center().y() - screenCenterY;
            const double dx2 = r2.center().x() - screenCenterX;
            const double dy2 = r2.center().y() - screenCenterY;
            return dx1 * dx1 + dy1 * dy1 < dx2 * dx2 + dy2 * dy2;
        });

    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        pendingTiles_.clear();
        for (TileRequest& request : missing) {
            if (inFlightTile_ && sameTile(inFlightTile_->key, request.key)) {
                continue;
            }
            const bool delivering = std::any_of(
                deliveringTiles_.begin(), deliveringTiles_.end(),
                [&request](const TileKey& key) { return sameTile(key, request.key); });
            if (!delivering) {
                pendingTiles_.push_back(std::move(request));
            }
        }
    }
    requestReady_.notify_one();
}

std::optional<RasterCanvas::TileRequest> RasterCanvas::takeNextRequest() {
    std::unique_lock<std::mutex> lock(requestMutex_);
    requestReady_.wait(lock, [this] { return stopping_ || !pendingTiles_.empty(); });
    if (stopping_) {
        return std::nullopt;
    }
    TileRequest request = std::move(pendingTiles_.front());
    pendingTiles_.pop_front();
    inFlightTile_ = request;
    return request;
}

void RasterCanvas::renderTile(RasterDocument* workerDocument, QString* openedPath,
                              std::uint64_t* openedGeneration, const TileRequest& request,
                              QImage* image, QString* error) {
    // 若单波段专题栅格（如 ONNX 语义分割输出）内嵌 GDALColorTable，在伪彩色模式下优先按调色板最近邻渲染。
    if (request.key.display == DisplayMode::PseudoColor &&
        renderPalettedThematicWindow(request.key.path, request.key.source, request.key.output, image)) {
        error->clear();
        return;
    }
    if (!workerDocument->isOpen() ||
        *openedGeneration != request.key.generation ||
        *openedPath != request.key.path) {
        if (workerDocument->open(request.key.path, error)) {
            *openedPath = request.key.path;
            *openedGeneration = request.key.generation;
        }
    }
    if (error->isEmpty()) {
        workerDocument->render(request.key.source, request.key.output, request.key.bands,
                               request.key.display, image, error);
    }
}

bool RasterCanvas::deliverTile(TileRequest request, QImage image, QString error) {
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        inFlightTile_.reset();
        if (stopping_) {
            return false;
        }
        deliveringTiles_.push_back(request.key);
        const TileKey deliveredKey = request.key;
        const bool posted = QMetaObject::invokeMethod(
            this,
            [this, request = std::move(request), image = std::move(image),
             error = std::move(error)]() mutable {
                receiveTile(request, std::move(image), std::move(error));
            },
            Qt::QueuedConnection);
        if (!posted) {
            auto it = std::find_if(
                deliveringTiles_.begin(), deliveringTiles_.end(),
                [&deliveredKey](const TileKey& key) { return sameTile(key, deliveredKey); });
            if (it != deliveringTiles_.end()) {
                deliveringTiles_.erase(it);
            }
        }
    }
    return true;
}

void RasterCanvas::renderLoop() {
    RasterDocument primaryWorker;
    QString primaryPath;
    std::uint64_t primaryGen = 0;

    RasterDocument swipeWorker;
    QString swipePath;
    std::uint64_t swipeGen = 0;

    for (;;) {
        std::optional<TileRequest> next = takeNextRequest();
        if (!next) {
            return;
        }
        TileRequest request = std::move(*next);
        QImage image;
        QString error;
        if (request.key.layerIndex == 1) {
            renderTile(&swipeWorker, &swipePath, &swipeGen, request, &image, &error);
        } else {
            renderTile(&primaryWorker, &primaryPath, &primaryGen, request, &image, &error);
        }
        if (!deliverTile(std::move(request), std::move(image), std::move(error))) {
            return;
        }
    }
}

void RasterCanvas::trimCache() {
    while ((cacheBytes_ > kCacheMemoryLimitBytes || cache_.size() > kCacheTileLimit) &&
           !cache_.empty()) {
        auto oldest = cache_.end();
        for (auto it = cache_.begin(); it != cache_.end(); ++it) {
            if (isVisibleTile(it->key)) {
                continue;
            }
            if (oldest == cache_.end() || it->lastUsed < oldest->lastUsed) {
                oldest = it;
            }
        }
        if (oldest == cache_.end()) {
            break;
        }
        cacheBytes_ -= oldest->bytes;
        cache_.erase(oldest);
    }
}

void RasterCanvas::insertCachedTile(TileKey key, QImage image) {
    const std::size_t bytes = static_cast<std::size_t>(image.sizeInBytes());
    if (CachedTile* existing = findCachedTile(key)) {
        cacheBytes_ -= existing->bytes;
        existing->image = std::move(image);
        existing->bytes = bytes;
        existing->lastUsed = ++cacheClock_;
    } else {
        cache_.push_back({std::move(key), std::move(image), bytes, ++cacheClock_});
    }
    cacheBytes_ += bytes;
    trimCache();
}

void RasterCanvas::receiveTile(const TileRequest& request, QImage image, QString error) {
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        auto it = std::find_if(
            deliveringTiles_.begin(), deliveringTiles_.end(),
            [&request](const TileKey& key) { return sameTile(key, request.key); });
        if (it != deliveringTiles_.end()) {
            deliveringTiles_.erase(it);
        }
    }

    const int layerIdx = request.key.layerIndex;
    const RasterDocument* expectedDoc = (layerIdx == 0) ? document_ : swipeDocument_;
    const std::uint64_t expectedGen = (layerIdx == 0) ? documentGeneration_ : swipeGeneration_;
    if (!expectedDoc || !expectedDoc->isOpen() ||
        (layerIdx == 1 && !isSwipeActive()) ||
        request.key.generation != expectedGen ||
        request.key.path != expectedDoc->path()) {
        return;
    }

    const auto [expectedDisplay, expectedBands] = effectiveLayerDisplay(layerIdx);
    if (request.key.bands != expectedBands ||
        request.key.display != expectedDisplay ||
        (request.serial != viewSerial_ && !isVisibleTile(request.key))) {
        return;
    }

    if (error.isEmpty() && !image.isNull()) {
        insertCachedTile(request.key, std::move(image));
    } else {
        if (!findFailedTile(request.key)) {
            const QString reason = error.isEmpty()
                                       ? QStringLiteral("无法生成当前图块。")
                                       : std::move(error);
            failedTiles_.push_back({request.key, reason});
            if (failedTiles_.size() > kFailedTileLimit) {
                failedTiles_.erase(failedTiles_.begin());
            }
        }
    }
    update();
}

void RasterCanvas::drawTile(QPainter& painter, const TileKey& key, const QImage& image,
                            bool clearPlaceholder) const {
    double sx = scale_;
    double sy = scale_;
    layerScales(key.layerIndex, &sx, &sy);
    const QRectF target = tileTargetRect(key.source, offsetX_, offsetY_, sx, sy);
    if (!target.intersects(QRectF(rect()))) {
        return;
    }
    if (clearPlaceholder) {
        const ThemeColors tc = ThemeManager::colorsForPalette(palette());
        painter.fillRect(target, tc.canvasBackdrop);
    }
    painter.drawImage(target, image);
}

void RasterCanvas::refreshVisibleTiles() {
    const std::vector<TileKey> nextVisible = currentVisibleTiles();
    if (!sameTileList(nextVisible, visibleTiles_)) {
        visibleTiles_ = nextVisible;
        ++viewSerial_;
        trimCache();
    }
}

double RasterCanvas::bestFallbackScaleX(int layerIndex) const {
    const RasterDocument* doc = (layerIndex == 0) ? document_ : swipeDocument_;
    if (!doc || !doc->isOpen()) {
        return 0.0;
    }
    const std::uint64_t expectedGen = (layerIndex == 0) ? documentGeneration_ : swipeGeneration_;
    const auto [expectedDisplay, expectedBands] = effectiveLayerDisplay(layerIndex);
    double curScaleX = scale_;
    double curScaleY = scale_;
    layerScales(layerIndex, &curScaleX, &curScaleY);

    struct FallbackLevel {
        double scaleX;
        double coverage;
        double distance;
    };
    std::vector<FallbackLevel> fallbackLevels;
    const QString path = doc->path();

    for (const CachedTile& tile : cache_) {
        if (tile.key.layerIndex != layerIndex ||
            tile.key.generation != expectedGen ||
            tile.key.path != path ||
            tile.key.bands != expectedBands ||
            tile.key.display != expectedDisplay ||
            std::abs(tile.key.scaleX - curScaleX) <= 1e-12) {
            continue;
        }
        const QRectF target = tileTargetRect(tile.key.source, offsetX_, offsetY_, curScaleX, curScaleY);
        const QRectF overlap = target.intersected(QRectF(rect()));
        if (overlap.isEmpty()) {
            continue;
        }
        auto level = std::find_if(
            fallbackLevels.begin(), fallbackLevels.end(),
            [&tile](const FallbackLevel& item) {
                return std::abs(item.scaleX - tile.key.scaleX) <= 1e-12;
            });
        if (level == fallbackLevels.end()) {
            fallbackLevels.push_back({tile.key.scaleX, 0.0,
                                      std::abs(std::log(tile.key.scaleX / curScaleX))});
            level = std::prev(fallbackLevels.end());
        }
        level->coverage += overlap.width() * overlap.height();
    }

    double fallbackScale = 0.0;
    double bestCoverage = 0.0;
    double closest = std::numeric_limits<double>::infinity();
    for (const FallbackLevel& level : fallbackLevels) {
        if (level.coverage > bestCoverage ||
            (level.coverage == bestCoverage && level.distance < closest)) {
            fallbackScale = level.scaleX;
            bestCoverage = level.coverage;
            closest = level.distance;
        }
    }
    return fallbackScale;
}

void RasterCanvas::drawFallbackTilesForLayer(QPainter& painter, int layerIndex) {
    const double fallbackScaleX = bestFallbackScaleX(layerIndex);
    if (fallbackScaleX <= 0.0) {
        return;
    }
    const RasterDocument* doc = (layerIndex == 0) ? document_ : swipeDocument_;
    if (!doc || !doc->isOpen()) {
        return;
    }
    const std::uint64_t expectedGen = (layerIndex == 0) ? documentGeneration_ : swipeGeneration_;
    const auto [expectedDisplay, expectedBands] = effectiveLayerDisplay(layerIndex);
    const QString path = doc->path();

    for (CachedTile& tile : cache_) {
        if (tile.key.layerIndex == layerIndex &&
            tile.key.generation == expectedGen &&
            tile.key.path == path &&
            tile.key.bands == expectedBands &&
            tile.key.display == expectedDisplay &&
            std::abs(tile.key.scaleX - fallbackScaleX) <= 1e-12) {
            drawTile(painter, tile.key, tile.image);
            tile.lastUsed = ++cacheClock_;
        }
    }
}

void RasterCanvas::drawVisibleTilesForLayer(QPainter& painter, int layerIndex,
                                            int* missingCount, QString* firstError) {
    for (const TileKey& key : visibleTiles_) {
        if (key.layerIndex != layerIndex) {
            continue;
        }
        if (CachedTile* tile = findCachedTile(key)) {
            drawTile(painter, tile->key, tile->image, true);
            tile->lastUsed = ++cacheClock_;
        } else if (const FailedTile* failed = findFailedTile(key)) {
            if (firstError->isEmpty()) {
                *firstError = failed->error;
            }
        } else {
            ++(*missingCount);
        }
    }
}

void RasterCanvas::drawStatusBanner(QPainter& painter, int missingCount,
                                    const QString& firstError) const {
    if (!missingCount && firstError.isEmpty()) {
        return;
    }
    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    const QString message = !firstError.isEmpty()
                                ? QStringLiteral("部分图块读取失败：%1").arg(firstError)
                                : QStringLiteral("正在读取当前视图：剩余 %1 块…").arg(missingCount);
    const int maxW = std::max(120, width() - 28);
    const int textW = painter.fontMetrics().horizontalAdvance(message);
    const int bannerW = std::min(maxW, textW + 28);
    const QRectF banner(14.0, 14.0, double(bannerW), 32.0);
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);
    QColor bg = tc.baseBg;
    bg.setAlpha(235);
    painter.setPen(QPen(tc.border, 1.0));
    painter.setBrush(bg);
    painter.drawRoundedRect(banner, 6.0, 6.0);
    painter.setPen(tc.primaryText);
    const QString elided = painter.fontMetrics().elidedText(
        message, Qt::ElideRight, int(banner.width()) - 24);
    painter.drawText(banner.adjusted(12.0, 0.0, -12.0, 0.0), Qt::AlignVCenter | Qt::AlignLeft, elided);
    painter.restore();
}

void RasterCanvas::drawSwipeOverlay(QPainter& painter, int splitX, bool statusBannerVisible) const {
    if (!isSwipeActive()) {
        return;
    }
    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    painter.fillRect(QRectF(double(splitX) - 2.0, 0.0, 4.0, double(height())), QColor(0, 0, 0, 110));
    painter.setPen(QPen(tc.accent, 2.0));
    painter.drawLine(QPointF(double(splitX), 0.0), QPointF(double(splitX), double(height())));

    const QRectF pill(double(splitX) - 24.0, double(height()) * 0.5 - 14.0, 48.0, 28.0);
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(0, 0, 0, 95));
    painter.drawRoundedRect(pill.translated(0.0, 1.5), 14.0, 14.0);

    const bool activeHandle = draggingSwipe_ || hoveringSwipe_;
    QColor pillBg = activeHandle ? tc.accent : tc.baseBg;
    if (!activeHandle) {
        pillBg.setAlpha(244);
    }
    painter.setPen(QPen(tc.accent, 1.6));
    painter.setBrush(pillBg);
    painter.drawRoundedRect(pill, 14.0, 14.0);

    const QColor iconColor = activeHandle ? QColor("#FFFFFF") : tc.primaryText;
    const double cx = pill.center().x();
    const double cy = pill.center().y();
    painter.setPen(QPen(iconColor, 1.6, Qt::SolidLine, Qt::RoundCap));
    painter.drawLine(QPointF(cx, cy - 6.0), QPointF(cx, cy + 6.0));

    QPolygonF leftArrow;
    leftArrow << QPointF(cx - 12.5, cy)
              << QPointF(cx - 5.5, cy - 4.6)
              << QPointF(cx - 5.5, cy + 4.6);
    QPolygonF rightArrow;
    rightArrow << QPointF(cx + 12.5, cy)
               << QPointF(cx + 5.5, cy - 4.6)
               << QPointF(cx + 5.5, cy + 4.6);
    painter.setPen(Qt::NoPen);
    painter.setBrush(iconColor);
    painter.drawPolygon(leftArrow);
    painter.drawPolygon(rightArrow);

    QFont badgeFont = painter.font();
    badgeFont.setWeight(QFont::DemiBold);
    badgeFont.setPointSizeF(std::max(8.5, badgeFont.pointSizeF() - 0.5));
    painter.setFont(badgeFont);

    const int maxBadgeW = std::max(120, width() / 2 - 28);
    const auto drawLayerBadge = [&](const QString& label, double x, double y,
                                    const QColor& indicator, bool rightSide) {
        const QString elided = painter.fontMetrics().elidedText(label, Qt::ElideMiddle, maxBadgeW - 28);
        const int tw = painter.fontMetrics().horizontalAdvance(elided);
        const double bw = std::min(double(maxBadgeW), double(tw + 28));
        const double bx = rightSide ? (x - bw) : x;
        const QRectF box(bx, y, bw, 30.0);

        QColor bg = tc.baseBg;
        bg.setAlpha(236);
        painter.setPen(QPen(tc.border, 1.0));
        painter.setBrush(bg);
        painter.drawRoundedRect(box, 6.0, 6.0);

        const QRectF bar = rightSide
            ? QRectF(box.right() - 6.0, box.top() + 5.0, 3.0, box.height() - 10.0)
            : QRectF(box.left() + 3.0, box.top() + 5.0, 3.0, box.height() - 10.0);
        painter.setPen(Qt::NoPen);
        painter.setBrush(indicator);
        painter.drawRoundedRect(bar, 1.5, 1.5);

        painter.setPen(tc.primaryText);
        const QRectF textBox = rightSide
            ? box.adjusted(10.0, 0.0, -12.0, 0.0)
            : box.adjusted(12.0, 0.0, -10.0, 0.0);
        painter.drawText(textBox, Qt::AlignVCenter | Qt::AlignLeft, elided);
    };

    const QString leftName = QStringLiteral("主图层：%1").arg(QFileInfo(document_->path()).fileName());
    const QString rightName = QStringLiteral("对比图层：%1").arg(QFileInfo(swipeDocument_->path()).fileName());
    drawLayerBadge(leftName, 14.0, statusBannerVisible ? 52.0 : 14.0, tc.accent, false);
    drawLayerBadge(rightName, double(width()) - 14.0, 14.0, tc.referenceCurve, true);

    painter.restore();
}

void RasterCanvas::drawVectorOverlay(QPainter& painter) const {
    if (vectorPolygons_.empty() || !document_ || !document_->isOpen() || scale_ <= 0.0) {
        return;
    }

    const QRectF viewRect(rect());
    const auto toScreen = [this](const QPolygonF& ring) {
        QPolygonF mapped;
        mapped.reserve(ring.size());
        for (const QPointF& pt : ring) {
            mapped << QPointF(offsetX_ + pt.x() * scale_,
                              offsetY_ + pt.y() * scale_);
        }
        return mapped;
    };

    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    for (const CanvasVectorPolygon& poly : vectorPolygons_) {
        if (poly.exteriorRing.size() < 3) continue;
        const QPolygonF screenExt = toScreen(poly.exteriorRing);
        if (!screenExt.boundingRect().intersects(viewRect)) {
            continue;
        }
        QPainterPath path;
        path.setFillRule(Qt::OddEvenFill);
        path.addPolygon(screenExt);
        path.closeSubpath();
        for (const QPolygonF& hole : poly.interiorRings) {
            if (hole.size() >= 3) {
                path.addPolygon(toScreen(hole));
                path.closeSubpath();
            }
        }

        const QColor stroke = poly.color.isValid()
            ? poly.color
            : defaultThematicClassColor(poly.classId);

        if (fillVectorPolygons_) {
            QColor fill = stroke;
            fill.setAlpha(46);
            painter.fillPath(path, fill);
        }

        painter.setPen(QPen(QColor(0, 0, 0, 130), 2.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);

        painter.setPen(QPen(stroke, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.drawPath(path);
    }

    // 若未开启双图层卷帘对比，则在左上角给出矢量图层叠加状态徽标
    if (!isSwipeActive() && !vectorLayerName_.isEmpty()) {
        const ThemeColors tc = ThemeManager::colorsForPalette(palette());
        QFont badgeFont = painter.font();
        badgeFont.setWeight(QFont::DemiBold);
        badgeFont.setPointSizeF(std::max(8.5, badgeFont.pointSizeF() - 0.5));
        painter.setFont(badgeFont);
        const QString text = QStringLiteral("矢量叠加：%1（%2 图斑）")
                                 .arg(vectorLayerName_)
                                 .arg(vectorPolygons_.size());
        const int maxW = std::max(140, width() - 40);
        const QString elided = painter.fontMetrics().elidedText(text, Qt::ElideMiddle, maxW - 28);
        const double bw = std::min(double(maxW), double(painter.fontMetrics().horizontalAdvance(elided) + 28));
        const QRectF box(14.0, 14.0, bw, 30.0);

        QColor bg = tc.baseBg;
        bg.setAlpha(236);
        painter.setPen(QPen(tc.border, 1.0));
        painter.setBrush(bg);
        painter.drawRoundedRect(box, 6.0, 6.0);

        painter.setPen(Qt::NoPen);
        painter.setBrush(tc.accent);
        painter.drawRoundedRect(QRectF(box.left() + 3.0, box.top() + 5.0, 3.0, box.height() - 10.0), 1.5, 1.5);

        painter.setPen(tc.primaryText);
        painter.drawText(box.adjusted(12.0, 0.0, -10.0, 0.0), Qt::AlignVCenter | Qt::AlignLeft, elided);
    }

    painter.restore();
}

void RasterCanvas::drawThematicLegendCard(QPainter& painter) const {
    if (!showLegendCard_ || legendEntries_.empty()) {
        return;
    }
    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    QFont titleFont = painter.font();
    titleFont.setWeight(QFont::Bold);
    titleFont.setPointSizeF(std::max(9.0, titleFont.pointSizeF() - 0.3));

    QFont rowFont = painter.font();
    rowFont.setWeight(QFont::DemiBold);
    rowFont.setPointSizeF(std::max(8.5, rowFont.pointSizeF() - 0.8));

    QFont metricFont = painter.font();
    metricFont.setWeight(QFont::Normal);
    metricFont.setPointSizeF(std::max(8.0, metricFont.pointSizeF() - 1.0));

    const QString header = legendTitle_.trimmed().isEmpty()
        ? QStringLiteral("专题分类图例")
        : legendTitle_.trimmed();

    const std::size_t shownCount = std::min<std::size_t>(legendEntries_.size(), 8);
    QFontMetrics fmTitle(titleFont);
    QFontMetrics fmRow(rowFont);
    QFontMetrics fmMetric(metricFont);

    int maxNameW = fmTitle.horizontalAdvance(header);
    int maxMetricW = 0;
    QStringList metricTexts;
    metricTexts.reserve(static_cast<int>(shownCount));

    for (std::size_t i = 0; i < shownCount; ++i) {
        const ThematicClassEntry& item = legendEntries_[i];
        maxNameW = std::max(maxNameW, fmRow.horizontalAdvance(item.className));
        QStringList mparts;
        if (item.areaM2 >= 0.0) mparts << formatAreaMetric(item.areaM2);
        if (item.percentage >= 0.0) mparts << QStringLiteral("%1%").arg(item.percentage, 0, 'f', 1);
        const QString mtext = mparts.join(QStringLiteral(" · "));
        maxMetricW = std::max(maxMetricW, fmMetric.horizontalAdvance(mtext));
        metricTexts << mtext;
    }

    const double rowH = 22.0;
    const double cardW = std::clamp(double(maxNameW + maxMetricW + 64), 190.0,
                                    std::max(200.0, width() * 0.46));
    const double cardH = 38.0 + shownCount * rowH + 10.0;
    const QRectF card(std::max(12.0, width() - cardW - 16.0),
                      std::max(12.0, height() - cardH - 16.0),
                      cardW, cardH);

    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(0, 0, 0, 85));
    painter.drawRoundedRect(card.translated(0.0, 2.0), 8.0, 8.0);

    QColor bg = tc.baseBg;
    bg.setAlpha(240);
    painter.setPen(QPen(tc.border, 1.2));
    painter.setBrush(bg);
    painter.drawRoundedRect(card, 8.0, 8.0);

    painter.setFont(titleFont);
    painter.setPen(tc.primaryText);
    const QString elidedHeader = fmTitle.elidedText(header, Qt::ElideRight, int(cardW - 24.0));
    painter.drawText(QRectF(card.left() + 12.0, card.top() + 7.0, cardW - 24.0, 20.0),
                     Qt::AlignLeft | Qt::AlignVCenter, elidedHeader);

    painter.setPen(QPen(tc.border, 1.0));
    painter.drawLine(QPointF(card.left() + 12.0, card.top() + 31.0),
                     QPointF(card.right() - 12.0, card.top() + 31.0));

    for (std::size_t i = 0; i < shownCount; ++i) {
        const ThematicClassEntry& item = legendEntries_[i];
        const double ry = card.top() + 37.0 + i * rowH;

        const QRectF swatch(card.left() + 12.0, ry + 3.5, 16.0, 13.0);
        painter.setPen(QPen(tc.border, 1.0));
        painter.setBrush(item.color.isValid() ? item.color : defaultThematicClassColor(item.classId));
        painter.drawRoundedRect(swatch, 3.0, 3.0);

        const QString& mtext = metricTexts[static_cast<int>(i)];
        const int mw = mtext.isEmpty() ? 0 : (fmMetric.horizontalAdvance(mtext) + 8);

        painter.setFont(rowFont);
        painter.setPen(tc.primaryText);
        const int availNameW = std::max(40, int(cardW - 44.0 - mw));
        const QString elidedName = fmRow.elidedText(item.className, Qt::ElideRight, availNameW);
        painter.drawText(QRectF(card.left() + 34.0, ry, double(availNameW), 20.0),
                         Qt::AlignLeft | Qt::AlignVCenter, elidedName);

        if (!mtext.isEmpty()) {
            painter.setFont(metricFont);
            painter.setPen(tc.secondaryText);
            painter.drawText(QRectF(card.right() - 12.0 - mw, ry, double(mw), 20.0),
                             Qt::AlignRight | Qt::AlignVCenter, mtext);
        }
    }

    painter.restore();
}

bool RasterCanvas::hitSwipeDivider(const QPointF& pos) const {
    if (!isSwipeActive()) {
        return false;
    }
    const double splitX = swipeRatio_ * width();
    const QRectF pill(splitX - 27.0, height() * 0.5 - 16.0, 54.0, 32.0);
    return pill.contains(pos) || std::abs(pos.x() - splitX) <= kSwipeHitTolerancePx;
}

void RasterCanvas::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    painter.fillRect(rect(), tc.canvasBackdrop);

    if (!document_ || !document_->isOpen()) {
        painter.save();
        QFont titleFont = painter.font();
        titleFont.setPointSizeF(titleFont.pointSizeF() + 2.0);
        titleFont.setWeight(QFont::DemiBold);
        painter.setFont(titleFont);
        painter.setPen(tc.primaryText);
        const int cy = height() / 2;
        painter.drawText(QRect(24, cy - 28, std::max(1, width() - 48), 26),
                         Qt::AlignHCenter | Qt::AlignBottom, QStringLiteral("尚未打开遥感影像"));
        QFont subFont = painter.font();
        subFont.setPointSizeF(std::max(9.0, titleFont.pointSizeF() - 2.5));
        subFont.setWeight(QFont::Normal);
        painter.setFont(subFont);
        painter.setPen(tc.secondaryText);
        painter.drawText(QRect(24, cy + 4, std::max(1, width() - 48), 40),
                         Qt::AlignHCenter | Qt::AlignTop | Qt::TextWordWrap,
                         QStringLiteral("点击工具栏「打开」或按 Ctrl+O 载入 GeoTIFF / IMG / ENVI 影像"));
        painter.restore();
        return;
    }

    refreshVisibleTiles();
    syncQueue();
    if (visibleTiles_.empty()) {
        return;
    }

    painter.setRenderHint(QPainter::SmoothPixmapTransform, false);

    int missingCount = 0;
    QString firstError;
    if (isSwipeActive()) {
        const int splitX = std::clamp(int(std::round(swipeRatio_ * width())), 0, width());

        painter.save();
        painter.setClipRect(QRect(0, 0, splitX, height()));
        drawFallbackTilesForLayer(painter, 0);
        drawVisibleTilesForLayer(painter, 0, &missingCount, &firstError);
        painter.restore();

        painter.save();
        painter.setClipRect(QRect(splitX, 0, width() - splitX, height()));
        painter.fillRect(QRect(splitX, 0, width() - splitX, height()), tc.canvasBackdrop);
        drawFallbackTilesForLayer(painter, 1);
        drawVisibleTilesForLayer(painter, 1, &missingCount, &firstError);
        painter.restore();

        drawVectorOverlay(painter);
        const bool bannerVisible = (missingCount > 0 || !firstError.isEmpty());
        drawStatusBanner(painter, missingCount, firstError);
        drawSwipeOverlay(painter, splitX, bannerVisible);
        drawThematicLegendCard(painter);
    } else {
        drawFallbackTilesForLayer(painter, 0);
        drawVisibleTilesForLayer(painter, 0, &missingCount, &firstError);
        drawVectorOverlay(painter);
        drawStatusBanner(painter, missingCount, firstError);
        drawThematicLegendCard(painter);
    }
}

void RasterCanvas::resizeEvent(QResizeEvent*) {
    if (fitMode_) {
        fitToWindow();
    } else {
        clampOffsets();
        update();
    }
}

void RasterCanvas::wheelEvent(QWheelEvent* event) {
    if (event->angleDelta().y() != 0) {
        const double steps = event->angleDelta().y() / kWheelStepDelta;
        zoomAt(event->position(), std::pow(kZoomInFactor, steps));
    }
    event->accept();
}

void RasterCanvas::mousePressEvent(QMouseEvent* event) {
    if (document_ && document_->isOpen() &&
        event->button() == Qt::LeftButton &&
        (event->modifiers() & Qt::ControlModifier) &&
        onPixelClicked) {
        const double x = (event->position().x() - offsetX_) / scale_ - 0.5;
        const double y = (event->position().y() - offsetY_) / scale_ - 0.5;
        if (x >= -0.5 && y >= -0.5 &&
            x < document_->width() - 0.5 && y < document_->height() - 0.5) {
            onPixelClicked(std::clamp(x, 0.0, double(document_->width() - 1)),
                           std::clamp(y, 0.0, double(document_->height() - 1)));
        }
        event->accept();
        return;
    }

    if (event->button() == Qt::LeftButton && hitSwipeDivider(event->position())) {
        draggingSwipe_ = true;
        hoveringSwipe_ = true;
        setCursor(Qt::SplitHCursor);
        update();
        event->accept();
        return;
    }

    if (document_ && document_->isOpen() &&
        (event->button() == Qt::LeftButton || event->button() == Qt::MiddleButton)) {
        dragging_ = true;
        dragLast_ = event->pos();
        lastPixel_ = {kUnsetPixelCoord, kUnsetPixelCoord};
        if (onPixelHovered) {
            onPixelHovered(-1, -1);
        }
        setCursor(Qt::ClosedHandCursor);
        event->accept();
    }
}

void RasterCanvas::mouseMoveEvent(QMouseEvent* event) {
    if (draggingSwipe_) {
        const double nextRatio = event->position().x() / double(std::max(1, width()));
        setSwipeRatio(nextRatio);
        return;
    }

    if (dragging_) {
        const QPoint delta = event->pos() - dragLast_;
        dragLast_ = event->pos();
        offsetX_ += delta.x();
        offsetY_ += delta.y();
        fitMode_ = false;
        clampOffsets();
        update();
        return;
    }

    const bool overDivider = hitSwipeDivider(event->position());
    if (overDivider != hoveringSwipe_) {
        hoveringSwipe_ = overDivider;
        setCursor(hoveringSwipe_ ? Qt::SplitHCursor : Qt::CrossCursor);
        update();
    }
    reportPixel(event->position());
}

void RasterCanvas::mouseReleaseEvent(QMouseEvent* event) {
    if (draggingSwipe_ && event->button() == Qt::LeftButton) {
        draggingSwipe_ = false;
        hoveringSwipe_ = hitSwipeDivider(event->position());
        setCursor(hoveringSwipe_ ? Qt::SplitHCursor : Qt::CrossCursor);
        update();
        reportPixel(event->position());
        return;
    }

    if (dragging_ &&
        (event->button() == Qt::LeftButton || event->button() == Qt::MiddleButton)) {
        dragging_ = false;
        hoveringSwipe_ = hitSwipeDivider(event->position());
        setCursor(hoveringSwipe_ ? Qt::SplitHCursor : Qt::CrossCursor);
        reportPixel(event->position());
    }
}

void RasterCanvas::leaveEvent(QEvent*) {
    if (hoveringSwipe_) {
        hoveringSwipe_ = false;
        update();
    }
    if (onPixelHovered) {
        onPixelHovered(-1, -1);
    }
    lastPixel_ = {kUnsetPixelCoord, kUnsetPixelCoord};
}

void RasterCanvas::reportPixel(const QPointF& point) {
    if (!document_ || !document_->isOpen() || !onPixelHovered) {
        return;
    }
    const QPoint pixel(int(std::floor((point.x() - offsetX_) / scale_)),
                       int(std::floor((point.y() - offsetY_) / scale_)));
    if (pixel == lastPixel_) {
        return;
    }
    lastPixel_ = pixel;
    if (pixel.x() < 0 || pixel.y() < 0 ||
        pixel.x() >= document_->width() || pixel.y() >= document_->height()) {
        onPixelHovered(-1, -1);
    } else {
        onPixelHovered(pixel.x(), pixel.y());
    }
}
