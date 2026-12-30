#pragma once

#include "RasterDocument.h"
#include "ThematicOverlayTypes.h"

#include <QImage>
#include <QPoint>
#include <QPointF>
#include <QRect>
#include <QSize>
#include <QString>
#include <QWidget>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

class QPainter;

// 交互式遥感影像视口画布：
// 支持屏幕坐标与源像元坐标双向变换、滚轮锚点缩放与拖拽漫游、256×256 固定源格网分块、
// 独立后台工作线程异步瓦片渲染、64 MB / 256 块双预算 LRU 瓦片缓存、双图层卷帘对比（Swipe Split-View）、
// 实时 OGR 矢量多边形图斑边界叠加及画布内嵌专题分类图例卡片。
class RasterCanvas final : public QWidget {
public:
    explicit RasterCanvas(QWidget* parent = nullptr);
    ~RasterCanvas() override;

    void setDocument(RasterDocument* document);
    void setSwipeDocument(RasterDocument* swipeDocument);
    bool isSwipeActive() const;

    void setSwipeRatio(double ratio);
    double swipeRatio() const { return swipeRatio_; }

    void setDisplay(DisplayMode display, const std::array<int, 3>& bands);
    DisplayMode displayMode() const { return display_; }
    std::array<int, 3> displayBands() const { return bands_; }

    // 矢量多边形边界叠加控制
    void setVectorOverlay(std::vector<CanvasVectorPolygon> polygons,
                          const QString& layerName = QString());
    void clearVectorOverlay();
    bool hasVectorOverlay() const { return !vectorPolygons_.empty(); }
    const std::vector<CanvasVectorPolygon>& vectorOverlay() const { return vectorPolygons_; }
    QString vectorOverlayName() const { return vectorLayerName_; }
    void setVectorFillEnabled(bool enabled);
    bool isVectorFillEnabled() const { return fillVectorPolygons_; }

    // 画布右下角专题分类图例卡片控制
    void setThematicLegend(std::vector<ThematicClassEntry> entries,
                           const QString& title = QString());
    void clearThematicLegend();
    void setLegendVisible(bool visible);
    bool isLegendVisible() const { return showLegendCard_; }
    const std::vector<ThematicClassEntry>& thematicLegend() const { return legendEntries_; }

    void fitToWindow();
    void actualSize();
    void zoomIn();
    void zoomOut();
    bool isCurrentViewComplete() const;

    std::function<void(int, int)> onPixelHovered;
    std::function<void(double, double)> onPixelClicked;
    std::function<void(double)> onSwipeRatioChanged;

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;

private:
    struct TileKey {
        int layerIndex = 0;                      // 0 = 主图层，1 = 卷帘对比图层
        QString path;                            // 影像文件路径
        QRect source;                            // 源影像像元窗口（0 起始）
        QSize output;                            // 目标瓦片像素尺寸
        std::array<int, 3> bands{};              // 1 起始波段组合
        DisplayMode display = DisplayMode::Gray; // 渲染显示模式
        double scaleX = 1.0;                     // 水平投影比例
        double scaleY = 1.0;                     // 垂直投影比例
        std::uint64_t generation = 0;            // 图层会话代数
    };

    struct TileRequest {
        TileKey key;
        std::uint64_t serial = 0;
    };

    struct CachedTile {
        TileKey key;
        QImage image;
        std::size_t bytes = 0;
        std::uint64_t lastUsed = 0;
    };

    struct FailedTile {
        TileKey key;
        QString error;
    };

    static bool sameTile(const TileKey& left, const TileKey& right);
    static bool sameTileList(const std::vector<TileKey>& left, const std::vector<TileKey>& right);

    std::pair<DisplayMode, std::array<int, 3>> effectiveLayerDisplay(int layerIndex) const;
    void layerScales(int layerIndex, double* scaleX, double* scaleY) const;
    std::vector<TileKey> visibleTilesForLayer(int layerIndex) const;
    std::vector<TileKey> currentVisibleTiles() const;

    void syncQueue();
    void receiveTile(const TileRequest& request, QImage image, QString error);
    void renderLoop();
    CachedTile* findCachedTile(const TileKey& key);
    const FailedTile* findFailedTile(const TileKey& key) const;
    bool isVisibleTile(const TileKey& key) const;
    void insertCachedTile(TileKey key, QImage image);
    void trimCache();
    void drawTile(QPainter& painter, const TileKey& key, const QImage& image,
                  bool clearPlaceholder = false) const;

    void refreshVisibleTiles();
    double bestFallbackScaleX(int layerIndex) const;
    void drawFallbackTilesForLayer(QPainter& painter, int layerIndex);
    void drawVisibleTilesForLayer(QPainter& painter, int layerIndex,
                                  int* missingCount, QString* firstError);
    void drawStatusBanner(QPainter& painter, int missingCount, const QString& firstError) const;
    void drawSwipeOverlay(QPainter& painter, int splitX, bool statusBannerVisible) const;
    void drawVectorOverlay(QPainter& painter) const;
    void drawThematicLegendCard(QPainter& painter) const;
    bool hitSwipeDivider(const QPointF& pos) const;

    std::optional<TileRequest> takeNextRequest();
    static void renderTile(RasterDocument* workerDocument, QString* openedPath,
                           std::uint64_t* openedGeneration, const TileRequest& request,
                           QImage* image, QString* error);
    bool deliverTile(TileRequest request, QImage image, QString error);

    void zoomAt(const QPointF& anchor, double factor);
    void clampOffsets();
    void reportPixel(const QPointF& point);

    RasterDocument* document_ = nullptr;
    RasterDocument* swipeDocument_ = nullptr;
    std::array<int, 3> bands_{1, 1, 1};
    DisplayMode display_ = DisplayMode::Gray;

    bool fitMode_ = true;
    bool dragging_ = false;
    bool draggingSwipe_ = false;
    bool hoveringSwipe_ = false;
    double swipeRatio_ = 0.5;

    std::vector<CanvasVectorPolygon> vectorPolygons_;
    QString vectorLayerName_;
    bool fillVectorPolygons_ = true;

    std::vector<ThematicClassEntry> legendEntries_;
    QString legendTitle_;
    bool showLegendCard_ = false;

    double scale_ = 1.0;
    double offsetX_ = 0.0;
    double offsetY_ = 0.0;
    QPoint dragLast_;
    QPoint lastPixel_{-2, -2};

    std::vector<CachedTile> cache_;
    std::size_t cacheBytes_ = 0;
    std::uint64_t cacheClock_ = 0;
    std::vector<FailedTile> failedTiles_;
    std::vector<TileKey> visibleTiles_;
    std::uint64_t documentGeneration_ = 0;
    std::uint64_t swipeGeneration_ = 0;
    std::uint64_t viewSerial_ = 0;

    std::thread renderThread_;
    std::mutex requestMutex_;
    std::condition_variable requestReady_;
    std::deque<TileRequest> pendingTiles_;
    std::optional<TileRequest> inFlightTile_;
    std::vector<TileKey> deliveringTiles_;
    bool stopping_ = false;
};
