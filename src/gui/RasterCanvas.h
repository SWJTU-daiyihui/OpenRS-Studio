#pragma once

#include "RasterDocument.h"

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
// 独立后台工作线程异步瓦片渲染、64 MB / 256 块双预算 LRU 瓦片缓存，以及双图层卷帘对比（Swipe Split-View）。
class RasterCanvas final : public QWidget {
public:
    explicit RasterCanvas(QWidget* parent = nullptr);
    ~RasterCanvas() override;

    // 绑定主显示影像文档（非拥有指针，由主窗口管理生命周期）。
    void setDocument(RasterDocument* document);
    // 绑定卷帘对比副图层影像文档（传入 nullptr 关闭双图层卷帘对比）。
    void setSwipeDocument(RasterDocument* swipeDocument);
    bool isSwipeActive() const;

    // 设置或读取卷帘分割线水平比例（限制在 [0.05, 0.95]）。
    void setSwipeRatio(double ratio);
    double swipeRatio() const { return swipeRatio_; }

    // 切换显示模式（灰度 / RGB 合成 / 伪彩色）及 1 起始波段组合。
    void setDisplay(DisplayMode display, const std::array<int, 3>& bands);
    // 自适应窗口完整居中显示整幅影像。
    void fitToWindow();
    // 以画布中心为锚点切换到 1:1 原始像元比例。
    void actualSize();
    // 以画布中心为锚点放大（1.25×）或缩小（0.8×）。
    void zoomIn();
    void zoomOut();
    // 判断当前可见视口内主图层（及激活状态下的卷帘对比图层）所有瓦片是否均已就绪。
    bool isCurrentViewComplete() const;

    // 鼠标悬停像元变化回调（0 起始列/行；移出影像或拖拽时上报 (-1, -1)）。
    std::function<void(int, int)> onPixelHovered;
    // Ctrl+左击采集控制点回调（首像元中心为 (0, 0)）。
    std::function<void(double, double)> onPixelClicked;
    // 拖动卷帘分割条时的比例变化回调。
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
        double scaleX = 1.0;                     // 水平投影比例（屏幕像素 / 源像元）
        double scaleY = 1.0;                     // 垂直投影比例（屏幕像素 / 源像元）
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
