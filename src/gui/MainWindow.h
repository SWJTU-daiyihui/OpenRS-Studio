#pragma once

#include "RasterDocument.h"
#include "RasterFusion.h"
#include "RasterStatistics.h"
#include "ThematicOverlayTypes.h"
#include "ThemeManager.h"

#include <QByteArray>
#include <QList>
#include <QMainWindow>
#include <QRect>
#include <QString>
#include <QStringList>

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

class QAction;
class QComboBox;
class QDockWidget;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressDialog;
class QPushButton;
class QTabWidget;
class QTableWidget;
class QThread;
class QTextEdit;
class QTimer;
class QTreeWidget;
class QTreeWidgetItem;
class RasterCanvas;
class HistogramCanvas;
class SpectralProfileWidget;
struct ClassificationReport;
struct OnnxSegmentationReport;
struct VectorizeReport;

// OpenRS Studio v2.0 桌面遥感定量工作站主窗口：
// 集成异步瓦片视口、双图层卷帘对比、实时像元光谱曲线、ONNX Runtime 重叠滑窗 AI 解译、
// GDAL/OGR 图斑矢量化与画布边界叠加、300-DPI 出版级专题制图及声明式 JSON 批处理流水线。
class MainWindow final : public QMainWindow {
public:
    MainWindow();
    ~MainWindow() override;

    bool loadRaster(const QString& path, bool showDialog = true);
    bool setSwipeRaster(const QString& path, double ratio = 0.5, bool showDialog = true);
    void clearSwipeRaster();

    bool loadVectorOverlay(const QString& vectorPath, bool showDialog = true);
    void clearVectorOverlayFromUi();
    void setThematicLegendVisible(bool visible);
    bool exportCartographicMapToFile(const QString& outputPath,
                                     const QString& customTitle = QString(),
                                     bool showDialog = false);

    void setThemeMode(ThemeMode mode);
    void toggleThemeMode();

    void setRgbMode(bool enabled);
    void showMetadataPanel();
    void showSpectralPanel();
    void waitForMetadataThread();
    bool smokeCheck();

private:
    void refreshBandControls();
    void refreshDisplay();

    void startMetadataLoad();
    void populateMetadata(const std::vector<MetadataNode>& nodes);
    void filterMetadata(const QString& query);

    void showPixel(int x, int y);
    void sampleInitialSpectralProfile();
    void updateSpectralProfile(int x, int y, const std::vector<double>& values, bool autoSampled);
    void syncSpectralPanelUi();

    void refreshSwipeCombo();
    void toggleSwipeFromMenu(bool checked);
    void ensureRasterListedInTree(const QString& path, const RasterDocument& doc);

    void refreshThematicLegend();
    void runAiSemanticSegmentation();
    void showAiSegmentationReport(const OnnxSegmentationReport& report);
    void runRasterVectorize();
    void promptLoadVectorOverlay();
    void showVectorizeReport(const VectorizeReport& report, const QString& title);
    void openCartographicComposer();
    void openPipelineRunner();

    void showAboutDiagnosticsDialog();

    void exportRaster();
    void computeArithmetic();
    void enhanceImage(int initialMethod = 0);
    void correctRadiometryImage(int initialMethod = 0);
    void processGeometry(int initialTab = 0);

    void runSegmentation(int initialMethod = 0);
    void runHarris();
    void runHough();
    void runGlcm();
    void runChangeDetection(int initialMethod = 2);

    void runKMeansClassification();
    void runIsodataClassification();
    void runGmmClassification();
    void runMaximumLikelihoodClassification();
    void runClassificationEvaluation();
    void showClassificationResult(const ClassificationReport& report, const QString& title);

    void runFusion();
    void compareFusionMethods();
    void evaluateFusionResult();
    void exportFusionResult();
    void showFusionMetrics(const FusionReport& report, const QString& title);
    void showFusionStatus(const QString& title, const QString& message);
    void showFusionComparisonTable(const QString& csvPath, const QString& title,
                                   const QStringList& failures = QStringList());
    void exportFusionMetrics();
    void loadProcessingResult(const QString& path, const QString& summary, const QString& source);

    void buildDisplayOverviews();
    void calculateStatistics(bool showDialog = true);
    void applyStatistics(RasterStatistics result);
    void showHistogram(int bandIndex);

    void createCanvas();
    QList<QDockWidget*> createDocks();
    void createMenus(const QList<QDockWidget*>& panelDocks);
    void createToolBar();
    void connectUiSignals();

    void resetStatisticsForNewRaster();
    void selectRasterInTree(const QString& path);
    void removeRasterItem(QTreeWidgetItem* item);
    void removeSelectedRaster();
    void removeOtherRasters(QTreeWidgetItem* keepItem);
    void clearAllRasters();
    void closeActiveRasterFromMenu();
    void closeCurrentRaster();
    void updateDataPanelButtons();
    void showDataTreeContextMenu(const QPoint& pos);
    void resetMetadataView();
    void queueMetadataLoad(std::uint64_t generation);
    void reportRasterLoaded(const QString& path);

    struct MetadataJob;
    void readMetadataJob(const std::shared_ptr<MetadataJob>& job);
    void applyMetadataJob(const std::shared_ptr<MetadataJob>& job);

    struct OverviewJob;
    bool chooseOverviewResampling(QByteArray* resampling);
    void startOverviewJob(const QByteArray& resampling);
    void updateOverviewProgress(const std::shared_ptr<OverviewJob>& job);
    static void buildOverviewCache(const std::shared_ptr<OverviewJob>& job);
    void finishOverviewJob(const std::shared_ptr<OverviewJob>& job);
    void clearOverviewUi();
    void applyBuiltOverviews(const std::shared_ptr<OverviewJob>& job);

    QStringList formatStatisticsText() const;
    void updateHistogramBandCombo();

    bool checkWindowRendering(const QRect& source);
    bool readCenterPixelValues(std::vector<double>* values);
    bool checkGeoTiffRoundTrip(const std::vector<double>& values);
    void waitForStatisticsThread();

    RasterDocument document_;
    RasterDocument swipeDocument_;
    RasterCanvas* canvas_ = nullptr;

    QDockWidget* dataDock_ = nullptr;
    QTreeWidget* tree_ = nullptr;
    QPushButton* removeRasterButton_ = nullptr;
    QPushButton* clearRastersButton_ = nullptr;
    QAction* closeRasterAction_ = nullptr;

    QTreeWidget* info_ = nullptr;
    QLineEdit* metadataSearch_ = nullptr;
    QDockWidget* infoDock_ = nullptr;

    QDockWidget* spectralDock_ = nullptr;
    QLabel* spectralSummaryLabel_ = nullptr;
    QPushButton* lockSpectralRefButton_ = nullptr;
    QPushButton* clearSpectralRefButton_ = nullptr;
    SpectralProfileWidget* spectralProfile_ = nullptr;
    QTableWidget* spectralTable_ = nullptr;

    QTextEdit* log_ = nullptr;
    QTextEdit* statsInfo_ = nullptr;
    HistogramCanvas* histogram_ = nullptr;
    QDockWidget* statsDock_ = nullptr;
    QPushButton* calculateButton_ = nullptr;
    QThread* statsThread_ = nullptr;

    std::shared_ptr<OverviewJob> overviewJob_;
    QThread* overviewThread_ = nullptr;
    QTimer* overviewProgressTimer_ = nullptr;
    QProgressDialog* overviewProgressDialog_ = nullptr;
    QAction* overviewAction_ = nullptr;

    std::atomic<std::uint64_t> metadataGeneration_{0};
    QThread* metadataThread_ = nullptr;
    QString pendingMetadataPath_;
    std::uint64_t pendingMetadataGeneration_ = 0;

    QComboBox* mode_ = nullptr;
    QComboBox* grayBand_ = nullptr;
    QComboBox* redChannel_ = nullptr;
    QComboBox* greenChannel_ = nullptr;
    QComboBox* blueChannel_ = nullptr;
    QComboBox* histogramBand_ = nullptr;

    QComboBox* swipeCombo_ = nullptr;
    QAction* swipeToggleAction_ = nullptr;
    QAction* clearVectorAction_ = nullptr;
    QAction* vectorFillAction_ = nullptr;
    QAction* showLegendAction_ = nullptr;
    QAction* lightThemeAction_ = nullptr;
    QAction* darkThemeAction_ = nullptr;
    QAction* themeToggleAction_ = nullptr;

    QString activeVectorOverlayPath_;
    std::vector<ThematicClassEntry> vectorLegendEntries_;

    RasterStatistics statistics_;
    bool statisticsReady_ = false;

    QDockWidget* fusionDock_ = nullptr;
    QLabel* fusionTitle_ = nullptr;
    QTableWidget* fusionMetrics_ = nullptr;
    QString fusionMsPath_;
    QString fusionPanPath_;
    QString fusionOutputPath_;
    FusionReport lastFusionReport_;
    QString lastFusionReportTitle_;

    QDockWidget* classificationDock_ = nullptr;
    QLabel* classificationTitle_ = nullptr;
    QTabWidget* classificationTabs_ = nullptr;
};
