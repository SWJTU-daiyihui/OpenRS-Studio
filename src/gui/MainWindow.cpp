#include "MainWindow.h"
#include "AiInferenceDialog.h"
#include "CartographicComposer.h"
#include "ClassificationDialogs.h"
#include "FeatureDialogs.h"
#include "FusionDialog.h"
#include "GeometryDialog.h"
#include "PipelineDialog.h"
#include "PipelineEngine.h"
#include "ProcessingDialogs.h"
#include "RasterAiInference.h"
#include "RasterCanvas.h"
#include "RasterClassification.h"
#include "RasterVectorize.h"
#include "SpectralProfileWidget.h"
#include "ThemeManager.h"
#include "VectorizeDialog.h"

#include <QMap>

#include <QAbstractItemView>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QByteArray>
#include <QClipboard>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDockWidget>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPainter>
#include <QProgressDialog>
#include <QPushButton>
#include <QSaveFile>
#include <QShortcut>
#include <QSignalBlocker>
#include <QStatusBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QToolBar>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <cpl_conv.h>
#include <cpl_error.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>
#include <ogr_srs_api.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>

namespace {

constexpr const char* kSelectSwipeSentinel = "__OPENRS_SELECT_SWIPE__";

struct GdalDatasetCloser {
    void operator()(GDALDataset* dataset) const noexcept {
        if (dataset) GDALClose(dataset);
    }
};

QString overviewGdalError(const QString& fallback) {
    const char* message = CPLGetLastErrorMsg();
    return message && *message ? QString::fromUtf8(message) : fallback;
}

bool isSameRasterPath(const QString& lhs, const QString& rhs) {
    if (lhs.isEmpty() || rhs.isEmpty()) return false;
    return QDir::cleanPath(QFileInfo(lhs).absoluteFilePath())
               .compare(QDir::cleanPath(QFileInfo(rhs).absoluteFilePath()), Qt::CaseInsensitive) == 0;
}

int detectOpenMpThreads() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return std::max(1, QThread::idealThreadCount());
#endif
}

QString openMpStatusSummary() {
#ifdef _OPENMP
    return QStringLiteral("OpenMP 已启用（最大 %1 线程）").arg(omp_get_max_threads());
#else
    return QStringLiteral("多核并行（硬件并发 %1 线程）").arg(std::max(1, QThread::idealThreadCount()));
#endif
}

QString projStatusSummary() {
    int major = 0, minor = 0, patch = 0;
    OSRGetPROJVersion(&major, &minor, &patch);
    OGRSpatialReference srs;
    const bool epsgOk = (srs.importFromEPSG(4326) == OGRERR_NONE);
    const char* projData = CPLGetConfigOption("PROJ_DATA", nullptr);
    const QString projPath = (projData && *projData)
        ? QString::fromUtf8(projData)
        : qEnvironmentVariable("PROJ_DATA");
    QString status = QStringLiteral("PROJ %1.%2.%3（EPSG:4326 数据库%4）")
                         .arg(major).arg(minor).arg(patch)
                         .arg(epsgOk ? QStringLiteral("就绪") : QStringLiteral("未就绪"));
    if (!projPath.isEmpty()) {
        status += QStringLiteral(" | PROJ_DATA=%1").arg(projPath);
    }
    return status;
}

std::vector<int> overviewLevels(int longestSide) {
    std::vector<int> levels;
    for (int factor = 2; factor > 0 && factor < longestSide;) {
        levels.push_back(factor);
        if (longestSide / factor <= 512 || factor > longestSide / 2) break;
        factor *= 2;
    }
    return levels;
}

int countBandsWithOverviews(GDALDataset* dataset) {
    int count = 0;
    const int datasetBandCount = dataset->GetRasterCount();
    for (int bandIndex = 1; bandIndex <= datasetBandCount; ++bandIndex) {
        GDALRasterBand* band = dataset->GetRasterBand(bandIndex);
        if (band && band->GetOverviewCount() > 0) ++count;
    }
    return count;
}

bool overviewBandsSufficient(GDALDataset* dataset, std::size_t expectedLevelCount) {
    for (int bandIndex = 1; bandIndex <= dataset->GetRasterCount(); ++bandIndex) {
        GDALRasterBand* band = dataset->GetRasterBand(bandIndex);
        if (!band || band->GetOverviewCount() < static_cast<int>(expectedLevelCount)) return false;
    }
    return true;
}

std::unique_ptr<GDALDataset, GdalDatasetCloser> openReadOnlyDataset(const QByteArray& encodedPath) {
    return std::unique_ptr<GDALDataset, GdalDatasetCloser>(
        static_cast<GDALDataset*>(GDALOpenEx(encodedPath.constData(),
            GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)));
}

QStringList formatMatrixRows(const std::vector<std::vector<double>>& matrix) {
    QStringList rows;
    for (size_t i = 0; i < matrix.size(); ++i) {
        QStringList cells;
        cells << QString("%1").arg(QString("B%1").arg(i + 1), 6);
        for (double value : matrix[i]) cells << QString("%1").arg(value, 11, 'g', 5);
        rows << cells.join(" ");
    }
    return rows;
}

struct FusionJob {
    std::atomic<int> progress{0};
    std::atomic<bool> cancel{false};
    bool ok = false;
    QString error;
    QString comparisonReport;
    QStringList failures;
    QStringList outcomes;
    FusionReport report;
};

FusionOptions comparisonOptions(FusionMethod method) {
    FusionOptions options;
    options.method = method;
    options.resampling = FusionResampling::Bilinear;
    options.redBand = 3;
    options.greenBand = 2;
    options.blueBand = 1;
    options.matchHistogram = fusionDefaultHistogramMatch(method);
    options.diffusionRadius = 2;
    options.diffusionSigma = 0.0;
    options.stretchOutput = false;
    return options;
}

bool runFusionWithProgress(QWidget* parent, const QString& msPath, const QString& panPath,
                           const QString& output, const FusionOptions& options,
                           FusionReport* report, QString* error) {
    auto job = std::make_shared<FusionJob>();
    QProgressDialog progress(QStringLiteral("正在融合影像…"), QStringLiteral("取消"), 0, 1000, parent);
    progress.setWindowTitle(QStringLiteral("多源影像融合"));
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);
    progress.setValue(0);
    QThread* thread = QThread::create([job, msPath, panPath, output, options] {
        try {
            job->ok = fuseImages(msPath, panPath, output, options, &job->report, &job->error,
                [job](double value) {
                    job->progress.store(int(std::clamp(value, 0.0, 1.0) * 1000.0));
                    return !job->cancel.load();
                });
        } catch (const std::exception& exception) {
            job->ok = false;
            job->error = QStringLiteral("融合异常：%1").arg(QString::fromUtf8(exception.what()));
        }
    });
    QObject* context = parent ? static_cast<QObject*>(parent) : static_cast<QObject*>(&progress);
    QObject::connect(&progress, &QProgressDialog::canceled, context, [job] { job->cancel.store(true); });
    QObject::connect(thread, &QThread::finished, &progress, &QDialog::accept, Qt::QueuedConnection);
    QTimer timer;
    timer.setInterval(80);
    QObject::connect(&timer, &QTimer::timeout, &progress, [&progress, thread, job] {
        progress.setValue(job->progress.load());
        if (job->cancel.load()) progress.setLabelText(QStringLiteral("正在取消，请等待当前融合步骤结束…"));
        if (!thread->isRunning()) progress.accept();
    });
    timer.start();
    thread->start();
    while (thread->isRunning()) progress.exec();
    thread->wait();
    delete thread;
    if (!job->ok) {
        if (error) *error = job->error.isEmpty() ? QStringLiteral("融合已取消。") : job->error;
        return false;
    }
    if (error) error->clear();
    if (!QFileInfo::exists(output)) {
        if (error) *error = QStringLiteral("融合结束但没有找到输出文件：%1").arg(output);
        return false;
    }
    if (report) *report = job->report;
    return true;
}

bool runFusionComparisonWithProgress(QWidget* parent, const QString& msPath, const QString& panPath,
                                     const QString& outputDirectory, QString* csvPath,
                                     QString* compareReport, QStringList* failures,
                                     QStringList* outcomes, QString* error) {
    const QVector<FusionMethod> methods = fusionComparisonMethods();
    const QStringList targets = fusionComparisonTargets(msPath, outputDirectory);
    const QString reportPath = fusionComparisonCsvPath(outputDirectory);
    if (targets.size() != methods.size()) {
        if (error) *error = QStringLiteral("对比方法的数量与目标文件数量不一致。");
        return false;
    }
    auto job = std::make_shared<FusionJob>();
    QProgressDialog progress(QStringLiteral("正在执行六方法全色锐化对比…"), QStringLiteral("取消"), 0, 1000, parent);
    progress.setWindowTitle(QStringLiteral("六方法全色锐化对比"));
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);
    progress.setValue(0);
    QThread* thread = QThread::create([job, msPath, panPath, methods, targets, reportPath] {
        try {
            const int span = 900 / int(methods.size());
            QStringList fused;
            QVector<FusionMethod> succeeded;
            for (int index = 0; index < methods.size(); ++index) {
                if (job->cancel.load()) {
                    job->error = QStringLiteral("已取消；已完成 %1/%2 种方法。")
                        .arg(index).arg(methods.size());
                    return;
                }
                const int base = index * span;
                FusionReport report;
                QString failure;
                bool done = false;
                try {
                    done = fuseImages(msPath, panPath, targets.at(index),
                        comparisonOptions(methods.at(index)), &report, &failure,
                        [job, base, span](double value) {
                            job->progress.store(base + int(std::clamp(value, 0.0, 1.0) * span));
                            return !job->cancel.load();
                        });
                } catch (const std::exception& exception) {
                    failure = QStringLiteral("异常：%1").arg(QString::fromUtf8(exception.what()));
                }
                if (!done) {
                    job->failures << QStringLiteral("%1：%2").arg(fusionMethodName(methods.at(index)),
                        failure.isEmpty() ? QStringLiteral("未给出原因") : failure);
                    job->outcomes << QStringLiteral("%1：失败（%2）").arg(fusionMethodName(methods.at(index)),
                        failure.isEmpty() ? QStringLiteral("未给出原因") : failure);
                    continue;
                }
                fused << targets.at(index);
                succeeded << methods.at(index);
                job->outcomes << QStringLiteral("%1：已写出 %2").arg(fusionMethodName(methods.at(index)),
                    QFileInfo(targets.at(index)).fileName());
            }
            if (job->cancel.load()) {
                job->error = QStringLiteral("已取消；未写出对比指标表。");
                return;
            }
            if (fused.isEmpty()) {
                job->error = QStringLiteral("六种方法都没有成功，未写出指标表：\n")
                    + job->failures.join(QStringLiteral("\n"));
                return;
            }
            job->progress.store(940);
            QString report;
            job->ok = compareFusion(msPath, panPath, fused, succeeded, reportPath, &report, &job->error);
            job->comparisonReport = report;
            if (job->ok) job->progress.store(1000);
        } catch (const std::exception& exception) {
            job->ok = false;
            job->error = QStringLiteral("对比异常：%1").arg(QString::fromUtf8(exception.what()));
        }
    });
    QObject* context = parent ? static_cast<QObject*>(parent) : static_cast<QObject*>(&progress);
    QObject::connect(&progress, &QProgressDialog::canceled, context, [job] { job->cancel.store(true); });
    QObject::connect(thread, &QThread::finished, &progress, &QDialog::accept, Qt::QueuedConnection);
    QTimer timer;
    timer.setInterval(80);
    QObject::connect(&timer, &QTimer::timeout, &progress, [&progress, thread, job] {
        progress.setValue(job->progress.load());
        if (job->cancel.load()) progress.setLabelText(QStringLiteral("正在取消，请等待当前融合步骤结束…"));
        if (!thread->isRunning()) progress.accept();
    });
    timer.start();
    thread->start();
    while (thread->isRunning()) progress.exec();
    thread->wait();
    delete thread;
    if (failures) *failures = job->failures;
    if (outcomes) *outcomes = job->outcomes;
    if (!job->ok) {
        QFile::remove(reportPath);
        if (error) *error = job->error.isEmpty() ? QStringLiteral("对比已取消。") : job->error;
        return false;
    }
    if (!QFileInfo::exists(reportPath)) {
        if (error) *error = QStringLiteral("对比结束但没有找到指标表：%1").arg(reportPath);
        return false;
    }
    if (error) error->clear();
    if (csvPath) *csvPath = reportPath;
    if (compareReport) *compareReport = job->comparisonReport;
    return true;
}

} // namespace

// 主题感知 256 桶波段直方图绘制控件：使用 palette() 语义颜色适配浅色与深色工作站主题。
class HistogramCanvas final : public QWidget {
public:
    explicit HistogramCanvas(QWidget* parent = nullptr) : QWidget(parent) { setMinimumHeight(190); }
    void setBand(const BandStatistics* band, const QString& title) {
        ready_ = band != nullptr;
        if (band) band_ = *band;
        title_ = title;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        const ThemeColors tc = ThemeManager::colorsForPalette(palette());

        const QRectF card = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
        painter.setPen(QPen(tc.border, 1.0));
        painter.setBrush(tc.baseBg);
        painter.drawRoundedRect(card, 6.0, 6.0);
        if (!ready_) {
            painter.setPen(tc.secondaryText);
            painter.drawText(rect().adjusted(16, 0, -16, 0), Qt::AlignCenter | Qt::TextWordWrap,
                             QStringLiteral("点击上方按钮计算统计量后，在此显示 256 桶波段直方图"));
            return;
        }
        QFont titleFont = painter.font();
        titleFont.setWeight(QFont::DemiBold);
        painter.setFont(titleFont);
        painter.setPen(tc.primaryText);
        painter.drawText(QRect(14, 10, width() - 140, 20), Qt::AlignLeft | Qt::AlignVCenter, title_);

        const auto peak = *std::max_element(band_.histogram.begin(), band_.histogram.end());
        QFont captionFont = painter.font();
        captionFont.setWeight(QFont::Normal);
        captionFont.setPointSizeF(std::max(8.5, captionFont.pointSizeF() - 1.0));
        painter.setFont(captionFont);
        painter.setPen(tc.secondaryText);
        painter.drawText(QRect(width() - 132, 10, 118, 20), Qt::AlignRight | Qt::AlignVCenter,
                         QStringLiteral("峰值 %1").arg(peak));

        const QRect plot(16, 38, std::max(1, width() - 32), std::max(1, height() - 66));
        painter.setRenderHint(QPainter::Antialiasing, false);
        painter.setPen(tc.subtleGrid);
        for (int k = 1; k <= 3; ++k) {
            const int gy = plot.bottom() - int(plot.height() * (k * 0.25));
            painter.drawLine(plot.left(), gy, plot.right(), gy);
        }
        if (peak > 0) {
            const double step = double(plot.width()) / 256.0;
            const int barWidth = std::max(1, int(std::ceil(step)));
            for (int i = 0; i < 256; ++i) {
                if (band_.histogram[i] == 0) continue;
                const int x = plot.left() + int(i * step);
                const int bar = std::max(1, int(double(band_.histogram[i]) / peak * (plot.height() - 2)));
                painter.fillRect(QRect(x, plot.bottom() - bar, barWidth, bar), tc.accent);
            }
        }
        painter.setPen(tc.border);
        painter.drawLine(plot.bottomLeft(), plot.bottomRight());
        painter.setPen(tc.secondaryText);
        painter.drawText(QRect(plot.left(), plot.bottom() + 5, plot.width() / 2, 18),
                         Qt::AlignLeft | Qt::AlignVCenter, QString::number(band_.min, 'g', 6));
        painter.drawText(QRect(plot.center().x(), plot.bottom() + 5, plot.width() / 2, 18),
                         Qt::AlignRight | Qt::AlignVCenter, QString::number(band_.max, 'g', 6));
    }

private:
    BandStatistics band_;
    QString title_;
    bool ready_ = false;
};

struct MainWindow::OverviewJob {
    QString path;
    QString error;
    QByteArray resampling;
    std::vector<int> levels;
    std::uint64_t generation = 0;
    std::atomic<int> progress{0};
    std::atomic<bool> cancel{false};
    bool alreadyHasOverviews = false;
    bool partialOverviews = false;
    bool sidecarConflict = false;
    bool cancelled = false;
    bool succeeded = false;
};

struct MainWindow::MetadataJob {
    QString path;
    QString error;
    std::vector<MetadataNode> nodes;
    std::uint64_t generation = 0;
};

MainWindow::MainWindow() {
    setWindowTitle(QStringLiteral("OpenRS Studio — 遥感影像处理与定量分析工作站"));
    resize(1440, 900);

    createCanvas();
    const QList<QDockWidget*> panelDocks = createDocks();
    createMenus(panelDocks);
    createToolBar();
    connectUiSignals();

    refreshBandControls();
    refreshSwipeCombo();
    updateDataPanelButtons();
    syncSpectralPanelUi();

    if (dataDock_ && infoDock_) {
        resizeDocks({dataDock_, infoDock_}, {245, 415}, Qt::Horizontal);
    }
}

void MainWindow::createCanvas() {
    canvas_ = new RasterCanvas(this);
    canvas_->onPixelHovered = [this](int x, int y) { showPixel(x, y); };
    setCentralWidget(canvas_);
}

QList<QDockWidget*> MainWindow::createDocks() {
    // 1. 左侧数据管理面板
    tree_ = new QTreeWidget;
    tree_->setHeaderLabel(QStringLiteral("影像图层与波段"));
    tree_->setAlternatingRowColors(true);
    tree_->setUniformRowHeights(true);
    tree_->setIndentation(16);
    tree_->setContextMenuPolicy(Qt::CustomContextMenu);
    auto* dataPanel = new QWidget;
    auto* dataLayout = new QVBoxLayout(dataPanel);
    dataLayout->setContentsMargins(10, 10, 10, 10);
    dataLayout->setSpacing(6);
    auto* dataHint = new QLabel(QStringLiteral("双击切换主图层；右键设为卷帘对比或移除"));
    dataHint->setProperty("role", QStringLiteral("hint"));
    dataLayout->addWidget(dataHint);
    dataLayout->addWidget(tree_, 1);
    auto* dataActions = new QHBoxLayout;
    dataActions->setContentsMargins(0, 0, 0, 0);
    dataActions->setSpacing(6);
    removeRasterButton_ = new QPushButton(QStringLiteral("移除影像"));
    removeRasterButton_->setObjectName("removeRasterButton");
    removeRasterButton_->setToolTip(QStringLiteral("从左侧列表移除选中影像（不删除磁盘源文件，快捷键 Delete）"));
    removeRasterButton_->setEnabled(false);
    clearRastersButton_ = new QPushButton(QStringLiteral("清空列表"));
    clearRastersButton_->setObjectName("clearRastersButton");
    clearRastersButton_->setToolTip(QStringLiteral("清空左侧影像列表（不删除磁盘源文件）"));
    clearRastersButton_->setEnabled(false);
    dataActions->addWidget(removeRasterButton_, 1);
    dataActions->addWidget(clearRastersButton_, 1);
    dataLayout->addLayout(dataActions);
    dataDock_ = new QDockWidget(QStringLiteral("数据管理"), this);
    dataDock_->setObjectName("dataDock");
    dataDock_->setWidget(dataPanel);
    addDockWidget(Qt::LeftDockWidgetArea, dataDock_);
    dataDock_->setMinimumWidth(235);

    // 2. 右侧影像元数据面板
    auto* infoPanel = new QWidget;
    auto* infoLayout = new QVBoxLayout(infoPanel);
    infoLayout->setContentsMargins(12, 10, 12, 12);
    infoLayout->setSpacing(8);
    auto* hint = new QLabel(QStringLiteral("按类别浏览空间参考与波段属性；双击字段查看完整内容"));
    hint->setProperty("role", QStringLiteral("hint"));
    infoLayout->addWidget(hint);
    metadataSearch_ = new QLineEdit;
    metadataSearch_->setPlaceholderText(QStringLiteral("搜索属性或值…"));
    metadataSearch_->setClearButtonEnabled(true);
    infoLayout->addWidget(metadataSearch_);
    info_ = new QTreeWidget;
    info_->setColumnCount(2);
    info_->setHeaderLabels({QStringLiteral("属性"), QStringLiteral("值")});
    info_->setAlternatingRowColors(true);
    info_->setUniformRowHeights(true);
    info_->setIndentation(16);
    info_->setColumnWidth(0, 150);
    info_->header()->setSectionResizeMode(0, QHeaderView::Interactive);
    info_->header()->setSectionResizeMode(1, QHeaderView::Stretch);
    infoLayout->addWidget(info_, 1);
    infoDock_ = new QDockWidget(QStringLiteral("影像元数据"), this);
    infoDock_->setObjectName("infoDock");
    infoDock_->setWidget(infoPanel);
    addDockWidget(Qt::RightDockWidgetArea, infoDock_);
    infoDock_->setMinimumWidth(395);

    connect(metadataSearch_, &QLineEdit::textChanged, this,
            [this](const QString& query) { filterMetadata(query); });
    connect(info_, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem* item, int) {
        const QString value = item->data(1, Qt::UserRole).toString();
        if (value.isEmpty()) return;
        QDialog dialog(this);
        dialog.setWindowTitle(item->text(0));
        dialog.resize(680, 380);
        auto* layout = new QVBoxLayout(&dialog);
        layout->setContentsMargins(18, 16, 18, 16);
        layout->setSpacing(12);
        auto* details = new QTextEdit;
        details->setReadOnly(true);
        details->setPlainText(value);
        layout->addWidget(details);
        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        auto* copy = buttons->addButton(QStringLiteral("复制值"), QDialogButtonBox::ActionRole);
        copy->setProperty("primary", true);
        connect(copy, &QPushButton::clicked, &dialog,
                [value] { QGuiApplication::clipboard()->setText(value); });
        connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        layout->addWidget(buttons);
        dialog.exec();
    });

    // 3. 右侧实时像元光谱曲线面板
    auto* spectralPanel = new QWidget;
    auto* spectralLayout = new QVBoxLayout(spectralPanel);
    spectralLayout->setContentsMargins(12, 10, 12, 12);
    spectralLayout->setSpacing(8);

    spectralSummaryLabel_ = new QLabel(QStringLiteral("移动鼠标至影像视口实时采样全波段像元光谱"));
    spectralSummaryLabel_->setObjectName("spectralSummaryLabel");
    spectralSummaryLabel_->setProperty("role", QStringLiteral("hint"));
    spectralSummaryLabel_->setWordWrap(true);
    spectralLayout->addWidget(spectralSummaryLabel_);

    auto* spectralBtnRow = new QHBoxLayout;
    spectralBtnRow->setContentsMargins(0, 0, 0, 0);
    spectralBtnRow->setSpacing(8);
    lockSpectralRefButton_ = new QPushButton(QStringLiteral("锁定当前像元为参考曲线"));
    lockSpectralRefButton_->setObjectName("lockSpectralRefButton");
    lockSpectralRefButton_->setProperty("primary", true);
    lockSpectralRefButton_->setEnabled(false);
    clearSpectralRefButton_ = new QPushButton(QStringLiteral("清除参考"));
    clearSpectralRefButton_->setObjectName("clearSpectralRefButton");
    clearSpectralRefButton_->setEnabled(false);
    spectralBtnRow->addWidget(lockSpectralRefButton_, 1);
    spectralBtnRow->addWidget(clearSpectralRefButton_, 0);
    spectralLayout->addLayout(spectralBtnRow);

    spectralProfile_ = new SpectralProfileWidget;
    spectralProfile_->setObjectName("spectralProfileChart");
    spectralProfile_->onStateChanged = [this] { syncSpectralPanelUi(); };
    spectralLayout->addWidget(spectralProfile_, 2);

    spectralTable_ = new QTableWidget(0, 4);
    spectralTable_->setObjectName("spectralValueTable");
    spectralTable_->setHorizontalHeaderLabels({
        QStringLiteral("波段"),
        QStringLiteral("当前值"),
        QStringLiteral("参考值"),
        QStringLiteral("差值 Δ")
    });
    spectralTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    spectralTable_->setAlternatingRowColors(true);
    spectralTable_->setSelectionBehavior(QAbstractItemView::SelectRows);
    spectralTable_->verticalHeader()->setVisible(false);
    spectralTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    spectralTable_->setMinimumHeight(130);
    spectralLayout->addWidget(spectralTable_, 1);

    spectralDock_ = new QDockWidget(QStringLiteral("像元光谱曲线"), this);
    spectralDock_->setObjectName("spectralDock");
    spectralDock_->setWidget(spectralPanel);
    addDockWidget(Qt::RightDockWidgetArea, spectralDock_);
    tabifyDockWidget(infoDock_, spectralDock_);

    // 4. 右侧统计与直方图面板
    auto* statsPanel = new QWidget;
    auto* statsLayout = new QVBoxLayout(statsPanel);
    statsLayout->setContentsMargins(12, 10, 12, 12);
    statsLayout->setSpacing(8);
    calculateButton_ = new QPushButton(QStringLiteral("计算完整影像统计量"));
    calculateButton_->setProperty("primary", true);
    calculateButton_->setToolTip(QStringLiteral("对当前影像所有波段执行分块流式统计与直方图计算 (F5)"));
    statsLayout->addWidget(calculateButton_);
    histogramBand_ = new QComboBox;
    histogramBand_->setEnabled(false);
    statsLayout->addWidget(histogramBand_);
    histogram_ = new HistogramCanvas;
    statsLayout->addWidget(histogram_);
    statsInfo_ = new QTextEdit;
    statsInfo_->setReadOnly(true);
    statsInfo_->setLineWrapMode(QTextEdit::NoWrap);
    statsInfo_->setFont(QFont("Consolas", 9));
    statsInfo_->setPlainText(QStringLiteral("打开影像后，计算各波段统计量与协方差/相关系数矩阵。"));
    statsLayout->addWidget(statsInfo_, 1);
    statsDock_ = new QDockWidget(QStringLiteral("统计与直方图"), this);
    statsDock_->setObjectName("statsDock");
    statsDock_->setWidget(statsPanel);
    addDockWidget(Qt::RightDockWidgetArea, statsDock_);
    tabifyDockWidget(spectralDock_, statsDock_);

    // 5. 右侧融合质量评价面板
    auto* fusionPanel = new QWidget;
    auto* fusionLayout = new QVBoxLayout(fusionPanel);
    fusionLayout->setContentsMargins(12, 10, 12, 12);
    fusionLayout->setSpacing(8);
    fusionTitle_ = new QLabel(QStringLiteral("执行多源融合或融合质量评价后在此显示客观指标"));
    fusionTitle_->setObjectName(QStringLiteral("fusionTitle"));
    fusionTitle_->setProperty("role", QStringLiteral("hint"));
    fusionTitle_->setWordWrap(true);
    fusionLayout->addWidget(fusionTitle_);
    fusionMetrics_ = new QTableWidget;
    fusionMetrics_->setObjectName(QStringLiteral("fusionMetrics"));
    fusionMetrics_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    fusionMetrics_->setAlternatingRowColors(true);
    fusionMetrics_->verticalHeader()->setVisible(false);
    fusionMetrics_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    fusionLayout->addWidget(fusionMetrics_, 1);
    auto* exportMetricsButton = new QPushButton(QStringLiteral("导出指标…"));
    exportMetricsButton->setObjectName(QStringLiteral("fusionExportMetrics"));
    connect(exportMetricsButton, &QPushButton::clicked, this, [this] { exportFusionMetrics(); });
    fusionLayout->addWidget(exportMetricsButton);
    fusionDock_ = new QDockWidget(QStringLiteral("融合质量评价"), this);
    fusionDock_->setObjectName("fusionDock");
    fusionDock_->setWidget(fusionPanel);
    addDockWidget(Qt::RightDockWidgetArea, fusionDock_);
    tabifyDockWidget(statsDock_, fusionDock_);

    // 6. 右侧分类与评价结果面板
    auto* classificationPanel = new QWidget;
    auto* classificationLayout = new QVBoxLayout(classificationPanel);
    classificationLayout->setContentsMargins(12, 10, 12, 12);
    classificationLayout->setSpacing(8);
    classificationTitle_ = new QLabel(QStringLiteral("执行非监督/监督分类或样本评价后在此显示精度报告"));
    classificationTitle_->setObjectName(QStringLiteral("classificationTitle"));
    classificationTitle_->setProperty("role", QStringLiteral("hint"));
    classificationTitle_->setWordWrap(true);
    classificationLayout->addWidget(classificationTitle_);
    classificationTabs_ = new QTabWidget;
    classificationTabs_->setObjectName(QStringLiteral("classificationTabs"));
    classificationLayout->addWidget(classificationTabs_, 1);
    classificationDock_ = new QDockWidget(QStringLiteral("分类与评价结果"), this);
    classificationDock_->setObjectName("classificationDock");
    classificationDock_->setWidget(classificationPanel);
    addDockWidget(Qt::RightDockWidgetArea, classificationDock_);
    tabifyDockWidget(fusionDock_, classificationDock_);

    infoDock_->raise();

    // 7. 底部运行记录面板
    log_ = new QTextEdit;
    log_->setReadOnly(true);
    log_->setMaximumHeight(96);
    log_->document()->setDocumentMargin(6);
    auto* logPanel = new QWidget;
    auto* logLayout = new QVBoxLayout(logPanel);
    logLayout->setContentsMargins(10, 6, 10, 8);
    logLayout->addWidget(log_);
    auto* logDock = new QDockWidget(QStringLiteral("运行记录"), this);
    logDock->setObjectName("logDock");
    logDock->setWidget(logPanel);
    addDockWidget(Qt::BottomDockWidgetArea, logDock);

    const QString onnxStatus = onnxRuntimeAvailable()
        ? QStringLiteral("ONNX Runtime %1").arg(onnxRuntimeVersionString())
        : QStringLiteral("ONNX Runtime 未启用");
    log_->append(QStringLiteral("OpenRS Studio v2.0.0 | Qt %1 | GDAL %2 | %3 | %4 | C++17 x64")
                     .arg(QString::fromLatin1(qVersion()),
                          QString::fromUtf8(GDALVersionInfo("RELEASE_NAME")),
                          onnxStatus,
                          openMpStatusSummary()));
    statusBar()->showMessage(QStringLiteral("就绪：按 Ctrl+O 或点击工具栏「打开」载入遥感影像"));
    return {dataDock_, infoDock_, spectralDock_, statsDock_, fusionDock_, classificationDock_, logDock};
}

void MainWindow::createMenus(const QList<QDockWidget*>& panelDocks) {
    // 1. 文件
    auto* fileMenu = menuBar()->addMenu(QStringLiteral("文件"));
    auto* openAction = fileMenu->addAction(QStringLiteral("打开影像…"), this, [this] {
        const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("打开遥感影像"), QString(),
            QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat *.jpg *.jpeg *.png *.bmp);;所有文件 (*)"));
        if (!path.isEmpty() && loadRaster(path)) setRgbMode(document_.bandCount() >= 3);
    });
    openAction->setShortcut(QKeySequence::Open);
    closeRasterAction_ = fileMenu->addAction(QStringLiteral("关闭当前影像"), this,
                                             [this] { closeActiveRasterFromMenu(); });
    closeRasterAction_->setShortcut(QKeySequence::Close);
    closeRasterAction_->setEnabled(false);
    fileMenu->addAction(QStringLiteral("导出 GeoTIFF 副本…"), this, [this] { exportRaster(); });
    overviewAction_ = fileMenu->addAction(QStringLiteral("构建显示金字塔…"), this,
                                          [this] { buildDisplayOverviews(); });
    fileMenu->addSeparator();
    auto* quitAction = fileMenu->addAction(QStringLiteral("退出"), qApp, &QApplication::quit);
    quitAction->setShortcut(QKeySequence::Quit);

    // 2. 视图
    auto* viewMenu = menuBar()->addMenu(QStringLiteral("视图"));
    auto* fitAction = viewMenu->addAction(QStringLiteral("适应窗口"), this, [this] { canvas_->fitToWindow(); });
    fitAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_0));
    auto* actualAction = viewMenu->addAction(QStringLiteral("实际像素 (1:1)"), this, [this] { canvas_->actualSize(); });
    actualAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_1));
    auto* zoomInAction = viewMenu->addAction(QStringLiteral("放大"), this, [this] { canvas_->zoomIn(); });
    zoomInAction->setShortcut(QKeySequence::ZoomIn);
    auto* zoomOutAction = viewMenu->addAction(QStringLiteral("缩小"), this, [this] { canvas_->zoomOut(); });
    zoomOutAction->setShortcut(QKeySequence::ZoomOut);
    viewMenu->addSeparator();

    swipeToggleAction_ = viewMenu->addAction(QStringLiteral("开启双图层卷帘对比"));
    swipeToggleAction_->setObjectName("actionToggleSwipe");
    swipeToggleAction_->setCheckable(true);
    connect(swipeToggleAction_, &QAction::triggered, this,
            [this](bool checked) { toggleSwipeFromMenu(checked); });

    viewMenu->addSeparator();
    auto* themeGroup = new QActionGroup(this);
    themeGroup->setExclusive(true);
    lightThemeAction_ = viewMenu->addAction(QStringLiteral("浅色工程主题"));
    lightThemeAction_->setCheckable(true);
    darkThemeAction_ = viewMenu->addAction(QStringLiteral("深色遥感主题"));
    darkThemeAction_->setCheckable(true);
    themeGroup->addAction(lightThemeAction_);
    themeGroup->addAction(darkThemeAction_);
    const bool isDark = ThemeManager::currentMode() == ThemeMode::Dark;
    darkThemeAction_->setChecked(isDark);
    lightThemeAction_->setChecked(!isDark);
    connect(lightThemeAction_, &QAction::triggered, this, [this] { setThemeMode(ThemeMode::Light); });
    connect(darkThemeAction_, &QAction::triggered, this, [this] { setThemeMode(ThemeMode::Dark); });

    viewMenu->addSeparator();
    for (auto* dock : panelDocks) viewMenu->addAction(dock->toggleViewAction());

    // 3. 显示与增强
    auto* displayEnhanceMenu = menuBar()->addMenu(QStringLiteral("显示与增强"));
    auto* statsAction = displayEnhanceMenu->addAction(QStringLiteral("计算统计量与直方图"), this,
                                                      [this] { calculateStatistics(); });
    statsAction->setShortcut(QKeySequence(Qt::Key_F5));
    displayEnhanceMenu->addSeparator();
    auto* stretchAction = displayEnhanceMenu->addAction(
        QStringLiteral("灰度拉伸增强（最小最大 / 百分位 / 标准差）…"), this, [this] { enhanceImage(1); });
    stretchAction->setObjectName("actionEnhancement");
    displayEnhanceMenu->addAction(QStringLiteral("直方图均衡化与正态化…"), this, [this] { enhanceImage(3); });
    displayEnhanceMenu->addAction(QStringLiteral("空域滤波与卷积（均值 / 高斯 / 锐化 / 中值）…"), this,
                                  [this] { enhanceImage(5); });
    displayEnhanceMenu->addAction(QStringLiteral("频域滤波（2D-FFT 频谱 / 高斯低通）…"), this,
                                  [this] { enhanceImage(10); });

    // 4. 辐射与光谱
    auto* radiationMenu = menuBar()->addMenu(QStringLiteral("辐射与光谱"));
    auto* arithmeticAction = radiationMenu->addAction(
        QStringLiteral("多波段运算与光谱指数（NDVI / NDWI / NDBI）…"), this, [this] { computeArithmetic(); });
    arithmeticAction->setObjectName("actionArithmetic");
    radiationMenu->addSeparator();
    auto* calibAction = radiationMenu->addAction(QStringLiteral("辐射定标（Gain × DN + Offset）…"), this,
                                                 [this] { correctRadiometryImage(0); });
    calibAction->setObjectName("actionRadiometry");
    radiationMenu->addAction(QStringLiteral("C 地形辐射校正（DEM）…"), this,
                             [this] { correctRadiometryImage(1); });

    // 5. 几何配准
    auto* geometryMenu = menuBar()->addMenu(QStringLiteral("几何配准"));
    auto* manualRegAction = geometryMenu->addAction(QStringLiteral("人工同名点配准与重采样…"), this,
                                                    [this] { processGeometry(0); });
    manualRegAction->setObjectName("actionGeometry");
    geometryMenu->addAction(QStringLiteral("影像自动配准（Harris / NCC / RANSAC）…"), this,
                            [this] { processGeometry(0); });
    geometryMenu->addSeparator();
    geometryMenu->addAction(QStringLiteral("无人机影像平面粗校正…"), this, [this] { processGeometry(1); });

    // 6. 多源融合
    auto* fusionMenu = menuBar()->addMenu(QStringLiteral("多源融合"));
    auto* fusionRunAction = fusionMenu->addAction(QStringLiteral("影像融合参数与执行…"), this,
                                                  [this] { runFusion(); });
    fusionRunAction->setObjectName("actionFusionRun");
    auto* fusionCompareAction = fusionMenu->addAction(QStringLiteral("六方法全色锐化对比…"), this,
                                                      [this] { compareFusionMethods(); });
    fusionCompareAction->setObjectName("actionFusionCompare");
    auto* fusionEvaluateAction = fusionMenu->addAction(QStringLiteral("融合质量定量评价…"), this,
                                                       [this] { evaluateFusionResult(); });
    fusionEvaluateAction->setObjectName("actionFusionEvaluate");
    auto* fusionExportAction = fusionMenu->addAction(QStringLiteral("导出融合成果…"), this,
                                                     [this] { exportFusionResult(); });
    fusionExportAction->setObjectName("actionFusionExport");

    // 7. 分割与特征
    auto* featureMenu = menuBar()->addMenu(QStringLiteral("分割与特征"));
    auto* segmentationAction = featureMenu->addAction(QStringLiteral("迭代阈值与 Otsu 分割…"), this,
                                                      [this] { runSegmentation(0); });
    segmentationAction->setObjectName("actionSegmentation");
    featureMenu->addAction(QStringLiteral("标记控制分水岭分割…"), this, [this] { runSegmentation(2); });
    featureMenu->addSeparator();
    auto* harrisAction = featureMenu->addAction(QStringLiteral("Harris 角点检测…"), this, [this] { runHarris(); });
    harrisAction->setObjectName("actionHarris");
    auto* houghAction = featureMenu->addAction(QStringLiteral("Hough 直线检测…"), this, [this] { runHough(); });
    houghAction->setObjectName("actionHough");
    auto* glcmAction = featureMenu->addAction(QStringLiteral("灰度共生矩阵（GLCM）纹理…"), this,
                                              [this] { runGlcm(); });
    glcmAction->setObjectName("actionGlcm");

    // 8. 影像分类
    auto* classificationMenu = menuBar()->addMenu(QStringLiteral("影像分类"));
    auto* kmeansAction = classificationMenu->addAction(QStringLiteral("K 均值聚类…"), this,
                                                       [this] { runKMeansClassification(); });
    kmeansAction->setObjectName("actionClassificationKMeans");
    auto* isodataAction = classificationMenu->addAction(QStringLiteral("ISODATA 动态聚类…"), this,
                                                        [this] { runIsodataClassification(); });
    isodataAction->setObjectName("actionClassificationIsodata");
    auto* gmmAction = classificationMenu->addAction(QStringLiteral("高斯混合模型聚类（GMM-EM）…"), this,
                                                    [this] { runGmmClassification(); });
    gmmAction->setObjectName("actionClassificationGmm");
    classificationMenu->addSeparator();
    auto* mlAction = classificationMenu->addAction(QStringLiteral("最大似然监督分类…"), this,
                                                   [this] { runMaximumLikelihoodClassification(); });
    mlAction->setObjectName("actionClassificationMaximumLikelihood");
    auto* evaluateAction = classificationMenu->addAction(QStringLiteral("训练样本可分离度与混淆矩阵…"), this,
                                                         [this] { runClassificationEvaluation(); });
    evaluateAction->setObjectName("actionClassificationEvaluate");

    // 9. AI 智能解译
    auto* aiMenu = menuBar()->addMenu(QStringLiteral("AI 智能解译"));
    auto* aiSegAction = aiMenu->addAction(
        QStringLiteral("ONNX 大幅面遥感语义分割（重叠滑窗汉宁羽化推理）…"),
        this, [this] { runAiSemanticSegmentation(); });
    aiSegAction->setObjectName("actionAiSegmentation");

    // 10. 变化检测
    auto* changeMenu = menuBar()->addMenu(QStringLiteral("变化检测"));
    changeMenu->addAction(QStringLiteral("双时相变化检测（差值法）…"), this,
                          [this] { runChangeDetection(0); });
    changeMenu->addAction(QStringLiteral("双时相变化检测（比值法）…"), this,
                          [this] { runChangeDetection(1); });
    auto* changeAction = changeMenu->addAction(QStringLiteral("双时相变化检测（变化向量分析 CVA）…"), this,
                                               [this] { runChangeDetection(2); });
    changeAction->setObjectName("actionChangeDetection");

    // 11. 矢量与制图
    auto* vectorMapMenu = menuBar()->addMenu(QStringLiteral("矢量与制图"));
    auto* vectorizeAction = vectorMapMenu->addAction(
        QStringLiteral("栅格图斑一键矢量化 (GeoJSON / Shapefile)…"),
        this, [this] { runRasterVectorize(); });
    vectorizeAction->setObjectName("actionVectorizeRaster");
    vectorMapMenu->addAction(
        QStringLiteral("加载外部矢量边界叠加 (.geojson / .shp)…"),
        this, [this] { promptLoadVectorOverlay(); });
    clearVectorAction_ = vectorMapMenu->addAction(
        QStringLiteral("清除矢量边界叠加"),
        this, [this] { clearVectorOverlayFromUi(); });
    clearVectorAction_->setEnabled(false);

    vectorFillAction_ = vectorMapMenu->addAction(QStringLiteral("填充矢量图斑半透明底色"));
    vectorFillAction_->setCheckable(true);
    vectorFillAction_->setChecked(true);
    connect(vectorFillAction_, &QAction::toggled, this, [this](bool checked) {
        if (canvas_) canvas_->setVectorFillEnabled(checked);
    });

    vectorMapMenu->addSeparator();
    showLegendAction_ = vectorMapMenu->addAction(QStringLiteral("显示/隐藏分类专题图例卡片"));
    showLegendAction_->setObjectName("actionToggleThematicLegend");
    showLegendAction_->setCheckable(true);
    showLegendAction_->setChecked(false);
    connect(showLegendAction_, &QAction::toggled, this,
            [this](bool checked) { setThematicLegendVisible(checked); });

    vectorMapMenu->addSeparator();
    auto* exportMapAction = vectorMapMenu->addAction(
        QStringLiteral("导出出版级专题制图 (比例尺/指北针/坐标格网/图例)…"),
        this, [this] { openCartographicComposer(); });
    exportMapAction->setObjectName("actionCartographicComposer");

    // 12. 批处理流水线
    auto* pipelineMenu = menuBar()->addMenu(QStringLiteral("批处理流水线"));
    auto* pipelineAction = pipelineMenu->addAction(
        QStringLiteral("JSON 自动化流水线与文件夹批处理…"),
        this, [this] { openPipelineRunner(); });
    pipelineAction->setObjectName("actionJsonPipeline");

    // 13. 帮助
    auto* helpMenu = menuBar()->addMenu(QStringLiteral("帮助"));
    helpMenu->addAction(QStringLiteral("关于 OpenRS Studio 与运行环境诊断…"), this,
                        [this] { showAboutDiagnosticsDialog(); });
}

void MainWindow::createToolBar() {
    auto* bar = addToolBar(QStringLiteral("工作站工具栏"));
    bar->setMovable(false);
    auto* openBtn = bar->addAction(QStringLiteral("打开"), this, [this] {
        const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("打开遥感影像"), QString(),
            QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat *.jpg *.jpeg *.png *.bmp);;所有文件 (*)"));
        if (!path.isEmpty() && loadRaster(path)) setRgbMode(document_.bandCount() >= 3);
    });
    openBtn->setToolTip(QStringLiteral("打开遥感影像 (Ctrl+O)"));
    bar->addSeparator();
    auto* fitBtn = bar->addAction(QStringLiteral("适窗"), this, [this] { canvas_->fitToWindow(); });
    fitBtn->setToolTip(QStringLiteral("适应窗口显示整幅影像 (Ctrl+0)"));
    auto* actualBtn = bar->addAction(QStringLiteral("1:1"), this, [this] { canvas_->actualSize(); });
    actualBtn->setToolTip(QStringLiteral("按原始 1:1 像元显示 (Ctrl+1)"));
    auto* inBtn = bar->addAction(QStringLiteral("＋"), this, [this] { canvas_->zoomIn(); });
    inBtn->setToolTip(QStringLiteral("放大视图 (Ctrl++)"));
    auto* outBtn = bar->addAction(QStringLiteral("－"), this, [this] { canvas_->zoomOut(); });
    outBtn->setToolTip(QStringLiteral("缩小视图 (Ctrl+-)"));
    bar->addSeparator();

    auto addCombo = [bar](const QString& label, const QString& tip, int minWidth = 64) {
        auto* caption = new QLabel(label);
        caption->setProperty("role", QStringLiteral("toolbarLabel"));
        bar->addWidget(caption);
        auto* combo = new QComboBox;
        combo->setMinimumWidth(minWidth);
        combo->setToolTip(tip);
        bar->addWidget(combo);
        return combo;
    };
    mode_ = addCombo(QStringLiteral("模式"), QStringLiteral("切换显示模式（灰度 / RGB / 伪彩色）"), 78);
    mode_->setObjectName("displayMode");
    mode_->addItems({QStringLiteral("灰度"), QStringLiteral("RGB"), QStringLiteral("伪彩色")});
    grayBand_ = addCombo(QStringLiteral("波段"), QStringLiteral("灰度或伪彩色模式使用的单波段"), 58);
    redChannel_ = addCombo(QStringLiteral("R"), QStringLiteral("RGB 模式红通道波段"), 54);
    greenChannel_ = addCombo(QStringLiteral("G"), QStringLiteral("RGB 模式绿通道波段"), 54);
    blueChannel_ = addCombo(QStringLiteral("B"), QStringLiteral("RGB 模式蓝通道波段"), 54);

    bar->addSeparator();
    swipeCombo_ = addCombo(QStringLiteral("卷帘对比:"),
                           QStringLiteral("选择副图层开启双图层卷帘分屏对比（拖拽中央 <|> 分割线）"), 155);
    swipeCombo_->setObjectName("swipeLayerCombo");

    bar->addSeparator();
    const bool isDark = ThemeManager::currentMode() == ThemeMode::Dark;
    themeToggleAction_ = bar->addAction(
        isDark ? QStringLiteral("浅色主题") : QStringLiteral("深色主题"),
        this, [this] { toggleThemeMode(); });
    themeToggleAction_->setObjectName("actionToolbarThemeToggle");
    themeToggleAction_->setToolTip(QStringLiteral("一键切换深色遥感工作站主题 / 浅色工程主题"));
}

void MainWindow::connectUiSignals() {
    for (auto* combo : {mode_, grayBand_, redChannel_, greenChannel_, blueChannel_}) {
        connect(combo, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this] { refreshDisplay(); });
    }
    connect(calculateButton_, &QPushButton::clicked, this, [this] { calculateStatistics(); });
    connect(histogramBand_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int index) { showHistogram(index); });

    connect(lockSpectralRefButton_, &QPushButton::clicked, this, [this] {
        if (spectralProfile_ && spectralProfile_->lockCurrentAsReference()) {
            const QPoint refPt = spectralProfile_->referencePixel();
            statusBar()->showMessage(
                QStringLiteral("已锁定像元 (%1, %2) 为参考光谱曲线").arg(refPt.x()).arg(refPt.y()));
        }
    });
    connect(clearSpectralRefButton_, &QPushButton::clicked, this, [this] {
        if (spectralProfile_) {
            spectralProfile_->clearReference();
            statusBar()->showMessage(QStringLiteral("已清除参考光谱曲线"));
        }
    });

    connect(swipeCombo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int index) {
        if (index <= 0) {
            clearSwipeRaster();
            return;
        }
        const QString data = swipeCombo_->itemData(index).toString();
        if (data == QString::fromLatin1(kSelectSwipeSentinel)) {
            const QString chosen = QFileDialog::getOpenFileName(
                this, QStringLiteral("选择卷帘对比副图层影像"),
                document_.isOpen() ? QFileInfo(document_.path()).absolutePath() : QString(),
                QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat *.jpg *.jpeg *.png *.bmp);;所有文件 (*)"));
            if (chosen.isEmpty()) {
                refreshSwipeCombo();
                return;
            }
            if (!document_.isOpen()) {
                if (loadRaster(chosen)) setRgbMode(document_.bandCount() >= 3);
                refreshSwipeCombo();
                return;
            }
            setSwipeRaster(chosen, canvas_->swipeRatio(), true);
            return;
        }
        if (!data.isEmpty()) {
            setSwipeRaster(data, canvas_->swipeRatio(), true);
        }
    });

    connect(tree_, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem* item, int) {
        const int band = item->data(0, Qt::UserRole).toInt();
        const auto* root = item->parent() ? item->parent() : item;
        const QString path = root->data(0, Qt::UserRole + 1).toString();
        if (!path.isEmpty() && (!document_.isOpen() || !isSameRasterPath(path, document_.path()))) {
            if (!loadRaster(path)) return;
            if (band <= 0) setRgbMode(document_.bandCount() >= 3);
        }
        if (band > 0) {
            mode_->setCurrentIndex(0);
            grayBand_->setCurrentIndex(band - 1);
        }
    });
    connect(tree_, &QTreeWidget::currentItemChanged, this,
            [this](QTreeWidgetItem*, QTreeWidgetItem*) { updateDataPanelButtons(); });
    connect(tree_, &QTreeWidget::customContextMenuRequested, this,
            [this](const QPoint& pos) { showDataTreeContextMenu(pos); });
    connect(removeRasterButton_, &QPushButton::clicked, this, [this] { removeSelectedRaster(); });
    connect(clearRastersButton_, &QPushButton::clicked, this, [this] { clearAllRasters(); });
    auto* deleteRasterShortcut = new QShortcut(QKeySequence::Delete, tree_);
    deleteRasterShortcut->setContext(Qt::WidgetWithChildrenShortcut);
    connect(deleteRasterShortcut, &QShortcut::activated, this, [this] { removeSelectedRaster(); });
}

MainWindow::~MainWindow() {
    if (overviewProgressTimer_) overviewProgressTimer_->stop();
    if (overviewJob_) overviewJob_->cancel.store(true, std::memory_order_relaxed);
    if (overviewThread_) {
        disconnect(overviewThread_, nullptr, this, nullptr);
        overviewThread_->wait();
        delete overviewThread_;
    }
    metadataGeneration_.fetch_add(1, std::memory_order_relaxed);
    pendingMetadataPath_.clear();
    if (metadataThread_) {
        disconnect(metadataThread_, nullptr, this, nullptr);
        metadataThread_->wait();
        delete metadataThread_;
    }
    if (statsThread_) {
        disconnect(statsThread_, nullptr, this, nullptr);
        statsThread_->wait();
        delete statsThread_;
    }
}

void MainWindow::setThemeMode(ThemeMode mode) {
    ThemeManager::apply(mode);
    const bool isDark = (mode == ThemeMode::Dark);
    if (lightThemeAction_ && darkThemeAction_) {
        const QSignalBlocker b1(lightThemeAction_);
        const QSignalBlocker b2(darkThemeAction_);
        darkThemeAction_->setChecked(isDark);
        lightThemeAction_->setChecked(!isDark);
    }
    if (themeToggleAction_) {
        themeToggleAction_->setText(isDark ? QStringLiteral("浅色主题") : QStringLiteral("深色主题"));
    }
    if (canvas_) canvas_->update();
    if (histogram_) histogram_->update();
    if (spectralProfile_) spectralProfile_->update();
    statusBar()->showMessage(QStringLiteral("已切换至%1").arg(ThemeManager::modeDisplayName(mode)));
}

void MainWindow::toggleThemeMode() {
    const ThemeMode next = (ThemeManager::currentMode() == ThemeMode::Dark)
                               ? ThemeMode::Light
                               : ThemeMode::Dark;
    setThemeMode(next);
}

bool MainWindow::loadRaster(const QString& path, bool showDialog) {
    QString error;
    if (!document_.open(path, &error)) {
        log_->append(QStringLiteral("读取失败：%1 — %2").arg(path, error));
        if (showDialog) QMessageBox::warning(this, QStringLiteral("无法打开影像"), error);
        return false;
    }
    const std::uint64_t generation = metadataGeneration_.fetch_add(1, std::memory_order_relaxed) + 1;
    resetStatisticsForNewRaster();
    selectRasterInTree(path);
    resetMetadataView();
    reportRasterLoaded(path);
    queueMetadataLoad(generation);
    refreshSwipeCombo();
    return true;
}

bool MainWindow::setSwipeRaster(const QString& path, double ratio, bool showDialog) {
    if (path.trimmed().isEmpty()) {
        clearSwipeRaster();
        return true;
    }
    if (!document_.isOpen()) {
        if (!loadRaster(path, showDialog)) return false;
        setRgbMode(document_.bandCount() >= 3);
        return true;
    }
    QString error;
    if (!swipeDocument_.open(path, &error)) {
        log_->append(QStringLiteral("卷帘对比影像读取失败：%1 — %2").arg(path, error));
        if (showDialog) QMessageBox::warning(this, QStringLiteral("无法打开对比影像"), error);
        refreshSwipeCombo();
        return false;
    }
    ensureRasterListedInTree(path, swipeDocument_);
    canvas_->setSwipeRatio(ratio);
    canvas_->setSwipeDocument(&swipeDocument_);
    if (swipeToggleAction_) {
        const QSignalBlocker blocker(swipeToggleAction_);
        swipeToggleAction_->setChecked(true);
    }
    refreshSwipeCombo();
    refreshThematicLegend();
    const QString leftName = QFileInfo(document_.path()).fileName();
    const QString rightName = QFileInfo(swipeDocument_.path()).fileName();
    log_->append(QStringLiteral("已开启双图层卷帘对比：主图层 %1 vs 对比图层 %2").arg(leftName, rightName));
    statusBar()->showMessage(
        QStringLiteral("双图层卷帘对比：%1 vs %2（拖拽画布中央 <|> 分割线调节视野）").arg(leftName, rightName));
    return true;
}

void MainWindow::clearSwipeRaster() {
    const bool wasOpen = swipeDocument_.isOpen();
    swipeDocument_.close();
    if (canvas_) {
        canvas_->setSwipeDocument(nullptr);
    }
    if (swipeToggleAction_) {
        const QSignalBlocker blocker(swipeToggleAction_);
        swipeToggleAction_->setChecked(false);
    }
    if (swipeCombo_) {
        const QSignalBlocker blocker(swipeCombo_);
        swipeCombo_->setCurrentIndex(0);
    }
    refreshThematicLegend();
    if (wasOpen) {
        statusBar()->showMessage(QStringLiteral("已关闭双图层卷帘对比"));
    }
}

void MainWindow::toggleSwipeFromMenu(bool checked) {
    if (!checked) {
        clearSwipeRaster();
        return;
    }
    if (!document_.isOpen()) {
        if (swipeToggleAction_) {
            const QSignalBlocker blocker(swipeToggleAction_);
            swipeToggleAction_->setChecked(false);
        }
        QMessageBox::information(this, QStringLiteral("卷帘对比"),
                                 QStringLiteral("请先打开主图层影像，再启用双图层卷帘对比。"));
        return;
    }
    // 优先选用当前会话中另一幅已加载的影像作为对比图层。
    QString candidatePath;
    if (tree_) {
        for (int i = tree_->topLevelItemCount() - 1; i >= 0; --i) {
            const QString itemPath = tree_->topLevelItem(i)->data(0, Qt::UserRole + 1).toString();
            if (!itemPath.isEmpty() && !isSameRasterPath(itemPath, document_.path())) {
                candidatePath = itemPath;
                break;
            }
        }
    }
    if (candidatePath.isEmpty()) {
        candidatePath = QFileDialog::getOpenFileName(
            this, QStringLiteral("选择卷帘对比副图层影像"),
            QFileInfo(document_.path()).absolutePath(),
            QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat *.jpg *.jpeg *.png *.bmp);;所有文件 (*)"));
    }
    if (candidatePath.isEmpty() || !setSwipeRaster(candidatePath, canvas_->swipeRatio(), true)) {
        if (swipeToggleAction_) {
            const QSignalBlocker blocker(swipeToggleAction_);
            swipeToggleAction_->setChecked(false);
        }
    }
}

void MainWindow::ensureRasterListedInTree(const QString& path, const RasterDocument& doc) {
    if (!tree_ || !doc.isOpen()) return;
    const QString absolutePath = QFileInfo(path).absoluteFilePath();
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        if (isSameRasterPath(tree_->topLevelItem(i)->data(0, Qt::UserRole + 1).toString(), absolutePath)) {
            return;
        }
    }
    auto* root = new QTreeWidgetItem(tree_, {QFileInfo(path).fileName()});
    root->setData(0, Qt::UserRole + 1, absolutePath);
    root->setToolTip(0, absolutePath);
    for (int b = 1; b <= doc.bandCount(); ++b) {
        auto* item = new QTreeWidgetItem(root, {doc.bandDescription(b)});
        item->setData(0, Qt::UserRole, b);
    }
    updateDataPanelButtons();
}

void MainWindow::refreshSwipeCombo() {
    if (!swipeCombo_) return;
    const QSignalBlocker blocker(swipeCombo_);
    const QString activeSwipePath = swipeDocument_.isOpen() ? swipeDocument_.path() : QString();
    swipeCombo_->clear();
    swipeCombo_->addItem(QStringLiteral("关闭卷帘"), QString());

    int selectedIndex = 0;
    if (tree_) {
        for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
            auto* root = tree_->topLevelItem(i);
            const QString itemPath = root->data(0, Qt::UserRole + 1).toString();
            if (itemPath.isEmpty()) continue;
            QString label = root->text(0);
            if (document_.isOpen() && isSameRasterPath(itemPath, document_.path())) {
                label += QStringLiteral(" (主图层)");
            }
            swipeCombo_->addItem(label, itemPath);
            if (!activeSwipePath.isEmpty() && isSameRasterPath(itemPath, activeSwipePath)) {
                selectedIndex = swipeCombo_->count() - 1;
            }
        }
    }
    if (!activeSwipePath.isEmpty() && selectedIndex == 0) {
        swipeCombo_->addItem(QFileInfo(activeSwipePath).fileName(),
                             QFileInfo(activeSwipePath).absoluteFilePath());
        selectedIndex = swipeCombo_->count() - 1;
    }
    swipeCombo_->addItem(QStringLiteral("选择对比影像…"), QString::fromLatin1(kSelectSwipeSentinel));
    swipeCombo_->setCurrentIndex(selectedIndex);
    swipeCombo_->setEnabled(document_.isOpen());
}

void MainWindow::resetStatisticsForNewRaster() {
    statisticsReady_ = false;
    statistics_ = {};
    statsInfo_->setPlainText(QStringLiteral("点击“计算完整影像统计量”生成结果。\n采用有效像元、总体方差和 256 桶直方图。"));
    histogram_->setBand(nullptr, {});
    histogramBand_->clear();
    histogramBand_->setEnabled(false);
}

void MainWindow::selectRasterInTree(const QString& path) {
    QTreeWidgetItem* root = nullptr;
    const QString absolutePath = QFileInfo(path).absoluteFilePath();
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        auto* candidate = tree_->topLevelItem(i);
        if (isSameRasterPath(candidate->data(0, Qt::UserRole + 1).toString(), absolutePath)) root = candidate;
        QFont font = candidate->font(0);
        font.setBold(false);
        candidate->setFont(0, font);
    }
    if (!root) {
        root = new QTreeWidgetItem(tree_, {QFileInfo(path).fileName()});
        root->setData(0, Qt::UserRole + 1, absolutePath);
        root->setToolTip(0, absolutePath);
        for (int b = 1; b <= document_.bandCount(); ++b) {
            auto* item = new QTreeWidgetItem(root, {document_.bandDescription(b)});
            item->setData(0, Qt::UserRole, b);
        }
    }
    QFont activeFont = root->font(0);
    activeFont.setBold(true);
    root->setFont(0, activeFont);
    root->setExpanded(true);
    tree_->setCurrentItem(root);
    updateDataPanelButtons();
}

void MainWindow::updateDataPanelButtons() {
    const bool hasItems = tree_ && tree_->topLevelItemCount() > 0;
    const bool hasSelection = tree_ && tree_->currentItem() != nullptr;
    if (removeRasterButton_) removeRasterButton_->setEnabled(hasSelection);
    if (clearRastersButton_) clearRastersButton_->setEnabled(hasItems);
    if (closeRasterAction_) closeRasterAction_->setEnabled(document_.isOpen());
}

void MainWindow::showDataTreeContextMenu(const QPoint& pos) {
    if (!tree_) return;
    QTreeWidgetItem* item = tree_->itemAt(pos);
    QMenu menu(this);
    if (item) {
        tree_->setCurrentItem(item);
        QTreeWidgetItem* root = item->parent() ? item->parent() : item;
        const QString path = root->data(0, Qt::UserRole + 1).toString();
        const bool isCurrent = document_.isOpen() && isSameRasterPath(path, document_.path());
        if (!isCurrent && !path.isEmpty()) {
            menu.addAction(QStringLiteral("切换到此影像（设为主图层）"), this, [this, path] {
                if (loadRaster(path)) setRgbMode(document_.bandCount() >= 3);
            });
            if (document_.isOpen()) {
                menu.addAction(QStringLiteral("设为卷帘对比副图层"), this, [this, path] {
                    setSwipeRaster(path, canvas_->swipeRatio(), true);
                });
            }
            menu.addSeparator();
        }
        menu.addAction(QStringLiteral("从列表移除（不删源文件）"), this,
                       [this, root] { removeRasterItem(root); });
        if (tree_->topLevelItemCount() > 1) {
            menu.addAction(QStringLiteral("移除其他影像"), this,
                           [this, root] { removeOtherRasters(root); });
        }
        menu.addSeparator();
        menu.addAction(QStringLiteral("清空影像列表"), this, [this] { clearAllRasters(); });
    } else if (tree_->topLevelItemCount() > 0) {
        menu.addAction(QStringLiteral("清空影像列表"), this, [this] { clearAllRasters(); });
    } else {
        return;
    }
    menu.exec(tree_->viewport()->mapToGlobal(pos));
}

void MainWindow::removeSelectedRaster() {
    if (!tree_) return;
    removeRasterItem(tree_->currentItem());
}

void MainWindow::removeRasterItem(QTreeWidgetItem* item) {
    if (!tree_ || !item) return;
    QTreeWidgetItem* root = item->parent() ? item->parent() : item;
    const int index = tree_->indexOfTopLevelItem(root);
    if (index < 0) return;

    const QString removedPath = root->data(0, Qt::UserRole + 1).toString();
    const QString removedName = root->text(0);
    const bool wasActive = document_.isOpen() && isSameRasterPath(removedPath, document_.path());
    const bool wasSwipe = swipeDocument_.isOpen() && isSameRasterPath(removedPath, swipeDocument_.path());

    delete tree_->takeTopLevelItem(index);
    log_->append(QStringLiteral("已从列表移除（未删除源文件）：%1")
                     .arg(removedPath.isEmpty() ? removedName : removedPath));

    if (wasSwipe) {
        clearSwipeRaster();
    }

    if (wasActive) {
        bool switched = false;
        while (tree_->topLevelItemCount() > 0 && !switched) {
            const int nextIndex = std::min(index, tree_->topLevelItemCount() - 1);
            QTreeWidgetItem* nextRoot = tree_->topLevelItem(nextIndex);
            const QString nextPath = nextRoot ? nextRoot->data(0, Qt::UserRole + 1).toString() : QString();
            if (!nextPath.isEmpty() && loadRaster(nextPath, false)) {
                setRgbMode(document_.bandCount() >= 3);
                switched = true;
            } else {
                delete tree_->takeTopLevelItem(nextIndex);
            }
        }
        if (!switched) {
            closeCurrentRaster();
            statusBar()->showMessage(QStringLiteral("已从列表移除：%1（未删除磁盘源文件）").arg(removedName));
        } else {
            statusBar()->showMessage(QStringLiteral("已从列表移除：%1，已切换到 %2")
                                         .arg(removedName, QFileInfo(document_.path()).fileName()));
        }
    } else {
        statusBar()->showMessage(QStringLiteral("已从列表移除：%1（未删除磁盘源文件）").arg(removedName));
    }
    refreshSwipeCombo();
    updateDataPanelButtons();
}

void MainWindow::removeOtherRasters(QTreeWidgetItem* keepItem) {
    if (!tree_ || !keepItem) return;
    QTreeWidgetItem* keepRoot = keepItem->parent() ? keepItem->parent() : keepItem;
    const QString keepPath = keepRoot->data(0, Qt::UserRole + 1).toString();
    const QString keepName = keepRoot->text(0);
    int removedCount = 0;
    for (int i = tree_->topLevelItemCount() - 1; i >= 0; --i) {
        if (tree_->topLevelItem(i) != keepRoot) {
            delete tree_->takeTopLevelItem(i);
            ++removedCount;
        }
    }
    if (removedCount <= 0) return;
    if (swipeDocument_.isOpen() && !isSameRasterPath(swipeDocument_.path(), keepPath)) {
        clearSwipeRaster();
    }
    log_->append(QStringLiteral("已移除列表中其余 %1 幅影像（未删除源文件），保留：%2")
                     .arg(removedCount)
                     .arg(keepPath.isEmpty() ? keepName : keepPath));
    if (!keepPath.isEmpty() && (!document_.isOpen() || !isSameRasterPath(keepPath, document_.path()))) {
        if (loadRaster(keepPath, false)) {
            setRgbMode(document_.bandCount() >= 3);
        } else {
            closeCurrentRaster();
        }
    } else {
        tree_->setCurrentItem(keepRoot);
    }
    refreshSwipeCombo();
    statusBar()->showMessage(QStringLiteral("已移除其余 %1 幅影像（未删除磁盘源文件）").arg(removedCount));
    updateDataPanelButtons();
}

void MainWindow::clearAllRasters() {
    if (!tree_ || tree_->topLevelItemCount() == 0) return;
    const int count = tree_->topLevelItemCount();
    if (count > 1) {
        const auto answer = QMessageBox::question(
            this, QStringLiteral("清空影像列表"),
            QStringLiteral("确定清空左侧列表中的全部 %1 幅影像吗？\n\n仅从工作站列表移除，不会删除磁盘上的原始文件。").arg(count),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (answer != QMessageBox::Yes) return;
    }
    tree_->clear();
    clearSwipeRaster();
    closeCurrentRaster();
    log_->append(QStringLiteral("已清空左侧影像列表（共 %1 幅，未删除任何磁盘文件）。").arg(count));
    statusBar()->showMessage(QStringLiteral("已清空影像列表（未删除磁盘源文件）"));
    updateDataPanelButtons();
}

void MainWindow::closeActiveRasterFromMenu() {
    if (!document_.isOpen()) return;
    if (tree_) {
        for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
            QTreeWidgetItem* root = tree_->topLevelItem(i);
            if (isSameRasterPath(root->data(0, Qt::UserRole + 1).toString(), document_.path())) {
                removeRasterItem(root);
                return;
            }
        }
    }
    closeCurrentRaster();
}

void MainWindow::closeCurrentRaster() {
    metadataGeneration_.fetch_add(1, std::memory_order_relaxed);
    pendingMetadataPath_.clear();
    pendingMetadataGeneration_ = 0;
    clearVectorOverlayFromUi();
    clearSwipeRaster();
    document_.close();
    canvas_->setDocument(nullptr);
    canvas_->clearThematicLegend();
    if (spectralProfile_) {
        spectralProfile_->clearAll();
    }
    {
        const QSignalBlocker blocker(metadataSearch_);
        metadataSearch_->clear();
    }
    metadataSearch_->setEnabled(false);
    info_->clear();
    resetStatisticsForNewRaster();
    refreshBandControls();
    refreshSwipeCombo();
    statusBar()->showMessage(QStringLiteral("就绪：按 Ctrl+O 或点击工具栏「打开」载入遥感影像"));
    updateDataPanelButtons();
}

void MainWindow::resetMetadataView() {
    {
        const QSignalBlocker blocker(metadataSearch_);
        metadataSearch_->clear();
    }
    metadataSearch_->setEnabled(false);
    info_->clear();
    new QTreeWidgetItem(info_, {QStringLiteral("正在后台读取元数据…")});
}

void MainWindow::queueMetadataLoad(std::uint64_t generation) {
    pendingMetadataPath_ = document_.path();
    pendingMetadataGeneration_ = generation;
    startMetadataLoad();
}

void MainWindow::reportRasterLoaded(const QString& path) {
    // 切换主图层时清除绑定旧影像像素坐标系的矢量边界叠加
    if (!activeVectorOverlayPath_.isEmpty()) {
        clearVectorOverlayFromUi();
    }
    refreshBandControls();
    canvas_->setDocument(&document_);
    refreshThematicLegend();
    sampleInitialSpectralProfile();
    statusBar()->showMessage(QStringLiteral("%1 × %2 | %3 波段 | 滚轮缩放，拖动平移，悬停查询原始像元与光谱")
        .arg(document_.width()).arg(document_.height()).arg(document_.bandCount()));
    log_->append(QStringLiteral("成功读取：") + path);
    std::cout << "RASTER_OK width=" << document_.width() << " height=" << document_.height()
              << " bands=" << document_.bandCount() << "\n";
}

void MainWindow::sampleInitialSpectralProfile() {
    if (!document_.isOpen() || !spectralProfile_) return;
    const int w = document_.width();
    const int h = document_.height();
    if (w <= 0 || h <= 0) return;

    int chosenX = w / 2;
    int chosenY = h / 2;
    std::vector<double> chosenValues;

    const std::array<std::pair<int, int>, 9> offsets{{
        {0, 0}, {-w / 6, -h / 6}, {w / 6, -h / 6}, {-w / 6, h / 6}, {w / 6, h / 6},
        {-w / 4, 0}, {w / 4, 0}, {0, -h / 4}, {0, h / 4}
    }};
    for (const auto& [dx, dy] : offsets) {
        const int px = std::clamp(w / 2 + dx, 0, w - 1);
        const int py = std::clamp(h / 2 + dy, 0, h - 1);
        std::vector<double> candidate;
        if (!document_.pixelValues(px, py, &candidate) || candidate.empty()) continue;
        bool hasNonZeroFinite = false;
        for (double v : candidate) {
            if (std::isfinite(v) && std::abs(v) > 1e-12) {
                hasNonZeroFinite = true;
                break;
            }
        }
        if (chosenValues.empty() || hasNonZeroFinite) {
            chosenX = px;
            chosenY = py;
            chosenValues = std::move(candidate);
            if (hasNonZeroFinite) break;
        }
    }
    if (!chosenValues.empty()) {
        updateSpectralProfile(chosenX, chosenY, chosenValues, true);
    }
}

void MainWindow::updateSpectralProfile(int x, int y, const std::vector<double>& values, bool autoSampled) {
    if (!spectralProfile_ || values.empty()) return;
    QStringList bandLabels;
    const int count = document_.bandCount();
    bandLabels.reserve(count);
    for (int b = 1; b <= count; ++b) {
        bandLabels << document_.bandDescription(b);
    }
    spectralProfile_->setLiveProfile(x, y, values, bandLabels, autoSampled);
}

void MainWindow::syncSpectralPanelUi() {
    if (!spectralProfile_) return;
    const bool hasLive = spectralProfile_->hasLiveProfile();
    const bool hasRef = spectralProfile_->hasReferenceProfile();
    if (lockSpectralRefButton_) lockSpectralRefButton_->setEnabled(hasLive);
    if (clearSpectralRefButton_) clearSpectralRefButton_->setEnabled(hasRef);

    if (!hasLive) {
        if (spectralSummaryLabel_) {
            spectralSummaryLabel_->setText(QStringLiteral("移动鼠标至影像视口实时采样全波段像元光谱"));
        }
        if (spectralTable_) {
            spectralTable_->setRowCount(0);
        }
        return;
    }

    const QPoint livePt = spectralProfile_->livePixel();
    const auto& liveVals = spectralProfile_->liveValues();
    const auto& refVals = spectralProfile_->referenceValues();

    double sum = 0.0;
    int validCount = 0;
    for (double v : liveVals) {
        if (std::isfinite(v)) {
            sum += v;
            ++validCount;
        }
    }
    const QString meanText = validCount > 0 ? QString::number(sum / validCount, 'g', 5) : QStringLiteral("NaN");
    QString summary = QStringLiteral("%1：(%2, %3)  |  波段数：%4  |  均值：%5")
                          .arg(spectralProfile_->isAutoSampled() ? QStringLiteral("中心预采样")
                                                                 : QStringLiteral("当前像元"))
                          .arg(livePt.x()).arg(livePt.y())
                          .arg(liveVals.size())
                          .arg(meanText);
    if (hasRef) {
        const QPoint refPt = spectralProfile_->referencePixel();
        summary += QStringLiteral("  |  参考：(%1, %2)").arg(refPt.x()).arg(refPt.y());
    }
    if (spectralSummaryLabel_) {
        spectralSummaryLabel_->setText(summary);
    }

    if (spectralTable_) {
        spectralTable_->setRowCount(static_cast<int>(liveVals.size()));
        for (int i = 0; i < static_cast<int>(liveVals.size()); ++i) {
            const double cur = liveVals[static_cast<std::size_t>(i)];
            const QString curText = std::isfinite(cur) ? QString::number(cur, 'g', 7) : QStringLiteral("NoData");
            QString refText = QStringLiteral("—");
            QString diffText = QStringLiteral("—");
            if (hasRef && i < static_cast<int>(refVals.size())) {
                const double ref = refVals[static_cast<std::size_t>(i)];
                refText = std::isfinite(ref) ? QString::number(ref, 'g', 7) : QStringLiteral("NoData");
                if (std::isfinite(cur) && std::isfinite(ref)) {
                    const double diff = cur - ref;
                    diffText = (diff >= 0.0 ? QStringLiteral("+") : QString()) + QString::number(diff, 'g', 5);
                }
            }
            spectralTable_->setItem(i, 0, new QTableWidgetItem(QStringLiteral("B%1").arg(i + 1)));
            spectralTable_->setItem(i, 1, new QTableWidgetItem(curText));
            spectralTable_->setItem(i, 2, new QTableWidgetItem(refText));
            spectralTable_->setItem(i, 3, new QTableWidgetItem(diffText));
        }
    }
}

void MainWindow::startMetadataLoad() {
    if (metadataThread_ || pendingMetadataPath_.isEmpty()) return;
    auto job = std::make_shared<MetadataJob>();
    job->path = pendingMetadataPath_;
    job->generation = pendingMetadataGeneration_;
    pendingMetadataPath_.clear();
    pendingMetadataGeneration_ = 0;
    metadataThread_ = QThread::create([this, job] { readMetadataJob(job); });
    QThread* thread = metadataThread_;
    connect(thread, &QThread::finished, this, [this, thread, job] {
        thread->wait();
        metadataThread_ = nullptr;
        delete thread;
        applyMetadataJob(job);
        startMetadataLoad();
    }, Qt::QueuedConnection);
    thread->start();
}

void MainWindow::waitForMetadataThread() {
    if (!metadataThread_ && pendingMetadataPath_.isEmpty()) return;
    QEventLoop loop;
    QTimer poll;
    poll.setInterval(15);
    connect(&poll, &QTimer::timeout, &loop, [this, &loop] {
        if (!metadataThread_ && pendingMetadataPath_.isEmpty()) {
            loop.quit();
        }
    });
    QTimer deadline;
    deadline.setSingleShot(true);
    connect(&deadline, &QTimer::timeout, &loop, &QEventLoop::quit);
    poll.start();
    deadline.start(30000);
    loop.exec();
}

void MainWindow::readMetadataJob(const std::shared_ptr<MetadataJob>& job) {
    if (job->generation != metadataGeneration_.load(std::memory_order_relaxed)) return;
    try {
        RasterDocument metadataDocument;
        if (!metadataDocument.open(job->path, &job->error)) return;
        if (job->generation != metadataGeneration_.load(std::memory_order_relaxed)) return;
        job->nodes = metadataDocument.metadataTree();
    } catch (const std::exception& exception) {
        job->error = QStringLiteral("读取元数据时出错：%1").arg(QString::fromUtf8(exception.what()));
    }
}

void MainWindow::applyMetadataJob(const std::shared_ptr<MetadataJob>& job) {
    if (job->generation == metadataGeneration_.load(std::memory_order_relaxed)) {
        metadataSearch_->setEnabled(true);
        if (!job->error.isEmpty()) {
            info_->clear();
            new QTreeWidgetItem(info_, {QStringLiteral("元数据读取失败"), job->error});
            log_->append(QStringLiteral("元数据读取失败：") + job->error);
        } else {
            populateMetadata(job->nodes);
        }
    }
}

void MainWindow::populateMetadata(const std::vector<MetadataNode>& nodes) {
    const QSignalBlocker blocker(metadataSearch_);
    metadataSearch_->clear();
    info_->setUpdatesEnabled(false);
    info_->clear();
    std::function<QTreeWidgetItem*(QTreeWidgetItem*, const MetadataNode&)> addNode;
    addNode = [this, &addNode](QTreeWidgetItem* parent, const MetadataNode& node) -> QTreeWidgetItem* {
        const QString compact = node.value.simplified();
        const QString preview = compact.size() > 74 ? compact.left(71) + QStringLiteral("…") : compact;
        auto* item = parent ? new QTreeWidgetItem(parent, {node.name, preview})
                            : new QTreeWidgetItem(info_, {node.name, preview});
        item->setData(1, Qt::UserRole, node.value);
        if (!node.value.isEmpty()) {
            item->setToolTip(1, node.value.size() > 180 ? QStringLiteral("双击查看完整内容") : node.value);
        }
        if (!node.children.empty()) {
            QFont labelFont = item->font(0);
            labelFont.setBold(true);
            item->setFont(0, labelFont);
        }
        for (const auto& child : node.children) addNode(item, child);
        return item;
    };
    for (const auto& group : nodes) addNode(nullptr, group);
    if (info_->topLevelItemCount() > 0) info_->topLevelItem(0)->setExpanded(true);
    if (info_->topLevelItemCount() > 1) info_->topLevelItem(1)->setExpanded(true);
    info_->setUpdatesEnabled(true);
}

void MainWindow::filterMetadata(const QString& query) {
    const QString needle = query.trimmed();
    std::function<bool(QTreeWidgetItem*, bool)> filter = [&](QTreeWidgetItem* item, bool parentMatches) {
        const bool matches = parentMatches || needle.isEmpty() ||
            item->text(0).contains(needle, Qt::CaseInsensitive) ||
            item->data(1, Qt::UserRole).toString().contains(needle, Qt::CaseInsensitive);
        bool childMatches = false;
        for (int index = 0; index < item->childCount(); ++index) {
            childMatches = filter(item->child(index), matches) || childMatches;
        }
        const bool visible = matches || childMatches;
        item->setHidden(!visible);
        if (!needle.isEmpty() && childMatches) item->setExpanded(true);
        return visible;
    };
    for (int index = 0; index < info_->topLevelItemCount(); ++index) {
        filter(info_->topLevelItem(index), false);
    }
}

void MainWindow::setRgbMode(bool enabled) {
    if (document_.bandCount() >= 3) mode_->setCurrentIndex(enabled ? 1 : 0);
}

void MainWindow::showMetadataPanel() {
    if (infoDock_) {
        infoDock_->show();
        infoDock_->raise();
    }
}

void MainWindow::showSpectralPanel() {
    if (spectralDock_) {
        spectralDock_->show();
        spectralDock_->raise();
    }
}

void MainWindow::showAboutDiagnosticsDialog() {
    QDialog dialog(this);
    dialog.setWindowTitle(QStringLiteral("关于 OpenRS Studio 与运行环境诊断"));
    dialog.resize(720, 540);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(20, 18, 20, 18);
    layout->setSpacing(12);

    auto* heading = new QLabel(QStringLiteral("OpenRS Studio v2.0.0 — 遥感影像处理与定量分析工作站"));
    heading->setProperty("role", QStringLiteral("sectionTitle"));
    QFont hFont = heading->font();
    hFont.setPointSizeF(hFont.pointSizeF() + 2.0);
    hFont.setWeight(QFont::Bold);
    heading->setFont(hFont);
    layout->addWidget(heading);

    auto* subTitle = new QLabel(QStringLiteral(
        "面向高分辨率卫星与航测遥感数据的跨模块 C++17 / Qt 6 / GDAL / OpenMP / ONNX Runtime 桌面定量处理与智能解译平台。"));
    subTitle->setProperty("role", QStringLiteral("hint"));
    subTitle->setWordWrap(true);
    layout->addWidget(subTitle);

    const int driverCount = GetGDALDriverManager() ? GetGDALDriverManager()->GetDriverCount() : 0;
    const QString onnxDiag = onnxRuntimeAvailable()
        ? QStringLiteral("ONNX Runtime %1 已启用（二维汉宁余弦窗重叠滑窗无缝推理）").arg(onnxRuntimeVersionString())
        : QStringLiteral("未启用");

    const QString diagReport = QStringLiteral(
        "=== 运行环境诊断 ===\n"
        "• 软件版本：OpenRS Studio v2.0.0 (64-bit Desktop Workstation)\n"
        "• Qt 框架：运行时 Qt %1（编译期 Qt %2，图形平台插件 %3）\n"
        "• GDAL / OGR：GDAL %4（已注册栅格/矢量驱动 %5 个）\n"
        "• AI 推理引擎：%6\n"
        "• 多核并行计算：%7（检测最大并发线程数 %8）\n"
        "• 空间参考引擎：%9\n"
        "• 当前工作主题：%10\n\n"
        "=== 分层架构摘要 ===\n"
        "1. openrs_core（核心数据与计算层）：\n"
        "   RAII 只读 GDAL 数据集封装、抽样分位数预览拉伸、分块流式全图统计/协方差矩阵、多波段运算与归一化光谱指数（NormalizedDiff）。\n"
        "2. openrs_alg（OpenMP 多核算法、ONNX AI 解译与批处理引擎层）：\n"
        "   • 传统定量遥感：辐射定标与 C 地形校正、空频域增强（2D-FFT）、RANSAC 自动配准与无人机共线方程粗校正、"
        "六方法全色锐化与定量评价（RMSE/SAM/ERGAS/UIQI）、Otsu/分水岭分割、Harris/Hough/GLCM 纹理、"
        "K-Means/ISODATA/GMM-EM/最大似然分类（JM 可分离度与混淆矩阵）及 CVA 变化检测。\n"
        "   • 智能解译与栅矢闭环：C++ ONNX Runtime 镜像延拓 + 二维汉宁窗重叠滑窗语义分割、GDALSieveFilter + GDALPolygonize 矢量化面积统计、"
        "声明式 JSON 多算子 DAG 自动化批处理流水线。\n"
        "3. OpenRS-Studio（异步工作站与出版级制图界面层）：\n"
        "   256×256 固定源像元格网 + 64 MB / 256 块双预算 LRU 异步瓦片渲染、双图层卷帘对比（Swipe Split-View）、"
        "实时像元光谱曲线分析仪、OGR 矢量图斑实时边界叠加、300-DPI 出版级专题地图制图器及深浅双主题引擎。")
        .arg(QString::fromLatin1(qVersion()),
             QString::fromLatin1(QT_VERSION_STR),
             QGuiApplication::platformName(),
             QString::fromUtf8(GDALVersionInfo("RELEASE_NAME")),
             QString::number(driverCount),
             onnxDiag,
             openMpStatusSummary(),
             QString::number(detectOpenMpThreads()),
             projStatusSummary(),
             ThemeManager::modeDisplayName(ThemeManager::currentMode()));

    auto* details = new QTextEdit;
    details->setReadOnly(true);
    details->setPlainText(diagReport);
    layout->addWidget(details, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    auto* copyBtn = buttons->addButton(QStringLiteral("复制诊断报告"), QDialogButtonBox::ActionRole);
    copyBtn->setProperty("primary", true);
    connect(copyBtn, &QPushButton::clicked, &dialog, [diagReport] {
        QGuiApplication::clipboard()->setText(diagReport);
    });
    buttons->button(QDialogButtonBox::Close)->setText(QStringLiteral("关闭"));
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);
    dialog.exec();
}

void MainWindow::refreshThematicLegend() {
    if (!canvas_) return;

    if (!vectorLegendEntries_.empty() && canvas_->hasVectorOverlay()) {
        canvas_->setThematicLegend(vectorLegendEntries_,
                                   QStringLiteral("矢量图斑专题图例"));
        return;
    }

    std::vector<ThematicClassEntry> entries;
    if (swipeDocument_.isOpen() &&
        inspectThematicRasterLegend(swipeDocument_.path(), &entries) &&
        !entries.empty()) {
        canvas_->setThematicLegend(
            std::move(entries),
            QStringLiteral("专题分类图例 · %1").arg(QFileInfo(swipeDocument_.path()).completeBaseName()));
        return;
    }

    entries.clear();
    if (document_.isOpen() &&
        inspectThematicRasterLegend(document_.path(), &entries) &&
        !entries.empty()) {
        canvas_->setThematicLegend(
            std::move(entries),
            QStringLiteral("专题分类图例 · %1").arg(QFileInfo(document_.path()).completeBaseName()));
        return;
    }

    canvas_->clearThematicLegend();
}

void MainWindow::setThematicLegendVisible(bool visible) {
    refreshThematicLegend();
    if (canvas_) {
        canvas_->setLegendVisible(visible);
    }
    if (showLegendAction_) {
        const QSignalBlocker blocker(showLegendAction_);
        showLegendAction_->setChecked(visible);
    }
}

bool MainWindow::loadVectorOverlay(const QString& vectorPath, bool showDialog) {
    if (!document_.isOpen()) {
        if (showDialog) {
            QMessageBox::information(this, QStringLiteral("矢量边界叠加"),
                                     QStringLiteral("请先打开参考遥感底图影像，再叠加外部矢量图斑。"));
        }
        return false;
    }
    std::vector<VectorOverlayFeature> features;
    QString error;
    if (!readVectorOverlay(vectorPath, document_.path(), &features, &error)) {
        log_->append(QStringLiteral("矢量叠加读取失败：%1 — %2").arg(vectorPath, error));
        if (showDialog) {
            QMessageBox::warning(this, QStringLiteral("无法加载矢量图层"), error);
        }
        return false;
    }

    struct AggStat {
        QString name;
        QColor color;
        double areaM2 = 0.0;
        int count = 0;
    };
    QMap<int, AggStat> classAgg;
    double totalAreaM2 = 0.0;

    std::vector<CanvasVectorPolygon> canvasPolys;
    canvasPolys.reserve(features.size());
    for (const VectorOverlayFeature& feat : features) {
        if (feat.exteriorRing.size() < 3) continue;
        CanvasVectorPolygon poly;
        poly.classId = feat.classId;
        poly.className = feat.className.isEmpty()
            ? thematicDefaultClassName(feat.classId)
            : feat.className;
        poly.areaM2 = feat.areaM2;
        poly.color = QColor(feat.colorR, feat.colorG, feat.colorB);
        poly.exteriorRing = QPolygonF(feat.exteriorRing);
        poly.interiorRings.reserve(feat.holeRings.size());
        for (const auto& hole : feat.holeRings) {
            if (hole.size() >= 3) {
                poly.interiorRings.emplace_back(hole);
            }
        }

        auto& st = classAgg[poly.classId];
        if (st.name.isEmpty()) st.name = poly.className;
        if (!st.color.isValid()) st.color = poly.color;
        st.areaM2 += std::max(0.0, feat.areaM2);
        st.count += 1;
        totalAreaM2 += std::max(0.0, feat.areaM2);

        canvasPolys.push_back(std::move(poly));
    }

    vectorLegendEntries_.clear();
    for (auto it = classAgg.cbegin(); it != classAgg.cend(); ++it) {
        ThematicClassEntry entry;
        entry.classId = it.key();
        entry.className = it.value().name;
        entry.color = it.value().color;
        entry.featureCount = it.value().count;
        if (totalAreaM2 > 0.0) {
            entry.areaM2 = it.value().areaM2;
            entry.percentage = 100.0 * it.value().areaM2 / totalAreaM2;
        }
        vectorLegendEntries_.push_back(std::move(entry));
    }

    activeVectorOverlayPath_ = QFileInfo(vectorPath).absoluteFilePath();
    canvas_->setVectorOverlay(std::move(canvasPolys), QFileInfo(vectorPath).fileName());
    if (clearVectorAction_) clearVectorAction_->setEnabled(true);
    setThematicLegendVisible(true);

    log_->append(QStringLiteral("已叠加矢量图层：%1（共 %2 个多边形图斑，%3 个地物类别）")
                     .arg(vectorPath)
                     .arg(canvas_->vectorOverlay().size())
                     .arg(vectorLegendEntries_.size()));
    statusBar()->showMessage(QStringLiteral("已叠加矢量边界：%1（%2 个图斑）")
                                 .arg(QFileInfo(vectorPath).fileName())
                                 .arg(canvas_->vectorOverlay().size()));
    return true;
}

void MainWindow::clearVectorOverlayFromUi() {
    activeVectorOverlayPath_.clear();
    vectorLegendEntries_.clear();
    if (canvas_) {
        canvas_->clearVectorOverlay();
    }
    if (clearVectorAction_) {
        clearVectorAction_->setEnabled(false);
    }
    refreshThematicLegend();
    statusBar()->showMessage(QStringLiteral("已清除矢量多边形叠加层"));
}

void MainWindow::promptLoadVectorOverlay() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("矢量边界叠加"),
                                 QStringLiteral("请先打开参考遥感底图影像，再选择外部矢量文件。"));
        return;
    }
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择叠加矢量要素文件"),
        QFileInfo(document_.path()).absolutePath(),
        QStringLiteral("GIS 矢量文件 (*.geojson *.json *.shp);;所有文件 (*)"));
    if (!path.isEmpty()) {
        loadVectorOverlay(path, true);
    }
}

void MainWindow::runRasterVectorize() {
    const QString defaultPath = document_.isOpen() ? document_.path() : QString();
    const VectorizeDialogResult res = showVectorizeDialog(
        defaultPath, std::max(1, document_.bandCount()), this);
    if (!res.succeeded) return;

    log_->append(res.report.summaryText().toHtmlEscaped().replace("\n", "<br>"));
    showVectorizeReport(res.report, QStringLiteral("栅格图斑矢量化统计"));
    if (classificationDock_) classificationDock_->raise();

    if (res.overlayOnCanvas && document_.isOpen()) {
        loadVectorOverlay(res.outputVectorPath, true);
    } else {
        statusBar()->showMessage(QStringLiteral("矢量化完成：%1（共 %2 个图斑）")
                                     .arg(res.outputVectorPath)
                                     .arg(res.report.totalPolygons));
    }
}

void MainWindow::showVectorizeReport(const VectorizeReport& report, const QString& title) {
    if (!classificationTabs_) return;
    if (classificationTitle_) {
        classificationTitle_->setText(
            QStringLiteral("%1 · %2 · 总图斑 %3 · 总面积 %4")
                .arg(title, report.driverName)
                .arg(report.totalPolygons)
                .arg(formatAreaMetric(report.totalAreaM2)));
    }
    classificationTabs_->clear();

    auto* summaryEdit = new QTextEdit;
    summaryEdit->setReadOnly(true);
    summaryEdit->setFont(QFont(QStringLiteral("Consolas"), 9));
    summaryEdit->setPlainText(report.summaryText());
    classificationTabs_->addTab(summaryEdit, QStringLiteral("摘要"));

    auto* table = new QTableWidget(static_cast<int>(report.classes.size()), 6);
    table->setHorizontalHeaderLabels({
        QStringLiteral("类别 ID"),
        QStringLiteral("地物名称"),
        QStringLiteral("图斑数"),
        QStringLiteral("面积 (m²)"),
        QStringLiteral("面积 (hm²)"),
        QStringLiteral("面积占比 (%)")
    });
    for (int r = 0; r < static_cast<int>(report.classes.size()); ++r) {
        const auto& c = report.classes[static_cast<std::size_t>(r)];
        table->setItem(r, 0, new QTableWidgetItem(QString::number(c.classId)));
        table->setItem(r, 1, new QTableWidgetItem(c.className));
        table->setItem(r, 2, new QTableWidgetItem(QString::number(c.polygonCount)));
        table->setItem(r, 3, new QTableWidgetItem(QString::number(c.areaM2, 'f', 1)));
        table->setItem(r, 4, new QTableWidgetItem(QString::number(c.areaHa, 'f', 3)));
        table->setItem(r, 5, new QTableWidgetItem(QString::number(c.areaPercentage, 'f', 2)));
    }
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setAlternatingRowColors(true);
    table->verticalHeader()->setVisible(false);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    classificationTabs_->addTab(table, QStringLiteral("矢量面积统计"));
}

void MainWindow::runAiSemanticSegmentation() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("AI 智能解译"),
                                 QStringLiteral("请先打开待解译的遥感影像。"));
        return;
    }
    const QString sourcePath = document_.path();
    const AiInferenceDialogResult res = showAiInferenceDialog(
        sourcePath, document_.bandCount(), this);
    if (!res.succeeded) return;

    log_->append(res.segReport.summaryText().toHtmlEscaped().replace("\n", "<br>"));
    showAiSegmentationReport(res.segReport);
    if (classificationDock_) classificationDock_->raise();

    if (!res.confidenceRasterPath.isEmpty() && QFileInfo::exists(res.confidenceRasterPath)) {
        RasterDocument confDoc;
        if (confDoc.open(res.confidenceRasterPath)) {
            ensureRasterListedInTree(res.confidenceRasterPath, confDoc);
        }
    }

    // 保留原多光谱底图为主图层，开启双图层卷帘对比展示 AI 语义分割栅格，并可选叠加矢量化图斑边界
    setSwipeRaster(res.outputClassRasterPath, 0.5, false);
    setThematicLegendVisible(true);
    if (res.autoVectorized && QFileInfo::exists(res.outputVectorPath)) {
        log_->append(res.vectorReport.summaryText().toHtmlEscaped().replace("\n", "<br>"));
        loadVectorOverlay(res.outputVectorPath, false);
    }
}

void MainWindow::showAiSegmentationReport(const OnnxSegmentationReport& report) {
    if (!classificationTabs_) return;
    if (classificationTitle_) {
        classificationTitle_->setText(
            QStringLiteral("ONNX 语义分割 · %1 类 · 瓦片 %2 块 · 平均置信度 %3% · 吞吐率 %4 MPixels/s")
                .arg(report.numClasses)
                .arg(report.tilesProcessed)
                .arg(report.meanConfidence * 100.0, 0, 'f', 1)
                .arg(report.throughputMPixelsPerSec, 0, 'f', 2));
    }
    classificationTabs_->clear();

    auto* details = new QTextEdit;
    details->setReadOnly(true);
    details->setFont(QFont(QStringLiteral("Consolas"), 9));
    details->setPlainText(report.summaryText());
    classificationTabs_->addTab(details, QStringLiteral("推理解译摘要"));

    auto* table = new QTableWidget(static_cast<int>(report.classes.size()), 5);
    table->setHorizontalHeaderLabels({
        QStringLiteral("类别 ID"),
        QStringLiteral("语义类别"),
        QStringLiteral("像元数"),
        QStringLiteral("覆盖占比 (%)"),
        QStringLiteral("平均置信度 (%)")
    });
    for (int r = 0; r < static_cast<int>(report.classes.size()); ++r) {
        const auto& c = report.classes[static_cast<std::size_t>(r)];
        table->setItem(r, 0, new QTableWidgetItem(QString::number(c.classId)));
        table->setItem(r, 1, new QTableWidgetItem(c.className));
        table->setItem(r, 2, new QTableWidgetItem(QString::number(c.pixelCount)));
        table->setItem(r, 3, new QTableWidgetItem(QString::number(c.ratio * 100.0, 'f', 2)));
        table->setItem(r, 4, new QTableWidgetItem(QString::number(c.meanConfidence * 100.0, 'f', 1)));
    }
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setAlternatingRowColors(true);
    table->verticalHeader()->setVisible(false);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    classificationTabs_->addTab(table, QStringLiteral("各类覆盖与置信度"));
}

bool MainWindow::exportCartographicMapToFile(const QString& outputPath,
                                             const QString& customTitle,
                                             bool showDialog) {
    if (!document_.isOpen()) {
        if (showDialog) {
            QMessageBox::information(this, QStringLiteral("专题制图"),
                                     QStringLiteral("请先打开遥感底图影像。"));
        }
        return false;
    }
    refreshThematicLegend();
    CartographicMapOptions opts;
    opts.title = customTitle;
    opts.displayMode = canvas_ ? canvas_->displayMode() : DisplayMode::Rgb;
    opts.displayBands = canvas_ ? canvas_->displayBands() : std::array<int, 3>{3, 2, 1};
    if (canvas_ && canvas_->hasVectorOverlay()) {
        opts.showVectorOverlay = true;
        opts.fillVectorPolygons = canvas_->isVectorFillEnabled();
        opts.vectorPolygons = canvas_->vectorOverlay();
    }
    if (canvas_ && !canvas_->thematicLegend().empty()) {
        opts.legendEntries = canvas_->thematicLegend();
    }
    QString error;
    if (!exportPublicationMap(document_, outputPath, opts, &error)) {
        log_->append(QStringLiteral("出版级专题图导出失败：") + error);
        if (showDialog) {
            QMessageBox::warning(this, QStringLiteral("导出失败"), error);
        }
        return false;
    }
    log_->append(QStringLiteral("已导出 300-DPI 出版级专题图：") + outputPath);
    statusBar()->showMessage(QStringLiteral("已导出出版级专题图：") + outputPath);
    return true;
}

void MainWindow::openCartographicComposer() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("出版级专题制图"),
                                 QStringLiteral("请先打开底图遥感影像，再打开制图版面设计器。"));
        return;
    }
    refreshThematicLegend();
    CartographicMapOptions opts;
    opts.displayMode = canvas_ ? canvas_->displayMode() : DisplayMode::Rgb;
    opts.displayBands = canvas_ ? canvas_->displayBands() : std::array<int, 3>{3, 2, 1};
    if (canvas_ && canvas_->hasVectorOverlay()) {
        opts.showVectorOverlay = true;
        opts.fillVectorPolygons = canvas_->isVectorFillEnabled();
        opts.vectorPolygons = canvas_->vectorOverlay();
    }
    if (canvas_ && !canvas_->thematicLegend().empty()) {
        opts.legendEntries = canvas_->thematicLegend();
    }
    const QString exported = showCartographicComposerDialog(document_, opts, this);
    if (!exported.isEmpty()) {
        log_->append(QStringLiteral("已导出 300-DPI 出版级专题图：") + exported);
        statusBar()->showMessage(QStringLiteral("已导出专题图：") + exported);
    }
}

void MainWindow::openPipelineRunner() {
    const QString currentPath = document_.isOpen() ? document_.path() : QString();
    const PipelineDialogResult res = showPipelineDialog(currentPath, this);
    if (!res.executed) return;

    const QString summary = res.batchMode
        ? res.batchReport.summaryText()
        : res.singleReport.summaryText();
    log_->append(summary.toHtmlEscaped().replace("\n", "<br>"));

    if (res.loadFinalOutput && !res.finalOutputPath.isEmpty() && QFileInfo::exists(res.finalOutputPath)) {
        const QString lower = res.finalOutputPath.toLower();
        if (lower.endsWith(QStringLiteral(".geojson")) ||
            lower.endsWith(QStringLiteral(".json")) ||
            lower.endsWith(QStringLiteral(".shp"))) {
            // 若最终产物为矢量多边形且前序步骤产出了分类栅格，将分类栅格加入列表并在当前底图叠加矢量边界
            if (!res.batchMode) {
                for (const auto& step : res.singleReport.steps) {
                    if (step.outputPath.endsWith(QStringLiteral(".tif"), Qt::CaseInsensitive) &&
                        QFileInfo::exists(step.outputPath)) {
                        RasterDocument stepDoc;
                        if (stepDoc.open(step.outputPath)) {
                            ensureRasterListedInTree(step.outputPath, stepDoc);
                        }
                    }
                }
                if (!document_.isOpen() && QFileInfo::exists(res.singleReport.primaryInputPath)) {
                    if (loadRaster(res.singleReport.primaryInputPath, false)) {
                        setRgbMode(document_.bandCount() >= 3);
                    }
                }
            }
            if (document_.isOpen()) {
                loadVectorOverlay(res.finalOutputPath, false);
                refreshSwipeCombo();
            }
        } else {
            loadProcessingResult(res.finalOutputPath, summary, currentPath);
        }
    }
}

void MainWindow::loadProcessingResult(const QString& path, const QString& summary, const QString& source) {
    if (path.isEmpty()) return;
    if (loadRaster(path)) {
        setRgbMode(document_.bandCount() >= 3);
        auto* item = tree_->currentItem();
        if (item) item->setToolTip(0, QStringLiteral("结果：%1\n来源：%2\n%3").arg(path, source, summary));
        log_->append(summary.toHtmlEscaped().replace("\n", "<br>"));
        statusBar()->showMessage(QStringLiteral("处理完成，已保存并加载结果；可在工具栏「卷帘对比」中与源图层同屏比对。"));
    }
}

void MainWindow::computeArithmetic() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("波段运算与光谱指数"),
                                 QStringLiteral("请先打开参与运算的影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showArithmeticDialog(source, document_.bandCount(), this, &summary);
    loadProcessingResult(output, summary, source);
}

void MainWindow::enhanceImage(int initialMethod) {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("显示与增强"),
                                 QStringLiteral("请先打开待处理影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showEnhancementDialog(source, document_.bandCount(), this, &summary, initialMethod);
    loadProcessingResult(output, summary, source);
}

void MainWindow::runSegmentation(int initialMethod) {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("影像分割"),
                                 QStringLiteral("请先打开待分割影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showSegmentationDialog(source, document_.bandCount(), this, &summary, initialMethod);
    loadProcessingResult(output, summary, source);
}

void MainWindow::runHarris() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("Harris 角点检测"),
                                 QStringLiteral("请先打开待检测影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showHarrisDialog(source, document_.bandCount(), this, &summary);
    loadProcessingResult(output, summary, source);
}

void MainWindow::runHough() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("Hough 直线检测"),
                                 QStringLiteral("请先打开待检测影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showHoughDialog(source, document_.bandCount(), this, &summary);
    loadProcessingResult(output, summary, source);
}

void MainWindow::runGlcm() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("灰度共生矩阵纹理"),
                                 QStringLiteral("请先打开待计算纹理的影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showGlcmDialog(source, document_.bandCount(), this, &summary);
    loadProcessingResult(output, summary, source);
}

void MainWindow::runChangeDetection(int initialMethod) {
    const QString before = document_.isOpen() ? document_.path() : QString();
    QString summary;
    const QString output = showChangeDetectionDialog(before, document_.bandCount(), this, &summary, initialMethod);
    loadProcessingResult(output, summary, before);
}

void MainWindow::runKMeansClassification() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("影像分类"), QStringLiteral("请先打开待分类影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    ClassificationReport report;
    const QString output = showUnsupervisedClassificationDialog(
        source, document_.bandCount(), ClassificationMethod::KMeans, this, &summary, &report);
    if (output.isEmpty()) return;
    loadProcessingResult(output, summary, source);
    if (mode_) mode_->setCurrentIndex(2);
    showClassificationResult(report, QStringLiteral("K 均值聚类"));
    if (classificationDock_) classificationDock_->raise();
}

void MainWindow::runIsodataClassification() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("影像分类"), QStringLiteral("请先打开待分类影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    ClassificationReport report;
    const QString output = showUnsupervisedClassificationDialog(
        source, document_.bandCount(), ClassificationMethod::Isodata, this, &summary, &report);
    if (output.isEmpty()) return;
    loadProcessingResult(output, summary, source);
    if (mode_) mode_->setCurrentIndex(2);
    showClassificationResult(report, QStringLiteral("ISODATA 动态聚类"));
    if (classificationDock_) classificationDock_->raise();
}

void MainWindow::runGmmClassification() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("影像分类"), QStringLiteral("请先打开待分类影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    ClassificationReport report;
    const QString output = showUnsupervisedClassificationDialog(
        source, document_.bandCount(), ClassificationMethod::Gmm, this, &summary, &report);
    if (output.isEmpty()) return;
    loadProcessingResult(output, summary, source);
    if (mode_) mode_->setCurrentIndex(2);
    showClassificationResult(report, QStringLiteral("高斯混合模型聚类（GMM-EM）"));
    if (classificationDock_) classificationDock_->raise();
}

void MainWindow::runMaximumLikelihoodClassification() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("影像分类"), QStringLiteral("请先打开待分类影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    ClassificationReport report;
    const QString output = showMaximumLikelihoodDialog(source, document_.bandCount(), this, &summary, &report);
    if (output.isEmpty()) return;
    loadProcessingResult(output, summary, source);
    if (mode_) mode_->setCurrentIndex(2);
    showClassificationResult(report, QStringLiteral("最大似然监督分类"));
    if (classificationDock_) classificationDock_->raise();
}

void MainWindow::runClassificationEvaluation() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("样本评价"),
                                 QStringLiteral("请先打开影像并准备训练样本。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    ClassificationReport report;
    const QString path = showSampleEvaluationDialog(source, document_.bandCount(), this, &report, &summary);
    if (path.isEmpty()) return;
    log_->append(summary.toHtmlEscaped().replace("\n", "<br>"));
    statusBar()->showMessage(QStringLiteral("样本评价完成，报告已保存：%1").arg(path));
    showClassificationResult(report, QStringLiteral("训练样本评价"));
    if (classificationDock_) classificationDock_->raise();
}

void MainWindow::showClassificationResult(const ClassificationReport& report, const QString& title) {
    if (!classificationTabs_) return;
    if (classificationTitle_) {
        QString heading = title;
        if (!report.methodName.isEmpty()) heading += QStringLiteral(" · %1").arg(report.methodName);
        if (report.classCount > 0) heading += QStringLiteral(" · 类别 %1").arg(report.classCount);
        if (report.validPixels > 0) heading += QStringLiteral(" · 有效像元 %1").arg(report.validPixels);
        if (!report.summaryText.isEmpty()) heading += QStringLiteral("\n%1").arg(report.summaryText);
        classificationTitle_->setText(heading);
    }
    classificationTabs_->clear();
    auto* details = new QTextEdit;
    details->setReadOnly(true);
    details->setFont(QFont(QStringLiteral("Consolas"), 9));
    details->setPlainText(report.details.isEmpty() ? report.summaryText : report.details);
    classificationTabs_->addTab(details, QStringLiteral("摘要"));
    for (const auto& table : report.tables) {
        auto* widget = new QTableWidget(0, table.headers.size());
        widget->setHorizontalHeaderLabels(table.headers);
        widget->setRowCount(static_cast<int>(table.rows.size()));
        for (int r = 0; r < static_cast<int>(table.rows.size()); ++r) {
            const auto& row = table.rows[static_cast<std::size_t>(r)];
            for (int c = 0; c < table.headers.size(); ++c) {
                widget->setItem(r, c, new QTableWidgetItem(c < static_cast<int>(row.size())
                                                               ? row[static_cast<std::size_t>(c)]
                                                               : QString()));
            }
        }
        widget->setEditTriggers(QAbstractItemView::NoEditTriggers);
        widget->setAlternatingRowColors(true);
        widget->verticalHeader()->setVisible(false);
        widget->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        classificationTabs_->addTab(widget, table.title);
    }
}

void MainWindow::correctRadiometryImage(int initialMethod) {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("辐射与光谱"),
                                 QStringLiteral("请先打开待处理影像。"));
        return;
    }
    const QString source = document_.path();
    QString summary;
    const QString output = showRadiometryDialog(source, document_.bandCount(), this, &summary, initialMethod);
    loadProcessingResult(output, summary, source);
}

void MainWindow::processGeometry(int initialTab) {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("几何配准"),
                                 QStringLiteral("请先打开待校正或配准的源影像。"));
        return;
    }
    const QString source = document_.path();
    GeometryDialog dialog(source, this, initialTab);
    if (dialog.exec() == QDialog::Accepted) {
        loadProcessingResult(dialog.outputPath(), dialog.resultSummary(), source);
    }
}

void MainWindow::runFusion() {
    const QString msPath = document_.isOpen() && document_.bandCount() >= 3 ? document_.path() : QString();
    FusionDialog dialog(msPath, this);
    if (dialog.exec() != QDialog::Accepted) return;
    const FusionOptions options = dialog.options();
    const QString ms = dialog.msPath();
    const QString pan = dialog.panPath();
    const QString output = dialog.outputPath();
    log_->append(QStringLiteral("融合参数：") + dialog.parameterSummary().toHtmlEscaped().replace("\n", "<br>"));
    FusionReport report;
    QString error;
    if (!runFusionWithProgress(this, ms, pan, output, options, &report, &error)) {
        log_->append(QStringLiteral("融合失败：") + error.toHtmlEscaped());
        showFusionStatus(QStringLiteral("融合未完成"),
                         QStringLiteral("融合失败或已取消，指标面板已清空：\n%1").arg(error));
        fusionDock_->raise();
        QMessageBox::warning(this, QStringLiteral("融合未完成"), error);
        return;
    }
    fusionMsPath_ = ms;
    fusionPanPath_ = pan;
    fusionOutputPath_ = output;
    loadProcessingResult(output,
        QStringLiteral("融合方法：%1；输出：%2\n%3").arg(fusionMethodName(options.method), output,
                                                        report.summaryText().trimmed()),
        QStringLiteral("多源融合"));
    showFusionMetrics(report, QStringLiteral("融合结果 · ") + fusionMethodName(options.method));
    fusionDock_->raise();
    log_->append(QStringLiteral("融合完成：%1；输出 %2").arg(fusionMethodName(options.method), output));
    statusBar()->showMessage(QStringLiteral("融合完成：") + output);
}

void MainWindow::compareFusionMethods() {
    const QString msPath = document_.isOpen() && document_.bandCount() >= 3 ? document_.path() : QString();
    FusionCompareDialog dialog(msPath, this);
    if (dialog.exec() != QDialog::Accepted) return;
    const QString ms = dialog.msPath();
    const QString pan = dialog.panPath();
    const QString directory = dialog.outputDirectory();
    log_->append(QStringLiteral("六方法对比：多光谱 %1；全色 %2；输出目录 %3").arg(ms, pan, directory));
    QString csvPath, reportText, error;
    QStringList failures;
    QStringList outcomes;
    if (!runFusionComparisonWithProgress(this, ms, pan, directory, &csvPath, &reportText, &failures,
                                         &outcomes, &error)) {
        for (const QString& line : outcomes) log_->append(QStringLiteral("对比：") + line.toHtmlEscaped());
        log_->append(QStringLiteral("六方法对比失败：") + error.toHtmlEscaped());
        showFusionStatus(QStringLiteral("六方法对比未完成"),
                         QStringLiteral("对比失败或已取消，未写出完整的指标表：\n%1\n"
                                        "输出目录中可能留有部分方法的中间结果，可手动清理：%2")
                             .arg(error, directory));
        fusionDock_->raise();
        QMessageBox::warning(this, QStringLiteral("对比未完成"), error);
        return;
    }
    for (const QString& line : outcomes) log_->append(QStringLiteral("对比：") + line.toHtmlEscaped());
    for (const QString& failure : failures) log_->append(QStringLiteral("对比中失败的方法：") + failure.toHtmlEscaped());
    const QString summaryPath = QDir(directory).filePath(QStringLiteral("qb_fusion_metrics.txt"));
    QByteArray summaryBytes = reportText.toUtf8();
    if (!failures.isEmpty()) {
        summaryBytes += QStringLiteral("\n\n未完成的方法：\n").toUtf8();
        summaryBytes += failures.join(QStringLiteral("\n")).toUtf8();
    }
    QSaveFile summaryFile(summaryPath);
    if (summaryFile.open(QIODevice::WriteOnly) && summaryFile.write(summaryBytes) >= 0) summaryFile.commit();
    fusionMsPath_ = ms;
    fusionPanPath_ = pan;
    showFusionComparisonTable(csvPath, QStringLiteral("六方法全色锐化对比 · ") + directory, failures);
    fusionDock_->raise();
    log_->append(QStringLiteral("六方法对比完成：指标表 %1；摘要 %2；未完成 %3 种")
                     .arg(csvPath, summaryPath).arg(failures.size()));
    statusBar()->showMessage(failures.isEmpty()
        ? QStringLiteral("六方法对比完成：") + csvPath
        : QStringLiteral("六方法对比完成（%1 种方法未完成）：%2").arg(failures.size()).arg(csvPath));
}

void MainWindow::evaluateFusionResult() {
    QString fusedPath = document_.isOpen() ? document_.path() : QString();
    if (fusedPath.isEmpty()) {
        log_->append(QStringLiteral("融合质量评价：当前没有打开的影像，请选择已保存的融合结果文件。"));
        fusedPath = QFileDialog::getOpenFileName(this, QStringLiteral("选择待评价的融合结果"),
            fusionOutputPath_.isEmpty() ? QDir::currentPath() : QFileInfo(fusionOutputPath_).absolutePath(),
            QStringLiteral("影像文件 (*.tif *.tiff *.img);;所有文件 (*)"));
        if (fusedPath.isEmpty()) {
            log_->append(QStringLiteral("融合质量评价已取消：未选择待评价的融合结果。"));
            return;
        }
    }
    QString ms = fusionMsPath_;
    QString pan = fusionPanPath_;
    const bool reusable = !fusionOutputPath_.isEmpty()
        && QDir::cleanPath(QFileInfo(fusedPath).absoluteFilePath()).compare(
               QDir::cleanPath(QFileInfo(fusionOutputPath_).absoluteFilePath()), Qt::CaseInsensitive) == 0;
    if (!reusable) {
        ms.clear();
        pan.clear();
        const QString start = QFileInfo(fusedPath).absolutePath();
        log_->append(QStringLiteral("融合质量评价：%1 不是本会话刚生成的融合结果，请指定参考多光谱与全色影像。")
                         .arg(QFileInfo(fusedPath).fileName()));
        ms = QFileDialog::getOpenFileName(this, QStringLiteral("选择评价用的多光谱影像"), start,
            QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat);;所有文件 (*)"));
        if (ms.isEmpty()) {
            log_->append(QStringLiteral("融合质量评价已取消：未选择参与评价的多光谱影像。"));
            return;
        }
        pan = QFileDialog::getOpenFileName(this, QStringLiteral("选择评价用的全色影像"), start,
            QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat);;所有文件 (*)"));
        if (pan.isEmpty()) {
            log_->append(QStringLiteral("融合质量评价已取消：未选择参与评价的全色影像。"));
            return;
        }
    }
    FusionReport report;
    QString error;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const bool ok = evaluateFusion(fusedPath, ms, pan, &report, &error);
    QApplication::restoreOverrideCursor();
    if (!ok) {
        log_->append(QStringLiteral("融合质量评价失败：") + error.toHtmlEscaped());
        showFusionStatus(QStringLiteral("融合质量评价未完成"),
                         QStringLiteral("评价失败，指标面板已清空：\n%1").arg(error));
        fusionDock_->raise();
        QMessageBox::warning(this, QStringLiteral("评价未完成"), error);
        return;
    }
    fusionMsPath_ = ms;
    fusionPanPath_ = pan;
    showFusionMetrics(report, QStringLiteral("融合质量评价 · ") + QFileInfo(fusedPath).fileName());
    fusionDock_->raise();
    log_->append(QStringLiteral("融合质量评价：%1（多光谱 %2；全色 %3）").arg(fusedPath, ms, pan));
    statusBar()->showMessage(QStringLiteral("融合质量评价完成：") + QFileInfo(fusedPath).fileName());
}

void MainWindow::exportFusionResult() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("未打开影像"),
                                 QStringLiteral("请先融合或打开需要导出的融合结果。"));
        return;
    }
    const QString source = document_.path();
    if (fusionOutputPath_.isEmpty()) {
        log_->append(QStringLiteral("提示：本会话尚无融合记录，按当前活动影像导出：") + source);
    } else if (QDir::cleanPath(QFileInfo(source).absoluteFilePath()).compare(
                   QDir::cleanPath(QFileInfo(fusionOutputPath_).absoluteFilePath()), Qt::CaseInsensitive) != 0) {
        log_->append(QStringLiteral("提示：当前活动影像与最近一次融合输出不同，按当前活动影像导出。"));
    }
    QString path = QFileDialog::getSaveFileName(this, QStringLiteral("导出融合成果"),
        QFileInfo(source).completeBaseName() + QStringLiteral("_融合成果.tif"),
        QStringLiteral("GeoTIFF (*.tif *.tiff)"));
    if (path.isEmpty()) return;
    if (!path.endsWith(".tif", Qt::CaseInsensitive) && !path.endsWith(".tiff", Qt::CaseInsensitive)) {
        path += ".tif";
    }
    QString error;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const bool ok = document_.exportGeoTiff(path, &error);
    QApplication::restoreOverrideCursor();
    if (!ok) {
        log_->append(QStringLiteral("导出融合成果失败：") + error);
        QMessageBox::warning(this, QStringLiteral("导出失败"), error);
        return;
    }
    log_->append(QStringLiteral("已导出融合成果：") + path);
    statusBar()->showMessage(QStringLiteral("已导出：") + path);
}

void MainWindow::showFusionMetrics(const FusionReport& report, const QString& title) {
    lastFusionReport_ = report;
    lastFusionReportTitle_ = title;
    fusionTitle_->setText(title);
    fusionMetrics_->clear();
    if (report.metrics.isEmpty()) {
        fusionMetrics_->setColumnCount(1);
        fusionMetrics_->setRowCount(1);
        fusionMetrics_->setHorizontalHeaderLabels({QStringLiteral("状态")});
        fusionMetrics_->setItem(0, 0, new QTableWidgetItem(
            QStringLiteral("算法没有返回结构化指标，详见运行记录。")));
        return;
    }
    int bands = 0;
    for (const FusionMetric& metric : report.metrics) {
        bands = std::max(bands, int(metric.perBand.size()));
    }
    QStringList headers{QStringLiteral("指标"), QStringLiteral("单位")};
    for (int band = 1; band <= bands; ++band) headers << QStringLiteral("B%1").arg(band);
    headers << QStringLiteral("综合");
    fusionMetrics_->setColumnCount(headers.size());
    fusionMetrics_->setHorizontalHeaderLabels(headers);
    fusionMetrics_->setRowCount(report.metrics.size());
    for (int row = 0; row < report.metrics.size(); ++row) {
        const FusionMetric& metric = report.metrics.at(row);
        auto* name = new QTableWidgetItem(metric.name);
        if (!metric.note.isEmpty()) name->setToolTip(metric.note);
        fusionMetrics_->setItem(row, 0, name);
        fusionMetrics_->setItem(row, 1, new QTableWidgetItem(metric.unit));
        for (int band = 0; band < bands; ++band) {
            const QString text = band < metric.perBand.size()
                ? QString::number(metric.perBand.at(band), 'g', 6) : QString();
            fusionMetrics_->setItem(row, 2 + band, new QTableWidgetItem(text));
        }
        fusionMetrics_->setItem(row, 2 + bands,
            new QTableWidgetItem(QString::number(metric.overall, 'g', 6)));
    }
    fusionMetrics_->resizeColumnsToContents();
}

void MainWindow::showFusionStatus(const QString& title, const QString& message) {
    lastFusionReport_ = FusionReport{};
    lastFusionReportTitle_ = title;
    fusionTitle_->setText(title);
    fusionMetrics_->clear();
    fusionMetrics_->setColumnCount(1);
    fusionMetrics_->setRowCount(1);
    fusionMetrics_->setHorizontalHeaderLabels({QStringLiteral("状态")});
    fusionMetrics_->setItem(0, 0, new QTableWidgetItem(message));
    fusionMetrics_->resizeColumnsToContents();
}

void MainWindow::showFusionComparisonTable(const QString& csvPath, const QString& title,
                                           const QStringList& failures) {
    lastFusionReport_ = FusionReport{};
    lastFusionReportTitle_ = title;
    fusionTitle_->setText(title);
    const auto methodLabel = [](const QString& id) {
        if (id == QStringLiteral("weighted")) return fusionMethodName(FusionMethod::Weighted);
        if (id == QStringLiteral("brovey")) return fusionMethodName(FusionMethod::Brovey);
        if (id == QStringLiteral("ihs")) return fusionMethodName(FusionMethod::Ihs);
        if (id == QStringLiteral("pca")) return fusionMethodName(FusionMethod::Pca);
        if (id == QStringLiteral("gs")) return fusionMethodName(FusionMethod::GramSchmidt);
        if (id == QStringLiteral("nndiffuse")) return fusionMethodName(FusionMethod::NnDiffuse);
        return id;
    };
    const auto columnLabel = [](const QString& column) {
        if (column == QStringLiteral("method")) return QStringLiteral("方法");
        if (column == QStringLiteral("H_joint")) return QStringLiteral("联合熵");
        if (column == QStringLiteral("AG_mean")) return QStringLiteral("平均梯度");
        if (column == QStringLiteral("D_mean")) return QStringLiteral("偏差指数");
        if (column == QStringLiteral("R_MS_mean")) return QStringLiteral("R_MS 相关");
        if (column == QStringLiteral("R_PAN_mean")) return QStringLiteral("R_PAN 相关");
        if (column == QStringLiteral("SAM_deg")) return QStringLiteral("SAM(°)");
        if (column == QStringLiteral("RMSE_down_mean")) return QStringLiteral("RMSE↓");
        if (column == QStringLiteral("SAM_down_deg")) return QStringLiteral("SAM↓(°)");
        if (column == QStringLiteral("ERGAS_down")) return QStringLiteral("ERGAS↓");
        if (column == QStringLiteral("UIQI_mean")) return QStringLiteral("UIQI");
        return column;
    };
    const auto showStatus = [this](const QString& message) {
        fusionMetrics_->clear();
        fusionMetrics_->setColumnCount(1);
        fusionMetrics_->setRowCount(1);
        fusionMetrics_->setHorizontalHeaderLabels({QStringLiteral("状态")});
        fusionMetrics_->setItem(0, 0, new QTableWidgetItem(message));
    };
    QFile file(csvPath);
    if (!file.open(QIODevice::ReadOnly)) {
        showStatus(QStringLiteral("无法读取指标表：%1").arg(csvPath));
        return;
    }
    QStringList rows = QString::fromUtf8(file.readAll()).split(QStringLiteral("\n"), Qt::SkipEmptyParts);
    if (rows.isEmpty()) {
        showStatus(QStringLiteral("指标表为空：%1").arg(csvPath));
        return;
    }
    const QStringList header = rows.takeFirst().trimmed().split(',');
    if (header.isEmpty()) {
        showStatus(QStringLiteral("指标表缺少表头：%1").arg(csvPath));
        return;
    }
    QStringList headers;
    for (const QString& column : header) headers << columnLabel(column.trimmed());
    fusionMetrics_->clear();
    fusionMetrics_->setColumnCount(header.size());
    fusionMetrics_->setRowCount(rows.size() + failures.size());
    fusionMetrics_->setHorizontalHeaderLabels(headers);
    for (int row = 0; row < rows.size(); ++row) {
        const QStringList cells = rows.at(row).trimmed().split(',');
        for (int column = 0; column < header.size(); ++column) {
            QString text = column < cells.size() ? cells.at(column).trimmed() : QString();
            if (column == 0) text = methodLabel(text);
            fusionMetrics_->setItem(row, column, new QTableWidgetItem(text));
        }
    }
    for (int index = 0; index < failures.size(); ++index) {
        const QString& failure = failures.at(index);
        const int row = rows.size() + index;
        const int separator = failure.indexOf(QStringLiteral("："));
        auto* method = new QTableWidgetItem(
            separator > 0 ? failure.left(separator) : QStringLiteral("未完成的方法"));
        method->setToolTip(failure);
        fusionMetrics_->setItem(row, 0, method);
        auto* status = new QTableWidgetItem(QStringLiteral("失败：%1").arg(
            separator > 0 ? failure.mid(separator + 1) : failure));
        status->setToolTip(failure);
        if (header.size() > 1) fusionMetrics_->setItem(row, 1, status);
        for (int column = 2; column < header.size(); ++column) {
            fusionMetrics_->setItem(row, column, new QTableWidgetItem(QStringLiteral("—")));
        }
    }
    fusionMetrics_->resizeColumnsToContents();
}

void MainWindow::exportFusionMetrics() {
    if (lastFusionReport_.metrics.isEmpty() && lastFusionReport_.lines.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("融合质量评价"),
            QStringLiteral("请先执行一次融合或融合质量评价，再导出指标。"));
        return;
    }
    QDir results(QDir::current().filePath(QStringLiteral("results")));
    results.mkpath(QStringLiteral("."));
    const QString suggested = results.filePath(QStringLiteral("融合指标_")
        + QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")) + QStringLiteral(".csv"));
    QString path = QFileDialog::getSaveFileName(this, QStringLiteral("导出融合指标"), suggested,
        QStringLiteral("CSV 指标 (*.csv);;文本摘要 (*.txt)"));
    if (path.isEmpty()) return;
    const bool textMode = path.endsWith(QStringLiteral(".txt"), Qt::CaseInsensitive);
    if (!textMode && !path.endsWith(QStringLiteral(".csv"), Qt::CaseInsensitive)) path += QStringLiteral(".csv");
    QString content;
    if (textMode) {
        content = lastFusionReport_.summaryText();
        if (content.trimmed().isEmpty()) content = QStringLiteral("（算法未给出摘要文本）");
    } else {
        content = lastFusionReport_.metricsCsv();
        if (content.trimmed().isEmpty()) {
            content = QStringLiteral("name,unit,overall\n");
            for (const FusionMetric& metric : lastFusionReport_.metrics) {
                content += QStringLiteral("%1,%2,%3\n").arg(metric.name, metric.unit,
                    QString::number(metric.overall, 'g', 6));
            }
        }
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(content.toUtf8()) < 0 || !file.commit()) {
        log_->append(QStringLiteral("导出融合指标失败：") + path);
        QMessageBox::warning(this, QStringLiteral("导出失败"), QStringLiteral("无法写入：%1").arg(path));
        return;
    }
    log_->append(QStringLiteral("已导出融合指标：") + path);
    statusBar()->showMessage(QStringLiteral("已导出融合指标：") + path);
}

void MainWindow::refreshBandControls() {
    const QSignalBlocker modeBlock(mode_);
    const QSignalBlocker grayBlock(grayBand_);
    const QSignalBlocker redBlock(redChannel_);
    const QSignalBlocker greenBlock(greenChannel_);
    const QSignalBlocker blueBlock(blueChannel_);
    for (auto* combo : {grayBand_, redChannel_, greenChannel_, blueChannel_}) combo->clear();
    const int count = document_.bandCount();
    for (int b = 1; b <= count; ++b) {
        const QString label = QString::number(b);
        for (auto* combo : {grayBand_, redChannel_, greenChannel_, blueChannel_}) {
            combo->addItem(label, b);
        }
    }
    mode_->setCurrentIndex(0);
    mode_->setEnabled(count > 0);
    grayBand_->setEnabled(count > 0);

    // 智能识别真彩色 RGB 通道：优先匹配波段颜色解释或波段名称中的 Red/Green/Blue，
    // 4 波段标准多光谱（B1=Blue, B2=Green, B3=Red, B4=NIR）默认采用 R=3, G=2, B=1 真彩色合成。
    int defaultR = 1;
    int defaultG = std::min(2, std::max(1, count));
    int defaultB = std::min(3, std::max(1, count));
    if (count >= 3) {
        int foundR = 0, foundG = 0, foundB = 0;
        for (int b = 1; b <= count; ++b) {
            const QString desc = document_.bandDescription(b).toLower();
            if (foundR == 0 && (desc.contains(QStringLiteral("红色")) || desc.contains(QStringLiteral("red")))) {
                foundR = b;
            }
            if (foundG == 0 && (desc.contains(QStringLiteral("绿色")) || desc.contains(QStringLiteral("green")))) {
                foundG = b;
            }
            if (foundB == 0 && (desc.contains(QStringLiteral("蓝色")) || desc.contains(QStringLiteral("blue")))) {
                foundB = b;
            }
        }
        if (foundR > 0 && foundG > 0 && foundB > 0) {
            defaultR = foundR;
            defaultG = foundG;
            defaultB = foundB;
        } else if (count >= 4) {
            defaultR = 3;
            defaultG = 2;
            defaultB = 1;
        }
    }
    redChannel_->setCurrentIndex(count > 0 ? (defaultR - 1) : -1);
    greenChannel_->setCurrentIndex(count > 0 ? (defaultG - 1) : -1);
    blueChannel_->setCurrentIndex(count > 0 ? (defaultB - 1) : -1);
    refreshDisplay();
}

void MainWindow::refreshDisplay() {
    const int requested = mode_->currentIndex();
    const bool rgb = requested == 1 && document_.bandCount() >= 3;
    const bool pseudo = requested == 2 && document_.bandCount() > 0;
    grayBand_->setEnabled(!rgb && document_.isOpen());
    for (auto* combo : {redChannel_, greenChannel_, blueChannel_}) combo->setEnabled(rgb);
    const int gray = grayBand_->currentData().toInt();
    std::array<int, 3> bands = rgb
        ? std::array<int, 3>{redChannel_->currentData().toInt(),
                             greenChannel_->currentData().toInt(),
                             blueChannel_->currentData().toInt()}
        : std::array<int, 3>{gray, gray, gray};
    canvas_->setDisplay(pseudo ? DisplayMode::PseudoColor
                               : (rgb ? DisplayMode::Rgb : DisplayMode::Gray), bands);
}

void MainWindow::showPixel(int x, int y) {
    if (x < 0 || !document_.isOpen()) {
        if (document_.isOpen()) {
            statusBar()->showMessage(QStringLiteral("滚轮缩放，拖动平移，悬停查询原始像元与实时光谱"));
        }
        return;
    }
    std::vector<double> values;
    if (!document_.pixelValues(x, y, &values)) return;

    updateSpectralProfile(x, y, values, false);

    QStringList parts;
    for (size_t i = 0; i < values.size(); ++i) {
        parts << QString("B%1=%2").arg(i + 1).arg(QString::number(values[i], 'g', 8));
    }
    QString message = QStringLiteral("列 %1，行 %2 | 主图层 %3").arg(x).arg(y).arg(parts.join("  "));

    if (swipeDocument_.isOpen() && document_.width() > 0 && document_.height() > 0) {
        const int sx = std::clamp(
            int(std::floor((double(x) + 0.5) * swipeDocument_.width() / document_.width())),
            0, std::max(0, swipeDocument_.width() - 1));
        const int sy = std::clamp(
            int(std::floor((double(y) + 0.5) * swipeDocument_.height() / document_.height())),
            0, std::max(0, swipeDocument_.height() - 1));
        std::vector<double> swipeVals;
        if (swipeDocument_.pixelValues(sx, sy, &swipeVals) && !swipeVals.empty()) {
            QStringList sparts;
            for (size_t i = 0; i < std::min<size_t>(swipeVals.size(), 4); ++i) {
                sparts << QString("B%1=%2").arg(i + 1).arg(QString::number(swipeVals[i], 'g', 6));
            }
            message += QStringLiteral(" | 对比图层 %1").arg(sparts.join(" "));
        }
    }

    double gx = 0, gy = 0;
    if (document_.geoCoordinate(x, y, &gx, &gy)) {
        message += QStringLiteral(" | 坐标 %1, %2").arg(gx, 0, 'g', 10).arg(gy, 0, 'g', 10);
    }
    statusBar()->showMessage(message);
}

void MainWindow::exportRaster() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("未打开影像"), QStringLiteral("请先打开影像。"));
        return;
    }
    QString path = QFileDialog::getSaveFileName(this, QStringLiteral("导出 GeoTIFF 副本"),
        QFileInfo(document_.path()).completeBaseName() + ".tif", QStringLiteral("GeoTIFF (*.tif *.tiff)"));
    if (path.isEmpty()) return;
    if (!path.endsWith(".tif", Qt::CaseInsensitive) && !path.endsWith(".tiff", Qt::CaseInsensitive)) {
        path += ".tif";
    }
    QString error;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const bool ok = document_.exportGeoTiff(path, &error);
    QApplication::restoreOverrideCursor();
    if (!ok) {
        log_->append(QStringLiteral("导出失败：") + error);
        QMessageBox::warning(this, QStringLiteral("导出失败"), error);
        return;
    }
    log_->append(QStringLiteral("已导出 GeoTIFF 副本：") + path);
    statusBar()->showMessage(QStringLiteral("已导出：") + path);
}

void MainWindow::buildDisplayOverviews() {
    if (!document_.isOpen()) {
        QMessageBox::information(this, QStringLiteral("未打开影像"), QStringLiteral("请先打开影像。"));
        return;
    }
    if (overviewThread_) {
        if (overviewProgressDialog_) overviewProgressDialog_->raise();
        return;
    }
    if (std::max(document_.width(), document_.height()) <= 512) {
        QMessageBox::information(this, QStringLiteral("无需构建"),
                                 QStringLiteral("当前影像的宽和高都不超过 512 像元，无需显示金字塔。"));
        return;
    }
    QByteArray resampling;
    if (!chooseOverviewResampling(&resampling)) return;
    startOverviewJob(resampling);
}

bool MainWindow::chooseOverviewResampling(QByteArray* resampling) {
    QDialog choices(this);
    choices.setWindowTitle(QStringLiteral("构建显示金字塔"));
    choices.setMinimumWidth(420);
    auto* layout = new QVBoxLayout(&choices);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(10);
    auto* description = new QLabel(
        QStringLiteral("将分级读取当前影像，在同一目录创建“%1.ovr”。\n"
                       "源影像保持只读；外部金字塔缓存需要额外磁盘空间。")
            .arg(QFileInfo(document_.path()).fileName()));
    description->setProperty("role", QStringLiteral("hint"));
    description->setWordWrap(true);
    layout->addWidget(description);
    auto* label = new QLabel(QStringLiteral("降采样方式："));
    label->setProperty("role", QStringLiteral("sectionTitle"));
    layout->addWidget(label);
    auto* method = new QComboBox;
    method->addItem(QStringLiteral("平均值（航测、多光谱等连续辐射影像）"), QByteArray("AVERAGE"));
    method->addItem(QStringLiteral("最近邻（分类图、离散类别编号影像）"), QByteArray("NEAREST"));
    layout->addWidget(method);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("开始构建"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::accepted, &choices, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &choices, &QDialog::reject);
    layout->addWidget(buttons);
    if (choices.exec() != QDialog::Accepted) return false;
    *resampling = method->currentData().toByteArray();
    return true;
}

void MainWindow::startOverviewJob(const QByteArray& resampling) {
    auto job = std::make_shared<OverviewJob>();
    job->path = document_.path();
    job->resampling = resampling;
    job->generation = metadataGeneration_.load(std::memory_order_relaxed);
    overviewJob_ = job;
    overviewAction_->setEnabled(false);
    overviewProgressDialog_ = new QProgressDialog(
        QStringLiteral("正在构建显示金字塔…"), QStringLiteral("取消"), 0, 100, this);
    overviewProgressDialog_->setWindowTitle(QStringLiteral("显示金字塔"));
    overviewProgressDialog_->setWindowModality(Qt::NonModal);
    overviewProgressDialog_->setMinimumDuration(0);
    overviewProgressDialog_->setAutoClose(false);
    overviewProgressDialog_->setAutoReset(false);
    connect(overviewProgressDialog_, &QProgressDialog::canceled, this, [this, job] {
        job->cancel.store(true, std::memory_order_relaxed);
        statusBar()->showMessage(QStringLiteral("正在取消显示金字塔构建…"));
    });
    overviewProgressDialog_->show();
    statusBar()->showMessage(QStringLiteral("正在后台构建显示金字塔…"));

    overviewProgressTimer_ = new QTimer(this);
    overviewProgressTimer_->setInterval(100);
    connect(overviewProgressTimer_, &QTimer::timeout, this, [this, job] {
        updateOverviewProgress(job);
    });
    overviewProgressTimer_->start();

    QThread* thread = QThread::create([job] { buildOverviewCache(job); });
    overviewThread_ = thread;
    connect(thread, &QThread::finished, this, [this, thread, job] {
        thread->wait();
        overviewThread_ = nullptr;
        delete thread;
        finishOverviewJob(job);
    }, Qt::QueuedConnection);
    thread->start();
}

void MainWindow::updateOverviewProgress(const std::shared_ptr<OverviewJob>& job) {
    if (overviewProgressDialog_) {
        overviewProgressDialog_->setValue(job->progress.load(std::memory_order_relaxed));
    }
}

void MainWindow::buildOverviewCache(const std::shared_ptr<OverviewJob>& job) {
    try {
        CPLSetThreadLocalConfigOption("USE_RRD", "NO");
        CPLSetThreadLocalConfigOption("HFA_USE_RRD", "NO");
        CPLErrorReset();
        const QByteArray encodedPath = job->path.toUtf8();
        auto dataset = openReadOnlyDataset(encodedPath);
        if (!dataset) {
            job->error = overviewGdalError(QStringLiteral("无法打开影像。"));
            return;
        }
        const int datasetBandCount = dataset->GetRasterCount();
        const int bandsWithOverviews = countBandsWithOverviews(dataset.get());
        if (bandsWithOverviews > 0) {
            job->alreadyHasOverviews = bandsWithOverviews == datasetBandCount;
            job->partialOverviews = !job->alreadyHasOverviews;
            return;
        }
        const QString sidecarPath = job->path + QStringLiteral(".ovr");
        if (QFileInfo::exists(sidecarPath)) {
            job->sidecarConflict = true;
            return;
        }
        if (job->cancel.load(std::memory_order_relaxed)) {
            job->cancelled = true;
            return;
        }
        const int longestSide = std::max(dataset->GetRasterXSize(), dataset->GetRasterYSize());
        job->levels = overviewLevels(longestSide);
        if (job->levels.empty()) {
            job->error = QStringLiteral("当前影像尺寸无需构建显示金字塔。");
            return;
        }
        auto progress = [](double fraction, const char*, void* context) -> int {
            auto* current = static_cast<OverviewJob*>(context);
            if (std::isfinite(fraction)) {
                current->progress.store(int(std::clamp(fraction, 0.0, 1.0) * 100),
                                        std::memory_order_relaxed);
            }
            return current->cancel.load(std::memory_order_relaxed) ? FALSE : TRUE;
        };
        CPLErrorReset();
        const CPLErr result = dataset->BuildOverviews(job->resampling.constData(),
            static_cast<int>(job->levels.size()), job->levels.data(), 0, nullptr,
            progress, job.get());
        if (result != CE_None) {
            job->cancelled = job->cancel.load(std::memory_order_relaxed);
            if (!job->cancelled) {
                job->error = overviewGdalError(QStringLiteral("GDAL 无法构建显示金字塔。"));
            }
            dataset.reset();
            if (QFileInfo::exists(sidecarPath) && !QFile::remove(sidecarPath)) {
                job->error += QStringLiteral("\n未能清理未完成的 .ovr，请检查该文件。");
            }
            return;
        }
        dataset.reset();
        if (!QFileInfo::exists(sidecarPath)) {
            job->error = QStringLiteral("GDAL 已完成处理，但未生成预期的 .ovr 文件。当前格式可能不支持此外部缓存。");
            return;
        }
        auto verified = openReadOnlyDataset(encodedPath);
        const bool allBandsHaveOverviews = verified && verified->GetRasterCount() == datasetBandCount &&
            overviewBandsSufficient(verified.get(), job->levels.size());
        if (!allBandsHaveOverviews) {
            job->error = QStringLiteral(".ovr 已生成，但 GDAL 重新打开后未识别到金字塔。请检查文件格式。");
            verified.reset();
            if (!QFile::remove(sidecarPath)) {
                job->error += QStringLiteral("\n未能清理无法使用的 .ovr，请检查该文件。");
            }
            return;
        }
        job->progress.store(100, std::memory_order_relaxed);
        job->succeeded = true;
    } catch (const std::exception& exception) {
        job->error = QStringLiteral("构建显示金字塔时出错：%1").arg(QString::fromUtf8(exception.what()));
    }
}

void MainWindow::finishOverviewJob(const std::shared_ptr<OverviewJob>& job) {
    clearOverviewUi();
    if (job->alreadyHasOverviews) {
        statusBar()->showMessage(QStringLiteral("影像已有可用的显示金字塔。"));
        QMessageBox::information(this, QStringLiteral("已有显示金字塔"),
                                 QStringLiteral("GDAL 已识别到这幅影像的缩略层，无需重复构建。"));
        return;
    }
    if (job->partialOverviews) {
        statusBar()->showMessage(QStringLiteral("只有部分波段有显示金字塔，未改写已有缓存。"));
        QMessageBox::warning(this, QStringLiteral("部分波段已有金字塔"),
                             QStringLiteral("GDAL 发现只有部分波段已有缩略层。为避免覆盖已有层，程序没有继续构建。"));
        return;
    }
    if (job->sidecarConflict) {
        const QString message = QStringLiteral("同名 .ovr 文件已存在，但 GDAL 未将它识别为当前影像的缩略层；为避免覆盖，已停止。\n%1.ovr")
                                    .arg(job->path);
        statusBar()->showMessage(QStringLiteral("显示金字塔未构建：同名 .ovr 已存在。"));
        QMessageBox::warning(this, QStringLiteral("缓存文件已存在"), message);
        return;
    }
    if (job->cancelled) {
        log_->append(QStringLiteral("已取消构建显示金字塔：") + job->path);
        statusBar()->showMessage(QStringLiteral("已取消显示金字塔构建。"));
        if (!job->error.isEmpty()) {
            log_->append(job->error);
            QMessageBox::warning(this, QStringLiteral("缓存清理未完成"), job->error);
        }
        return;
    }
    if (!job->succeeded) {
        const QString message = job->error.isEmpty()
            ? QStringLiteral("构建失败，请检查源影像及其所在目录的读写权限。") : job->error;
        log_->append(QStringLiteral("显示金字塔构建失败：") + message);
        statusBar()->showMessage(QStringLiteral("显示金字塔构建失败。"));
        QMessageBox::warning(this, QStringLiteral("构建失败"), message);
        return;
    }
    applyBuiltOverviews(job);
}

void MainWindow::clearOverviewUi() {
    overviewJob_.reset();
    overviewAction_->setEnabled(true);
    if (overviewProgressTimer_) {
        overviewProgressTimer_->stop();
        overviewProgressTimer_->deleteLater();
        overviewProgressTimer_ = nullptr;
    }
    if (overviewProgressDialog_) {
        overviewProgressDialog_->close();
        overviewProgressDialog_->deleteLater();
        overviewProgressDialog_ = nullptr;
    }
}

void MainWindow::applyBuiltOverviews(const std::shared_ptr<OverviewJob>& job) {
    QStringList factors;
    for (int level : job->levels) factors << QString::number(level);
    log_->append(QStringLiteral("已构建外部 .ovr 显示金字塔（缩小因子 %1）：%2.ovr")
                     .arg(factors.join(QStringLiteral("、")), job->path));
    if (job->generation != metadataGeneration_.load(std::memory_order_relaxed) ||
        job->path != document_.path()) {
        statusBar()->showMessage(QStringLiteral("显示金字塔已创建；重新打开该影像即可使用。"));
        return;
    }
    QString error;
    if (!document_.open(job->path, &error)) {
        statusBar()->showMessage(QStringLiteral("显示金字塔已创建；重新打开影像即可使用。"));
        log_->append(QStringLiteral("自动刷新影像失败：") + error);
        return;
    }
    canvas_->setDocument(&document_);
    const std::uint64_t generation = metadataGeneration_.fetch_add(1, std::memory_order_relaxed) + 1;
    resetMetadataView();
    queueMetadataLoad(generation);
    statusBar()->showMessage(QStringLiteral("显示金字塔已创建并启用：%1.ovr").arg(job->path));
}

void MainWindow::calculateStatistics(bool showDialog) {
    if (!document_.isOpen()) {
        if (showDialog) QMessageBox::information(this, QStringLiteral("未打开影像"), QStringLiteral("请先打开影像。"));
        return;
    }
    if (statsThread_) return;
    struct Job {
        QString path;
        QString error;
        RasterStatistics result;
        bool ok = false;
    };
    auto job = std::make_shared<Job>();
    job->path = document_.path();
    calculateButton_->setEnabled(false);
    statusBar()->showMessage(QStringLiteral("正在后台计算完整影像统计量…"));
    statsThread_ = QThread::create([job] {
        job->ok = computeRasterStatistics(job->path, &job->result, &job->error);
    });
    QThread* thread = statsThread_;
    connect(thread, &QThread::finished, this, [this, thread, job, showDialog] {
        thread->wait();
        statsThread_ = nullptr;
        delete thread;
        calculateButton_->setEnabled(true);
        if (job->path != document_.path()) return;
        if (!job->ok) {
            log_->append(QStringLiteral("统计失败：") + job->error);
            statusBar()->showMessage(QStringLiteral("统计失败：") + job->error);
            if (showDialog) QMessageBox::warning(this, QStringLiteral("统计失败"), job->error);
            return;
        }
        applyStatistics(std::move(job->result));
    });
    thread->start();
}

void MainWindow::applyStatistics(RasterStatistics result) {
    statistics_ = std::move(result);
    statisticsReady_ = true;
    statsInfo_->setPlainText(formatStatisticsText().join("\n"));
    updateHistogramBandCombo();
    showHistogram(0);
    statsDock_->raise();
    statusBar()->showMessage(QStringLiteral("统计完成：%1 波段").arg(statistics_.bands.size()));
    log_->append(QStringLiteral("已计算完整影像统计量：") + document_.path());
}

QStringList MainWindow::formatStatisticsText() const {
    QStringList lines;
    lines << QStringLiteral("有效像元统计；方差为总体方差（分母 N）。")
          << QStringLiteral("直方图：各波段最小值到最大值等宽分为 256 桶。")
          << QStringLiteral("共同样本中方差为 0 时，相关系数未定义，矩阵按 0 显示。")
          << QString();
    for (size_t i = 0; i < statistics_.bands.size(); ++i) {
        const auto& b = statistics_.bands[i];
        lines << QStringLiteral("波段 %1  N=%2").arg(i + 1).arg(b.validCount);
        if (b.validCount == 0) {
            lines << QStringLiteral("  无有效像元，统计量未定义");
        } else {
            lines << QStringLiteral("  最小 %1  最大 %2").arg(b.min, 0, 'g', 9).arg(b.max, 0, 'g', 9)
                  << QStringLiteral("  均值 %1  方差 %2").arg(b.mean, 0, 'g', 9).arg(b.variance, 0, 'g', 9);
        }
        lines << QString();
    }
    lines << QStringLiteral("波段间统计（所有波段均有效的共同像元 N=%1）").arg(statistics_.jointValidCount)
          << QStringLiteral("协方差矩阵：");
    QStringList header{QStringLiteral("       ")};
    for (size_t i = 0; i < statistics_.bands.size(); ++i) {
        header << QString("%1").arg(QString("B%1").arg(i + 1), 11);
    }
    lines << header.join(" ");
    lines << formatMatrixRows(statistics_.covariance);
    lines << QString() << QStringLiteral("相关系数矩阵：");
    lines << header.join(" ");
    lines << formatMatrixRows(statistics_.correlation);
    return lines;
}

void MainWindow::updateHistogramBandCombo() {
    histogramBand_->clear();
    for (size_t i = 0; i < statistics_.bands.size(); ++i) {
        histogramBand_->addItem(QStringLiteral("波段 %1 直方图").arg(i + 1));
    }
    histogramBand_->setEnabled(true);
}

void MainWindow::showHistogram(int bandIndex) {
    if (!statisticsReady_ || bandIndex < 0 || bandIndex >= int(statistics_.bands.size())) {
        histogram_->setBand(nullptr, {});
        return;
    }
    histogram_->setBand(&statistics_.bands[bandIndex], QStringLiteral("波段 %1 · 256 桶").arg(bandIndex + 1));
}

bool MainWindow::smokeCheck() {
    if (!document_.isOpen()) return true;
    const QRect source(0, 0, std::min(64, document_.width()), std::min(64, document_.height()));
    if (!checkWindowRendering(source)) return false;
    std::vector<double> values;
    if (!readCenterPixelValues(&values)) return false;
    if (!checkGeoTiffRoundTrip(values)) return false;
    calculateStatistics(false);
    if (statsThread_) waitForStatisticsThread();
    if (!statisticsReady_ || statistics_.bands.size() != size_t(document_.bandCount())) {
        std::cerr << "Statistics failed\n";
        return false;
    }
    return true;
}

bool MainWindow::checkWindowRendering(const QRect& source) {
    QString error;
    QImage gray;
    if (!document_.render(source, QSize(64, 64), {1, 1, 1}, DisplayMode::Gray, &gray, &error) || gray.isNull()) {
        std::cerr << "Gray window render failed\n";
        return false;
    }
    if (document_.bandCount() >= 3) {
        QImage rgb;
        if (!document_.render(source, QSize(64, 64), {1, 2, 3}, DisplayMode::Rgb, &rgb, &error) || rgb.isNull()) {
            std::cerr << "RGB window render failed\n";
            return false;
        }
    }
    QImage pseudo;
    if (!document_.render(source, QSize(64, 64), {1, 1, 1}, DisplayMode::PseudoColor, &pseudo, &error) ||
        pseudo.isNull()) {
        std::cerr << "Pseudo-color window render failed\n";
        return false;
    }
    bool colored = false;
    for (int y = 0; y < pseudo.height() && !colored; ++y) {
        for (int x = 0; x < pseudo.width(); ++x) {
            if (qAlpha(pseudo.pixel(x, y)) != 0 && pseudo.pixel(x, y) != gray.pixel(x, y)) {
                colored = true;
                break;
            }
        }
    }
    if (!colored) {
        std::cerr << "Pseudo-color render is not colored\n";
        return false;
    }
    return true;
}

bool MainWindow::readCenterPixelValues(std::vector<double>* values) {
    QString error;
    if (!document_.pixelValues(document_.width() / 2, document_.height() / 2, values, &error) ||
        values->size() != size_t(document_.bandCount())) {
        std::cerr << "Pixel query failed\n";
        return false;
    }
    return true;
}

bool MainWindow::checkGeoTiffRoundTrip(const std::vector<double>& values) {
    QString error;
    QTemporaryDir temp;
    if (!temp.isValid()) return false;
    const QString copy = temp.path() + "/openrs-roundtrip-copy.tif";
    RasterDocument reopened;
    if (!document_.exportGeoTiff(copy, &error) || !reopened.open(copy, &error) ||
        reopened.width() != document_.width() || reopened.height() != document_.height() ||
        reopened.bandCount() != document_.bandCount()) {
        std::cerr << "GeoTIFF export/readback failed\n";
        return false;
    }
    std::vector<double> copied;
    if (!reopened.pixelValues(document_.width() / 2, document_.height() / 2, &copied, &error) || copied != values) {
        std::cerr << "GeoTIFF pixel readback differs\n";
        return false;
    }
    return true;
}

void MainWindow::waitForStatisticsThread() {
    QEventLoop loop;
    QTimer poll;
    poll.setInterval(10);
    connect(&poll, &QTimer::timeout, &loop, [this, &loop] {
        if (!statsThread_) loop.quit();
    });
    QTimer deadline;
    deadline.setSingleShot(true);
    connect(&deadline, &QTimer::timeout, &loop, &QEventLoop::quit);
    poll.start();
    deadline.start(120000);
    loop.exec();
}
