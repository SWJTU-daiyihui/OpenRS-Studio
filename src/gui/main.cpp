#include "MainWindow.h"
#include "PipelineEngine.h"
#include "RasterCanvas.h"
#include "ThemeManager.h"

#include <QAction>
#include <QApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QFontDatabase>
#include <QHash>
#include <QMessageBox>
#include <QPushButton>
#include <QTemporaryDir>
#include <QTimer>
#include <QTranslator>

#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

// 内置中文标准按钮与文件对话框短语翻译器，确保无外部 Qt 翻译包时仍呈纯中文界面。
class ChineseUiTranslator final : public QTranslator {
public:
    bool isEmpty() const override { return false; }
    QString translate(const char*, const char* source, const char*, int) const override {
        static const QHash<QString, QString> words{
            {"OK", QStringLiteral("确定")}, {"&OK", QStringLiteral("确定")},
            {"Cancel", QStringLiteral("取消")}, {"&Cancel", QStringLiteral("取消")},
            {"Close", QStringLiteral("关闭")}, {"&Close", QStringLiteral("关闭")},
            {"Save", QStringLiteral("保存")}, {"&Save", QStringLiteral("保存")},
            {"Open", QStringLiteral("打开")}, {"&Open", QStringLiteral("打开")},
            {"Yes", QStringLiteral("是")}, {"&Yes", QStringLiteral("是")},
            {"No", QStringLiteral("否")}, {"&No", QStringLiteral("否")},
            {"Apply", QStringLiteral("应用")}, {"&Apply", QStringLiteral("应用")},
            {"Reset", QStringLiteral("重置")}, {"Restore Defaults", QStringLiteral("恢复默认")},
            {"Abort", QStringLiteral("中止")}, {"Retry", QStringLiteral("重试")},
            {"Ignore", QStringLiteral("忽略")}, {"Help", QStringLiteral("帮助")},
            {"Show Details...", QStringLiteral("显示详细信息…")},
            {"Hide Details...", QStringLiteral("隐藏详细信息…")},
            {"Select All", QStringLiteral("全选")}, {"&Copy", QStringLiteral("复制")},
            {"&Paste", QStringLiteral("粘贴")}, {"Cu&t", QStringLiteral("剪切")},
            {"&Undo", QStringLiteral("撤销")}, {"&Redo", QStringLiteral("重做")},
            {"Delete", QStringLiteral("删除")}, {"File name:", QStringLiteral("文件名：")},
            {"Files of type:", QStringLiteral("文件类型：")}, {"Look in:", QStringLiteral("查找范围：")}
        };
        return words.value(QString::fromUtf8(source));
    }
};

// GDAL / PROJ 往返读写自检：在临时目录创建带 EPSG:4326 空间参考与仿射变换的 GeoTIFF 并重开核验。
static bool verifyGdal() {
    QTemporaryDir temp;
    if (!temp.isValid()) return false;
    const auto path = (temp.path() + "/roundtrip.tif").toUtf8();
    auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!driver) return false;
    Dataset dataset(driver->Create(path.constData(), 8, 8, 1, GDT_UInt16, nullptr), GDALClose);
    if (!dataset) return false;
    OGRSpatialReference srs;
    if (srs.importFromEPSG(4326) != OGRERR_NONE) return false;
    srs.SetAxisMappingStrategy(OAMS_TRADITIONAL_GIS_ORDER);
    double transform[6] = {116, 0.01, 0, 40, 0, -0.01};
    if (dataset->SetSpatialRef(&srs) != CE_None || dataset->SetGeoTransform(transform) != CE_None) {
        return false;
    }
    std::vector<unsigned short> values(64, 1234);
    if (dataset->GetRasterBand(1)->RasterIO(GF_Write, 0, 0, 8, 8, values.data(), 8, 8, GDT_UInt16, 0, 0) != CE_None) {
        return false;
    }
    dataset.reset();
    dataset.reset(static_cast<GDALDataset*>(GDALOpen(path.constData(), GA_ReadOnly)));
    unsigned short pixel = 0;
    double actual[6]{};
    if (!dataset || dataset->GetRasterXSize() != 8 || !dataset->GetSpatialRef() ||
        dataset->GetGeoTransform(actual) != CE_None) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (std::abs(actual[i] - transform[i]) > 1e-10) return false;
    }
    return dataset->GetSpatialRef()->IsSame(&srs) &&
           dataset->GetRasterBand(1)->RasterIO(GF_Read, 3, 3, 1, 1, &pixel, 1, 1, GDT_UInt16, 0, 0) == CE_None &&
           pixel == 1234;
}

namespace {

struct CommandLine {
    bool smoke = false;
    bool smokeOverviews = false;
    bool rgb = false;
    bool showMetadata = false;
    bool showSpectral = false;
    bool showLegend = false;
    ThemeMode themeMode = ThemeMode::Dark;

    bool hasRasterArgument = false;
    QString rasterPath;

    bool hasSwipeRasterArgument = false;
    QString swipeRasterPath;
    double swipeRatio = 0.5;

    bool hasOverlayVectorArgument = false;
    QString overlayVectorPath;

    bool hasExportMapArgument = false;
    QString exportMapPath;
    QString mapTitle;

    bool hasPipelineArgument = false;
    QString pipelinePath;
    QString pipelineInputPath;
    QString pipelineSecondaryInputPath;
    QString pipelineBatchDir;
    QString pipelineOutputDir;

    bool hasScreenshotArgument = false;
    QString screenshotPath;
};

QString argumentValue(const QStringList& args, const QString& flag, const QString& fallback = QString()) {
    const int index = args.indexOf(flag);
    return index >= 0 && index + 1 < args.size() ? args[index + 1] : fallback;
}

CommandLine parseArguments(const QStringList& args) {
    CommandLine command;
    command.smoke = args.contains(QStringLiteral("--smoke"));
    command.smokeOverviews = command.smoke && args.contains(QStringLiteral("--smoke-overviews"));
    command.rgb = args.contains(QStringLiteral("--rgb"));
    command.showMetadata = args.contains(QStringLiteral("--show-metadata"));
    command.showSpectral = args.contains(QStringLiteral("--show-spectral"));
    command.showLegend = args.contains(QStringLiteral("--show-legend"));

    const QString themeArg = argumentValue(args, QStringLiteral("--theme"));
    if (!themeArg.isEmpty()) {
        command.themeMode = ThemeManager::parseMode(themeArg, ThemeMode::Dark);
    }

    const int rasterIndex = args.indexOf(QStringLiteral("--raster"));
    if (rasterIndex >= 0 && rasterIndex + 1 < args.size()) {
        command.hasRasterArgument = true;
        command.rasterPath = args[rasterIndex + 1];
    }

    const int swipeIndex = args.indexOf(QStringLiteral("--swipe-raster"));
    if (swipeIndex >= 0 && swipeIndex + 1 < args.size()) {
        command.hasSwipeRasterArgument = true;
        command.swipeRasterPath = args[swipeIndex + 1];
    }

    const QString ratioArg = argumentValue(args, QStringLiteral("--swipe-ratio"));
    if (!ratioArg.isEmpty()) {
        bool ok = false;
        const double parsed = ratioArg.toDouble(&ok);
        if (ok && std::isfinite(parsed)) {
            command.swipeRatio = std::clamp(parsed, 0.05, 0.95);
        }
    }

    const int overlayIndex = args.indexOf(QStringLiteral("--overlay-vector"));
    if (overlayIndex >= 0 && overlayIndex + 1 < args.size()) {
        command.hasOverlayVectorArgument = true;
        command.overlayVectorPath = args[overlayIndex + 1];
    }

    const int exportMapIndex = args.indexOf(QStringLiteral("--export-map"));
    if (exportMapIndex >= 0 && exportMapIndex + 1 < args.size()) {
        command.hasExportMapArgument = true;
        command.exportMapPath = args[exportMapIndex + 1];
    }
    command.mapTitle = argumentValue(args, QStringLiteral("--map-title"));

    const int pipelineIndex = args.indexOf(QStringLiteral("--pipeline"));
    if (pipelineIndex >= 0 && pipelineIndex + 1 < args.size()) {
        command.hasPipelineArgument = true;
        command.pipelinePath = args[pipelineIndex + 1];
    }
    command.pipelineInputPath = argumentValue(args, QStringLiteral("--input"), command.rasterPath);
    command.pipelineSecondaryInputPath = argumentValue(args, QStringLiteral("--secondary-input"));
    command.pipelineBatchDir = argumentValue(args, QStringLiteral("--batch-dir"));
    command.pipelineOutputDir = argumentValue(
        args, QStringLiteral("--output-dir"),
        QDir::current().filePath(QStringLiteral("results/pipeline_cli")));

    const int screenshotIndex = args.indexOf(QStringLiteral("--screenshot"));
    if (screenshotIndex >= 0 && screenshotIndex + 1 < args.size()) {
        command.hasScreenshotArgument = true;
        command.screenshotPath = args[screenshotIndex + 1];
    }
    return command;
}

int runHeadlessPipeline(const CommandLine& command) {
    QString error;
    if (!command.pipelineBatchDir.trimmed().isEmpty()) {
        BatchPipelineReport report;
        const bool ok = runBatchJsonPipeline(
            command.pipelinePath, command.pipelineBatchDir, command.pipelineOutputDir,
            &report, &error);
        if (!ok) {
            std::cerr << "PIPELINE_FAILED: " << error.toUtf8().constData() << "\n";
            return 10;
        }
        std::cout << report.summaryText().toUtf8().constData() << "\n"
                  << "PIPELINE_OK mode=batch files=" << report.succeededFiles
                  << " elapsed_ms=" << report.totalElapsedMs << "\n";
        return 0;
    }

    if (command.pipelineInputPath.trimmed().isEmpty()) {
        std::cerr << "PIPELINE_FAILED: missing --input <raster> or --batch-dir <dir>\n";
        return 10;
    }

    PipelineRunContext ctx;
    ctx.inputPath = command.pipelineInputPath;
    ctx.secondaryInputPath = command.pipelineSecondaryInputPath;
    ctx.outputDirectory = command.pipelineOutputDir;
    QString workDir = QDir::currentPath();
    if (!QFileInfo::exists(QDir(workDir).filePath(QStringLiteral("samples")))) {
        for (const QString& rel : {QStringLiteral("."), QStringLiteral(".."), QStringLiteral("../..")}) {
            const QString cand = QDir(QCoreApplication::applicationDirPath()).filePath(rel);
            if (QFileInfo::exists(QDir(cand).filePath(QStringLiteral("samples")))) {
                workDir = QDir::cleanPath(cand);
                break;
            }
        }
    }
    ctx.workingDirectory = workDir;
    ctx.overwriteExisting = true;

    PipelineRunReport report;
    const bool ok = runJsonPipeline(command.pipelinePath, ctx, &report, &error);
    if (!ok) {
        std::cerr << "PIPELINE_FAILED: " << error.toUtf8().constData() << "\n";
        return 10;
    }
    std::cout << report.summaryText().toUtf8().constData() << "\n"
              << "PIPELINE_OK steps=" << report.steps.size()
              << " final=" << report.finalOutputPath.toUtf8().constData()
              << " elapsed_ms=" << report.totalElapsedMs << "\n";
    return 0;
}

int prepareRasterForSmoke(CommandLine* command, std::unique_ptr<QTemporaryDir>* overviewTestDir) {
    if (!command->hasRasterArgument || !command->smokeOverviews) return 0;
    *overviewTestDir = std::make_unique<QTemporaryDir>();
    if (!(*overviewTestDir)->isValid()) return 7;
    const QString copy = (*overviewTestDir)->filePath(QFileInfo(command->rasterPath).fileName());
    if (!QFile::copy(command->rasterPath, copy)) {
        std::cerr << "Unable to copy raster for overview smoke check\n";
        return 7;
    }
    command->rasterPath = copy;
    return 0;
}

bool checkOverviewMenuForSmoke(MainWindow& window, const CommandLine& command) {
    QAction* action = nullptr;
    for (QAction* candidate : window.findChildren<QAction*>()) {
        if (candidate->text().contains(QStringLiteral("构建显示金字塔"))) {
            action = candidate;
            break;
        }
    }
    if (!action) {
        std::cerr << "Overview menu action missing\n";
        return false;
    }
    QTimer acceptChoices;
    acceptChoices.setInterval(20);
    QObject::connect(&acceptChoices, &QTimer::timeout, [&] {
        auto* dialog = qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* buttons = dialog ? dialog->findChild<QDialogButtonBox*>() : nullptr;
        if (buttons && buttons->button(QDialogButtonBox::Ok)) {
            buttons->button(QDialogButtonBox::Ok)->click();
        }
    });
    QTimer choiceDeadline;
    choiceDeadline.setSingleShot(true);
    QObject::connect(&choiceDeadline, &QTimer::timeout, [&] {
        if (auto* dialog = qobject_cast<QDialog*>(QApplication::activeModalWidget())) {
            dialog->reject();
        }
    });
    acceptChoices.start();
    choiceDeadline.start(5000);
    action->trigger();
    acceptChoices.stop();
    choiceDeadline.stop();

    QEventLoop overviewLoop;
    QTimer overviewPoll;
    overviewPoll.setInterval(20);
    QObject::connect(&overviewPoll, &QTimer::timeout, [&] {
        if (auto* box = qobject_cast<QMessageBox*>(QApplication::activeModalWidget())) {
            box->accept();
        }
        if (action->isEnabled()) overviewLoop.quit();
    });
    QTimer overviewDeadline;
    overviewDeadline.setSingleShot(true);
    QObject::connect(&overviewDeadline, &QTimer::timeout, &overviewLoop, &QEventLoop::quit);
    overviewPoll.start();
    overviewDeadline.start(30000);
    overviewLoop.exec();

    const QByteArray encodedPath = command.rasterPath.toUtf8();
    Dataset checked(static_cast<GDALDataset*>(GDALOpenEx(encodedPath.constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)), GDALClose);
    bool overviewsReady = checked && QFileInfo::exists(command.rasterPath + ".ovr");
    if (overviewsReady) {
        for (int band = 1; band <= checked->GetRasterCount(); ++band) {
            if (!checked->GetRasterBand(band) ||
                checked->GetRasterBand(band)->GetOverviewCount() == 0) {
                overviewsReady = false;
            }
        }
    }
    if (!action->isEnabled() || !overviewsReady) {
        std::cerr << "Overview menu smoke check failed\n";
        return false;
    }
    std::cout << "OVERVIEW_OK bands=" << checked->GetRasterCount()
              << " levels=" << checked->GetRasterBand(1)->GetOverviewCount() << "\n";
    return true;
}

void scheduleSmoke(QApplication& app, MainWindow& window, const CommandLine& command) {
    QTimer::singleShot(450, [&] {
        window.resize(1440, 900);
        QApplication::processEvents();

        if (!window.smokeCheck()) {
            app.exit(5);
            return;
        }
        window.waitForMetadataThread();

        if (command.hasRasterArgument) {
            auto* canvas = static_cast<RasterCanvas*>(window.centralWidget());
            if (!canvas) {
                std::cerr << "Raster canvas missing\n";
                app.exit(6);
                return;
            }
            auto waitPreview = [canvas] {
                QApplication::processEvents();
                if (canvas->isCurrentViewComplete()) return true;
                QEventLoop loop;
                QTimer poll;
                poll.setInterval(20);
                QObject::connect(&poll, &QTimer::timeout, &loop, [canvas, &loop] {
                    if (canvas->isCurrentViewComplete()) loop.quit();
                });
                QTimer deadline;
                deadline.setSingleShot(true);
                QObject::connect(&deadline, &QTimer::timeout, &loop, &QEventLoop::quit);
                poll.start();
                deadline.start(30000);
                loop.exec();
                return canvas->isCurrentViewComplete();
            };
            if (!waitPreview()) {
                std::cerr << "Fit-to-window preview timed out\n";
                app.exit(6);
                return;
            }
            canvas->actualSize();
            if (!waitPreview()) {
                std::cerr << "1:1 preview timed out\n";
                app.exit(6);
                return;
            }
            canvas->zoomIn();
            if (!waitPreview()) {
                std::cerr << "Zoomed preview timed out\n";
                app.exit(6);
                return;
            }
            canvas->fitToWindow();
            if (!waitPreview()) {
                std::cerr << "Restored preview timed out\n";
                app.exit(6);
                return;
            }
        }

        if (command.showMetadata) {
            window.showMetadataPanel();
        }
        if (command.showSpectral) {
            window.showSpectralPanel();
        }
        if (command.showLegend) {
            window.setThematicLegendVisible(true);
        }
        QApplication::processEvents();
        window.repaint();
        QApplication::processEvents();

        if (command.hasExportMapArgument) {
            if (!window.exportCartographicMapToFile(command.exportMapPath, command.mapTitle, false)) {
                std::cerr << "Failed to export publication map: "
                          << command.exportMapPath.toUtf8().constData() << "\n";
                app.exit(11);
                return;
            }
            std::cout << "MAP_EXPORT_OK path="
                      << command.exportMapPath.toUtf8().constData() << "\n";
        }

        if (command.hasScreenshotArgument) {
            QFileInfo outInfo(command.screenshotPath);
            outInfo.absoluteDir().mkpath(QStringLiteral("."));
            if (!window.grab().save(command.screenshotPath)) {
                std::cerr << "Failed to save screenshot: "
                          << command.screenshotPath.toUtf8().constData() << "\n";
                app.exit(4);
                return;
            }
        }

        if (command.smokeOverviews) {
            if (!checkOverviewMenuForSmoke(window, command)) {
                app.exit(7);
                return;
            }
        }
        std::cout << "SMOKE_OK Qt=" << qVersion() << " GDAL=" << GDALVersionInfo("RELEASE_NAME")
                  << " EPSG=4326 GeoTIFF=1234\n";
        app.quit();
    });
}

int runGui(QApplication& app, const CommandLine& command) {
    MainWindow window;
    window.setThemeMode(command.themeMode);
    window.resize(1440, 900);

    // 纯命令行专题制图导出（未开启交互且无 --smoke 时无需弹出窗口或阻塞事件循环）
    const bool headlessMapOnly = command.hasExportMapArgument &&
                                 !command.smoke &&
                                 !command.hasScreenshotArgument;
    if (!headlessMapOnly) {
        window.show();
    }

    if (!command.rasterPath.isEmpty() && !window.loadRaster(command.rasterPath, false)) {
        return 3;
    }
    if (command.rgb) {
        window.setRgbMode(true);
    }
    if (command.hasSwipeRasterArgument &&
        !window.setSwipeRaster(command.swipeRasterPath, command.swipeRatio, false)) {
        return 3;
    }
    if (command.hasOverlayVectorArgument &&
        !window.loadVectorOverlay(command.overlayVectorPath, false)) {
        return 3;
    }
    if (command.showLegend) {
        window.setThematicLegendVisible(true);
    }
    if (command.showMetadata) {
        window.showMetadataPanel();
    }
    if (command.showSpectral) {
        window.showSpectralPanel();
    }

    if (headlessMapOnly) {
        if (!window.exportCartographicMapToFile(command.exportMapPath, command.mapTitle, false)) {
            std::cerr << "Failed to export publication map: "
                      << command.exportMapPath.toUtf8().constData() << "\n";
            return 11;
        }
        std::cout << "MAP_EXPORT_OK path="
                  << command.exportMapPath.toUtf8().constData() << "\n";
        return 0;
    }

    if (command.smoke) {
        scheduleSmoke(app, window, command);
    }
    return app.exec();
}

} // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);

    const QStringList args = app.arguments();
    CommandLine command = parseArguments(args);

    GDALAllRegister();
    CPLSetConfigOption("GDAL_FILENAME_IS_UTF8", "YES");

    if (command.hasPipelineArgument) {
        return runHeadlessPipeline(command);
    }

    ThemeManager::apply(app, command.themeMode);

    ChineseUiTranslator chinese;
    app.installTranslator(&chinese);

    const int fontId = QFontDatabase::addApplicationFont("C:/Windows/Fonts/msyh.ttc");
    if (fontId >= 0) {
        const QStringList families = QFontDatabase::applicationFontFamilies(fontId);
        const QString chosen = families.contains(QStringLiteral("Microsoft YaHei UI"))
            ? QStringLiteral("Microsoft YaHei UI") : families.value(0);
        app.setFont(QFont(chosen, 10));
    }

    if (command.smoke && !verifyGdal()) {
        std::cerr << "GDAL roundtrip failed\n";
        return 2;
    }

    std::unique_ptr<QTemporaryDir> overviewTestDir;
    const int rasterSetup = prepareRasterForSmoke(&command, &overviewTestDir);
    if (rasterSetup != 0) return rasterSetup;

    return runGui(app, command);
}
