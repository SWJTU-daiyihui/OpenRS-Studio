#include "FeatureDialogs.h"
#include "RasterChangeDetection.h"
#include "RasterFeature.h"
#include "RasterSegmentation.h"
#include "RasterTexture.h"

#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QSaveFile>
#include <QSpinBox>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <memory>

namespace {

QDoubleSpinBox* number(double value, double low, double high, int decimals = 4) {
    auto* spin = new QDoubleSpinBox;
    spin->setRange(low, high);
    spin->setDecimals(decimals);
    spin->setValue(value);
    return spin;
}

QComboBox* singleBandSelector(int count, int initial) {
    auto* combo = new QComboBox;
    const int bands = std::max(count, 1);
    for (int b = 1; b <= bands; ++b) combo->addItem(QStringLiteral("波段 %1").arg(b));
    combo->setCurrentIndex(std::clamp(initial, 1, bands) - 1);
    return combo;
}

QWidget* fileRow(QLineEdit* edit, QWidget* parent, bool save) {
    auto* row = new QWidget;
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(edit, 1);
    auto* browse = new QPushButton(QStringLiteral("浏览…"));
    layout->addWidget(browse);
    QObject::connect(browse, &QPushButton::clicked, parent, [=] {
        const auto path = save
            ? QFileDialog::getSaveFileName(parent, QStringLiteral("保存处理结果"), edit->text(),
                                           QStringLiteral("GeoTIFF (*.tif)"))
            : QFileDialog::getOpenFileName(parent, QStringLiteral("选择影像"), edit->text(),
                                           QStringLiteral("栅格 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) edit->setText(path);
    });
    return row;
}

QString defaultOutput(const QString& input, const QString& suffix) {
    // 处理输出默认写入工作目录 results/，保证源影像文件只读安全。
    QDir directory(QDir::current().filePath("results"));
    directory.mkpath(".");
    return directory.filePath(QFileInfo(input).completeBaseName() + "_" + suffix + "_" +
                              QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".tif");
}

using Work = std::function<bool(QString*, QString*, std::function<bool(double)>)>;

QString process(QWidget* parent, const QString& output, const QString& parameters,
                const Work& work, QString* summary) {
    if (output.trimmed().isEmpty() || QFileInfo::exists(output)) {
        QMessageBox::warning(parent, QStringLiteral("输出路径无效"),
                             QStringLiteral("请指定尚不存在的新文件，处理结果不会覆盖已有文件。"));
        return {};
    }
    if (!QFileInfo(output).dir().exists()) {
        QMessageBox::warning(parent, QStringLiteral("输出路径无效"), QStringLiteral("输出目录不存在。"));
        return {};
    }
    struct Job {
        std::atomic<int> progress{0};
        std::atomic<bool> cancel{false};
        bool ok = false;
        QString summary;
        QString error;
    };
    auto job = std::make_shared<Job>();
    QProgressDialog progress(QStringLiteral("正在处理影像…"), QStringLiteral("取消"), 0, 1000, parent);
    progress.setWindowTitle(QStringLiteral("影像处理"));
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);
    QThread* thread = QThread::create([job, work] {
        try {
            job->ok = work(&job->summary, &job->error, [job](double value) {
                job->progress.store(int(std::clamp(value, 0.0, 1.0) * 1000));
                return !job->cancel.load();
            });
        } catch (const std::exception& e) {
            job->error = QStringLiteral("处理异常：%1").arg(QString::fromUtf8(e.what()));
        }
    });
    QObject::connect(&progress, &QProgressDialog::canceled, parent, [job] { job->cancel.store(true); });
    QObject::connect(thread, &QThread::finished, &progress, &QDialog::accept, Qt::QueuedConnection);
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, &progress, [&] {
        progress.setValue(job->progress.load());
        if (!thread->isRunning()) progress.accept();
        if (job->cancel.load()) {
            progress.setLabelText(QStringLiteral("正在取消，请等待当前处理步骤结束…"));
        }
    });
    timer.start(80);
    thread->start();
    while (thread->isRunning()) progress.exec();
    thread->wait();
    timer.stop();
    delete thread;
    if (!job->ok) {
        QMessageBox::warning(parent, QStringLiteral("处理未完成"),
                             job->error.isEmpty() ? QStringLiteral("处理已取消。") : job->error);
        return {};
    }
    const QString details = parameters + "\n" + job->summary + QStringLiteral("\n输出：") + output;
    QSaveFile record(output + ".processing.txt");
    if (!QFileInfo::exists(record.fileName()) && record.open(QIODevice::WriteOnly)) {
        record.write(details.toUtf8());
        record.commit();
    }
    if (summary) *summary = details;
    return output;
}

void addButtons(QDialog& dialog, QVBoxLayout* layout) {
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("处理并加载"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);
}

QFormLayout* makeForm(QVBoxLayout* layout, QLabel* hint) {
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);
    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);
    return form;
}

} // namespace

QString showSegmentationDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                               int initialMethod) {
    QDialog dialog(parent);
    dialog.setObjectName("segmentationDialog");
    dialog.setWindowTitle(QStringLiteral("阈值分割与标记控制分水岭分割"));
    dialog.resize(700, 520);
    auto* layout = new QVBoxLayout(&dialog);
    auto* hint = new QLabel(QStringLiteral("阈值法输出 255=前景、0=背景 的单波段 Byte 影像；"
                                           "分水岭输出 1..N 的区域编号，0 表示分水岭边界线或无效像元。"));
    auto* form = makeForm(layout, hint);
    auto* method = new QComboBox;
    method->setObjectName("segmentationMethod");
    method->addItems({
        QStringLiteral("迭代阈值法"),
        QStringLiteral("最大类间方差法（Otsu）"),
        QStringLiteral("标记控制分水岭分割")
    });
    method->setCurrentIndex(std::clamp(initialMethod, 0, method->count() - 1));
    form->addRow(QStringLiteral("分割方法"), method);
    auto* band = singleBandSelector(bands, 1);
    band->setObjectName("segmentationBand");
    form->addRow(QStringLiteral("输入波段"), band);
    auto* tolerance = number(0.5, 0.001, 1000, 4);
    tolerance->setObjectName("segmentationTolerance");
    form->addRow(QStringLiteral("收敛容差（灰度级）"), tolerance);
    auto* iterations = new QSpinBox;
    iterations->setObjectName("segmentationIterations");
    iterations->setRange(1, 1000);
    iterations->setValue(100);
    form->addRow(QStringLiteral("最大迭代次数"), iterations);
    auto* bins = new QSpinBox;
    bins->setObjectName("segmentationBins");
    bins->setRange(16, 1024);
    bins->setValue(256);
    form->addRow(QStringLiteral("Otsu 候选级数"), bins);
    auto* marker = number(-1.0, -1.0, 1e9, 4);
    marker->setObjectName("segmentationMarkerThreshold");
    marker->setToolTip(QStringLiteral("梯度低于该值的像元作为内部种子标记；-1 表示按梯度图的 Otsu 阈值自动确定。"));
    form->addRow(QStringLiteral("分水岭标记阈值"), marker);
    auto* smoothing = new QSpinBox;
    smoothing->setObjectName("segmentationSmoothing");
    smoothing->setRange(0, 10);
    smoothing->setValue(2);
    form->addRow(QStringLiteral("平滑次数"), smoothing);
    auto* output = new QLineEdit(defaultOutput(input, "segmentation"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));
    auto update = [=] {
        const int index = method->currentIndex();
        form->setRowVisible(tolerance, index == 0);
        form->setRowVisible(iterations, index == 0);
        form->setRowVisible(bins, index != 0);
        form->setRowVisible(marker, index == 2);
        form->setRowVisible(smoothing, index == 2);
    };
    QObject::connect(method, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    update();
    addButtons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) return {};
    SegmentationOptions options;
    options.method = static_cast<SegmentationMethod>(method->currentIndex());
    options.band = band->currentIndex() + 1;
    options.tolerance = tolerance->value();
    options.maxIterations = iterations->value();
    options.histogramBins = bins->value();
    options.markerThreshold = marker->value();
    options.smoothingIterations = smoothing->value();
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("输入：%1\n方法：%2\n波段：%3\n容差：%4；最大迭代：%5；候选级数：%6")
        .arg(input, method->currentText()).arg(options.band).arg(options.tolerance)
        .arg(options.maxIterations).arg(options.histogramBins);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       SegmentationReport report;
                       const bool ok = segmentRaster(input, path, options, &report, e, p);
                       if (ok) *s = report.summaryText();
                       return ok;
                   }, summary);
}

QString showHarrisDialog(const QString& input, int bands, QWidget* parent, QString* summary) {
    QDialog dialog(parent);
    dialog.setObjectName("harrisDialog");
    dialog.setWindowTitle(QStringLiteral("Harris 角点特征检测"));
    dialog.resize(680, 520);
    auto* layout = new QVBoxLayout(&dialog);
    auto* hint = new QLabel(QStringLiteral("输出单波段 Float32 角点响应图并附加 .corners.csv 角点坐标表。"
                                           "响应图可直接灰度或伪彩色显示，缺测像元设为 NoData。"));
    auto* form = makeForm(layout, hint);
    auto* band = singleBandSelector(bands, 1);
    band->setObjectName("harrisBand");
    form->addRow(QStringLiteral("输入波段"), band);
    auto* sigma = number(1.0, 0.1, 10, 3);
    sigma->setObjectName("harrisSigma");
    form->addRow(QStringLiteral("高斯平滑标准差 σ"), sigma);
    auto* k = number(0.04, 0.001, 0.24, 4);
    k->setObjectName("harrisK");
    form->addRow(QStringLiteral("响应系数 k"), k);
    auto* ratio = number(0.02, 0.0001, 1, 4);
    ratio->setObjectName("harrisThreshold");
    form->addRow(QStringLiteral("角点阈值比例"), ratio);
    auto* radius = new QSpinBox;
    radius->setObjectName("harrisRadius");
    radius->setRange(1, 10);
    radius->setValue(1);
    form->addRow(QStringLiteral("非极大抑制半径（像元）"), radius);
    auto* corners = new QSpinBox;
    corners->setObjectName("harrisMaxCorners");
    corners->setRange(1, 100000);
    corners->setValue(500);
    form->addRow(QStringLiteral("角点数量上限"), corners);
    auto* output = new QLineEdit(defaultOutput(input, "harris"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));
    addButtons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) return {};
    HarrisOptions options;
    options.band = band->currentIndex() + 1;
    options.sigma = sigma->value();
    options.k = k->value();
    options.thresholdRatio = ratio->value();
    options.nonMaxRadius = radius->value();
    options.maxCorners = corners->value();
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("输入：%1\n方法：Harris\n波段：%2\nσ=%3；k=%4；阈值比例=%5；抑制半径=%6；上限=%7")
        .arg(input).arg(options.band).arg(options.sigma).arg(options.k).arg(options.thresholdRatio)
        .arg(options.nonMaxRadius).arg(options.maxCorners);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       HarrisReport report;
                       const bool ok = detectHarrisCorners(input, path, options, &report, e, p);
                       if (ok) *s = report.summaryText();
                       return ok;
                   }, summary);
}

QString showHoughDialog(const QString& input, int bands, QWidget* parent, QString* summary) {
    QDialog dialog(parent);
    dialog.setObjectName("houghDialog");
    dialog.setWindowTitle(QStringLiteral("Canny 边缘与 Hough 直线检测"));
    dialog.resize(680, 620);
    auto* layout = new QVBoxLayout(&dialog);
    auto* hint = new QLabel(QStringLiteral("先用高斯平滑、Sobel 梯度、方向非极大值抑制与双阈值滞后连接提取 Canny 边缘，"
                                           "再在 (ρ, θ) 参数空间累加投票。输出 255=直线、128=其余边缘、0=背景，并附加 .lines.csv。"));
    auto* form = makeForm(layout, hint);
    auto* band = singleBandSelector(bands, 1);
    band->setObjectName("houghBand");
    form->addRow(QStringLiteral("输入波段"), band);
    auto* sigma = number(1.4, 0.1, 10, 3);
    sigma->setObjectName("houghSigma");
    form->addRow(QStringLiteral("边缘高斯平滑 σ"), sigma);
    auto* high = number(0.2, 0.001, 1, 4);
    high->setObjectName("houghHigh");
    form->addRow(QStringLiteral("Canny 高阈值比例"), high);
    auto* low = number(0.4, 0.001, 0.99, 4);
    low->setObjectName("houghLow");
    form->addRow(QStringLiteral("Canny 低阈值比例（相对高阈值）"), low);
    auto* theta = number(1.0, 0.1, 10, 2);
    theta->setObjectName("houghTheta");
    form->addRow(QStringLiteral("角度步长（°）"), theta);
    auto* rho = number(1.0, 0.1, 10, 2);
    rho->setObjectName("houghRho");
    form->addRow(QStringLiteral("距离步长（像元）"), rho);
    auto* vote = number(0.35, 0.01, 1, 4);
    vote->setObjectName("houghVote");
    form->addRow(QStringLiteral("峰值阈值比例"), vote);
    auto* suppress = new QSpinBox;
    suppress->setObjectName("houghSuppress");
    suppress->setRange(1, 30);
    suppress->setValue(4);
    form->addRow(QStringLiteral("峰值抑制半径（格）"), suppress);
    auto* lines = new QSpinBox;
    lines->setObjectName("houghMaxLines");
    lines->setRange(1, 200);
    lines->setValue(12);
    form->addRow(QStringLiteral("直线数量上限"), lines);
    auto* output = new QLineEdit(defaultOutput(input, "hough"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));
    addButtons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) return {};
    HoughOptions options;
    options.band = band->currentIndex() + 1;
    options.sigma = sigma->value();
    options.highThresholdRatio = high->value();
    options.lowThresholdRatio = low->value();
    options.thetaStep = theta->value();
    options.rhoStep = rho->value();
    options.voteRatio = vote->value();
    options.neighborSuppress = suppress->value();
    options.maxLines = lines->value();
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("输入：%1\n方法：Hough\n波段：%2\nσ=%3；高阈值比例=%4；低阈值比例=%5\n"
                                              "θ步长=%6°；ρ步长=%7；峰值比例=%8；抑制=%9；上限=%10")
        .arg(input).arg(options.band).arg(options.sigma).arg(options.highThresholdRatio)
        .arg(options.lowThresholdRatio).arg(options.thetaStep).arg(options.rhoStep)
        .arg(options.voteRatio).arg(options.neighborSuppress).arg(options.maxLines);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       HoughReport report;
                       const bool ok = detectHoughLines(input, path, options, &report, e, p);
                       if (ok) *s = report.summaryText();
                       return ok;
                   }, summary);
}

QString showGlcmDialog(const QString& input, int bands, QWidget* parent, QString* summary) {
    QDialog dialog(parent);
    dialog.setObjectName("glcmDialog");
    dialog.setWindowTitle(QStringLiteral("灰度共生矩阵（GLCM）纹理特征"));
    dialog.resize(680, 480);
    auto* layout = new QVBoxLayout(&dialog);
    auto* hint = new QLabel(QStringLiteral("以滑动窗口为单位统计 GLCM，四个方向 0°/45°/90°/135° 合并归一化后"
                                           "计算角二阶矩（ASM）、对比度、逆差矩（IDM）与熵，输出四波段 Float32 纹理影像。"));
    auto* form = makeForm(layout, hint);
    auto* band = singleBandSelector(bands, 1);
    band->setObjectName("glcmBand");
    form->addRow(QStringLiteral("输入波段"), band);
    auto* window = new QSpinBox;
    window->setObjectName("glcmWindow");
    window->setRange(3, 15);
    window->setSingleStep(2);
    window->setValue(5);
    form->addRow(QStringLiteral("窗口边长（奇数）"), window);
    auto* levels = new QSpinBox;
    levels->setObjectName("glcmLevels");
    levels->setRange(4, 64);
    levels->setValue(16);
    form->addRow(QStringLiteral("灰度量化级数"), levels);
    auto* distance = new QSpinBox;
    distance->setObjectName("glcmDistance");
    distance->setRange(1, 4);
    distance->setValue(1);
    form->addRow(QStringLiteral("共生距离 d"), distance);
    auto* output = new QLineEdit(defaultOutput(input, "glcm"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));
    addButtons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) return {};
    GlcmOptions options;
    options.band = band->currentIndex() + 1;
    options.windowSize = window->value();
    options.levels = levels->value();
    options.distance = distance->value();
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("输入：%1\n方法：GLCM\n波段：%2\n窗口=%3；量化级=%4；d=%5")
        .arg(input).arg(options.band).arg(options.windowSize).arg(options.levels).arg(options.distance);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       GlcmReport report;
                       const bool ok = computeGlcmTexture(input, path, options, &report, e, p);
                       if (ok) *s = report.summaryText();
                       return ok;
                   }, summary);
}

QString showChangeDetectionDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                                  int initialMethod) {
    QDialog dialog(parent);
    dialog.setObjectName("changeDialog");
    dialog.setWindowTitle(QStringLiteral("双时相遥感变化检测"));
    dialog.resize(720, 620);
    auto* layout = new QVBoxLayout(&dialog);
    auto* hint = new QLabel(QStringLiteral("按「空间配准 → 多波段差异度量 → 自动/统计阈值分割 → 形态学后处理」执行："
                                           "先逐像元计算变化强度，再分割变化与未变化区域，最后通过形态学开运算与最小图斑过滤抑制碎斑噪声，"
                                           "输出变化区域高亮为红色的三波段叠加图。"));
    auto* form = makeForm(layout, hint);
    auto* beforeEdit = new QLineEdit(input);
    beforeEdit->setObjectName("changeBefore");
    auto* beforeRow = new QWidget;
    auto* beforeLayout = new QHBoxLayout(beforeRow);
    beforeLayout->setContentsMargins(0, 0, 0, 0);
    beforeLayout->addWidget(beforeEdit, 1);
    auto* browseBefore = new QPushButton(QStringLiteral("浏览…"));
    beforeLayout->addWidget(browseBefore);
    form->addRow(QStringLiteral("前时相影像"), beforeRow);

    auto* afterEdit = new QLineEdit;
    afterEdit->setObjectName("changeAfter");
    auto* afterRow = new QWidget;
    auto* afterLayout = new QHBoxLayout(afterRow);
    afterLayout->setContentsMargins(0, 0, 0, 0);
    afterLayout->addWidget(afterEdit, 1);
    auto* browse = new QPushButton(QStringLiteral("浏览…"));
    afterLayout->addWidget(browse);
    QObject::connect(browse, &QPushButton::clicked, &dialog, [&] {
        const QString startDir = !afterEdit->text().trimmed().isEmpty()
            ? afterEdit->text().trimmed()
            : QFileInfo(beforeEdit->text().trimmed()).absolutePath();
        const auto path = QFileDialog::getOpenFileName(&dialog, QStringLiteral("选择后时相影像"),
            startDir, QStringLiteral("栅格 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) afterEdit->setText(path);
    });
    form->addRow(QStringLiteral("后时相影像"), afterRow);

    auto* method = new QComboBox;
    method->setObjectName("changeMethod");
    method->addItems({
        QStringLiteral("差值法（|后−前|）"),
        QStringLiteral("比值法（|后/前−1|）"),
        QStringLiteral("变化向量分析 CVA")
    });
    method->setCurrentIndex(std::clamp(initialMethod, 0, method->count() - 1));
    form->addRow(QStringLiteral("比较方法"), method);

    auto* bandsCombo = new QComboBox;
    bandsCombo->setObjectName("changeBands");
    bandsCombo->addItem(QStringLiteral("全部共同波段"));
    for (int b = 1; b <= std::max(bands, 1); ++b) {
        bandsCombo->addItem(QStringLiteral("波段 %1").arg(b));
    }
    form->addRow(QStringLiteral("参与波段"), bandsCombo);

    auto* thresholdMode = new QComboBox;
    thresholdMode->setObjectName("changeThresholdMode");
    thresholdMode->addItems({
        QStringLiteral("Otsu 自动阈值"),
        QStringLiteral("人工阈值"),
        QStringLiteral("均值 + k·标准差")
    });
    form->addRow(QStringLiteral("阈值方法"), thresholdMode);

    auto* manual = number(0, 0, 1e9, 6);
    manual->setObjectName("changeManual");
    form->addRow(QStringLiteral("人工阈值"), manual);
    auto* sigmaFactor = number(2.0, 0.1, 10, 3);
    sigmaFactor->setObjectName("changeSigma");
    form->addRow(QStringLiteral("标准差倍数 k"), sigmaFactor);
    auto* openRadius = new QSpinBox;
    openRadius->setObjectName("changeOpen");
    openRadius->setRange(0, 10);
    openRadius->setValue(1);
    form->addRow(QStringLiteral("开运算半径（像元，0=不做）"), openRadius);
    auto* minimumPatch = new QSpinBox;
    minimumPatch->setObjectName("changePatch");
    minimumPatch->setRange(0, 1000000);
    minimumPatch->setValue(30);
    form->addRow(QStringLiteral("最小图斑（像元，0=不过滤）"), minimumPatch);

    auto* output = new QLineEdit(defaultOutput(input.isEmpty() ? QStringLiteral("change") : input, "change"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));

    QObject::connect(browseBefore, &QPushButton::clicked, &dialog, [&] {
        const auto path = QFileDialog::getOpenFileName(&dialog, QStringLiteral("选择前时相影像"),
            beforeEdit->text().trimmed(), QStringLiteral("栅格 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) {
            beforeEdit->setText(path);
            if (input.isEmpty()) output->setText(defaultOutput(path, "change"));
        }
    });
    auto update = [=] {
        const int mode = thresholdMode->currentIndex();
        form->setRowVisible(manual, mode == 1);
        form->setRowVisible(sigmaFactor, mode == 2);
    };
    QObject::connect(thresholdMode, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    update();
    addButtons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) return {};

    const QString before = beforeEdit->text().trimmed();
    const QString after = afterEdit->text().trimmed();
    if (before.isEmpty() || after.isEmpty()) {
        QMessageBox::warning(parent, QStringLiteral("参数无效"),
                             QStringLiteral("请分别选择前时相与后时相影像。"));
        return {};
    }
    ChangeDetectionOptions options;
    options.method = static_cast<ChangeMethod>(method->currentIndex());
    options.thresholdMode = static_cast<ChangeThresholdMode>(thresholdMode->currentIndex());
    options.band = bandsCombo->currentIndex();
    options.manualThreshold = manual->value();
    options.sigmaFactor = sigmaFactor->value();
    options.openRadius = openRadius->value();
    options.minimumPatchPixels = minimumPatch->value();
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("前时相：%1\n后时相：%2\n方法：%3\n阈值：%4；人工阈值=%5；k=%6\n"
                                              "波段：%7\n开运算=%8；最小图斑=%9")
        .arg(before, after, method->currentText(), thresholdMode->currentText())
        .arg(options.manualThreshold).arg(options.sigmaFactor).arg(bandsCombo->currentText())
        .arg(options.openRadius).arg(options.minimumPatchPixels);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       ChangeDetectionReport report;
                       const bool ok = detectChanges(before, after, path, options, &report, e, p);
                       if (ok) *s = report.summaryText();
                       return ok;
                   }, summary);
}
