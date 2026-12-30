#include "AiInferenceDialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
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
#include <QRegularExpression>
#include <QSpinBox>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <vector>

namespace {

QString locateBundledOnnxModel() {
    const QStringList candidates{
        QDir::current().filePath(QStringLiteral("samples/models/landcover_4band_seg.onnx")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("samples/models/landcover_4band_seg.onnx")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../samples/models/landcover_4band_seg.onnx")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../../samples/models/landcover_4band_seg.onnx"))
    };
    for (const QString& path : candidates) {
        if (QFileInfo::exists(path)) {
            return QDir::cleanPath(QFileInfo(path).absoluteFilePath());
        }
    }
    return {};
}

QString defaultAiOutput(const QString& inputRaster, const QString& suffixAndExt) {
    QDir dir(QDir::current().filePath(QStringLiteral("results")));
    dir.mkpath(QStringLiteral("."));
    const QString stem = inputRaster.trimmed().isEmpty()
        ? QStringLiteral("scene")
        : QFileInfo(inputRaster).completeBaseName();
    return dir.filePath(stem + QStringLiteral("_") +
                        QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")) +
                        suffixAndExt);
}

QString formatShape(const std::vector<qint64>& dims) {
    QStringList parts;
    for (qint64 d : dims) {
        parts << (d <= 0 ? QStringLiteral("Dynamic") : QString::number(d));
    }
    return QStringLiteral("[") + parts.join(QStringLiteral(", ")) + QStringLiteral("]");
}

} // namespace

AiInferenceDialogResult showAiInferenceDialog(const QString& inputRasterPath,
                                              int rasterBandCount,
                                              QWidget* parent) {
    AiInferenceDialogResult result;
    if (!onnxRuntimeAvailable()) {
        QMessageBox::warning(parent, QStringLiteral("ONNX Runtime 未启用"),
                             QStringLiteral("当前构建未链接 ONNX Runtime C++ SDK，无法执行本地深度学习推理。"));
        return result;
    }

    QDialog dialog(parent);
    dialog.setObjectName(QStringLiteral("aiInferenceDialog"));
    dialog.setWindowTitle(QStringLiteral("ONNX Runtime 大幅面遥感语义分割（重叠滑窗汉宁羽化推理）"));
    dialog.resize(780, 640);

    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(10);

    auto* hint = new QLabel(QStringLiteral(
        "采用纯 C++17 ONNX Runtime (%1) 推理引擎，对任意幅面多光谱影像执行边界镜像延拓、重叠滑窗分块与二维汉宁窗"
        "（2D Hann Cosine Window）概率场加权无缝拼接，彻底消除瓦片接缝并输出分类 GeoTIFF 与像素级置信度图。")
        .arg(onnxRuntimeVersionString()));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    auto* inputReadOnly = new QLineEdit(inputRasterPath);
    inputReadOnly->setReadOnly(true);
    form->addRow(QStringLiteral("输入遥感影像"), inputReadOnly);

    auto* modelEdit = new QLineEdit(locateBundledOnnxModel());
    modelEdit->setPlaceholderText(QStringLiteral("选择 4D NCHW 语义分割 .onnx 模型文件…"));
    auto* modelRow = new QWidget;
    auto* modelLayout = new QHBoxLayout(modelRow);
    modelLayout->setContentsMargins(0, 0, 0, 0);
    modelLayout->addWidget(modelEdit, 1);
    auto* browseModelBtn = new QPushButton(QStringLiteral("选择模型…"));
    modelLayout->addWidget(browseModelBtn);
    form->addRow(QStringLiteral("ONNX 模型文件"), modelRow);

    auto* modelInfoLabel = new QLabel(QStringLiteral("请选择 .onnx 模型以自动探查输入/输出张量结构"));
    modelInfoLabel->setProperty("role", QStringLiteral("hint"));
    modelInfoLabel->setWordWrap(true);
    form->addRow(QStringLiteral("张量结构探查"), modelInfoLabel);

    auto* bandMapHost = new QWidget;
    auto* bandMapLayout = new QHBoxLayout(bandMapHost);
    bandMapLayout->setContentsMargins(0, 0, 0, 0);
    bandMapLayout->setSpacing(6);
    form->addRow(QStringLiteral("模型输入波段"), bandMapHost);

    auto* normCombo = new QComboBox;
    normCombo->addItem(onnxNormalizationModeName(OnnxNormalizationMode::Scale01FromMinMax),
                       static_cast<int>(OnnxNormalizationMode::Scale01FromMinMax));
    normCombo->addItem(onnxNormalizationModeName(OnnxNormalizationMode::Reflectance10000),
                       static_cast<int>(OnnxNormalizationMode::Reflectance10000));
    normCombo->addItem(onnxNormalizationModeName(OnnxNormalizationMode::PerBandZScore),
                       static_cast<int>(OnnxNormalizationMode::PerBandZScore));
    normCombo->addItem(onnxNormalizationModeName(OnnxNormalizationMode::Raw),
                       static_cast<int>(OnnxNormalizationMode::Raw));
    form->addRow(QStringLiteral("辐射归一化"), normCombo);

    auto* scaleSpin = new QDoubleSpinBox;
    scaleSpin->setRange(1e-8, 1e6);
    scaleSpin->setDecimals(6);
    scaleSpin->setValue(1.0);
    form->addRow(QStringLiteral("原始缩放系数"), scaleSpin);

    auto* tileRow = new QWidget;
    auto* tileLayout = new QHBoxLayout(tileRow);
    tileLayout->setContentsMargins(0, 0, 0, 0);
    tileLayout->setSpacing(10);
    auto* tileSpin = new QSpinBox;
    tileSpin->setRange(32, 1024);
    tileSpin->setSingleStep(32);
    tileSpin->setValue(128);
    auto* overlapSpin = new QSpinBox;
    overlapSpin->setRange(0, 256);
    overlapSpin->setSingleStep(8);
    overlapSpin->setValue(32);
    auto* threadsSpin = new QSpinBox;
    threadsSpin->setRange(0, 64);
    threadsSpin->setValue(0);
    threadsSpin->setSpecialValueText(QStringLiteral("自动多核"));
    tileLayout->addWidget(new QLabel(QStringLiteral("瓦片边长:")));
    tileLayout->addWidget(tileSpin);
    tileLayout->addWidget(new QLabel(QStringLiteral("重叠边距:")));
    tileLayout->addWidget(overlapSpin);
    tileLayout->addWidget(new QLabel(QStringLiteral("推理线程:")));
    tileLayout->addWidget(threadsSpin);
    tileLayout->addStretch(1);
    form->addRow(QStringLiteral("滑窗分块参数"), tileRow);

    auto* hannCheck = new QCheckBox(QStringLiteral("启用二维汉宁窗（2D Hann Cosine Window）概率场加权无缝羽化消缝"));
    hannCheck->setChecked(true);
    form->addRow(QStringLiteral("边缘消缝融合"), hannCheck);

    auto* classNamesEdit = new QLineEdit(QStringLiteral("水体, 植被, 建筑与道路, 裸地与干草地"));
    classNamesEdit->setPlaceholderText(QStringLiteral("按类别 1..K 逗号分隔，写入输出 GeoTIFF 的 CLASS_NAMES 元数据"));
    form->addRow(QStringLiteral("语义类别名称"), classNamesEdit);

    const QString tsBase = QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss"));
    QDir resultsDir(QDir::current().filePath(QStringLiteral("results")));
    resultsDir.mkpath(QStringLiteral("."));
    const QString stem = QFileInfo(inputRasterPath).completeBaseName();

    auto* outClassEdit = new QLineEdit(resultsDir.filePath(stem + QStringLiteral("_ai_seg_") + tsBase + QStringLiteral(".tif")));
    auto* outClassRow = new QWidget;
    auto* outClassLayout = new QHBoxLayout(outClassRow);
    outClassLayout->setContentsMargins(0, 0, 0, 0);
    outClassLayout->addWidget(outClassEdit, 1);
    auto* browseOutBtn = new QPushButton(QStringLiteral("浏览…"));
    outClassLayout->addWidget(browseOutBtn);
    form->addRow(QStringLiteral("输出分类栅格"), outClassRow);

    auto* confCheck = new QCheckBox(QStringLiteral("同时输出像素级最大 Softmax 置信度栅格 (Float32 [0, 1])"));
    confCheck->setChecked(true);
    form->addRow(QStringLiteral("不确定性量化"), confCheck);

    auto* confEdit = new QLineEdit(resultsDir.filePath(stem + QStringLiteral("_ai_conf_") + tsBase + QStringLiteral(".tif")));
    auto* confRow = new QWidget;
    auto* confLayout = new QHBoxLayout(confRow);
    confLayout->setContentsMargins(0, 0, 0, 0);
    confLayout->addWidget(confEdit, 1);
    auto* browseConfBtn = new QPushButton(QStringLiteral("浏览…"));
    confLayout->addWidget(browseConfBtn);
    form->addRow(QStringLiteral("置信度栅格路径"), confRow);

    auto* autoVecCheck = new QCheckBox(QStringLiteral("推理完成后自动执行 OGR 图斑矢量化 (.geojson) 并在主视口叠加边界"));
    autoVecCheck->setChecked(true);
    form->addRow(QStringLiteral("矢量化闭环"), autoVecCheck);

    std::vector<QComboBox*> channelCombos;
    auto rebuildChannelSelectors = [&](int expectedChannels) {
        while (QLayoutItem* item = bandMapLayout->takeAt(0)) {
            if (QWidget* w = item->widget()) w->deleteLater();
            delete item;
        }
        channelCombos.clear();
        const int cCount = std::clamp(expectedChannels > 0 ? expectedChannels : std::min(4, std::max(1, rasterBandCount)), 1, 16);
        const int maxB = std::max(1, rasterBandCount);
        for (int c = 0; c < cCount; ++c) {
            bandMapLayout->addWidget(new QLabel(QStringLiteral("C%1:").arg(c + 1)));
            auto* cb = new QComboBox;
            for (int b = 1; b <= maxB; ++b) {
                cb->addItem(QStringLiteral("B%1").arg(b), b);
            }
            cb->setCurrentIndex(std::min(c, maxB - 1));
            bandMapLayout->addWidget(cb);
            channelCombos.push_back(cb);
        }
        bandMapLayout->addStretch(1);
    };

    auto refreshModelInspection = [&] {
        const QString mp = modelEdit->text().trimmed();
        if (mp.isEmpty() || !QFileInfo::exists(mp)) {
            modelInfoLabel->setText(QStringLiteral("尚未选择有效的 .onnx 模型文件"));
            rebuildChannelSelectors(std::min(4, std::max(1, rasterBandCount)));
            return;
        }
        OnnxModelInfo info;
        QString err;
        if (!inspectOnnxModel(mp, &info, &err)) {
            modelInfoLabel->setText(QStringLiteral("模型解析失败：%1").arg(err));
            return;
        }
        modelInfoLabel->setText(
            QStringLiteral("输入 %1 %2  ->  输出 %3 %4  |  语义类别：%5 类  |  空间轴：%6")
                .arg(info.inputName, formatShape(info.inputShape),
                     info.outputName, formatShape(info.outputShape))
                .arg(info.numClasses)
                .arg(info.dynamicSpatialAxes ? QStringLiteral("动态任意瓦片") : QStringLiteral("固定瓦片尺寸")));
        rebuildChannelSelectors(info.expectedChannels);
        if (!info.dynamicSpatialAxes && info.fixedTileWidth > 0) {
            tileSpin->setValue(info.fixedTileWidth);
            tileSpin->setEnabled(false);
        } else {
            tileSpin->setEnabled(true);
        }
    };

    auto updateDynamicVisibility = [&] {
        const auto mode = static_cast<OnnxNormalizationMode>(normCombo->currentData().toInt());
        form->setRowVisible(scaleSpin, mode == OnnxNormalizationMode::Raw);
        form->setRowVisible(confRow, confCheck->isChecked());
    };

    QObject::connect(browseModelBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getOpenFileName(
            &dialog, QStringLiteral("选择 ONNX 语义分割模型"), modelEdit->text(),
            QStringLiteral("ONNX 模型 (*.onnx);;所有文件 (*)"));
        if (!p.isEmpty()) {
            modelEdit->setText(p);
            refreshModelInspection();
        }
    });
    QObject::connect(modelEdit, &QLineEdit::editingFinished, &dialog, refreshModelInspection);
    QObject::connect(normCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [&](int) { updateDynamicVisibility(); });
    QObject::connect(confCheck, &QCheckBox::toggled, &dialog, [&](bool) { updateDynamicVisibility(); });
    QObject::connect(browseOutBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getSaveFileName(
            &dialog, QStringLiteral("保存语义分割分类栅格"), outClassEdit->text(),
            QStringLiteral("GeoTIFF (*.tif *.tiff)"));
        if (!p.isEmpty()) outClassEdit->setText(p);
    });
    QObject::connect(browseConfBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getSaveFileName(
            &dialog, QStringLiteral("保存置信度栅格"), confEdit->text(),
            QStringLiteral("GeoTIFF (*.tif *.tiff)"));
        if (!p.isEmpty()) confEdit->setText(p);
    });

    refreshModelInspection();
    updateDynamicVisibility();

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* runBtn = buttons->button(QDialogButtonBox::Ok);
    runBtn->setText(QStringLiteral("启动 ONNX 滑窗推理"));
    runBtn->setProperty("primary", true);
    runBtn->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    if (dialog.exec() != QDialog::Accepted) {
        return result;
    }

    const QString modelPath = modelEdit->text().trimmed();
    const QString outClassPath = outClassEdit->text().trimmed();
    if (modelPath.isEmpty() || !QFileInfo::exists(modelPath)) {
        QMessageBox::warning(parent, QStringLiteral("模型路径无效"),
                             QStringLiteral("请选择存在的 .onnx 深度学习模型文件。"));
        return result;
    }
    if (outClassPath.isEmpty() || QFileInfo::exists(outClassPath)) {
        QMessageBox::warning(parent, QStringLiteral("输出路径无效"),
                             QStringLiteral("请指定尚不存在的分类输出 GeoTIFF 文件路径。"));
        return result;
    }

    OnnxSegmentationOptions segOpts;
    segOpts.modelPath = modelPath;
    for (QComboBox* cb : channelCombos) {
        segOpts.bandIndices.push_back(cb->currentData().toInt());
    }
    segOpts.tileSize = tileSpin->value();
    segOpts.overlap = std::min(overlapSpin->value(), std::max(0, segOpts.tileSize - 8));
    segOpts.useHannBlending = hannCheck->isChecked();
    segOpts.normalization = static_cast<OnnxNormalizationMode>(normCombo->currentData().toInt());
    segOpts.scaleFactor = scaleSpin->value();
    segOpts.intraOpThreads = threadsSpin->value();
    if (confCheck->isChecked() && !confEdit->text().trimmed().isEmpty()) {
        segOpts.confidenceOutputPath = confEdit->text().trimmed();
    }
    const QStringList rawNames = classNamesEdit->text().split(
        QRegularExpression(QStringLiteral("[,，;；]+")), Qt::SkipEmptyParts);
    for (const QString& n : rawNames) {
        segOpts.classNames << n.trimmed();
    }

    QFileInfo(outClassPath).absoluteDir().mkpath(QStringLiteral("."));
    if (!segOpts.confidenceOutputPath.isEmpty()) {
        QFileInfo(segOpts.confidenceOutputPath).absoluteDir().mkpath(QStringLiteral("."));
    }

    const bool wantAutoVectorize = autoVecCheck->isChecked();
    const QString autoVecPath = wantAutoVectorize
        ? defaultAiOutput(inputRasterPath, QStringLiteral("ai_polygons.geojson"))
        : QString();

    struct Job {
        std::atomic<int> progress{0};
        std::atomic<bool> cancel{false};
        bool ok = false;
        bool vecOk = false;
        OnnxSegmentationReport segReport;
        VectorizeReport vecReport;
        QString error;
    };
    auto job = std::make_shared<Job>();

    QProgressDialog progress(QStringLiteral("正在执行 ONNX Runtime 重叠滑窗汉宁羽化推理…"),
                             QStringLiteral("取消"), 0, 1000, parent);
    progress.setWindowTitle(QStringLiteral("AI 智能遥感解译"));
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);

    QThread* thread = QThread::create([job, inputRasterPath, outClassPath, segOpts, wantAutoVectorize, autoVecPath] {
        try {
            const double segWeight = wantAutoVectorize ? 0.85 : 1.0;
            job->ok = runOnnxSemanticSegmentation(
                inputRasterPath, outClassPath, segOpts, &job->segReport, &job->error,
                [job, segWeight](double frac) {
                    job->progress.store(int(std::clamp(frac, 0.0, 1.0) * segWeight * 1000.0));
                    return !job->cancel.load();
                });
            if (job->ok && wantAutoVectorize && !job->cancel.load()) {
                VectorizeOptions vopts;
                vopts.bandIndex = 1;
                vopts.eightConnected = true;
                vopts.minPatchPixels = 6;
                vopts.excludeZeroAndNoData = true;
                vopts.orderedClassNames = segOpts.classNames;
                QString vecErr;
                job->vecOk = vectorizeThematicRaster(
                    outClassPath, autoVecPath, vopts, &job->vecReport, &vecErr,
                    [job](double frac) {
                        job->progress.store(850 + int(std::clamp(frac, 0.0, 1.0) * 150.0));
                        return !job->cancel.load();
                    });
            }
        } catch (const std::exception& ex) {
            job->ok = false;
            job->error = QStringLiteral("AI 推理异常：%1").arg(QString::fromUtf8(ex.what()));
        }
    });

    QObject::connect(&progress, &QProgressDialog::canceled, parent, [job] { job->cancel.store(true); });
    QObject::connect(thread, &QThread::finished, &progress, &QDialog::accept, Qt::QueuedConnection);
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, &progress, [&] {
        progress.setValue(job->progress.load());
        if (!thread->isRunning()) progress.accept();
    });
    timer.start(60);
    thread->start();
    while (thread->isRunning()) progress.exec();
    thread->wait();
    timer.stop();
    delete thread;

    if (!job->ok) {
        QMessageBox::warning(parent, QStringLiteral("AI 推理未完成"),
                             job->error.isEmpty() ? QStringLiteral("推理已取消。") : job->error);
        return result;
    }

    result.succeeded = true;
    result.outputClassRasterPath = outClassPath;
    result.confidenceRasterPath = segOpts.confidenceOutputPath;
    result.segReport = std::move(job->segReport);
    if (job->vecOk) {
        result.autoVectorized = true;
        result.outputVectorPath = autoVecPath;
        result.vectorReport = std::move(job->vecReport);
    }
    return result;
}
