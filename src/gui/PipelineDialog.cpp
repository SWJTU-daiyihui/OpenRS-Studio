#include "PipelineDialog.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressDialog>
#include <QPushButton>
#include <QSaveFile>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTemporaryFile>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>

namespace {

QString locateSamplePipelineDir() {
    const QStringList dirs{
        QDir::current().filePath(QStringLiteral("samples/pipelines")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("samples/pipelines")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../samples/pipelines")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../../samples/pipelines"))
    };
    for (const QString& d : dirs) {
        if (QFileInfo(d).isDir()) {
            return QDir::cleanPath(QFileInfo(d).absoluteFilePath());
        }
    }
    return {};
}

QString builtInNdviVectorizeJson() {
    return QStringLiteral(
        "{\n"
        "  \"name\": \"NDVI 植被指数提取与 Otsu 图斑自动矢量化\",\n"
        "  \"description\": \"计算归一化植被指数 (B4-B3)/(B4+B3)，Otsu 自适应分割高植被覆盖区并输出 GeoJSON 矢量多边形\",\n"
        "  \"steps\": [\n"
        "    {\n"
        "      \"id\": \"ndvi\",\n"
        "      \"op\": \"band_math\",\n"
        "      \"input\": \"${input}\",\n"
        "      \"output\": \"${output_dir}/${stem}_ndvi.tif\",\n"
        "      \"params\": {\n"
        "        \"operator\": \"normalized_diff\",\n"
        "        \"left_band\": 4,\n"
        "        \"right_band\": 3\n"
        "      }\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"veg_mask\",\n"
        "      \"op\": \"otsu_threshold\",\n"
        "      \"input\": \"${step.ndvi.output}\",\n"
        "      \"output\": \"${output_dir}/${stem}_veg_mask.tif\",\n"
        "      \"params\": {\n"
        "        \"mode\": \"otsu\",\n"
        "        \"band\": 1,\n"
        "        \"bins\": 256\n"
        "      }\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"veg_polygons\",\n"
        "      \"op\": \"vectorize\",\n"
        "      \"input\": \"${step.veg_mask.output}\",\n"
        "      \"output\": \"${output_dir}/${stem}_veg_polygons.geojson\",\n"
        "      \"params\": {\n"
        "        \"eight_connected\": true,\n"
        "        \"min_patch_pixels\": 6,\n"
        "        \"class_names\": { \"255\": \"植被覆盖区\" }\n"
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n");
}

QString builtInAiVectorizeJson() {
    return QStringLiteral(
        "{\n"
        "  \"name\": \"ONNX 遥感语义分割与 OGR 矢量面积统计闭环\",\n"
        "  \"description\": \"执行二维汉宁窗重叠滑窗 ONNX 推理，随后自动滤除碎斑并导出带面积属性的 GeoJSON 矢量图层\",\n"
        "  \"steps\": [\n"
        "    {\n"
        "      \"id\": \"ai_seg\",\n"
        "      \"op\": \"onnx_segmentation\",\n"
        "      \"input\": \"${input}\",\n"
        "      \"output\": \"${output_dir}/${stem}_landcover.tif\",\n"
        "      \"params\": {\n"
        "        \"model\": \"${project_dir}/samples/models/landcover_4band_seg.onnx\",\n"
        "        \"bands\": [1, 2, 3, 4],\n"
        "        \"tile_size\": 128,\n"
        "        \"overlap\": 32,\n"
        "        \"hann_blending\": true,\n"
        "        \"normalization\": \"minmax_01\",\n"
        "        \"class_names\": [\"水体\", \"植被\", \"建筑与道路\", \"裸地与干草地\"]\n"
        "      }\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"polygons\",\n"
        "      \"op\": \"vectorize\",\n"
        "      \"input\": \"${step.ai_seg.output}\",\n"
        "      \"output\": \"${output_dir}/${stem}_landcover.geojson\",\n"
        "      \"params\": {\n"
        "        \"eight_connected\": true,\n"
        "        \"min_patch_pixels\": 6,\n"
        "        \"class_names\": [\"水体\", \"植被\", \"建筑与道路\", \"裸地与干草地\"]\n"
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n");
}

} // namespace

PipelineDialogResult showPipelineDialog(const QString& currentRasterPath,
                                        QWidget* parent) {
    PipelineDialogResult out;

    QDialog dialog(parent);
    dialog.setObjectName(QStringLiteral("pipelineDialog"));
    dialog.setWindowTitle(QStringLiteral("声明式 JSON 遥感处理流水线与文件夹批处理引擎"));
    dialog.resize(940, 740);

    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(10);

    auto* hint = new QLabel(QStringLiteral(
        "支持编排多步骤 DAG 遥感算子（%1），通过 ${input}、${output_dir}、${stem}、${step.<id>.output} 自动串联中间结果，"
        "可对单景影像或整个文件夹内的全部 GeoTIFF 批量执行并统计逐步耗时。")
        .arg(supportedPipelineOperations().join(QStringLiteral(" / "))));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    // 顶部模板快捷工具行
    auto* toolbarRow = new QHBoxLayout;
    toolbarRow->setSpacing(8);
    auto* loadAiTplBtn = new QPushButton(QStringLiteral("AI 语义分割+矢量化模板"));
    auto* loadNdviTplBtn = new QPushButton(QStringLiteral("NDVI+Otsu+矢量化模板"));
    auto* openJsonBtn = new QPushButton(QStringLiteral("打开 JSON…"));
    auto* saveJsonBtn = new QPushButton(QStringLiteral("保存 JSON…"));
    auto* validateBtn = new QPushButton(QStringLiteral("校验流水线语法"));
    auto* statusBadge = new QLabel;
    statusBadge->setProperty("role", QStringLiteral("hint"));
    toolbarRow->addWidget(loadAiTplBtn);
    toolbarRow->addWidget(loadNdviTplBtn);
    toolbarRow->addWidget(openJsonBtn);
    toolbarRow->addWidget(saveJsonBtn);
    toolbarRow->addWidget(validateBtn);
    toolbarRow->addStretch(1);
    toolbarRow->addWidget(statusBadge);
    layout->addLayout(toolbarRow);

    auto* jsonEditor = new QPlainTextEdit;
    jsonEditor->setFont(QFont(QStringLiteral("Consolas"), 9));
    jsonEditor->setMinimumHeight(230);
    layout->addWidget(jsonEditor, 2);

    // 若磁盘已有 samples/pipelines/ai_landcover_vectorize.json 则优先读取真实示例
    const QString sampleDir = locateSamplePipelineDir();
    bool loadedSampleFile = false;
    if (!sampleDir.isEmpty()) {
        const QString aiSample = QDir(sampleDir).filePath(QStringLiteral("ai_landcover_vectorize.json"));
        QFile f(aiSample);
        if (f.open(QIODevice::ReadOnly)) {
            jsonEditor->setPlainText(QString::fromUtf8(f.readAll()));
            loadedSampleFile = true;
        }
    }
    if (!loadedSampleFile) {
        jsonEditor->setPlainText(builtInAiVectorizeJson());
    }

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    auto* modeCombo = new QComboBox;
    modeCombo->addItem(QStringLiteral("单景影像流水线执行"));
    modeCombo->addItem(QStringLiteral("文件夹批量 GeoTIFF 自动化批处理"));
    form->addRow(QStringLiteral("运行模式"), modeCombo);

    auto* singleInputEdit = new QLineEdit(currentRasterPath);
    auto* singleInRow = new QWidget;
    auto* singleInLayout = new QHBoxLayout(singleInRow);
    singleInLayout->setContentsMargins(0, 0, 0, 0);
    singleInLayout->addWidget(singleInputEdit, 1);
    auto* browseSingleBtn = new QPushButton(QStringLiteral("浏览…"));
    singleInLayout->addWidget(browseSingleBtn);
    form->addRow(QStringLiteral("主输入影像 (${input})"), singleInRow);

    const QString defaultBatchIn = !currentRasterPath.isEmpty()
        ? QFileInfo(currentRasterPath).absolutePath()
        : QDir::current().filePath(QStringLiteral("samples"));
    auto* batchInputEdit = new QLineEdit(defaultBatchIn);
    auto* batchInRow = new QWidget;
    auto* batchInLayout = new QHBoxLayout(batchInRow);
    batchInLayout->setContentsMargins(0, 0, 0, 0);
    batchInLayout->addWidget(batchInputEdit, 1);
    auto* browseBatchBtn = new QPushButton(QStringLiteral("选择目录…"));
    batchInLayout->addWidget(browseBatchBtn);
    form->addRow(QStringLiteral("批量输入文件夹"), batchInRow);

    QDir defaultOutDir(QDir::current().filePath(
        QStringLiteral("results/pipeline_") +
        QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss"))));
    auto* outDirEdit = new QLineEdit(defaultOutDir.absolutePath());
    auto* outDirRow = new QWidget;
    auto* outDirLayout = new QHBoxLayout(outDirRow);
    outDirLayout->setContentsMargins(0, 0, 0, 0);
    outDirLayout->addWidget(outDirEdit, 1);
    auto* browseOutDirBtn = new QPushButton(QStringLiteral("选择目录…"));
    outDirLayout->addWidget(browseOutDirBtn);
    form->addRow(QStringLiteral("输出目录 (${output_dir})"), outDirRow);

    auto* loadOutputCheck = new QCheckBox(QStringLiteral("执行完成后自动将产出栅格或矢量图斑加载至主视口"));
    loadOutputCheck->setChecked(true);
    form->addRow(QStringLiteral("工作站联动"), loadOutputCheck);

    // 步骤耗时遥测表
    auto* stepTable = new QTableWidget(0, 4);
    stepTable->setHorizontalHeaderLabels({
        QStringLiteral("步骤 ID"),
        QStringLiteral("算子 (op)"),
        QStringLiteral("耗时 (ms)"),
        QStringLiteral("输出产物路径")
    });
    stepTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    stepTable->setAlternatingRowColors(true);
    stepTable->verticalHeader()->setVisible(false);
    stepTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    stepTable->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    stepTable->horizontalHeader()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
    stepTable->horizontalHeader()->setSectionResizeMode(3, QHeaderView::Stretch);
    stepTable->setMinimumHeight(130);
    layout->addWidget(stepTable, 1);

    auto updateModeRows = [&] {
        const bool isBatch = (modeCombo->currentIndex() == 1);
        form->setRowVisible(singleInRow, !isBatch);
        form->setRowVisible(batchInRow, isBatch);
    };
    QObject::connect(modeCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [&](int) { updateModeRows(); });
    updateModeRows();

    auto runValidation = [&](bool showPopup) -> bool {
        QString name;
        int steps = 0;
        QString err;
        if (!validateJsonPipeline(jsonEditor->toPlainText(), &name, &steps, &err)) {
            statusBadge->setText(QStringLiteral("语法错误：%1").arg(err));
            if (showPopup) {
                QMessageBox::warning(&dialog, QStringLiteral("JSON 流水线校验未通过"), err);
            }
            return false;
        }
        statusBadge->setText(QStringLiteral("校验通过：%1（共 %2 步）").arg(name).arg(steps));
        if (showPopup) {
            QMessageBox::information(&dialog, QStringLiteral("校验通过"),
                                     QStringLiteral("流水线「%1」语法与算子校验通过，共包含 %2 个处理步骤。")
                                         .arg(name).arg(steps));
        }
        return true;
    };

    QObject::connect(loadAiTplBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = sampleDir.isEmpty()
            ? QString()
            : QDir(sampleDir).filePath(QStringLiteral("ai_landcover_vectorize.json"));
        QFile f(p);
        if (!p.isEmpty() && f.open(QIODevice::ReadOnly)) {
            jsonEditor->setPlainText(QString::fromUtf8(f.readAll()));
        } else {
            jsonEditor->setPlainText(builtInAiVectorizeJson());
        }
        runValidation(false);
    });
    QObject::connect(loadNdviTplBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = sampleDir.isEmpty()
            ? QString()
            : QDir(sampleDir).filePath(QStringLiteral("ndvi_otsu_vectorize.json"));
        QFile f(p);
        if (!p.isEmpty() && f.open(QIODevice::ReadOnly)) {
            jsonEditor->setPlainText(QString::fromUtf8(f.readAll()));
        } else {
            jsonEditor->setPlainText(builtInNdviVectorizeJson());
        }
        runValidation(false);
    });
    QObject::connect(openJsonBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getOpenFileName(
            &dialog, QStringLiteral("打开 JSON 流水线定义文件"),
            sampleDir.isEmpty() ? QDir::currentPath() : sampleDir,
            QStringLiteral("JSON 流水线 (*.json);;所有文件 (*)"));
        if (p.isEmpty()) return;
        QFile f(p);
        if (f.open(QIODevice::ReadOnly)) {
            jsonEditor->setPlainText(QString::fromUtf8(f.readAll()));
            runValidation(false);
        }
    });
    QObject::connect(saveJsonBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getSaveFileName(
            &dialog, QStringLiteral("保存 JSON 流水线"),
            QDir::current().filePath(QStringLiteral("pipeline.json")),
            QStringLiteral("JSON 流水线 (*.json)"));
        if (p.isEmpty()) return;
        QSaveFile sf(p);
        if (sf.open(QIODevice::WriteOnly)) {
            sf.write(jsonEditor->toPlainText().toUtf8());
            sf.commit();
            statusBadge->setText(QStringLiteral("已保存：%1").arg(QFileInfo(p).fileName()));
        }
    });
    QObject::connect(validateBtn, &QPushButton::clicked, &dialog, [&] { runValidation(true); });

    QObject::connect(browseSingleBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getOpenFileName(
            &dialog, QStringLiteral("选择主输入遥感影像"), singleInputEdit->text(),
            QStringLiteral("栅格影像 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!p.isEmpty()) singleInputEdit->setText(p);
    });
    QObject::connect(browseBatchBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getExistingDirectory(
            &dialog, QStringLiteral("选择批量 GeoTIFF 输入目录"), batchInputEdit->text());
        if (!p.isEmpty()) batchInputEdit->setText(p);
    });
    QObject::connect(browseOutDirBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getExistingDirectory(
            &dialog, QStringLiteral("选择流水线输出目录"), outDirEdit->text());
        if (!p.isEmpty()) outDirEdit->setText(p);
    });

    runValidation(false);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    auto* execBtn = buttons->addButton(QStringLiteral("执行流水线"), QDialogButtonBox::ActionRole);
    execBtn->setProperty("primary", true);
    buttons->button(QDialogButtonBox::Close)->setText(QStringLiteral("关闭"));
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    QObject::connect(execBtn, &QPushButton::clicked, &dialog, [&] {
        if (!runValidation(true)) return;
        const bool isBatch = (modeCombo->currentIndex() == 1);
        const QString jsonText = jsonEditor->toPlainText();
        const QString outDir = outDirEdit->text().trimmed();
        if (outDir.isEmpty()) {
            QMessageBox::warning(&dialog, QStringLiteral("参数不完整"), QStringLiteral("请指定输出目录。"));
            return;
        }
        if (!isBatch) {
            const QString inFile = singleInputEdit->text().trimmed();
            if (inFile.isEmpty() || !QFileInfo::exists(inFile)) {
                QMessageBox::warning(&dialog, QStringLiteral("参数不完整"), QStringLiteral("请选择有效的主输入影像。"));
                return;
            }
        } else {
            const QString inDir = batchInputEdit->text().trimmed();
            if (inDir.isEmpty() || !QFileInfo(inDir).isDir()) {
                QMessageBox::warning(&dialog, QStringLiteral("参数不完整"), QStringLiteral("请选择有效的批量输入目录。"));
                return;
            }
        }

        struct Job {
            std::atomic<int> progress{0};
            std::atomic<bool> cancel{false};
            bool ok = false;
            PipelineRunReport singleRep;
            BatchPipelineReport batchRep;
            QString error;
        };
        auto job = std::make_shared<Job>();

        QProgressDialog progress(QStringLiteral("正在按顺序调度执行 JSON 流水线算子…"),
                                 QStringLiteral("取消"), 0, 1000, &dialog);
        progress.setWindowTitle(QStringLiteral("流水线执行引擎"));
        progress.setMinimumDuration(0);
        progress.setAutoClose(false);
        progress.setAutoReset(false);

        const QString singleIn = singleInputEdit->text().trimmed();
        const QString batchIn = batchInputEdit->text().trimmed();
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

        QThread* thread = QThread::create([job, isBatch, jsonText, singleIn, batchIn, outDir, workDir] {
            try {
                if (!isBatch) {
                    PipelineRunContext ctx;
                    ctx.inputPath = singleIn;
                    ctx.outputDirectory = outDir;
                    ctx.workingDirectory = workDir;
                    ctx.overwriteExisting = true;
                    job->ok = runJsonPipeline(
                        jsonText, ctx, &job->singleRep, &job->error,
                        [job](double frac) {
                            job->progress.store(int(std::clamp(frac, 0.0, 1.0) * 1000.0));
                            return !job->cancel.load();
                        });
                } else {
                    QTemporaryFile tmpJson(QDir::temp().filePath(QStringLiteral("openrs_pipe_XXXXXX.json")));
                    if (!tmpJson.open()) {
                        job->error = QStringLiteral("无法创建临时流水线描述文件。");
                        return;
                    }
                    tmpJson.write(jsonText.toUtf8());
                    tmpJson.flush();
                    job->ok = runBatchJsonPipeline(
                        tmpJson.fileName(), batchIn, outDir, &job->batchRep, &job->error,
                        [job](double frac) {
                            job->progress.store(int(std::clamp(frac, 0.0, 1.0) * 1000.0));
                            return !job->cancel.load();
                        });
                }
            } catch (const std::exception& ex) {
                job->ok = false;
                job->error = QStringLiteral("流水线异常：%1").arg(QString::fromUtf8(ex.what()));
            }
        });

        QObject::connect(&progress, &QProgressDialog::canceled, &dialog, [job] { job->cancel.store(true); });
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
            QMessageBox::warning(&dialog, QStringLiteral("流水线执行失败"),
                                 job->error.isEmpty() ? QStringLiteral("执行已取消。") : job->error);
            return;
        }

        // 更新表格遥测结果
        const std::vector<PipelineStepResult>& stepsToShow = !isBatch
            ? job->singleRep.steps
            : (!job->batchRep.fileReports.empty() ? job->batchRep.fileReports.back().steps
                                                  : std::vector<PipelineStepResult>{});
        stepTable->setRowCount(static_cast<int>(stepsToShow.size()));
        for (int r = 0; r < static_cast<int>(stepsToShow.size()); ++r) {
            const auto& st = stepsToShow[static_cast<std::size_t>(r)];
            stepTable->setItem(r, 0, new QTableWidgetItem(st.id));
            stepTable->setItem(r, 1, new QTableWidgetItem(st.op));
            stepTable->setItem(r, 2, new QTableWidgetItem(QString::number(st.elapsedMs, 'f', 1)));
            stepTable->setItem(r, 3, new QTableWidgetItem(st.outputPath));
        }

        out.executed = true;
        out.batchMode = isBatch;
        out.loadFinalOutput = loadOutputCheck->isChecked();
        if (!isBatch) {
            out.finalOutputPath = job->singleRep.finalOutputPath;
            out.singleReport = std::move(job->singleRep);
            statusBadge->setText(QStringLiteral("执行成功：总耗时 %1 ms").arg(out.singleReport.totalElapsedMs, 0, 'f', 1));
        } else {
            if (!job->batchRep.fileReports.empty()) {
                out.finalOutputPath = job->batchRep.fileReports.back().finalOutputPath;
            }
            out.batchReport = std::move(job->batchRep);
            statusBadge->setText(QStringLiteral("批处理完成：成功 %1/%2 幅，总耗时 %3 ms")
                                     .arg(out.batchReport.succeededFiles)
                                     .arg(out.batchReport.totalFiles)
                                     .arg(out.batchReport.totalElapsedMs, 0, 'f', 1));
        }

        if (out.loadFinalOutput) {
            dialog.accept();
        }
    });

    dialog.exec();
    return out;
}
