#include "VectorizeDialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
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

namespace {

QString defaultVectorOutput(const QString& inputRaster, const QString& ext) {
    QDir dir(QDir::current().filePath(QStringLiteral("results")));
    dir.mkpath(QStringLiteral("."));
    const QString stem = inputRaster.trimmed().isEmpty()
        ? QStringLiteral("thematic")
        : QFileInfo(inputRaster).completeBaseName();
    return dir.filePath(stem + QStringLiteral("_polygons_") +
                        QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")) +
                        ext);
}

} // namespace

VectorizeDialogResult showVectorizeDialog(const QString& defaultRasterPath,
                                          int bandCount,
                                          QWidget* parent) {
    VectorizeDialogResult out;

    QDialog dialog(parent);
    dialog.setObjectName(QStringLiteral("vectorizeDialog"));
    dialog.setWindowTitle(QStringLiteral("栅格图斑一键矢量化（GeoJSON / Shapefile）"));
    dialog.resize(700, 480);

    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);

    auto* hint = new QLabel(QStringLiteral(
        "采用 GDAL/OGR 引擎对分类图、语义分割结果或二值掩膜执行形态学碎斑滤除（GDALSieveFilter）与多边形拓扑提取（GDALPolygonize），"
        "自动计算各图斑平面/大地面积（area_m2）与周长（perim_m）属性。"));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    auto* inputEdit = new QLineEdit(defaultRasterPath);
    auto* inputRow = new QWidget;
    auto* inputLayout = new QHBoxLayout(inputRow);
    inputLayout->setContentsMargins(0, 0, 0, 0);
    inputLayout->addWidget(inputEdit, 1);
    auto* browseInBtn = new QPushButton(QStringLiteral("浏览…"));
    inputLayout->addWidget(browseInBtn);
    form->addRow(QStringLiteral("输入专题栅格"), inputRow);

    auto* bandCombo = new QComboBox;
    const int maxB = std::max(1, bandCount);
    for (int b = 1; b <= maxB; ++b) {
        bandCombo->addItem(QStringLiteral("波段 %1").arg(b), b);
    }
    form->addRow(QStringLiteral("目标波段"), bandCombo);

    auto* connCombo = new QComboBox;
    connCombo->addItem(QStringLiteral("8 邻域连通（推荐，对角相连归并同一图斑）"), true);
    connCombo->addItem(QStringLiteral("4 邻域正交连通"), false);
    form->addRow(QStringLiteral("图斑连通性"), connCombo);

    auto* sieveSpin = new QSpinBox;
    sieveSpin->setRange(0, 100000);
    sieveSpin->setValue(4);
    sieveSpin->setToolTip(QStringLiteral("面积小于该像元数的椒盐碎斑将在矢量化前自动并入相邻主图斑（0 或 1 表示不过滤）。"));
    form->addRow(QStringLiteral("最小图斑滤除（像元）"), sieveSpin);

    auto* excludeZeroCheck = new QCheckBox(QStringLiteral("排除背景值 0 与源影像 NoData 无效像元"));
    excludeZeroCheck->setChecked(true);
    form->addRow(QStringLiteral("掩膜规则"), excludeZeroCheck);

    auto* classNamesEdit = new QLineEdit;
    classNamesEdit->setPlaceholderText(QStringLiteral("可选：按类别 1..K 逗号分隔，如 水体, 植被, 建筑与道路, 裸地（留空自动读取元数据）"));
    form->addRow(QStringLiteral("类别名称映射"), classNamesEdit);

    auto* formatCombo = new QComboBox;
    formatCombo->addItem(QStringLiteral("GeoJSON 矢量要素集 (.geojson)"), static_cast<int>(VectorExportFormat::GeoJson));
    formatCombo->addItem(QStringLiteral("ESRI Shapefile (.shp)"), static_cast<int>(VectorExportFormat::EsriShapefile));
    form->addRow(QStringLiteral("矢量格式"), formatCombo);

    auto* outputEdit = new QLineEdit(defaultVectorOutput(defaultRasterPath, QStringLiteral(".geojson")));
    auto* outputRow = new QWidget;
    auto* outputLayout = new QHBoxLayout(outputRow);
    outputLayout->setContentsMargins(0, 0, 0, 0);
    outputLayout->addWidget(outputEdit, 1);
    auto* browseOutBtn = new QPushButton(QStringLiteral("浏览…"));
    outputLayout->addWidget(browseOutBtn);
    form->addRow(QStringLiteral("输出矢量路径"), outputRow);

    auto* overlayCheck = new QCheckBox(QStringLiteral("矢量化完成后立即在主视口叠加显示矢量多边形边界与专题面积图例"));
    overlayCheck->setChecked(true);
    form->addRow(QStringLiteral("画布联动"), overlayCheck);

    QObject::connect(browseInBtn, &QPushButton::clicked, &dialog, [&] {
        const QString p = QFileDialog::getOpenFileName(
            &dialog, QStringLiteral("选择待矢量化的专题栅格"), inputEdit->text(),
            QStringLiteral("栅格影像 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!p.isEmpty()) {
            inputEdit->setText(p);
            const QString ext = (formatCombo->currentIndex() == 1)
                ? QStringLiteral(".shp") : QStringLiteral(".geojson");
            outputEdit->setText(defaultVectorOutput(p, ext));
        }
    });

    QObject::connect(formatCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog, [&](int idx) {
        QString cur = outputEdit->text().trimmed();
        if (cur.isEmpty()) return;
        if (idx == 1 && cur.endsWith(QStringLiteral(".geojson"), Qt::CaseInsensitive)) {
            cur.chop(8);
            outputEdit->setText(cur + QStringLiteral(".shp"));
        } else if (idx == 0 && cur.endsWith(QStringLiteral(".shp"), Qt::CaseInsensitive)) {
            cur.chop(4);
            outputEdit->setText(cur + QStringLiteral(".geojson"));
        }
    });

    QObject::connect(browseOutBtn, &QPushButton::clicked, &dialog, [&] {
        const QString filter = (formatCombo->currentIndex() == 1)
            ? QStringLiteral("ESRI Shapefile (*.shp)")
            : QStringLiteral("GeoJSON (*.geojson *.json);;ESRI Shapefile (*.shp)");
        const QString p = QFileDialog::getSaveFileName(
            &dialog, QStringLiteral("保存矢量化结果"), outputEdit->text(), filter);
        if (!p.isEmpty()) outputEdit->setText(p);
    });

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okBtn = buttons->button(QDialogButtonBox::Ok);
    okBtn->setText(QStringLiteral("执行矢量化"));
    okBtn->setProperty("primary", true);
    okBtn->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    if (dialog.exec() != QDialog::Accepted) {
        return out;
    }

    const QString inRaster = inputEdit->text().trimmed();
    const QString outVector = outputEdit->text().trimmed();
    if (inRaster.isEmpty() || !QFileInfo::exists(inRaster)) {
        QMessageBox::warning(parent, QStringLiteral("参数无效"), QStringLiteral("请选择有效的输入专题栅格文件。"));
        return out;
    }
    if (outVector.isEmpty()) {
        QMessageBox::warning(parent, QStringLiteral("参数无效"), QStringLiteral("请指定输出矢量文件路径。"));
        return out;
    }

    VectorizeOptions options;
    options.bandIndex = bandCombo->currentData().toInt();
    options.eightConnected = connCombo->currentData().toBool();
    options.minPatchPixels = sieveSpin->value();
    options.excludeZeroAndNoData = excludeZeroCheck->isChecked();
    options.format = static_cast<VectorExportFormat>(formatCombo->currentData().toInt());

    const QString rawNames = classNamesEdit->text().trimmed();
    if (!rawNames.isEmpty()) {
        const QStringList tokens = rawNames.split(QRegularExpression(QStringLiteral("[,，;；]+")),
                                                  Qt::SkipEmptyParts);
        for (const QString& t : tokens) {
            options.orderedClassNames << t.trimmed();
        }
    }

    QFileInfo(outVector).absoluteDir().mkpath(QStringLiteral("."));

    struct Job {
        std::atomic<int> progress{0};
        std::atomic<bool> cancel{false};
        bool ok = false;
        VectorizeReport report;
        QString error;
    };
    auto job = std::make_shared<Job>();

    QProgressDialog progress(QStringLiteral("正在执行图斑滤除与 OGR 多边形矢量化…"),
                             QStringLiteral("取消"), 0, 1000, parent);
    progress.setWindowTitle(QStringLiteral("栅格矢量化"));
    progress.setMinimumDuration(0);
    progress.setAutoClose(false);
    progress.setAutoReset(false);

    QThread* thread = QThread::create([job, inRaster, outVector, options] {
        try {
            job->ok = vectorizeThematicRaster(
                inRaster, outVector, options, &job->report, &job->error,
                [job](double frac) {
                    job->progress.store(int(std::clamp(frac, 0.0, 1.0) * 1000.0));
                    return !job->cancel.load();
                });
        } catch (const std::exception& ex) {
            job->ok = false;
            job->error = QStringLiteral("矢量化异常：%1").arg(QString::fromUtf8(ex.what()));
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
        QMessageBox::warning(parent, QStringLiteral("矢量化未完成"),
                             job->error.isEmpty() ? QStringLiteral("操作已取消。") : job->error);
        return out;
    }

    out.succeeded = true;
    out.inputRasterPath = inRaster;
    out.outputVectorPath = outVector;
    out.overlayOnCanvas = overlayCheck->isChecked();
    out.report = std::move(job->report);
    return out;
}
