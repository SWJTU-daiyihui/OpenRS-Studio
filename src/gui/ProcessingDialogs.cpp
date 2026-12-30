#include "ProcessingDialogs.h"
#include "RasterArithmetic.h"
#include "RasterEnhancement.h"
#include "RasterRadiometry.h"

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
#include <QPlainTextEdit>
#include <QProgressDialog>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <cmath>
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

QComboBox* bandSelector(int count) {
    auto* combo = new QComboBox;
    combo->setObjectName("processingBand");
    combo->addItem(QStringLiteral("全部波段"));
    for (int b = 1; b <= count; ++b) {
        combo->addItem(QStringLiteral("波段 %1").arg(b));
    }
    return combo;
}

QComboBox* singleBandSelector(int count, int initial) {
    auto* combo = new QComboBox;
    const int maxBands = std::max(count, 1);
    for (int b = 1; b <= maxBands; ++b) {
        combo->addItem(QStringLiteral("波段 %1").arg(b));
    }
    const int wanted = std::clamp(initial, 1, maxBands);
    combo->setCurrentIndex(wanted - 1);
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
            : QFileDialog::getOpenFileName(parent, QStringLiteral("选择同网格 DEM"), edit->text(),
                                           QStringLiteral("栅格 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) edit->setText(path);
    });
    return row;
}

QString defaultOutput(const QString& input, const QString& suffix) {
    // 处理结果默认写入工作目录 results/，确保原始遥感影像始终保持只读。
    QDir directory(QDir::current().filePath("results"));
    directory.mkpath(".");
    return directory.filePath(QFileInfo(input).completeBaseName() + "_" + suffix + "_" +
                              QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".tif");
}

using Work = std::function<bool(QString*, QString*, std::function<bool(double)>)>;

// 通用异步栅格处理执行器：工作线程仅持有参数值副本，进度与取消请求通过原子变量通信。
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

} // namespace

QString showEnhancementDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                              int initialMethod) {
    QDialog dialog(parent);
    dialog.setObjectName("enhancementDialog");
    dialog.setWindowTitle(QStringLiteral("辐射拉伸、直方图增强与空频域滤波"));
    dialog.resize(680, 560);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* hint = new QLabel(QStringLiteral("生成新的处理结果并加入数据树。原始影像保持只读；线性及直方图增强输出范围为 0～255。"));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    auto* method = new QComboBox;
    method->setObjectName("enhancementMethod");
    method->addItems({
        QStringLiteral("最小值—最大值拉伸"),
        QStringLiteral("百分比截断拉伸"),
        QStringLiteral("标准差拉伸"),
        QStringLiteral("直方图均衡化"),
        QStringLiteral("直方图正态化"),
        QStringLiteral("均值滤波（3×3）"),
        QStringLiteral("高斯滤波（3×3）"),
        QStringLiteral("锐化（3×3）"),
        QStringLiteral("中值滤波（3×3）"),
        QStringLiteral("自定义卷积"),
        QStringLiteral("FFT 频谱（居中对数幅度）"),
        QStringLiteral("高斯低通滤波")
    });
    method->setCurrentIndex(std::clamp(initialMethod, 0, method->count() - 1));
    form->addRow(QStringLiteral("处理方法"), method);

    auto* band = bandSelector(bands);
    form->addRow(QStringLiteral("输入波段"), band);
    auto* lower = number(2, 0, 99.99);
    form->addRow(QStringLiteral("低端百分位（%）"), lower);
    auto* upper = number(98, 0.01, 100);
    form->addRow(QStringLiteral("高端百分位（%）"), upper);
    auto* sigma = number(2, 0.01, 20);
    form->addRow(QStringLiteral("标准差倍数"), sigma);
    auto* cutoff = number(0.1, 0.0001, 0.7);
    form->addRow(QStringLiteral("截止频率（周期/像元）"), cutoff);
    auto* kernel = new QPlainTextEdit(QStringLiteral("0 -1 0\n-1 5 -1\n0 -1 0"));
    kernel->setMaximumHeight(90);
    form->addRow(QStringLiteral("奇数方阵卷积核（空格分隔）"), kernel);
    auto* output = new QLineEdit(defaultOutput(input, "enhancement"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));

    auto update = [=] {
        const int m = method->currentIndex();
        form->setRowVisible(lower, m == 1);
        form->setRowVisible(upper, m == 1);
        form->setRowVisible(sigma, m == 2);
        form->setRowVisible(cutoff, m == 11);
        form->setRowVisible(kernel, m == 9);
    };
    QObject::connect(method, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    update();

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("处理并加载"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    if (dialog.exec() != QDialog::Accepted) return {};

    EnhancementOptions options;
    options.method = static_cast<EnhancementMethod>(method->currentIndex());
    options.band = band->currentIndex();
    options.lowerPercent = lower->value();
    options.upperPercent = upper->value();
    options.sigma = sigma->value();
    options.cutoff = cutoff->value();
    if (options.method == EnhancementMethod::CustomConvolution) {
        const auto entries = kernel->toPlainText().split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
        for (const auto& entry : entries) {
            bool ok = false;
            const double value = entry.toDouble(&ok);
            if (!ok || !std::isfinite(value)) {
                QMessageBox::warning(parent, QStringLiteral("卷积核无效"),
                                     QStringLiteral("卷积核必须为有限数值组成的奇数方阵。"));
                return {};
            }
            options.kernel.push_back(value);
        }
    }
    const QString path = output->text().trimmed();
    const QString parameters = QStringLiteral("输入：%1\n方法：%2\n波段：%3\n百分位：%4～%5；σ：%6；截止频率：%7\n卷积核：%8")
        .arg(input, method->currentText(), band->currentText())
        .arg(options.lowerPercent).arg(options.upperPercent).arg(options.sigma)
        .arg(options.cutoff).arg(kernel->toPlainText());
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       return enhanceRaster(input, path, options, s, e, p);
                   }, summary);
}

QString showRadiometryDialog(const QString& input, int bands, QWidget* parent, QString* summary,
                             int initialMethod) {
    QDialog dialog(parent);
    dialog.setObjectName("radiometryDialog");
    dialog.setWindowTitle(QStringLiteral("传感器辐射定标与地形辐射校正"));
    dialog.resize(680, 480);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* hint = new QLabel(QStringLiteral("定标系数应来自传感器元数据；C 地形校正需要与源影像同网格、同投影、高程单位为米的 DEM。"));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    auto* method = new QComboBox;
    method->setObjectName("radiometryMethod");
    method->addItems({
        QStringLiteral("辐射定标（Gain × DN + Offset）"),
        QStringLiteral("C 地形辐射校正（DEM）")
    });
    method->setCurrentIndex(std::clamp(initialMethod, 0, method->count() - 1));
    form->addRow(QStringLiteral("处理方法"), method);

    auto* band = bandSelector(bands);
    form->addRow(QStringLiteral("输入波段"), band);
    auto* gain = number(1, -1e9, 1e9, 8);
    form->addRow(QStringLiteral("增益 Gain"), gain);
    auto* offset = number(0, -1e9, 1e9, 8);
    form->addRow(QStringLiteral("偏移 Offset"), offset);
    auto* zenith = number(30, 0, 89.9);
    form->addRow(QStringLiteral("太阳天顶角（°）"), zenith);
    auto* azimuth = number(135, 0, 359.9999);
    form->addRow(QStringLiteral("太阳方位角（北起顺时针，°）"), azimuth);
    auto* dem = new QLineEdit;
    auto* demRow = fileRow(dem, &dialog, false);
    form->addRow(QStringLiteral("DEM 文件"), demRow);
    auto* output = new QLineEdit(defaultOutput(input, "radiometry"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));

    auto update = [=] {
        const int m = method->currentIndex();
        form->setRowVisible(band, m <= 1);
        form->setRowVisible(gain, m == 0);
        form->setRowVisible(offset, m == 0);
        form->setRowVisible(zenith, m == 1);
        form->setRowVisible(azimuth, m == 1);
        form->setRowVisible(demRow, m == 1);
    };
    QObject::connect(method, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    update();

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("处理并加载"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    if (dialog.exec() != QDialog::Accepted) return {};

    RadiometryOptions options;
    options.method = static_cast<RadiometryMethod>(method->currentIndex());
    options.band = band->currentIndex();
    options.gain = gain->value();
    options.offset = offset->value();
    options.sunZenith = zenith->value();
    options.sunAzimuth = azimuth->value();
    options.demPath = dem->text().trimmed();
    const auto path = output->text().trimmed();
    const auto parameters = QStringLiteral("输入：%1\n方法：%2\n波段：%3\nGain=%4；Offset=%5；太阳天顶角=%6°；方位角=%7°\nDEM：%8")
        .arg(input, method->currentText(), band->currentText())
        .arg(options.gain).arg(options.offset).arg(options.sunZenith).arg(options.sunAzimuth)
        .arg(options.demPath);
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       return correctRadiometry(input, path, options, s, e, p);
                   }, summary);
}

QString showArithmeticDialog(const QString& input, int bands, QWidget* parent, QString* summary) {
    QDialog dialog(parent);
    dialog.setObjectName("arithmeticDialog");
    dialog.setWindowTitle(QStringLiteral("多波段运算与遥感光谱指数"));
    dialog.resize(720, 490);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* hint = new QLabel(QStringLiteral(
        "两个操作数共用源影像网格，结果输出为新的单波段 Float32 GeoTIFF 并加入数据树。"
        "支持四则运算及归一化差值 (A - B) / (A + B)，可一键套用 NDVI / NDWI / NDBI 光谱指数预设。"));
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    // 快捷遥感光谱指数预设按钮栏
    auto* presetRow = new QWidget;
    auto* presetLayout = new QHBoxLayout(presetRow);
    presetLayout->setContentsMargins(0, 0, 0, 0);
    presetLayout->setSpacing(8);
    auto* ndviBtn = new QPushButton(QStringLiteral("NDVI 植被 (B4,B3)"));
    ndviBtn->setObjectName("presetNdvi");
    ndviBtn->setToolTip(QStringLiteral("归一化植被指数：(NIR - Red) / (NIR + Red)"));
    auto* ndwiBtn = new QPushButton(QStringLiteral("NDWI 水体 (B2,B4)"));
    ndwiBtn->setObjectName("presetNdwi");
    ndwiBtn->setToolTip(QStringLiteral("归一化水体指数：(Green - NIR) / (Green + NIR)"));
    auto* ndbiBtn = new QPushButton(QStringLiteral("NDBI 建筑"));
    ndbiBtn->setObjectName("presetNdbi");
    ndbiBtn->setToolTip(QStringLiteral("归一化建筑指数：(SWIR - NIR) / (SWIR + NIR)，按可用波段数自动钳位"));
    presetLayout->addWidget(ndviBtn);
    presetLayout->addWidget(ndwiBtn);
    presetLayout->addWidget(ndbiBtn);
    presetLayout->addStretch(1);
    form->addRow(QStringLiteral("光谱指数预设"), presetRow);

    auto* operation = new QComboBox;
    operation->setObjectName("arithmeticOperator");
    operation->addItem(QStringLiteral("相加（A + B）"), static_cast<int>(ArithmeticOperator::Add));
    operation->addItem(QStringLiteral("相减（A − B）"), static_cast<int>(ArithmeticOperator::Subtract));
    operation->addItem(QStringLiteral("相乘（A × B）"), static_cast<int>(ArithmeticOperator::Multiply));
    operation->addItem(QStringLiteral("相除（A ÷ B）"), static_cast<int>(ArithmeticOperator::Divide));
    operation->addItem(QStringLiteral("归一化差值 (A - B) / (A + B)"),
                       static_cast<int>(ArithmeticOperator::NormalizedDiff));
    form->addRow(QStringLiteral("运算"), operation);

    auto* leftKind = new QComboBox;
    leftKind->setObjectName("arithmeticLeftKind");
    leftKind->addItems({QStringLiteral("波段"), QStringLiteral("常数")});
    form->addRow(QStringLiteral("左操作数 A"), leftKind);

    auto* leftBand = singleBandSelector(bands, 1);
    leftBand->setObjectName("arithmeticLeftBand");
    form->addRow(QStringLiteral("　A 的波段"), leftBand);

    auto* leftConstant = number(0, -1e12, 1e12, 6);
    leftConstant->setObjectName("arithmeticLeftConstant");
    form->addRow(QStringLiteral("　A 的常数"), leftConstant);

    auto* rightKind = new QComboBox;
    rightKind->setObjectName("arithmeticRightKind");
    rightKind->addItems({QStringLiteral("波段"), QStringLiteral("常数")});
    form->addRow(QStringLiteral("右操作数 B"), rightKind);

    auto* rightBand = singleBandSelector(bands, 2);
    rightBand->setObjectName("arithmeticRightBand");
    form->addRow(QStringLiteral("　B 的波段"), rightBand);

    auto* rightConstant = number(1, -1e12, 1e12, 6);
    rightConstant->setObjectName("arithmeticRightConstant");
    form->addRow(QStringLiteral("　B 的常数"), rightConstant);

    auto* output = new QLineEdit(defaultOutput(input, "arithmetic"));
    output->setObjectName("processingOutput");
    form->addRow(QStringLiteral("输出文件"), fileRow(output, &dialog, true));

    auto* presetStatus = new QLabel;
    presetStatus->setProperty("role", QStringLiteral("hint"));
    presetStatus->setWordWrap(true);
    layout->addWidget(presetStatus);

    auto update = [=] {
        const bool leftIsBand = leftKind->currentIndex() == 0;
        const bool rightIsBand = rightKind->currentIndex() == 0;
        form->setRowVisible(leftBand, leftIsBand);
        form->setRowVisible(leftConstant, !leftIsBand);
        form->setRowVisible(rightBand, rightIsBand);
        form->setRowVisible(rightConstant, !rightIsBand);
    };
    QObject::connect(leftKind, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    QObject::connect(rightKind, QOverload<int>::of(&QComboBox::currentIndexChanged), &dialog,
                     [=](int) { update(); });
    update();

    const int maxBands = std::max(bands, 1);
    auto applyPreset = [=](int wantedLeft, int wantedRight, const QString& suffix, const QString& label) {
        const int normIdx = operation->findData(static_cast<int>(ArithmeticOperator::NormalizedDiff));
        if (normIdx >= 0) {
            operation->setCurrentIndex(normIdx);
        }
        leftKind->setCurrentIndex(0);
        rightKind->setCurrentIndex(0);
        int a = std::clamp(wantedLeft, 1, maxBands);
        int b = std::clamp(wantedRight, 1, maxBands);
        if (maxBands >= 2 && a == b) {
            a = (b > 1) ? (b - 1) : 2;
        }
        leftBand->setCurrentIndex(a - 1);
        rightBand->setCurrentIndex(b - 1);
        output->setText(defaultOutput(input, suffix));
        presetStatus->setText(QStringLiteral("已套用预设：%1 → (B%2 − B%3) / (B%2 + B%3)")
                                  .arg(label).arg(a).arg(b));
    };

    QObject::connect(ndviBtn, &QPushButton::clicked, &dialog, [=] {
        applyPreset(4, 3, QStringLiteral("ndvi"), QStringLiteral("NDVI 归一化植被指数"));
    });
    QObject::connect(ndwiBtn, &QPushButton::clicked, &dialog, [=] {
        applyPreset(2, 4, QStringLiteral("ndwi"), QStringLiteral("NDWI 归一化水体指数"));
    });
    QObject::connect(ndbiBtn, &QPushButton::clicked, &dialog, [=] {
        applyPreset(5, 4, QStringLiteral("ndbi"), QStringLiteral("NDBI 归一化建筑指数"));
    });

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("处理并加载"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    if (dialog.exec() != QDialog::Accepted) return {};
    if (leftKind->currentIndex() == 1 && rightKind->currentIndex() == 1) {
        QMessageBox::warning(parent, QStringLiteral("参数无效"),
                             QStringLiteral("至少有一个操作数必须是影像波段；两个常数相运算没有意义。"));
        return {};
    }

    ArithmeticOptions options;
    options.op = static_cast<ArithmeticOperator>(operation->currentData().toInt());
    options.leftSource = leftKind->currentIndex() == 0 ? ArithmeticOperand::Band : ArithmeticOperand::Constant;
    options.leftBand = leftBand->currentIndex() + 1;
    options.leftConstant = leftConstant->value();
    options.rightSource = rightKind->currentIndex() == 0 ? ArithmeticOperand::Band : ArithmeticOperand::Constant;
    options.rightBand = rightBand->currentIndex() + 1;
    options.rightConstant = rightConstant->value();

    const QString path = output->text().trimmed();
    const auto text = [&](ArithmeticOperand source, int band, double constant) {
        return source == ArithmeticOperand::Band
            ? QStringLiteral("波段 %1").arg(band)
            : QString::number(constant, 'g', 12);
    };
    const auto parameters = QStringLiteral("输入：%1\n运算：%2\nA=%3；B=%4")
        .arg(input, operation->currentText())
        .arg(text(options.leftSource, options.leftBand, options.leftConstant))
        .arg(text(options.rightSource, options.rightBand, options.rightConstant));
    return process(parent, path, parameters,
                   [=](QString* s, QString* e, std::function<bool(double)> p) {
                       return computeBandArithmetic(input, path, options, s, e, p);
                   }, summary);
}
