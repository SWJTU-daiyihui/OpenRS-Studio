#include "FusionDialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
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
#include <QPushButton>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QVBoxLayout>

#include <cpl_error.h>
#include <gdal_priv.h>

#include <algorithm>
#include <array>
#include <memory>

namespace {

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

Dataset openInput(const QString& path) {
    GDALAllRegister();
    return Dataset(static_cast<GDALDataset*>(GDALOpenEx(path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr)), GDALClose);
}

QString defaultFusionOutput(const QString& msPath) {
    QDir results(QDir::current().filePath(QStringLiteral("results")));
    results.mkpath(QStringLiteral("."));
    const QString base = msPath.trimmed().isEmpty()
        ? QStringLiteral("fusion") : QFileInfo(msPath.trimmed()).completeBaseName();
    return results.filePath(base + QStringLiteral("_融合_")
        + QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss_zzz"))
        + QStringLiteral(".tif"));
}

QString defaultComparisonDirectory(const QString& msPath) {
    QDir results(QDir::current().filePath(QStringLiteral("results")));
    results.mkpath(QStringLiteral("."));
    const QString base = msPath.trimmed().isEmpty()
        ? QStringLiteral("fusion") : QFileInfo(msPath.trimmed()).completeBaseName();
    return results.filePath(base + QStringLiteral("_融合对比_")
        + QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")));
}

// 按同目录常见多光谱/全色配对命名约定自动探测配对全色影像路径。
QString guessPanPath(const QString& msPath) {
    if (msPath.trimmed().isEmpty()) return {};
    const QFileInfo ms(msPath.trimmed());
    const QDir directory = ms.absoluteDir();
    const QString base = ms.completeBaseName();
    const QString lower = base.toLower();
    QString stem = base;
    if (lower.endsWith(QStringLiteral("_msi"))) stem = base.left(base.size() - 4);
    else if (lower.endsWith(QStringLiteral("_ms"))) stem = base.left(base.size() - 3);
    else if (lower.endsWith(QStringLiteral("msi"))) stem = base.left(base.size() - 3);
    const QStringList candidates{
        stem + QStringLiteral("_pan.tif"),
        stem + QStringLiteral("_pan.img"),
        stem + QStringLiteral("pan.tif"),
        stem + QStringLiteral("pan.img")
    };
    for (const QString& candidate : candidates) {
        const QString path = directory.filePath(candidate);
        if (QFileInfo::exists(path)) return path;
    }
    return {};
}

QWidget* fileRow(QLineEdit* edit, QWidget* parent, const QString& title, bool save) {
    auto* row = new QWidget;
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(edit, 1);
    auto* browse = new QPushButton(QStringLiteral("浏览…"));
    layout->addWidget(browse);
    QObject::connect(browse, &QPushButton::clicked, parent, [=] {
        const QString path = save
            ? QFileDialog::getSaveFileName(parent, title, edit->text(), QStringLiteral("GeoTIFF (*.tif *.tiff)"))
            : QFileDialog::getOpenFileName(parent, title, edit->text(),
                QStringLiteral("影像文件 (*.img *.tif *.tiff *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) edit->setText(path);
    });
    return row;
}

QWidget* directoryRow(QLineEdit* edit, QWidget* parent) {
    auto* row = new QWidget;
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(edit, 1);
    auto* browse = new QPushButton(QStringLiteral("浏览…"));
    layout->addWidget(browse);
    QObject::connect(browse, &QPushButton::clicked, parent, [=] {
        const QString path = QFileDialog::getExistingDirectory(parent,
            QStringLiteral("选择融合结果输出目录"),
            edit->text().isEmpty() ? QDir::currentPath() : edit->text());
        if (!path.isEmpty()) edit->setText(path);
    });
    return row;
}

QComboBox* bandSelector(int count, int initial, const QString& objectName) {
    auto* combo = new QComboBox;
    combo->setObjectName(objectName);
    const int upper = std::max(count, 3);
    for (int band = 1; band <= upper; ++band) combo->addItem(QString::number(band), band);
    combo->setCurrentIndex(std::clamp(initial, 1, upper) - 1);
    return combo;
}

QVector<double> parseWeights(const QString& text) {
    QVector<double> weights;
    const QStringList tokens = text.split(
        QRegularExpression(QStringLiteral("[,，;；\\s]+")), Qt::SkipEmptyParts);
    for (const QString& token : tokens) {
        bool converted = false;
        const double value = token.toDouble(&converted);
        if (!converted) return {};
        weights << value;
    }
    return weights;
}

QString pathKey(const QString& path) {
    return QDir::cleanPath(QFileInfo(path).absoluteFilePath()).toLower();
}

} // namespace

QVector<FusionMethod> fusionComparisonMethods() {
    return {FusionMethod::Weighted, FusionMethod::Brovey, FusionMethod::Ihs,
            FusionMethod::Pca, FusionMethod::GramSchmidt, FusionMethod::NnDiffuse};
}

QStringList fusionComparisonTargets(const QString& msPath, const QString& outputDirectory) {
    const QString base = QFileInfo(msPath.trimmed()).completeBaseName();
    const std::array<const char*, 6> suffixes{
        "weighted", "brovey", "ihs", "pca", "gs", "nndiffuse"};
    QStringList targets;
    for (std::size_t index = 0; index < suffixes.size(); ++index) {
        const QString number = QStringLiteral("%1").arg(int(index) + 1, 2, 10, QLatin1Char('0'));
        targets << QDir(outputDirectory).filePath(QStringLiteral("%1_fused_%2_%3.tif")
            .arg(base).arg(number).arg(QString::fromLatin1(suffixes[index])));
    }
    return targets;
}

QString fusionComparisonCsvPath(const QString& outputDirectory) {
    return QDir(outputDirectory).filePath(QStringLiteral("qb_fusion_metrics.csv"));
}

bool fusionDefaultHistogramMatch(FusionMethod method) {
    switch (method) {
    case FusionMethod::Weighted:
    case FusionMethod::Brovey:
        return false;
    case FusionMethod::Ihs:
    case FusionMethod::Pca:
    case FusionMethod::GramSchmidt:
    case FusionMethod::NnDiffuse:
    default:
        return true;
    }
}

bool validateFusionInputs(const QString& msPath, const QString& panPath, QString* error) {
    const auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    const QString ms = msPath.trimmed();
    const QString pan = panPath.trimmed();
    if (ms.isEmpty()) return fail(QStringLiteral("请选择多光谱影像。"));
    if (pan.isEmpty()) return fail(QStringLiteral("请选择全色影像。"));
    for (const QString& path : {ms, pan}) {
        const QFileInfo info(path);
        if (!info.exists() || !info.isFile()) {
            return fail(QStringLiteral("找不到影像文件：%1").arg(info.absoluteFilePath()));
        }
        if (!info.isReadable()) {
            return fail(QStringLiteral("影像文件不可读：%1").arg(info.absoluteFilePath()));
        }
    }
    if (pathKey(ms) == pathKey(pan)) {
        return fail(QStringLiteral("多光谱与全色不能是同一个文件。"));
    }
    const Dataset msDataset = openInput(ms);
    if (!msDataset) {
        return fail(QStringLiteral("无法以只读方式打开多光谱影像：%1：%2")
            .arg(ms, QString::fromUtf8(CPLGetLastErrorMsg())));
    }
    const Dataset panDataset = openInput(pan);
    if (!panDataset) {
        return fail(QStringLiteral("无法以只读方式打开全色影像：%1：%2")
            .arg(pan, QString::fromUtf8(CPLGetLastErrorMsg())));
    }
    const int msBands = msDataset->GetRasterCount();
    const int panBands = panDataset->GetRasterCount();
    if (msBands < 3) {
        return fail(QStringLiteral("多光谱影像至少要有 3 个波段（当前 %1 个）。").arg(msBands));
    }
    if (panBands != 1) {
        return fail(QStringLiteral("全色影像必须是单波段（当前 %1 个波段）。").arg(panBands));
    }
    const int msWidth = msDataset->GetRasterXSize();
    const int msHeight = msDataset->GetRasterYSize();
    const int panWidth = panDataset->GetRasterXSize();
    const int panHeight = panDataset->GetRasterYSize();
    if (msWidth <= 0 || msHeight <= 0 || panWidth <= 0 || panHeight <= 0) {
        return fail(QStringLiteral("影像尺寸无效（多光谱 %1×%2，全色 %3×%4）。")
            .arg(msWidth).arg(msHeight).arg(panWidth).arg(panHeight));
    }
    if (panWidth % msWidth != 0 || panHeight % msHeight != 0
        || panWidth / msWidth != panHeight / msHeight) {
        return fail(QStringLiteral(
            "全色网格应能被多光谱网格整除且行、列倍率一致：多光谱 %1×%2，全色 %3×%4。")
            .arg(msWidth).arg(msHeight).arg(panWidth).arg(panHeight));
    }
    return true;
}

FusionDialog::FusionDialog(const QString& msPath, QWidget* parent) : QDialog(parent) {
    setObjectName(QStringLiteral("fusionDialog"));
    setWindowTitle(QStringLiteral("多源遥感影像全色锐化融合"));
    resize(780, 580);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* hint = new QLabel(QStringLiteral(
        "多光谱与全色应为同一区域且已完成空间配准；全色网格应能被多光谱网格整除（通常 4 倍分辨率比）。\n"
        "原始影像保持只读，融合成果保存为 Float32 GeoTIFF，空间参考继承高分辨率全色影像。\n"
        "直方图匹配默认值随算法切换：加权与 Brovey 采用经典比值/加权原始定义；"
        "IHS / PCA / Gram-Schmidt / NNDiffuse 先将全色直方图匹配至对应亮度分量基准（I / PC1 / GS1 / P_diff）。"), this);
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    form_ = new QFormLayout;
    form_->setHorizontalSpacing(14);
    form_->setVerticalSpacing(8);
    form_->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form_);

    msEdit_ = new QLineEdit(msPath.trimmed(), this);
    msEdit_->setObjectName(QStringLiteral("fusionMsPath"));
    form_->addRow(QStringLiteral("多光谱影像"),
                  fileRow(msEdit_, this, QStringLiteral("选择多光谱影像"), false));
    connect(msEdit_, &QLineEdit::editingFinished, this, [this] { reloadMsBands(); });

    panEdit_ = new QLineEdit(guessPanPath(msPath), this);
    panEdit_->setObjectName(QStringLiteral("fusionPanPath"));
    form_->addRow(QStringLiteral("全色影像"),
                  fileRow(panEdit_, this, QStringLiteral("选择全色影像"), false));

    outputEdit_ = new QLineEdit(defaultFusionOutput(msPath), this);
    outputEdit_->setObjectName(QStringLiteral("fusionOutput"));
    form_->addRow(QStringLiteral("输出 GeoTIFF（不覆盖）"),
                  fileRow(outputEdit_, this, QStringLiteral("保存融合结果"), true));

    method_ = new QComboBox(this);
    method_->setObjectName(QStringLiteral("fusionMethod"));
    for (FusionMethod method : fusionComparisonMethods()) {
        method_->addItem(fusionMethodName(method), int(method));
    }
    form_->addRow(QStringLiteral("融合方法"), method_);

    resampling_ = new QComboBox(this);
    resampling_->setObjectName(QStringLiteral("fusionResampling"));
    const std::array<FusionResampling, 3> resamplings{
        FusionResampling::Nearest, FusionResampling::Bilinear, FusionResampling::Bicubic};
    for (FusionResampling resampling : resamplings) {
        resampling_->addItem(fusionResamplingName(resampling), int(resampling));
    }
    resampling_->setCurrentIndex(1);
    form_->addRow(QStringLiteral("多光谱重采样"), resampling_);

    redBand_ = bandSelector(0, 3, QStringLiteral("fusionRedBand"));
    greenBand_ = bandSelector(0, 2, QStringLiteral("fusionGreenBand"));
    blueBand_ = bandSelector(0, 1, QStringLiteral("fusionBlueBand"));
    bandRow_ = new QWidget(this);
    auto* bandLayout = new QHBoxLayout(bandRow_);
    bandLayout->setContentsMargins(0, 0, 0, 0);
    bandLayout->addWidget(new QLabel(QStringLiteral("R")));
    bandLayout->addWidget(redBand_, 1);
    bandLayout->addWidget(new QLabel(QStringLiteral("G")));
    bandLayout->addWidget(greenBand_, 1);
    bandLayout->addWidget(new QLabel(QStringLiteral("B")));
    bandLayout->addWidget(blueBand_, 1);
    form_->addRow(QStringLiteral("光谱组合波段"), bandRow_);

    histogramMatch_ = new QCheckBox(QStringLiteral("分量替换前对全色影像执行直方图匹配"), this);
    histogramMatch_->setObjectName(QStringLiteral("fusionHistMatch"));
    histogramMatch_->setToolTip(QStringLiteral(
        "加权与 Brovey 采用经典定义直接注入全色分量；IHS / PCA / GS / NNDiffuse 先将全色直方图"
        "匹配到各自亮度基准（I / PC1 / GS1 / P_diff）。切换方法时自动重置为该算法的推荐配置。"));
    histogramMatch_->setChecked(false);
    form_->addRow(QStringLiteral("直方图匹配"), histogramMatch_);

    weightMode_ = new QComboBox(this);
    weightMode_->setObjectName(QStringLiteral("fusionWeightMode"));
    weightMode_->addItem(QStringLiteral("自动（按相关系数定权）"));
    weightMode_->addItem(QStringLiteral("手动指定"));
    form_->addRow(QStringLiteral("加权模式"), weightMode_);

    weightsEdit_ = new QLineEdit(this);
    weightsEdit_->setObjectName(QStringLiteral("fusionWeights"));
    weightsEdit_->setPlaceholderText(QStringLiteral("逗号分隔的 P 波段权重 ω_P，如 0.8,0.8,0.8；留空回落自动"));
    form_->addRow(QStringLiteral("手动 ω_P"), weightsEdit_);
    connect(weightMode_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this] { updateParameterVisibility(); });

    radius_ = new QSpinBox(this);
    radius_->setObjectName(QStringLiteral("fusionRadius"));
    radius_->setRange(1, 8);
    radius_->setValue(2);
    form_->addRow(QStringLiteral("NNDiffuse 半径"), radius_);

    sigma_ = new QDoubleSpinBox(this);
    sigma_->setObjectName(QStringLiteral("fusionSigma"));
    sigma_->setRange(0.0, 1000.0);
    sigma_->setDecimals(3);
    sigma_->setValue(0.0);
    sigma_->setSpecialValueText(QStringLiteral("自动（窗口标准差）"));
    form_->addRow(QStringLiteral("NNDiffuse σ"), sigma_);

    stretch_ = new QCheckBox(QStringLiteral("将结果线性拉伸到 0–1 后写盘"), this);
    stretch_->setObjectName(QStringLiteral("fusionStretch"));
    form_->addRow(QStringLiteral("结果拉伸"), stretch_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("开始融合并加载"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::accepted, this, [this] { confirm(); });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);

    connect(method_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this] { applyMethodDefaults(); updateParameterVisibility(); });
    reloadMsBands();
    applyMethodDefaults();
    updateParameterVisibility();
}

void FusionDialog::applyMethodDefaults() {
    const auto method = static_cast<FusionMethod>(method_->currentData().toInt());
    const QSignalBlocker blocker(histogramMatch_);
    histogramMatch_->setChecked(fusionDefaultHistogramMatch(method));
}

void FusionDialog::reloadMsBands() {
    int bands = 0;
    const QString path = msEdit_->text().trimmed();
    if (!path.isEmpty()) {
        const Dataset dataset = openInput(path);
        if (dataset) bands = dataset->GetRasterCount();
    }
    msBandCount_ = bands;
    const int count = std::max(bands, 3);
    const std::array<QComboBox*, 3> combos{redBand_, greenBand_, blueBand_};
    for (std::size_t index = 0; index < combos.size(); ++index) {
        QComboBox* combo = combos[index];
        const int previous = combo->currentData().toInt();
        const int initial = previous > 0 ? previous : 3 - int(index);
        const QSignalBlocker blocker(combo);
        combo->clear();
        for (int band = 1; band <= count; ++band) combo->addItem(QString::number(band), band);
        combo->setCurrentIndex(std::clamp(initial, 1, count) - 1);
    }
}

void FusionDialog::updateParameterVisibility() {
    const FusionOptions current = options();
    const bool bands = current.method == FusionMethod::Brovey || current.method == FusionMethod::Ihs;
    const bool histogram = current.method != FusionMethod::Weighted
        && current.method != FusionMethod::Brovey;
    const bool weighted = current.method == FusionMethod::Weighted;
    const bool diffusion = current.method == FusionMethod::NnDiffuse;
    form_->setRowVisible(bandRow_, bands);
    form_->setRowVisible(histogramMatch_, histogram);
    form_->setRowVisible(weightMode_, weighted);
    form_->setRowVisible(weightsEdit_, weighted);
    form_->setRowVisible(radius_, diffusion);
    form_->setRowVisible(sigma_, diffusion);
    weightsEdit_->setEnabled(weighted && weightMode_->currentIndex() == 1);
}

void FusionDialog::confirm() {
    reloadMsBands();
    updateParameterVisibility();
    QString error;
    if (!validate(&error)) {
        QMessageBox::warning(this, QStringLiteral("融合参数无效"), error);
        return;
    }
    accept();
}

FusionOptions FusionDialog::options() const {
    FusionOptions options;
    options.method = static_cast<FusionMethod>(method_->currentData().toInt());
    options.resampling = static_cast<FusionResampling>(resampling_->currentData().toInt());
    options.redBand = redBand_->currentData().toInt();
    options.greenBand = greenBand_->currentData().toInt();
    options.blueBand = blueBand_->currentData().toInt();
    options.matchHistogram = histogramMatch_->isChecked();
    options.stretchOutput = stretch_->isChecked();
    options.diffusionRadius = radius_->value();
    options.diffusionSigma = sigma_->value();
    const QVector<double> weights = parseWeights(weightsEdit_->text());
    const bool manual = weightMode_->currentIndex() == 1;
    options.autoWeights = !manual || weights.isEmpty();
    options.bandWeights = options.autoWeights ? QVector<double>() : weights;
    return options;
}

QString FusionDialog::msPath() const { return msEdit_->text().trimmed(); }
QString FusionDialog::panPath() const { return panEdit_->text().trimmed(); }

QString FusionDialog::outputPath() const {
    QString path = outputEdit_->text().trimmed();
    if (path.isEmpty()) return {};
    if (!path.endsWith(QStringLiteral(".tif"), Qt::CaseInsensitive)
        && !path.endsWith(QStringLiteral(".tiff"), Qt::CaseInsensitive)) {
        path += QStringLiteral(".tif");
    }
    return QFileInfo(path).absoluteFilePath();
}

QString FusionDialog::parameterSummary() const {
    const FusionOptions current = options();
    QStringList parts;
    parts << QStringLiteral("多光谱：%1").arg(msPath());
    parts << QStringLiteral("全色：%1").arg(panPath());
    parts << QStringLiteral("方法：%1").arg(method_->currentText());
    parts << QStringLiteral("重采样：%1").arg(resampling_->currentText());
    if (current.method == FusionMethod::Brovey || current.method == FusionMethod::Ihs) {
        parts << QStringLiteral("RGB 波段：%1/%2/%3").arg(redBand_->currentText())
            .arg(greenBand_->currentText()).arg(blueBand_->currentText());
    }
    if (current.method == FusionMethod::Weighted) {
        parts << QStringLiteral("加权：%1").arg(current.autoWeights
            ? QStringLiteral("自动") : weightsEdit_->text().trimmed());
    }
    if (current.method == FusionMethod::Ihs || current.method == FusionMethod::Pca
        || current.method == FusionMethod::GramSchmidt) {
        parts << QStringLiteral("直方图匹配：%1")
            .arg(histogramMatch_->isChecked() ? QStringLiteral("是") : QStringLiteral("否"));
    }
    if (current.method == FusionMethod::NnDiffuse) {
        parts << QStringLiteral("扩散半径：%1").arg(radius_->value())
            << QStringLiteral("σ：%1").arg(sigma_->value(), 0, 'g', 6);
    }
    parts << QStringLiteral("结果拉伸：%1")
        .arg(stretch_->isChecked() ? QStringLiteral("是") : QStringLiteral("否"));
    parts << QStringLiteral("输出：%1").arg(outputPath());
    return parts.join(QStringLiteral("\n"));
}

bool FusionDialog::validate(QString* error) const {
    const auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    const QString ms = msPath();
    const QString pan = panPath();
    if (!validateFusionInputs(ms, pan, error)) return false;
    const QString target = outputPath();
    if (target.isEmpty()) return fail(QStringLiteral("请指定融合结果的输出路径。"));
    if (QFileInfo::exists(target)) {
        return fail(QStringLiteral("输出文件已存在：%1\n请换一个文件名，融合结果不会覆盖已有文件。")
            .arg(target));
    }
    if (pathKey(target) == pathKey(ms) || pathKey(target) == pathKey(pan)) {
        return fail(QStringLiteral("输出路径不能是输入影像本身：%1").arg(target));
    }
    const QDir directory = QFileInfo(target).absoluteDir();
    if (!directory.exists() && !QDir().mkpath(directory.absolutePath())) {
        return fail(QStringLiteral("无法创建输出目录：%1").arg(directory.absolutePath()));
    }
    const FusionOptions current = options();
    if (current.method == FusionMethod::Brovey || current.method == FusionMethod::Ihs) {
        const int red = current.redBand;
        const int green = current.greenBand;
        const int blue = current.blueBand;
        if (red == green || green == blue || red == blue) {
            return fail(QStringLiteral("光谱组合需要三个互不相同的波段（当前 R=%1、G=%2、B=%3）。")
                .arg(red).arg(green).arg(blue));
        }
        const int bands = msBandCount_ > 0 ? msBandCount_ : 1;
        for (const int band : {red, green, blue}) {
            if (band < 1 || band > bands) {
                return fail(QStringLiteral("光谱组合波段超出多光谱范围：多光谱共 %1 个波段，"
                                           "R/G/B 应为 1–%1。").arg(bands));
            }
        }
    }
    if (current.method == FusionMethod::Weighted && !current.autoWeights) {
        const QVector<double> weights = parseWeights(weightsEdit_->text());
        if (weights.isEmpty()) {
            return fail(QStringLiteral("手动加权至少需要 1 个 0–1 的权重，或改回自动定权。"));
        }
        if (msBandCount_ > 0 && weights.size() > msBandCount_) {
            return fail(QStringLiteral("手动权重个数（%1）多于多光谱波段数（%2）。")
                .arg(weights.size()).arg(msBandCount_));
        }
        for (const double weight : weights) {
            if (weight < 0.0 || weight > 1.0) {
                return fail(QStringLiteral("手动权重必须落在 0–1：%1。").arg(weight));
            }
        }
    }
    return true;
}

FusionCompareDialog::FusionCompareDialog(const QString& msPath, QWidget* parent) : QDialog(parent) {
    setObjectName(QStringLiteral("fusionCompareDialog"));
    setWindowTitle(QStringLiteral("六方法全色锐化融合定量对比"));
    resize(780, 360);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* hint = new QLabel(QStringLiteral(
        "依次执行加权、Brovey、IHS、PCA、Gram-Schmidt、NNDiffuse 六种全色锐化融合，再统一计算客观指标并写出 qb_fusion_metrics.csv。\n"
        "输出目录中已存在同名结果时不会覆盖，请指定新目录。"), this);
    hint->setProperty("role", QStringLiteral("hint"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    layout->addLayout(form);

    msEdit_ = new QLineEdit(msPath.trimmed(), this);
    msEdit_->setObjectName(QStringLiteral("fusionCompareMs"));
    form->addRow(QStringLiteral("多光谱影像"),
                 fileRow(msEdit_, this, QStringLiteral("选择多光谱影像"), false));

    panEdit_ = new QLineEdit(guessPanPath(msPath), this);
    panEdit_->setObjectName(QStringLiteral("fusionComparePan"));
    form->addRow(QStringLiteral("全色影像"),
                 fileRow(panEdit_, this, QStringLiteral("选择全色影像"), false));

    directoryEdit_ = new QLineEdit(defaultComparisonDirectory(msPath), this);
    directoryEdit_->setObjectName(QStringLiteral("fusionCompareDirectory"));
    form->addRow(QStringLiteral("输出目录"), directoryRow(directoryEdit_, this));
    form->addRow(QStringLiteral("指标表"), new QLabel(QStringLiteral("qb_fusion_metrics.csv"), this));

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(QStringLiteral("开始六方法对比"));
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::accepted, this, [this] { confirm(); });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

QString FusionCompareDialog::msPath() const { return msEdit_->text().trimmed(); }
QString FusionCompareDialog::panPath() const { return panEdit_->text().trimmed(); }

QString FusionCompareDialog::outputDirectory() const {
    const QString text = directoryEdit_->text().trimmed();
    return text.isEmpty() ? QString() : QDir(text).absolutePath();
}

void FusionCompareDialog::confirm() {
    QString error;
    if (!validate(&error)) {
        QMessageBox::warning(this, QStringLiteral("对比参数无效"), error);
        return;
    }
    accept();
}

bool FusionCompareDialog::validate(QString* error) const {
    const auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    const QString ms = msPath();
    const QString pan = panPath();
    if (!validateFusionInputs(ms, pan, error)) return false;
    const QString directory = outputDirectory();
    if (directory.isEmpty()) return fail(QStringLiteral("请指定保存六方法结果的输出目录。"));
    if (!QDir().mkpath(directory)) {
        return fail(QStringLiteral("无法创建输出目录：%1").arg(directory));
    }
    if (!QFileInfo(directory).isDir()) {
        return fail(QStringLiteral("输出路径不是目录：%1").arg(directory));
    }
    for (const QString& target : fusionComparisonTargets(ms, directory)) {
        if (QFileInfo::exists(target)) {
            return fail(QStringLiteral("输出目录中已存在对比结果：%1\n请换一个目录，避免覆盖上一轮结果。")
                .arg(QFileInfo(target).fileName()));
        }
    }
    if (QFileInfo::exists(fusionComparisonCsvPath(directory))) {
        return fail(QStringLiteral("输出目录中已存在指标表 qb_fusion_metrics.csv，"
                                   "请换一个目录避免覆盖上一轮结果。"));
    }
    return true;
}
