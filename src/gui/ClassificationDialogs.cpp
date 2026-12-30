#include "ClassificationDialogs.h"
#include "RasterDocument.h"
#include "ThemeManager.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFocusEvent>
#include <QFont>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPolygonF>
#include <QProgressDialog>
#include <QPushButton>
#include <QResizeEvent>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <memory>

namespace {

const std::array<QColor, 12>& classPalette() {
    static const std::array<QColor, 12> palette = {
        QColor(220, 64, 64), QColor(64, 128, 220), QColor(60, 168, 96), QColor(232, 152, 40),
        QColor(152, 88, 200), QColor(40, 176, 196), QColor(204, 84, 152), QColor(120, 120, 120),
        QColor(188, 188, 48), QColor(84, 124, 64), QColor(164, 96, 40), QColor(96, 96, 184)};
    return palette;
}

QDoubleSpinBox* number(double value, double low, double high, int decimals = 4) {
    auto* spin = new QDoubleSpinBox;
    spin->setRange(low, high);
    spin->setDecimals(decimals);
    spin->setValue(value);
    return spin;
}

QLineEdit* readOnlyLine(const QString& text) {
    auto* edit = new QLineEdit(text);
    edit->setReadOnly(true);
    return edit;
}

QWidget* fileRow(QLineEdit* edit, QWidget* parent, bool save,
                 const QString& filter = QStringLiteral("GeoTIFF (*.tif)")) {
    auto* row = new QWidget;
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(edit, 1);
    auto* browse = new QPushButton(QStringLiteral("浏览…"));
    layout->addWidget(browse);
    QObject::connect(browse, &QPushButton::clicked, parent, [=] {
        const auto path = save
            ? QFileDialog::getSaveFileName(parent, QStringLiteral("保存处理结果"), edit->text(), filter)
            : QFileDialog::getOpenFileName(parent, QStringLiteral("选择影像"), edit->text(),
                                           QStringLiteral("栅格 (*.tif *.tiff *.img *.dat);;所有文件 (*)"));
        if (!path.isEmpty()) edit->setText(path);
    });
    return row;
}

QString defaultOutput(const QString& input, const QString& suffix) {
    QDir directory(QDir::current().filePath("results"));
    directory.mkpath(".");
    return directory.filePath(QFileInfo(input).completeBaseName() + "_" + suffix + "_" +
                              QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".tif");
}

QString defaultEvaluationOutput(const QString& input) {
    QDir directory(QDir::current().filePath("results"));
    directory.mkpath(".");
    return directory.filePath(QFileInfo(input).completeBaseName() + "_samples_" +
                              QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".md");
}

QWidget* bandCheckboxes(int bandCount, QVector<QCheckBox*>* checks) {
    auto* widget = new QWidget;
    auto* layout = new QHBoxLayout(widget);
    layout->setContentsMargins(0, 0, 0, 0);
    for (int b = 1; b <= bandCount; ++b) {
        auto* check = new QCheckBox(QString::number(b));
        check->setChecked(true);
        check->setObjectName(QStringLiteral("classificationBand%1").arg(b));
        checks->push_back(check);
        layout->addWidget(check);
    }
    layout->addStretch(1);
    return widget;
}

QStringList checkedBands(const QVector<QCheckBox*>& checks) {
    QStringList bands;
    for (int i = 0; i < checks.size(); ++i) {
        if (checks[i]->isChecked()) bands << QString::number(i + 1);
    }
    return bands;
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
    progress.setWindowTitle(QStringLiteral("影像分类处理"));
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

void addButtons(QDialog& dialog, QVBoxLayout* layout,
                const QString& okText = QStringLiteral("处理并加载")) {
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    auto* okButton = buttons->button(QDialogButtonBox::Ok);
    okButton->setText(okText);
    okButton->setProperty("primary", true);
    okButton->setDefault(true);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&dialog] { dialog.accept(); });
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);
}

QLabel* hintLabel(const QString& text) {
    auto* label = new QLabel(text);
    label->setWordWrap(true);
    label->setProperty("role", QStringLiteral("hint"));
    return label;
}

} // namespace

TrainingCanvas::TrainingCanvas(QWidget* parent) : QWidget(parent) {
    setMinimumSize(420, 340);
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(true);
    setCursor(Qt::CrossCursor);
    detailTimer_ = new QTimer(this);
    detailTimer_->setSingleShot(true);
    detailTimer_->setInterval(65);
    connect(detailTimer_, &QTimer::timeout, this, &TrainingCanvas::rebuildDetailImage);
}

QColor TrainingCanvas::classColor(int classIndex) {
    const auto& palette = classPalette();
    int index = (classIndex - 1) % int(palette.size());
    if (index < 0) index = 0;
    return palette[std::size_t(index)];
}

QSize TrainingCanvas::sizeHint() const { return QSize(680, 500); }

void TrainingCanvas::setDocument(const RasterDocument* document) {
    document_ = document;
    regions_.clear();
    draftVertices_.clear();
    detailImage_ = QImage();
    detailSrcRect_ = QRect();
    selected_ = -1;
    dragging_ = false;
    panning_ = false;
    zoom_ = 1.0;
    if (document_ && document_->width() > 0 && document_->height() > 0) {
        centerImage_ = QPointF(document_->width() * 0.5, document_->height() * 0.5);
    } else {
        centerImage_ = QPointF(0.0, 0.0);
    }
    if (document_ && document_->bandCount() >= 3) {
        previewMode_ = DisplayMode::Rgb;
        previewBands_ = (document_->bandCount() >= 4) ? std::array<int, 3>{3, 2, 1}
                                                      : std::array<int, 3>{1, 2, 3};
    } else {
        previewMode_ = DisplayMode::Gray;
        previewBands_ = {1, 1, 1};
    }
    rebuildImage();
    emit draftChanged();
    emit zoomChanged(zoom_);
    update();
}

void TrainingCanvas::setBand(int band) {
    const int clamped = std::max(band, 1);
    if (previewMode_ == DisplayMode::Gray && previewBands_[0] == clamped) return;
    previewMode_ = DisplayMode::Gray;
    previewBands_ = {clamped, clamped, clamped};
    detailImage_ = QImage();
    detailSrcRect_ = QRect();
    rebuildImage();
    if (zoom_ > 1.05) scheduleDetailRender();
    update();
}

void TrainingCanvas::setPreviewRgb(int redBand, int greenBand, int blueBand) {
    const std::array<int, 3> target{std::max(redBand, 1), std::max(greenBand, 1), std::max(blueBand, 1)};
    if (previewMode_ == DisplayMode::Rgb && previewBands_ == target) return;
    previewMode_ = DisplayMode::Rgb;
    previewBands_ = target;
    detailImage_ = QImage();
    detailSrcRect_ = QRect();
    rebuildImage();
    if (zoom_ > 1.05) scheduleDetailRender();
    update();
}

void TrainingCanvas::zoomIn() {
    zoomAt(1.35, QPointF(width() * 0.5, height() * 0.5));
}

void TrainingCanvas::zoomOut() {
    zoomAt(1.0 / 1.35, QPointF(width() * 0.5, height() * 0.5));
}

void TrainingCanvas::resetView() {
    if (!document_ || document_->width() <= 0 || document_->height() <= 0) return;
    zoom_ = 1.0;
    centerImage_ = QPointF(document_->width() * 0.5, document_->height() * 0.5);
    detailImage_ = QImage();
    detailSrcRect_ = QRect();
    if (detailTimer_) detailTimer_->stop();
    emit zoomChanged(zoom_);
    update();
}

void TrainingCanvas::setDrawMode(RoiDrawMode mode) {
    if (drawMode_ == mode) return;
    drawMode_ = mode;
    dragging_ = false;
    cancelDraft();
    update();
}

void TrainingCanvas::setClassCount(int classCount) {
    classCount_ = std::max(classCount, 1);
    if (currentClass_ > classCount_) currentClass_ = classCount_;
    update();
}

void TrainingCanvas::setCurrentClass(int classIndex) {
    currentClass_ = std::clamp(classIndex, 1, classCount_);
    update();
}

void TrainingCanvas::addRegion(const TrainingRegion& region) {
    if (region.isPolygon()) {
        addPolygonRegion(region.classIndex, region.vertices);
    } else {
        addRegion(region.classIndex, region.x, region.y, region.width, region.height);
    }
}

void TrainingCanvas::addRegion(int classIndex, int x, int y, int width, int height) {
    if (!document_ || width <= 0 || height <= 0) return;
    TrainingRegion region;
    region.classIndex = std::clamp(classIndex, 1, classCount_);
    region.x = std::max(x, 0);
    region.y = std::max(y, 0);
    region.width = std::min(width, document_->width() - region.x);
    region.height = std::min(height, document_->height() - region.y);
    if (region.width <= 0 || region.height <= 0) return;
    regions_.push_back(std::move(region));
    selected_ = static_cast<int>(regions_.size()) - 1;
    notifyChanged();
    update();
}

void TrainingCanvas::addPolygonRegion(int classIndex, const std::vector<QPointF>& vertices) {
    if (!document_ || vertices.size() < 3) return;
    double minX = vertices[0].x(), maxX = minX;
    double minY = vertices[0].y(), maxY = minY;
    std::vector<QPointF> clamped;
    clamped.reserve(vertices.size());
    for (const QPointF& pt : vertices) {
        const QPointF c = clampImagePoint(pt);
        minX = std::min(minX, c.x());
        maxX = std::max(maxX, c.x());
        minY = std::min(minY, c.y());
        maxY = std::max(maxY, c.y());
        clamped.push_back(c);
    }
    const int x0 = std::clamp(int(std::floor(minX)), 0, document_->width());
    const int y0 = std::clamp(int(std::floor(minY)), 0, document_->height());
    const int x1 = std::clamp(int(std::ceil(maxX)), 0, document_->width());
    const int y1 = std::clamp(int(std::ceil(maxY)), 0, document_->height());
    if (x1 <= x0 || y1 <= y0) return;

    TrainingRegion region;
    region.classIndex = std::clamp(classIndex, 1, classCount_);
    region.x = x0;
    region.y = y0;
    region.width = x1 - x0;
    region.height = y1 - y0;
    region.vertices = std::move(clamped);
    if (estimateRegionSamples(region, document_->width(), document_->height(), 1) <= 0) return;

    regions_.push_back(std::move(region));
    selected_ = static_cast<int>(regions_.size()) - 1;
    notifyChanged();
    update();
}

bool TrainingCanvas::finishDraftPolygon() {
    if (draftVertices_.size() < 3) return false;
    const auto completed = draftVertices_;
    draftVertices_.clear();
    emit draftChanged();
    addPolygonRegion(currentClass_, completed);
    update();
    return true;
}

void TrainingCanvas::undoDraftVertex() {
    if (draftVertices_.empty()) return;
    draftVertices_.pop_back();
    emit draftChanged();
    update();
}

void TrainingCanvas::cancelDraft() {
    if (draftVertices_.empty()) return;
    draftVertices_.clear();
    emit draftChanged();
    update();
}

void TrainingCanvas::selectRegion(int index) {
    selected_ = (index >= 0 && index < static_cast<int>(regions_.size())) ? index : -1;
    update();
}

void TrainingCanvas::clearRegions() {
    cancelDraft();
    if (regions_.empty()) return;
    regions_.clear();
    selected_ = -1;
    notifyChanged();
    update();
}

void TrainingCanvas::removeSelectedRegion() {
    if (selected_ < 0 || selected_ >= static_cast<int>(regions_.size())) return;
    regions_.erase(regions_.begin() + selected_);
    selected_ = -1;
    notifyChanged();
    update();
}

void TrainingCanvas::notifyChanged() {
    emit regionsChanged();
}

double TrainingCanvas::fitScale() const {
    if (!document_ || document_->width() <= 0 || document_->height() <= 0 || width() <= 0 || height() <= 0) {
        return 1.0;
    }
    return std::min(double(width()) / document_->width(), double(height()) / document_->height());
}

double TrainingCanvas::viewScale() const {
    return fitScale() * zoom_;
}

void TrainingCanvas::clampView() {
    if (!document_ || document_->width() <= 0 || document_->height() <= 0) return;
    const double s = viewScale();
    if (s <= 0.0) return;
    const double docW = double(document_->width());
    const double docH = double(document_->height());
    const double halfViewW = width() * 0.5 / s;
    const double halfViewH = height() * 0.5 / s;
    if (docW <= halfViewW * 2.0) {
        centerImage_.setX(docW * 0.5);
    } else {
        centerImage_.setX(std::clamp(centerImage_.x(), halfViewW, docW - halfViewW));
    }
    if (docH <= halfViewH * 2.0) {
        centerImage_.setY(docH * 0.5);
    } else {
        centerImage_.setY(std::clamp(centerImage_.y(), halfViewH, docH - halfViewH));
    }
}

void TrainingCanvas::zoomAt(double factor, const QPointF& widgetPivot) {
    if (!document_ || image_.isNull() || document_->width() <= 0 || document_->height() <= 0) return;
    const double nextZoom = std::clamp(zoom_ * factor, 1.0, 24.0);
    if (std::abs(nextZoom - zoom_) < 1e-6) return;
    const QPointF beforeImg = widgetToImage(widgetPivot.toPoint());
    zoom_ = nextZoom;
    if (zoom_ <= 1.001) {
        zoom_ = 1.0;
        centerImage_ = QPointF(document_->width() * 0.5, document_->height() * 0.5);
        detailImage_ = QImage();
        detailSrcRect_ = QRect();
        if (detailTimer_) detailTimer_->stop();
    } else {
        const double s = viewScale();
        centerImage_.setX(beforeImg.x() - (widgetPivot.x() - width() * 0.5) / s);
        centerImage_.setY(beforeImg.y() - (widgetPivot.y() - height() * 0.5) / s);
        clampView();
        scheduleDetailRender();
    }
    emit zoomChanged(zoom_);
    update();
}

void TrainingCanvas::scheduleDetailRender() {
    if (!document_ || zoom_ <= 1.05 || !detailTimer_) return;
    detailTimer_->start();
}

void TrainingCanvas::rebuildDetailImage() {
    if (!document_ || image_.isNull() || zoom_ <= 1.05 || width() <= 0 || height() <= 0) {
        detailImage_ = QImage();
        detailSrcRect_ = QRect();
        return;
    }
    const QPointF topLeft = widgetToImage(QPoint(0, 0));
    const QPointF bottomRight = widgetToImage(QPoint(width(), height()));
    const int x0 = std::clamp(int(std::floor(topLeft.x())) - 1, 0, document_->width());
    const int y0 = std::clamp(int(std::floor(topLeft.y())) - 1, 0, document_->height());
    const int x1 = std::clamp(int(std::ceil(bottomRight.x())) + 1, 0, document_->width());
    const int y1 = std::clamp(int(std::ceil(bottomRight.y())) + 1, 0, document_->height());
    if (x1 <= x0 || y1 <= y0) return;

    const QRect srcRect(x0, y0, x1 - x0, y1 - y0);
    const double s = viewScale();
    const int outW = std::clamp(int(std::ceil(srcRect.width() * std::min(s, 1.0))), 1, std::min(srcRect.width(), 1600));
    const int outH = std::clamp(int(std::ceil(srcRect.height() * std::min(s, 1.0))), 1, std::min(srcRect.height(), 1600));
    const DisplayMode mode = (previewMode_ == DisplayMode::Rgb && document_->bandCount() >= 3)
                                 ? DisplayMode::Rgb
                                 : DisplayMode::Gray;
    const std::array<int, 3> bands = (mode == DisplayMode::Rgb)
        ? std::array<int, 3>{std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[1], 1, document_->bandCount()),
                             std::clamp(previewBands_[2], 1, document_->bandCount())}
        : std::array<int, 3>{std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[0], 1, document_->bandCount())};
    QImage rendered;
    QString error;
    if (document_->render(srcRect, QSize(outW, outH), bands, mode, &rendered, &error)) {
        detailImage_ = rendered;
        detailSrcRect_ = srcRect;
        update();
    }
}

void TrainingCanvas::updateCursor() {
    if (panning_) {
        setCursor(Qt::ClosedHandCursor);
    } else if (spaceHeld_) {
        setCursor(Qt::OpenHandCursor);
    } else {
        setCursor(Qt::CrossCursor);
    }
}

QRectF TrainingCanvas::imageRectF() const {
    if (!document_ || image_.isNull() || document_->width() <= 0 || document_->height() <= 0) return QRectF();
    const QPointF tl = imageToWidgetF(QPointF(0.0, 0.0));
    const QPointF br = imageToWidgetF(QPointF(double(document_->width()), double(document_->height())));
    return QRectF(tl, br);
}

QPointF TrainingCanvas::imageToWidgetF(const QPointF& point) const {
    if (!document_ || image_.isNull() || document_->width() <= 0 || document_->height() <= 0) return QPointF();
    const double s = viewScale();
    return QPointF(width() * 0.5 + (point.x() - centerImage_.x()) * s,
                   height() * 0.5 + (point.y() - centerImage_.y()) * s);
}

QPointF TrainingCanvas::widgetToImage(const QPoint& point) const {
    if (!document_ || image_.isNull() || document_->width() <= 0 || document_->height() <= 0) return QPointF();
    const double s = viewScale();
    if (s <= 0.0) return QPointF();
    return QPointF(centerImage_.x() + (point.x() - width() * 0.5) / s,
                   centerImage_.y() + (point.y() - height() * 0.5) / s);
}

QPointF TrainingCanvas::clampImagePoint(const QPointF& point) const {
    if (!document_) return point;
    return QPointF(std::clamp(point.x(), 0.0, double(document_->width())),
                   std::clamp(point.y(), 0.0, double(document_->height())));
}

QRect TrainingCanvas::normalizedDragRect() const {
    if (!document_ || image_.isNull()) return QRect();
    const QPointF first = clampImagePoint(widgetToImage(origin_));
    const QPointF second = clampImagePoint(widgetToImage(current_));
    QRect rect(QPoint(int(std::min(first.x(), second.x())), int(std::min(first.y(), second.y()))),
               QPoint(int(std::max(first.x(), second.x())), int(std::max(first.y(), second.y()))));
    return rect.intersected(QRect(0, 0, document_->width(), document_->height()));
}

bool TrainingCanvas::isNearDraftStart(const QPoint& widgetPoint) const {
    if (draftVertices_.size() < 3) return false;
    const QPointF startWidget = imageToWidgetF(draftVertices_.front());
    const double dx = widgetPoint.x() - startWidget.x();
    const double dy = widgetPoint.y() - startWidget.y();
    return (dx * dx + dy * dy) <= 9.0 * 9.0;
}

int TrainingCanvas::regionAt(const QPointF& imagePoint) const {
    for (int i = static_cast<int>(regions_.size()) - 1; i >= 0; --i) {
        const auto& region = regions_[i];
        if (region.isPolygon()) {
            if (pointInPolygon(region.vertices, imagePoint.x(), imagePoint.y())) return i;
        } else {
            if (QRectF(region.x, region.y, region.width, region.height).contains(imagePoint)) return i;
        }
    }
    return -1;
}

void TrainingCanvas::rebuildImage() {
    image_ = QImage();
    if (!document_ || document_->width() <= 0 || document_->height() <= 0) return;
    constexpr int kMaxPreviewSide = 1024;
    const int docW = document_->width();
    const int docH = document_->height();
    QSize previewSize(docW, docH);
    if (std::max(docW, docH) > kMaxPreviewSide) {
        const double scale = double(kMaxPreviewSide) / std::max(docW, docH);
        previewSize = QSize(std::max(1, int(std::round(docW * scale))),
                            std::max(1, int(std::round(docH * scale))));
    }
    QImage image;
    QString error;
    const DisplayMode mode = (previewMode_ == DisplayMode::Rgb && document_->bandCount() >= 3)
                                 ? DisplayMode::Rgb
                                 : DisplayMode::Gray;
    const std::array<int, 3> bands = (mode == DisplayMode::Rgb)
        ? std::array<int, 3>{std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[1], 1, document_->bandCount()),
                             std::clamp(previewBands_[2], 1, document_->bandCount())}
        : std::array<int, 3>{std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[0], 1, document_->bandCount()),
                             std::clamp(previewBands_[0], 1, document_->bandCount())};
    if (!document_->render(QRect(0, 0, docW, docH), previewSize, bands, mode, &image, &error)) {
        return;
    }
    image_ = image;
    if (selected_ < 0 || selected_ >= static_cast<int>(regions_.size())) selected_ = -1;
}

void TrainingCanvas::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    const ThemeColors tc = ThemeManager::colorsForPalette(palette());
    painter.fillRect(rect(), tc.canvasBackdrop);
    if (!document_ || image_.isNull()) {
        painter.setPen(tc.secondaryText);
        painter.drawText(rect(), Qt::AlignCenter,
                         document_ ? QStringLiteral("无法渲染影像预览") : QStringLiteral("尚未打开影像"));
        return;
    }
    const QRectF target = imageRectF();
    painter.setRenderHint(QPainter::SmoothPixmapTransform, viewScale() < 1.8);
    painter.drawImage(target, image_);
    if (!detailImage_.isNull() && detailSrcRect_.isValid()) {
        const QPointF dtl = imageToWidgetF(QPointF(detailSrcRect_.left(), detailSrcRect_.top()));
        const QPointF dbr = imageToWidgetF(QPointF(detailSrcRect_.right() + 1, detailSrcRect_.bottom() + 1));
        painter.drawImage(QRectF(dtl, dbr), detailImage_);
    }
    painter.setRenderHint(QPainter::Antialiasing, true);

    const double scaleX = viewScale();
    const double scaleY = viewScale();

    auto drawBadge = [&painter](const QPointF& anchor, int classIndex) {
        const QString badgeText = QString::number(classIndex);
        QFont font = painter.font();
        font.setBold(true);
        painter.setFont(font);
        const int bw = std::max(16, painter.fontMetrics().horizontalAdvance(badgeText) + 8);
        const QRectF badgeRect(anchor.x() - bw * 0.5, anchor.y() - 8.0, double(bw), 16.0);
        painter.save();
        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(22, 24, 29, 220));
        painter.drawRoundedRect(badgeRect, 3.0, 3.0);
        painter.setPen(QColor("#FFFFFF"));
        painter.drawText(badgeRect, Qt::AlignCenter, badgeText);
        painter.restore();
    };

    for (int i = 0; i < static_cast<int>(regions_.size()); ++i) {
        const auto& region = regions_[i];
        const QColor color = classColor(region.classIndex);
        QColor fill = color;
        fill.setAlpha(72);
        QPen pen(color, i == selected_ ? 2.4 : 1.6);
        if (i == selected_) pen.setStyle(Qt::DashLine);

        if (region.isPolygon()) {
            QPolygonF poly;
            poly.reserve(static_cast<int>(region.vertices.size()));
            double sumX = 0.0, sumY = 0.0;
            for (const QPointF& pt : region.vertices) {
                const QPointF wp = imageToWidgetF(pt);
                poly << wp;
                sumX += wp.x();
                sumY += wp.y();
            }
            painter.setPen(pen);
            painter.setBrush(fill);
            painter.drawPolygon(poly);
            if (i == selected_) {
                painter.setPen(QPen(Qt::white, 1.2));
                painter.setBrush(color);
                for (const QPointF& wp : poly) {
                    painter.drawEllipse(wp, 3.5, 3.5);
                }
            }
            drawBadge(QPointF(sumX / poly.size(), sumY / poly.size()), region.classIndex);
        } else {
            QRectF widgetRect(target.left() + region.x * scaleX, target.top() + region.y * scaleY,
                              region.width * scaleX, region.height * scaleY);
            painter.fillRect(widgetRect, fill);
            painter.setPen(pen);
            painter.setBrush(Qt::NoBrush);
            painter.drawRect(widgetRect);
            drawBadge(QPointF(widgetRect.left() + 12.0, widgetRect.top() + 10.0), region.classIndex);
        }
    }

    if (drawMode_ == RoiDrawMode::Polygon && !draftVertices_.empty()) {
        const QColor color = classColor(currentClass_);
        QPolygonF previewPoly;
        for (const QPointF& pt : draftVertices_) {
            previewPoly << imageToWidgetF(pt);
        }
        const QPointF hoverWidget = hasHover_ ? imageToWidgetF(hoverImagePos_) : previewPoly.last();
        const bool snapToStart = hasHover_ && draftVertices_.size() >= 3 &&
                                 isNearDraftStart(hoverWidget.toPoint());
        if (hasHover_ && !snapToStart) {
            previewPoly << hoverWidget;
        }
        if (previewPoly.size() >= 3) {
            QColor draftFill = color;
            draftFill.setAlpha(46);
            painter.setPen(Qt::NoPen);
            painter.setBrush(draftFill);
            painter.drawPolygon(previewPoly);
        }
        painter.setPen(QPen(color, 2.0));
        for (std::size_t k = 1; k < draftVertices_.size(); ++k) {
            painter.drawLine(imageToWidgetF(draftVertices_[k - 1]), imageToWidgetF(draftVertices_[k]));
        }
        if (hasHover_) {
            const QPointF lastW = imageToWidgetF(draftVertices_.back());
            const QPointF targetW = snapToStart ? imageToWidgetF(draftVertices_.front()) : hoverWidget;
            painter.setPen(QPen(color, 1.5, Qt::DashLine));
            painter.drawLine(lastW, targetW);
            if (draftVertices_.size() >= 2 && !snapToStart) {
                QColor guideColor = color;
                guideColor.setAlpha(150);
                painter.setPen(QPen(guideColor, 1.2, Qt::DotLine));
                painter.drawLine(hoverWidget, imageToWidgetF(draftVertices_.front()));
            }
        }
        for (std::size_t k = 0; k < draftVertices_.size(); ++k) {
            const QPointF wp = imageToWidgetF(draftVertices_[k]);
            if (k == 0 && snapToStart) {
                painter.setPen(QPen(QColor("#FFFFFF"), 2.0));
                painter.setBrush(QColor(22, 163, 74, 220));
                painter.drawEllipse(wp, 6.5, 6.5);
            } else {
                painter.setPen(QPen(Qt::white, 1.5));
                painter.setBrush(k == 0 ? color.lighter(120) : color);
                painter.drawEllipse(wp, k == 0 ? 4.5 : 3.5, k == 0 ? 4.5 : 3.5);
            }
        }
    }

    if (drawMode_ == RoiDrawMode::Rectangle && dragging_) {
        const QRect rect = normalizedDragRect();
        if (!rect.isEmpty()) {
            QRectF widgetRect(target.left() + rect.x() * scaleX, target.top() + rect.y() * scaleY,
                              rect.width() * scaleX, rect.height() * scaleY);
            QColor color = classColor(currentClass_);
            color.setAlpha(110);
            painter.fillRect(widgetRect, color);
            painter.setPen(QPen(classColor(currentClass_), 1.5, Qt::DashLine));
            painter.setBrush(Qt::NoBrush);
            painter.drawRect(widgetRect);
        }
    }
}

void TrainingCanvas::mousePressEvent(QMouseEvent* event) {
    if (!document_ || image_.isNull()) return;
    setFocus();
    const QPoint widgetPos = event->position().toPoint();
    if (event->button() == Qt::MiddleButton || (event->button() == Qt::LeftButton && spaceHeld_)) {
        panning_ = true;
        panLastPos_ = widgetPos;
        updateCursor();
        event->accept();
        return;
    }

    const QPointF imagePoint = widgetToImage(widgetPos);

    if (drawMode_ == RoiDrawMode::Polygon) {
        if (event->button() == Qt::RightButton) {
            if (!draftVertices_.empty()) {
                if (draftVertices_.size() >= 3) {
                    finishDraftPolygon();
                } else {
                    cancelDraft();
                }
                return;
            }
            const int hit = regionAt(imagePoint);
            if (hit >= 0) {
                regions_.erase(regions_.begin() + hit);
                selected_ = -1;
                notifyChanged();
                update();
            }
            return;
        }
        if (event->button() != Qt::LeftButton) return;
        if (!imageRectF().contains(QPointF(widgetPos))) return;
        if (isNearDraftStart(widgetPos)) {
            finishDraftPolygon();
            return;
        }
        const QPointF clamped = clampImagePoint(imagePoint);
        if (!draftVertices_.empty()) {
            const QPointF prevW = imageToWidgetF(draftVertices_.back());
            const double dx = widgetPos.x() - prevW.x();
            const double dy = widgetPos.y() - prevW.y();
            if (dx * dx + dy * dy < 4.0) return;
        }
        selected_ = -1;
        draftVertices_.push_back(clamped);
        emit draftChanged();
        update();
        return;
    }

    if (event->button() == Qt::RightButton) {
        const int hit = regionAt(imagePoint);
        if (hit >= 0) {
            regions_.erase(regions_.begin() + hit);
            selected_ = -1;
            notifyChanged();
            update();
        }
        return;
    }
    if (event->button() != Qt::LeftButton) return;
    if (!imageRectF().contains(QPointF(widgetPos))) return;
    const int hit = regionAt(imagePoint);
    if (hit >= 0) {
        selected_ = hit;
        update();
        return;
    }
    dragging_ = true;
    selected_ = -1;
    origin_ = widgetPos;
    current_ = origin_;
    update();
}

void TrainingCanvas::mouseDoubleClickEvent(QMouseEvent* event) {
    if (!document_ || image_.isNull()) return;
    if (spaceHeld_ || panning_) return;
    if (drawMode_ == RoiDrawMode::Polygon && event->button() == Qt::LeftButton &&
        draftVertices_.size() >= 3) {
        finishDraftPolygon();
        event->accept();
        return;
    }
    QWidget::mouseDoubleClickEvent(event);
}

void TrainingCanvas::mouseMoveEvent(QMouseEvent* event) {
    if (!document_ || image_.isNull()) return;
    const QPoint widgetPos = event->position().toPoint();
    if (panning_) {
        const QPoint delta = widgetPos - panLastPos_;
        panLastPos_ = widgetPos;
        const double s = viewScale();
        if (s > 0.0) {
            centerImage_.setX(centerImage_.x() - delta.x() / s);
            centerImage_.setY(centerImage_.y() - delta.y() / s);
            clampView();
            if (zoom_ > 1.05) scheduleDetailRender();
            update();
        }
        return;
    }
    const QPointF imagePoint = widgetToImage(widgetPos);
    hasHover_ = imageRectF().contains(QPointF(widgetPos));
    hoverImagePos_ = clampImagePoint(imagePoint);
    emit pixelHovered(int(std::floor(imagePoint.x())), int(std::floor(imagePoint.y())));
    if (dragging_) {
        current_ = widgetPos;
        update();
    } else if (drawMode_ == RoiDrawMode::Polygon && !draftVertices_.empty()) {
        update();
    }
}

void TrainingCanvas::mouseReleaseEvent(QMouseEvent* event) {
    if (panning_ && (event->button() == Qt::MiddleButton || event->button() == Qt::LeftButton)) {
        panning_ = false;
        updateCursor();
        if (zoom_ > 1.05) scheduleDetailRender();
        event->accept();
        return;
    }
    if (drawMode_ != RoiDrawMode::Rectangle || event->button() != Qt::LeftButton || !dragging_) return;
    dragging_ = false;
    const QRect rect = normalizedDragRect();
    if (rect.width() >= 1 && rect.height() >= 1) {
        addRegion(currentClass_, rect.x(), rect.y(), rect.width(), rect.height());
    }
    update();
}

void TrainingCanvas::wheelEvent(QWheelEvent* event) {
    if (!document_ || image_.isNull()) return;
    const int delta = event->angleDelta().y();
    if (delta == 0) return;
    const double steps = double(delta) / 120.0;
    zoomAt(std::pow(1.22, steps), event->position());
    event->accept();
}

void TrainingCanvas::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        spaceHeld_ = true;
        updateCursor();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Plus || event->key() == Qt::Key_Equal) {
        zoomIn();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Minus) {
        zoomOut();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_0) {
        resetView();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Escape && !draftVertices_.empty()) {
        cancelDraft();
        event->accept();
        return;
    }
    if ((event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter) &&
        draftVertices_.size() >= 3) {
        finishDraftPolygon();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Backspace && !draftVertices_.empty()) {
        undoDraftVertex();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Delete && draftVertices_.empty() && selected_ >= 0) {
        removeSelectedRegion();
        event->accept();
        return;
    }
    QWidget::keyPressEvent(event);
}

void TrainingCanvas::keyReleaseEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        spaceHeld_ = false;
        updateCursor();
        event->accept();
        return;
    }
    QWidget::keyReleaseEvent(event);
}

void TrainingCanvas::focusOutEvent(QFocusEvent* event) {
    spaceHeld_ = false;
    panning_ = false;
    updateCursor();
    QWidget::focusOutEvent(event);
}

void TrainingCanvas::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    clampView();
    if (zoom_ > 1.05) scheduleDetailRender();
}

TrainingEditor::TrainingEditor(const RasterDocument* document, int bandCount, int initialClassCount,
                               QWidget* parent)
    : QWidget(parent), document_(document), bandCount_(bandCount) {
    setObjectName(QStringLiteral("trainingEditor"));
    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(12);
    auto* controls = new QWidget;
    controls->setMinimumWidth(330);
    auto* form = new QFormLayout(controls);
    form->setContentsMargins(0, 0, 0, 0);
    form->setHorizontalSpacing(12);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    classSpin_ = new QSpinBox;
    classSpin_->setRange(2, 12);
    classSpin_->setValue(std::clamp(initialClassCount, 2, 12));
    classSpin_->setObjectName(QStringLiteral("classificationClasses"));
    form->addRow(QStringLiteral("类别数"), classSpin_);
    classCombo_ = new QComboBox;
    classCombo_->setObjectName(QStringLiteral("classificationCurrentClass"));
    form->addRow(QStringLiteral("当前类别"), classCombo_);
    drawModeCombo_ = new QComboBox;
    drawModeCombo_->setObjectName(QStringLiteral("classificationDrawMode"));
    drawModeCombo_->addItems({QStringLiteral("多边形 ROI（推荐）"), QStringLiteral("矩形 ROI")});
    form->addRow(QStringLiteral("绘制方式"), drawModeCombo_);
    strideSpin_ = new QSpinBox;
    strideSpin_->setRange(1, 8);
    strideSpin_->setValue(1);
    strideSpin_->setObjectName(QStringLiteral("classificationSampleStride"));
    strideSpin_->setToolTip(QStringLiteral("隔几个像元取一个训练样本；区域较小时用 1。"));
    form->addRow(QStringLiteral("采样步长"), strideSpin_);
    bandCombo_ = new QComboBox;
    bandCombo_->setObjectName(QStringLiteral("classificationBand"));
    if (bandCount >= 3) {
        bandCombo_->addItem(QStringLiteral("RGB 彩色（B3 / B2 / B1）"));
        bandCombo_->addItem(QStringLiteral("RGB 彩色（B1 / B2 / B3）"));
    }
    for (int b = 1; b <= std::max(bandCount, 1); ++b) {
        bandCombo_->addItem(QStringLiteral("灰度 · 波段 %1").arg(b));
    }
    form->addRow(QStringLiteral("预览显示"), bandCombo_);
    auto* zoomRow = new QWidget;
    auto* zoomLayout = new QHBoxLayout(zoomRow);
    zoomLayout->setContentsMargins(0, 0, 0, 0);
    zoomLayout->setSpacing(6);
    auto* zoomInBtn = new QPushButton(QStringLiteral("放大 +"));
    auto* zoomOutBtn = new QPushButton(QStringLiteral("缩小 −"));
    auto* zoomFitBtn = new QPushButton(QStringLiteral("适窗"));
    zoomLabel_ = new QLabel(QStringLiteral("100%"));
    zoomLabel_->setProperty("role", QStringLiteral("hint"));
    zoomLabel_->setMinimumWidth(46);
    zoomLabel_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    zoomLayout->addWidget(zoomInBtn);
    zoomLayout->addWidget(zoomOutBtn);
    zoomLayout->addWidget(zoomFitBtn);
    zoomLayout->addStretch(1);
    zoomLayout->addWidget(zoomLabel_);
    form->addRow(QStringLiteral("画布缩放"), zoomRow);
    regionTable_ = new QTableWidget(0, 4);
    regionTable_->setObjectName(QStringLiteral("classificationRegionTable"));
    regionTable_->setHorizontalHeaderLabels({QStringLiteral("类别"), QStringLiteral("形状"),
                                             QStringLiteral("顶点 / 范围"), QStringLiteral("约像元")});
    regionTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    regionTable_->setSelectionBehavior(QAbstractItemView::SelectRows);
    regionTable_->setSelectionMode(QAbstractItemView::SingleSelection);
    regionTable_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    regionTable_->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    regionTable_->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    regionTable_->horizontalHeader()->setSectionResizeMode(3, QHeaderView::ResizeToContents);
    regionTable_->verticalHeader()->setVisible(false);
    regionTable_->setMinimumHeight(145);
    form->addRow(QStringLiteral("样本区域"), regionTable_);
    auto* polyButtons = new QWidget;
    auto* polyLayout = new QHBoxLayout(polyButtons);
    polyLayout->setContentsMargins(0, 0, 0, 0);
    polyLayout->setSpacing(6);
    finishPolyButton_ = new QPushButton(QStringLiteral("闭合多边形"));
    finishPolyButton_->setEnabled(false);
    undoVertexButton_ = new QPushButton(QStringLiteral("退一点"));
    undoVertexButton_->setEnabled(false);
    auto* deleteButton = new QPushButton(QStringLiteral("删除选中"));
    auto* clearButton = new QPushButton(QStringLiteral("清空"));
    polyLayout->addWidget(finishPolyButton_);
    polyLayout->addWidget(undoVertexButton_);
    polyLayout->addWidget(deleteButton);
    polyLayout->addWidget(clearButton);
    form->addRow(polyButtons);
    countLabel_ = new QLabel;
    countLabel_->setWordWrap(true);
    countLabel_->setObjectName(QStringLiteral("classificationSampleCounts"));
    form->addRow(countLabel_);
    form->addRow(hintLabel(
        QStringLiteral("缩放平移：滚轮以光标为中心缩放，按住中键或空格+左键拖拽平移（不打断勾绘）。\n"
                       "多边形：左键逐点勾绘，双击 / 右键 / 点起点闭合，Backspace 退点，Esc 取消；空闲时右键已有区域删除。")));
    layout->addWidget(controls, 0);
    canvas_ = new TrainingCanvas;
    canvas_->setObjectName(QStringLiteral("classificationRoiCanvas"));
    canvas_->setDocument(document_);
    canvas_->setClassCount(classSpin_->value());
    canvas_->setDrawMode(RoiDrawMode::Polygon);
    applyPreviewSelection(bandCombo_->currentIndex());
    layout->addWidget(canvas_, 1);
    refreshClassCombo();
    refreshCounts();
    refreshDraftButtons();
    connect(zoomInBtn, &QPushButton::clicked, canvas_, &TrainingCanvas::zoomIn);
    connect(zoomOutBtn, &QPushButton::clicked, canvas_, &TrainingCanvas::zoomOut);
    connect(zoomFitBtn, &QPushButton::clicked, canvas_, &TrainingCanvas::resetView);
    connect(canvas_, &TrainingCanvas::zoomChanged, this, [this](double zoom) {
        if (zoomLabel_) zoomLabel_->setText(QStringLiteral("%1%").arg(int(std::round(zoom * 100.0))));
    });
    connect(classSpin_, qOverload<int>(&QSpinBox::valueChanged), this, &TrainingEditor::setClassCount);
    connect(classCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int index) { canvas_->setCurrentClass(index + 1); });
    connect(drawModeCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int index) {
                canvas_->setDrawMode(index == 0 ? RoiDrawMode::Polygon : RoiDrawMode::Rectangle);
                refreshDraftButtons();
            });
    connect(strideSpin_, qOverload<int>(&QSpinBox::valueChanged), this, [this] {
        refreshRegionTable();
        refreshCounts();
    });
    connect(bandCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int index) { applyPreviewSelection(index); });
    connect(canvas_, &TrainingCanvas::regionsChanged, this, [this] {
        refreshRegionTable();
        refreshCounts();
        refreshDraftButtons();
        emit regionsChanged();
    });
    connect(canvas_, &TrainingCanvas::draftChanged, this, &TrainingEditor::refreshDraftButtons);
    connect(finishPolyButton_, &QPushButton::clicked, this, [this] { canvas_->finishDraftPolygon(); });
    connect(undoVertexButton_, &QPushButton::clicked, this, [this] { canvas_->undoDraftVertex(); });
    connect(deleteButton, &QPushButton::clicked, this, [this] {
        if (canvas_->selectedRegion() < 0) {
            QMessageBox::information(this, QStringLiteral("未选择区域"),
                                     QStringLiteral("请先在影像或列表中选中一个训练区域。"));
            return;
        }
        canvas_->removeSelectedRegion();
    });
    connect(clearButton, &QPushButton::clicked, this, [this] {
        if (canvas_->regions().empty() && canvas_->draftVertexCount() == 0) return;
        if (QMessageBox::question(this, QStringLiteral("清空训练区域"),
                                  QStringLiteral("确定删除全部训练样本区域吗？")) == QMessageBox::Yes) {
            canvas_->clearRegions();
        }
    });
    connect(regionTable_, &QTableWidget::cellClicked, this, [this](int row) {
        if (row >= 0 && row < static_cast<int>(canvas_->regions().size())) canvas_->selectRegion(row);
    });
}

void TrainingEditor::applyPreviewSelection(int comboIndex) {
    if (!canvas_) return;
    if (bandCount_ >= 3) {
        if (comboIndex == 0) {
            canvas_->setPreviewRgb(3, 2, 1);
            return;
        }
        if (comboIndex == 1) {
            canvas_->setPreviewRgb(1, 2, 3);
            return;
        }
        canvas_->setBand(comboIndex - 1);
    } else {
        canvas_->setBand(comboIndex + 1);
    }
}

void TrainingEditor::refreshDraftButtons() {
    const int n = canvas_ ? canvas_->draftVertexCount() : 0;
    if (finishPolyButton_) finishPolyButton_->setEnabled(n >= 3);
    if (undoVertexButton_) undoVertexButton_->setEnabled(n >= 1);
}

void TrainingEditor::setClassCount(int classCount) {
    classCount = std::clamp(classCount, 2, 12);
    if (refreshing_) return;
    refreshing_ = true;
    if (classSpin_->value() != classCount) {
        QSignalBlocker blocker(classSpin_);
        classSpin_->setValue(classCount);
    }
    canvas_->setClassCount(classCount);
    std::vector<TrainingRegion> kept;
    for (const auto& region : canvas_->regions()) {
        if (region.classIndex <= classCount) kept.push_back(region);
    }
    if (kept.size() != canvas_->regions().size()) {
        canvas_->clearRegions();
        for (const auto& region : kept) {
            canvas_->addRegion(region);
        }
    }
    refreshClassCombo();
    refreshRegionTable();
    refreshCounts();
    refreshDraftButtons();
    refreshing_ = false;
}

void TrainingEditor::refreshClassCombo() {
    const int previous = std::max(classCombo_->currentIndex(), 0);
    QSignalBlocker blocker(classCombo_);
    classCombo_->clear();
    for (int c = 1; c <= classSpin_->value(); ++c) {
        classCombo_->addItem(QStringLiteral("类别 %1").arg(c));
    }
    classCombo_->setCurrentIndex(std::min(previous, classCombo_->count() - 1));
    canvas_->setCurrentClass(classCombo_->currentIndex() + 1);
}

void TrainingEditor::refreshRegionTable() {
    const auto regions = canvas_->regions();
    const int stride = strideSpin_->value();
    const int docW = document_ ? document_->width() : 0;
    const int docH = document_ ? document_->height() : 0;
    regionTable_->setRowCount(static_cast<int>(regions.size()));
    for (int row = 0; row < static_cast<int>(regions.size()); ++row) {
        const auto& region = regions[row];
        const int est = estimateRegionSamples(region, docW, docH, stride);
        const QString shape = region.isPolygon() ? QStringLiteral("多边形") : QStringLiteral("矩形");
        const QString detail = region.isPolygon()
            ? QStringLiteral("%1 顶点").arg(region.vertices.size())
            : QStringLiteral("%1,%2 %3×%4").arg(region.x).arg(region.y).arg(region.width).arg(region.height);
        const QStringList values{QString::number(region.classIndex), shape, detail, QString::number(est)};
        for (int column = 0; column < values.size(); ++column) {
            regionTable_->setItem(row, column, new QTableWidgetItem(values[column]));
        }
    }
}

void TrainingEditor::refreshCounts() {
    const QVector<int> counts = sampleCounts();
    QStringList parts;
    for (int c = 0; c < counts.size(); ++c) {
        parts << QStringLiteral("类别 %1：%2").arg(c + 1).arg(counts[c]);
    }
    countLabel_->setText(QStringLiteral("各类样本（约）：%1\n至少需要 波段数+2 = %2 个有效像元/类。")
                             .arg(parts.join(QStringLiteral("；")))
                             .arg(bandCount_ + 2));
}

std::vector<TrainingRegion> TrainingEditor::regions() const { return canvas_->regions(); }
int TrainingEditor::classCount() const { return classSpin_->value(); }
int TrainingEditor::sampleStride() const { return strideSpin_->value(); }
int TrainingEditor::previewBand() const {
    const int idx = bandCombo_->currentIndex();
    return (bandCount_ >= 3) ? std::max(1, idx - 1) : (idx + 1);
}

QVector<int> TrainingEditor::sampleCounts() const {
    QVector<int> counts(classSpin_->value(), 0);
    const int stride = strideSpin_->value();
    const int docW = document_ ? document_->width() : 0;
    const int docH = document_ ? document_->height() : 0;
    for (const auto& region : canvas_->regions()) {
        if (region.classIndex < 1 || region.classIndex > counts.size()) continue;
        counts[region.classIndex - 1] += estimateRegionSamples(region, docW, docH, stride);
    }
    return counts;
}

QString TrainingEditor::validationError() const {
    if (canvas_->regions().empty()) {
        return QStringLiteral("请先在右侧影像上绘制训练样本区域（多边形请先闭合）。");
    }
    const QVector<int> counts = sampleCounts();
    for (const auto& region : canvas_->regions()) {
        if (region.classIndex < 1 || region.classIndex > counts.size()) {
            return QStringLiteral("存在类别编号超出当前类别数的区域，请删除后重新绘制。");
        }
    }
    for (int c = 0; c < counts.size(); ++c) {
        if (counts[c] == 0) {
            return QStringLiteral("类别 %1 还没有样本区域。").arg(c + 1);
        }
        if (counts[c] < bandCount_ + 2) {
            return QStringLiteral("类别 %1 的样本约 %2 个，少于 %3（波段数+2），请扩大区域或减小采样步长。")
                .arg(c + 1).arg(counts[c]).arg(bandCount_ + 2);
        }
    }
    return {};
}

ClassificationDialog::ClassificationDialog(const QString& input, int bandCount,
                                           ClassificationMethod method, QWidget* parent)
    : QDialog(parent), input_(input), method_(method), bandCount_(bandCount) {
    setObjectName(QStringLiteral("classificationDialog"));
    setWindowTitle(classificationMethodName(method));
    setMinimumWidth(600);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    form->addRow(QStringLiteral("输入影像"), readOnlyLine(input_));
    form->addRow(QStringLiteral("分类方法"), new QLabel(classificationMethodName(method_)));
    form->addRow(QStringLiteral("参与波段"), bandCheckboxes(bandCount_, &bandChecks_));
    clusterSpin_ = new QSpinBox;
    clusterSpin_->setRange(2, 12);
    clusterSpin_->setValue(4);
    clusterSpin_->setObjectName(QStringLiteral("classificationClasses"));
    clusterSpin_->setToolTip(QStringLiteral("聚类数需与地物类别数大致相当；结果按前两波段均值排序编号。"));
    form->addRow(method_ == ClassificationMethod::Isodata ? QStringLiteral("期望聚类数 K")
                                                          : QStringLiteral("聚类数"),
                 clusterSpin_);
    iterationsSpin_ = new QSpinBox;
    iterationsSpin_->setRange(1, 500);
    iterationsSpin_->setValue(50);
    iterationsSpin_->setObjectName(QStringLiteral("classificationIterations"));
    form->addRow(QStringLiteral("最大迭代次数"), iterationsSpin_);
    toleranceSpin_ = number(method_ == ClassificationMethod::Gmm ? 0.001 : 0.01, 1e-6, 1000.0, 6);
    toleranceSpin_->setObjectName(QStringLiteral("classificationTolerance"));
    if (method_ == ClassificationMethod::Gmm) {
        toleranceSpin_->setToolTip(QStringLiteral("每像元平均对数似然相邻迭代的绝对变化阈值。"));
    }
    form->addRow(QStringLiteral("收敛容差"), toleranceSpin_);
    if (method_ == ClassificationMethod::Isodata) {
        auto* minClustersSpin = new QSpinBox;
        minClustersSpin->setRange(2, 12);
        minClustersSpin->setValue(2);
        minClustersSpin->setObjectName(QStringLiteral("classificationMinClusters"));
        minClustersSpin->setToolTip(QStringLiteral("ISODATA 合并与删小类后的最小允许类别数。"));
        form->addRow(QStringLiteral("最小类别数"), minClustersSpin);

        auto* maxClustersSpin = new QSpinBox;
        maxClustersSpin->setRange(2, 16);
        maxClustersSpin->setValue(8);
        maxClustersSpin->setObjectName(QStringLiteral("classificationMaxClusters"));
        maxClustersSpin->setToolTip(QStringLiteral("ISODATA 分裂操作后的最大允许类别数。"));
        form->addRow(QStringLiteral("最大类别数"), maxClustersSpin);

        auto* minSamplesSpin = new QSpinBox;
        minSamplesSpin->setRange(1, 100000);
        minSamplesSpin->setValue(20);
        minSamplesSpin->setObjectName(QStringLiteral("classificationMinSamples"));
        minSamplesSpin->setToolTip(QStringLiteral("类内有效像元数少于 θ_N 时删除该过小类别。"));
        form->addRow(QStringLiteral("最小像元数 θ_N"), minSamplesSpin);

        auto* splitStdSpin = number(120.0, 0.01, 10000.0, 2);
        splitStdSpin->setObjectName(QStringLiteral("classificationSplitStdDev"));
        splitStdSpin->setToolTip(QStringLiteral("某波段类内标准差大于 θ_S 且满足条件时沿该维分裂。"));
        form->addRow(QStringLiteral("分裂标准差 θ_S"), splitStdSpin);

        auto* mergeDistSpin = number(50.0, 0.0, 10000.0, 2);
        mergeDistSpin->setObjectName(QStringLiteral("classificationMergeDistance"));
        mergeDistSpin->setToolTip(QStringLiteral("两类中心欧氏距离小于 θ_C 时执行加权质心合并。"));
        form->addRow(QStringLiteral("合并距离 θ_C"), mergeDistSpin);

        auto* maxMergeSpin = new QSpinBox;
        maxMergeSpin->setRange(1, 16);
        maxMergeSpin->setValue(2);
        maxMergeSpin->setObjectName(QStringLiteral("classificationMaxMergePairs"));
        maxMergeSpin->setToolTip(QStringLiteral("单轮迭代中最多允许合并的类别对数 L。"));
        form->addRow(QStringLiteral("单轮最大合并对 L"), maxMergeSpin);
    } else if (method_ == ClassificationMethod::Gmm) {
        auto* regularizationSpin = number(0.01, 0.0, 10.0, 4);
        regularizationSpin->setObjectName(QStringLiteral("classificationRegularization"));
        regularizationSpin->setToolTip(
            QStringLiteral("Σ' = Σ + λ·平均方差·I；防止 EM 迭代中协方差矩阵奇异。"));
        form->addRow(QStringLiteral("协方差正则化 λ"), regularizationSpin);
    }
    const QString suffix = (method_ == ClassificationMethod::KMeans)
                               ? QStringLiteral("kmeans")
                               : (method_ == ClassificationMethod::Isodata ? QStringLiteral("isodata")
                                                                           : QStringLiteral("gmm"));
    outputEdit_ = new QLineEdit(defaultOutput(input_, suffix));
    outputEdit_->setObjectName(QStringLiteral("processingOutput"));
    form->addRow(QStringLiteral("输出影像"), fileRow(outputEdit_, this, true));
    layout->addLayout(form);
    layout->addWidget(hintLabel(QStringLiteral(
        "非监督分类不使用训练样本，全部有效像元都会分配 1..K 的类别编号；"
        "输出为单波段 Byte GeoTIFF，0 表示无效像元。")));
    addButtons(*this, layout);
}

QStringList ClassificationDialog::selectedBands() const { return checkedBands(bandChecks_); }

ClassificationOptions ClassificationDialog::options() const {
    ClassificationOptions options;
    options.method = method_;
    options.bands.clear();
    for (int i = 0; i < bandChecks_.size(); ++i) {
        if (bandChecks_[i]->isChecked()) options.bands.push_back(i + 1);
    }
    options.clusterCount = clusterSpin_->value();
    options.maxIterations = iterationsSpin_->value();
    options.tolerance = toleranceSpin_->value();
    if (auto* minClustersSpin = findChild<QSpinBox*>(QStringLiteral("classificationMinClusters"))) {
        options.minClusters = minClustersSpin->value();
    }
    if (auto* maxClustersSpin = findChild<QSpinBox*>(QStringLiteral("classificationMaxClusters"))) {
        options.maxClusters = maxClustersSpin->value();
    }
    if (auto* minSamplesSpin = findChild<QSpinBox*>(QStringLiteral("classificationMinSamples"))) {
        options.minSamplesPerClass = minSamplesSpin->value();
    }
    if (auto* splitStdSpin = findChild<QDoubleSpinBox*>(QStringLiteral("classificationSplitStdDev"))) {
        options.splitStdDev = splitStdSpin->value();
    }
    if (auto* mergeDistSpin = findChild<QDoubleSpinBox*>(QStringLiteral("classificationMergeDistance"))) {
        options.mergeDistance = mergeDistSpin->value();
    }
    if (auto* maxMergeSpin = findChild<QSpinBox*>(QStringLiteral("classificationMaxMergePairs"))) {
        options.maxMergePairs = maxMergeSpin->value();
    }
    if (auto* regularizationSpin =
            findChild<QDoubleSpinBox*>(QStringLiteral("classificationRegularization"))) {
        options.covarianceRegularization = regularizationSpin->value();
    }
    return options;
}

QString ClassificationDialog::parameters() const {
    QStringList lines;
    lines << QStringLiteral("输入影像：") + input_;
    lines << QStringLiteral("方法：") + classificationMethodName(method_);
    lines << QStringLiteral("参与波段：") + selectedBands().join(QStringLiteral(", "));
    lines << QStringLiteral("期望聚类数：") + QString::number(clusterSpin_->value());
    lines << QStringLiteral("最大迭代：") + QString::number(iterationsSpin_->value());
    lines << QStringLiteral("收敛容差：") + QString::number(toleranceSpin_->value());
    if (method_ == ClassificationMethod::Isodata) {
        const ClassificationOptions opt = options();
        lines << QStringLiteral("类别数范围：[%1, %2]").arg(opt.minClusters).arg(opt.maxClusters);
        lines << QStringLiteral("最小像元数 θ_N：") + QString::number(opt.minSamplesPerClass);
        lines << QStringLiteral("分裂标准差 θ_S：") + QString::number(opt.splitStdDev, 'f', 2);
        lines << QStringLiteral("合并距离 θ_C：") + QString::number(opt.mergeDistance, 'f', 2);
        lines << QStringLiteral("单轮最大合并对 L：") + QString::number(opt.maxMergePairs);
    }
    if (auto* regularizationSpin =
            findChild<QDoubleSpinBox*>(QStringLiteral("classificationRegularization"))) {
        lines << QStringLiteral("协方差正则化 λ：") +
                     QString::number(regularizationSpin->value(), 'f', 4);
    }
    return lines.join(QLatin1Char('\n'));
}

void ClassificationDialog::accept() {
    const QStringList bands = selectedBands();
    if (bands.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("参数不完整"),
                                 QStringLiteral("至少选择一个参与计算的波段。"));
        return;
    }
    const ClassificationOptions options = this->options();
    if (method_ == ClassificationMethod::Isodata &&
        (options.minClusters > options.clusterCount || options.clusterCount > options.maxClusters)) {
        QMessageBox::information(this, QStringLiteral("参数不合理"),
                                 QStringLiteral("ISODATA 需满足：最小类别数 ≤ 期望聚类数 ≤ 最大类别数。"));
        return;
    }
    const QString output = outputEdit_->text();
    const QString input = input_;
    auto report = std::make_shared<ClassificationReport>();
    QString summary;
    const QString result = process(this, output, parameters(),
        [input, output, options, report](QString*, QString* error,
                                         std::function<bool(double)> progress) {
            return classifyRaster(input, output, options, report.get(), error, progress);
        }, &summary);
    if (result.isEmpty()) return;
    outputPath_ = result;
    summary_ = summary;
    report_ = *report;
    QDialog::accept();
}

MaximumLikelihoodDialog::MaximumLikelihoodDialog(const QString& input, int bandCount, QWidget* parent)
    : QDialog(parent), input_(input), bandCount_(bandCount) {
    setObjectName(QStringLiteral("likelihoodDialog"));
    setWindowTitle(QStringLiteral("最大似然监督分类"));
    setMinimumWidth(880);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    form->addRow(QStringLiteral("输入影像"), readOnlyLine(input_));
    form->addRow(QStringLiteral("参与波段"), bandCheckboxes(bandCount_, &bandChecks_));
    regularizationSpin_ = number(0.01, 0.0, 10.0, 4);
    regularizationSpin_->setObjectName(QStringLiteral("classificationRegularization"));
    regularizationSpin_->setToolTip(QStringLiteral("Σ' = Σ + λ·平均方差·I；样本少或波段高度相关时适当增大。"));
    form->addRow(QStringLiteral("协方差正则化 λ"), regularizationSpin_);
    outputEdit_ = new QLineEdit(defaultOutput(input_, QStringLiteral("ml")));
    outputEdit_->setObjectName(QStringLiteral("processingOutput"));
    form->addRow(QStringLiteral("输出影像"), fileRow(outputEdit_, this, true));
    layout->addLayout(form);
    QString openError;
    if (!document_.open(input_, &openError)) {
        layout->addWidget(hintLabel(QStringLiteral("无法打开影像：%1").arg(openError)));
        addButtons(*this, layout);
        QTimer::singleShot(0, this, &QDialog::reject);
        return;
    }
    editor_ = new TrainingEditor(&document_, bandCount_, 4);
    layout->addWidget(editor_, 1);
    layout->addWidget(hintLabel(QStringLiteral(
        "每一类均需绘制训练区域。最大似然判别函数 g_i=ln p(ω_i)−0.5 ln|Σ_i|−0.5(x−μ_i)^T Σ_i^-1 (x−μ_i)，"
        "先验概率由各类样本数估计；协方差矩阵按 λ 正则化以保证正定可逆。")));
    addButtons(*this, layout);
}

QStringList MaximumLikelihoodDialog::selectedBands() const { return checkedBands(bandChecks_); }

ClassificationOptions MaximumLikelihoodDialog::options() const {
    ClassificationOptions options;
    options.method = ClassificationMethod::MaximumLikelihood;
    options.bands.clear();
    for (int i = 0; i < bandChecks_.size(); ++i) {
        if (bandChecks_[i]->isChecked()) options.bands.push_back(i + 1);
    }
    options.clusterCount = editor_ ? editor_->classCount() : 2;
    options.covarianceRegularization = regularizationSpin_->value();
    options.sampleStride = editor_ ? editor_->sampleStride() : 1;
    if (editor_) options.trainingRegions = editor_->regions();
    return options;
}

QString MaximumLikelihoodDialog::parameters() const {
    QStringList lines;
    lines << QStringLiteral("输入影像：") + input_;
    lines << QStringLiteral("方法：最大似然监督分类");
    lines << QStringLiteral("参与波段：") + selectedBands().join(QStringLiteral(", "));
    lines << QStringLiteral("类别数：") + QString::number(editor_ ? editor_->classCount() : 0);
    lines << QStringLiteral("协方差正则化 λ：") + QString::number(regularizationSpin_->value());
    lines << QStringLiteral("采样步长：") + QString::number(editor_ ? editor_->sampleStride() : 1);
    if (editor_) {
        const auto counts = editor_->sampleCounts();
        QStringList parts;
        for (int c = 0; c < counts.size(); ++c) parts << QString::number(counts[c]);
        lines << QStringLiteral("各类样本（约）：") + parts.join(QStringLiteral(" / "));
        const auto regions = editor_->regions();
        QStringList items;
        for (const auto& region : regions) {
            if (region.isPolygon()) {
                items << QStringLiteral("类%1(多边形,%2顶点,框%3,%4,%5×%6)")
                             .arg(region.classIndex).arg(region.vertices.size())
                             .arg(region.x).arg(region.y).arg(region.width).arg(region.height);
            } else {
                items << QStringLiteral("类%1(矩形,%2,%3,%4×%5)")
                             .arg(region.classIndex).arg(region.x).arg(region.y)
                             .arg(region.width).arg(region.height);
            }
        }
        lines << QStringLiteral("训练区域：") + items.join(QStringLiteral("；"));
    }
    return lines.join(QLatin1Char('\n'));
}

void MaximumLikelihoodDialog::accept() {
    if (selectedBands().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("参数不完整"),
                                 QStringLiteral("至少选择一个参与计算的波段。"));
        return;
    }
    if (!editor_) return;
    if (editor_->canvas()->draftVertexCount() >= 3) {
        editor_->canvas()->finishDraftPolygon();
    }
    const QString validation = editor_->validationError();
    if (!validation.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("训练样本不足"), validation);
        return;
    }
    const QString output = outputEdit_->text();
    const QString input = input_;
    const ClassificationOptions options = this->options();
    auto report = std::make_shared<ClassificationReport>();
    QString summary;
    const QString result = process(this, output, parameters(),
        [input, output, options, report](QString*, QString* error,
                                         std::function<bool(double)> progress) {
            return classifyRaster(input, output, options, report.get(), error, progress);
        }, &summary);
    if (result.isEmpty()) return;
    outputPath_ = result;
    summary_ = summary;
    report_ = *report;
    QDialog::accept();
}

SampleEvaluationDialog::SampleEvaluationDialog(const QString& input, int bandCount, QWidget* parent)
    : QDialog(parent), input_(input), bandCount_(bandCount) {
    setObjectName(QStringLiteral("evaluationDialog"));
    setWindowTitle(QStringLiteral("训练样本可分离度与混淆矩阵评价"));
    setMinimumWidth(900);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 16, 18, 16);
    layout->setSpacing(12);
    auto* form = new QFormLayout;
    form->setHorizontalSpacing(14);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    form->addRow(QStringLiteral("输入影像"), readOnlyLine(input_));
    form->addRow(QStringLiteral("参与波段"), bandCheckboxes(bandCount_, &bandChecks_));
    regularizationSpin_ = number(0.01, 0.0, 10.0, 4);
    regularizationSpin_->setObjectName(QStringLiteral("classificationRegularization"));
    form->addRow(QStringLiteral("协方差正则化 λ"), regularizationSpin_);
    reportEdit_ = new QLineEdit(defaultEvaluationOutput(input_));
    reportEdit_->setObjectName(QStringLiteral("evaluationOutput"));
    form->addRow(QStringLiteral("评价报告"), fileRow(reportEdit_, this, true,
                                                      QStringLiteral("Markdown (*.md);;所有文件 (*)")));
    layout->addLayout(form);
    QString openError;
    if (!document_.open(input_, &openError)) {
        layout->addWidget(hintLabel(QStringLiteral("无法打开影像：%1").arg(openError)));
        addButtons(*this, layout, QStringLiteral("开始评价"));
        QTimer::singleShot(0, this, &QDialog::reject);
        return;
    }
    editor_ = new TrainingEditor(&document_, bandCount_, 4);
    layout->addWidget(editor_, 1);
    layout->addWidget(hintLabel(QStringLiteral(
        "评价基于训练样本集：两两计算 Bhattacharyya / Jeffries-Matusita (JM) 光谱可分离度，并采用留一交叉验证生成混淆矩阵、"
        "总体精度 OA、Kappa 系数与逐类制图精度 PA / 用户精度 UA。")));
    addButtons(*this, layout, QStringLiteral("开始评价"));
}

QStringList SampleEvaluationDialog::selectedBands() const { return checkedBands(bandChecks_); }

ClassificationOptions SampleEvaluationDialog::options() const {
    ClassificationOptions options;
    options.method = ClassificationMethod::MaximumLikelihood;
    options.bands.clear();
    for (int i = 0; i < bandChecks_.size(); ++i) {
        if (bandChecks_[i]->isChecked()) options.bands.push_back(i + 1);
    }
    options.clusterCount = editor_ ? editor_->classCount() : 2;
    options.covarianceRegularization = regularizationSpin_->value();
    options.sampleStride = editor_ ? editor_->sampleStride() : 1;
    if (editor_) options.trainingRegions = editor_->regions();
    return options;
}

QString SampleEvaluationDialog::parameters() const {
    QStringList lines;
    lines << QStringLiteral("输入影像：") + input_;
    lines << QStringLiteral("方法：训练样本可分离度与混淆矩阵评价");
    lines << QStringLiteral("参与波段：") + selectedBands().join(QStringLiteral(", "));
    lines << QStringLiteral("类别数：") + QString::number(editor_ ? editor_->classCount() : 0);
    lines << QStringLiteral("协方差正则化 λ：") + QString::number(regularizationSpin_->value());
    lines << QStringLiteral("采样步长：") + QString::number(editor_ ? editor_->sampleStride() : 1);
    if (editor_) {
        const auto counts = editor_->sampleCounts();
        QStringList parts;
        for (int c = 0; c < counts.size(); ++c) parts << QString::number(counts[c]);
        lines << QStringLiteral("各类样本（约）：") + parts.join(QStringLiteral(" / "));
    }
    return lines.join(QLatin1Char('\n'));
}

void SampleEvaluationDialog::accept() {
    if (selectedBands().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("参数不完整"),
                                 QStringLiteral("至少选择一个参与计算的波段。"));
        return;
    }
    if (!editor_) return;
    if (editor_->canvas()->draftVertexCount() >= 3) {
        editor_->canvas()->finishDraftPolygon();
    }
    const QString validation = editor_->validationError();
    if (!validation.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("训练样本不足"), validation);
        return;
    }
    const QString path = reportEdit_->text().trimmed();
    if (path.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("报告路径无效"),
                             QStringLiteral("请指定评价报告的保存路径。"));
        return;
    }
    if (QFileInfo::exists(path) &&
        QMessageBox::question(this, QStringLiteral("覆盖报告"),
                              QStringLiteral("报告文件已存在，是否覆盖？\n%1").arg(path)) != QMessageBox::Yes) {
        return;
    }
    if (!QFileInfo(path).dir().exists()) {
        QMessageBox::warning(this, QStringLiteral("报告路径无效"), QStringLiteral("报告目录不存在。"));
        return;
    }
    const ClassificationOptions options = this->options();
    QApplication::setOverrideCursor(Qt::WaitCursor);
    ClassificationReport report;
    QString error;
    const bool ok = evaluateTrainingSamples(input_, options, &report, &error, nullptr);
    QApplication::restoreOverrideCursor();
    if (!ok) {
        QMessageBox::warning(this, QStringLiteral("评价未完成"),
                             error.isEmpty() ? QStringLiteral("评价失败。") : error);
        return;
    }
    const QString markdown = QStringLiteral(
        "# 训练样本可分离度与混淆矩阵评价报告\n\n"
        "- 输入影像：`%1`\n"
        "- 生成时间：%2\n\n---\n\n%3\n")
        .arg(input_, QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm:ss")),
             report.details);
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        QMessageBox::warning(this, QStringLiteral("无法写入报告"), file.errorString());
        return;
    }
    file.write(markdown.toUtf8());
    if (!file.commit()) {
        QMessageBox::warning(this, QStringLiteral("无法写入报告"), file.errorString());
        return;
    }
    report_ = report;
    reportPath_ = path;
    summary_ = report.summaryText + QStringLiteral("\n报告：") + path;
    QDialog::accept();
}

QString showUnsupervisedClassificationDialog(const QString& input, int bandCount,
                                             ClassificationMethod method, QWidget* parent,
                                             QString* summary, ClassificationReport* report) {
    ClassificationDialog dialog(input, bandCount, method, parent);
    if (dialog.exec() != QDialog::Accepted) return {};
    if (summary) *summary = dialog.summary();
    if (report) *report = dialog.report();
    return dialog.outputPath();
}

QString showMaximumLikelihoodDialog(const QString& input, int bandCount, QWidget* parent,
                                    QString* summary, ClassificationReport* report) {
    MaximumLikelihoodDialog dialog(input, bandCount, parent);
    if (dialog.exec() != QDialog::Accepted) return {};
    if (summary) *summary = dialog.summary();
    if (report) *report = dialog.report();
    return dialog.outputPath();
}

QString showSampleEvaluationDialog(const QString& input, int bandCount, QWidget* parent,
                                   ClassificationReport* report, QString* summary) {
    SampleEvaluationDialog dialog(input, bandCount, parent);
    if (dialog.exec() != QDialog::Accepted) return {};
    if (report) *report = dialog.report();
    if (summary) *summary = dialog.summary();
    return dialog.reportPath();
}
