#include "GeometryDialog.h"
#include "RasterCanvas.h"
#include "RasterDocument.h"
#include "RasterGeometry.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QSplitter>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextStream>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

struct GeometryDialog::Impl {
    GeometryDialog* owner;
    QString sourcePath, resultPath, resultText;
    RasterDocument sourceDocument, referenceDocument;
    RasterCanvas *sourceCanvas = nullptr, *referenceCanvas = nullptr;
    QLineEdit *referenceEdit = nullptr, *outputEdit = nullptr;
    QTableWidget* table = nullptr;
    QPlainTextEdit* log = nullptr;
    QProgressBar* progress = nullptr;
    QPushButton *runButton = nullptr, *cancelButton = nullptr;
    QComboBox* interpolation = nullptr;
    QTabWidget* tabs = nullptr;
    QWidget* controls = nullptr;
    QLabel* hover = nullptr;
    std::array<QDoubleSpinBox*, 11> uav{};
    QSpinBox *autoPoints = nullptr, *autoSearch = nullptr, *autoPatch = nullptr;
    QDoubleSpinBox *autoCorrelation = nullptr, *autoThreshold = nullptr;
    AffineGeometry model;
    bool modelReady = false, busy = false;
    std::atomic_bool cancelled{false}, finished{false};
    std::atomic_int percent{0};
    std::thread worker;
    QTimer* poll = nullptr;

    struct JobResult {
        bool ok = false;
        bool automatic = false;
        QString path;
        QString summary;
        QString error;
        std::vector<GeometryPoint> points;
        AffineGeometry fitted;
    };
    std::mutex resultMutex;
    JobResult jobResult;

    explicit Impl(GeometryDialog* dialog, const QString& source, int initialTab)
        : owner(dialog), sourcePath(source) {
        owner->setWindowTitle(QStringLiteral("几何配准与无人机粗校正"));
        owner->resize(1200, 880);
        auto* outer = new QVBoxLayout(owner);
        outer->setContentsMargins(18, 16, 18, 16);
        outer->setSpacing(10);

        controls = new QWidget(owner);
        auto* content = new QVBoxLayout(controls);
        content->setContentsMargins(0, 0, 0, 0);
        content->setSpacing(10);

        auto* sourceLabel = new QLabel(QStringLiteral("源影像（只读）：%1").arg(sourcePath));
        sourceLabel->setProperty("role", QStringLiteral("hint"));
        sourceLabel->setWordWrap(true);
        content->addWidget(sourceLabel);

        tabs = new QTabWidget;
        content->addWidget(tabs, 1);
        makeRegistrationTab();
        makeUavTab();
        tabs->setCurrentIndex(std::clamp(initialTab, 0, tabs->count() - 1));

        auto* common = new QFormLayout;
        common->setHorizontalSpacing(14);
        common->setVerticalSpacing(8);
        common->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
        interpolation = new QComboBox;
        interpolation->addItems({
            QStringLiteral("最近邻"),
            QStringLiteral("双线性"),
            QStringLiteral("双三次（Catmull-Rom）")
        });
        common->addRow(QStringLiteral("重采样方法"), interpolation);

        outputEdit = new QLineEdit;
        outputEdit->setObjectName("geometryOutput");
        QDir results(QDir::current().filePath("results"));
        results.mkpath(".");
        outputEdit->setText(results.filePath(
            QFileInfo(sourcePath).completeBaseName() + QStringLiteral("_几何配准_") +
            QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".tif"));
        common->addRow(QStringLiteral("输出 GeoTIFF（禁止覆盖）"), pathRow(outputEdit, [this] {
            const QString path = QFileDialog::getSaveFileName(
                owner, QStringLiteral("保存几何配准结果"), outputEdit->text(),
                QStringLiteral("GeoTIFF 影像 (*.tif *.tiff)"));
            if (!path.isEmpty()) outputEdit->setText(path);
        }));
        content->addLayout(common);
        outer->addWidget(controls, 1);

        log = new QPlainTextEdit;
        log->setReadOnly(true);
        log->setMaximumHeight(140);
        outer->addWidget(log);

        progress = new QProgressBar;
        progress->setRange(0, 100);
        progress->setValue(0);
        outer->addWidget(progress);

        auto* actions = new QHBoxLayout;
        actions->addStretch();
        runButton = new QPushButton(QStringLiteral("生成校正结果并载入工作站"));
        cancelButton = new QPushButton(QStringLiteral("关闭"));
        runButton->setObjectName("geometryRun");
        runButton->setProperty("primary", true);
        runButton->setDefault(true);
        actions->addWidget(runButton);
        actions->addWidget(cancelButton);
        outer->addLayout(actions);

        QObject::connect(runButton, &QPushButton::clicked, owner, [this] { run(); });
        QObject::connect(cancelButton, &QPushButton::clicked, owner, [this] {
            if (busy) {
                cancelled = true;
                cancelButton->setEnabled(false);
                log->appendPlainText(QStringLiteral("正在取消，请等待当前数据块释放。"));
            } else {
                owner->reject();
            }
        });

        poll = new QTimer(owner);
        poll->setInterval(100);
        QObject::connect(poll, &QTimer::timeout, owner, [this] { pollJob(); });

        QString error;
        if (sourceDocument.open(sourcePath, &error)) {
            sourceCanvas->setDocument(&sourceDocument);
            if (sourceDocument.bandCount() >= 3) {
                sourceCanvas->setDisplay(DisplayMode::Rgb, {1, 2, 3});
            }
        } else {
            log->setPlainText(error);
        }
        log->appendPlainText(QStringLiteral("同名控制点采用 0 起始像元中心坐标。先选中表格行，再在左右影像 Ctrl+左击采集；检查点仅参与独立精度检核，不参与模型拟合。"));
    }

    ~Impl() {
        cancelled = true;
        if (worker.joinable()) worker.join();
        sourceCanvas->setDocument(nullptr);
        referenceCanvas->setDocument(nullptr);
    }

    QWidget* pathRow(QLineEdit* edit, std::function<void()> browse) {
        auto* row = new QWidget;
        auto* layout = new QHBoxLayout(row);
        layout->setContentsMargins(0, 0, 0, 0);
        auto* btn = new QPushButton(QStringLiteral("浏览…"));
        layout->addWidget(edit, 1);
        layout->addWidget(btn);
        QObject::connect(btn, &QPushButton::clicked, owner, [browse] { browse(); });
        return row;
    }

    QDoubleSpinBox* spin(double value, double minimum, double maximum, int decimals = 5) {
        auto* s = new QDoubleSpinBox;
        s->setRange(minimum, maximum);
        s->setDecimals(decimals);
        s->setValue(value);
        return s;
    }

    QPushButton* button(const QString& text, QHBoxLayout* row, std::function<void()> action) {
        auto* b = new QPushButton(text);
        row->addWidget(b);
        QObject::connect(b, &QPushButton::clicked, owner, [action] { action(); });
        return b;
    }

    void makeRegistrationTab() {
        auto* page = new QWidget;
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(14, 12, 14, 12);
        layout->setSpacing(8);

        auto* refRow = new QHBoxLayout;
        refRow->addWidget(new QLabel(QStringLiteral("参考影像")));
        referenceEdit = new QLineEdit;
        referenceEdit->setObjectName("geometryReference");
        refRow->addWidget(referenceEdit, 1);
        button(QStringLiteral("选择并显示…"), refRow, [this] {
            const QString path = QFileDialog::getOpenFileName(
                owner, QStringLiteral("选择参考影像"), QFileInfo(sourcePath).absolutePath(),
                QStringLiteral("影像文件 (*.tif *.tiff *.img *.dat *.jpg *.png);;所有文件 (*)"));
            if (!path.isEmpty()) {
                referenceEdit->setText(path);
                loadReference();
            }
        });
        QObject::connect(referenceEdit, &QLineEdit::editingFinished, owner, [this] { loadReference(); });
        layout->addLayout(refRow);

        auto* splitter = new QSplitter(Qt::Horizontal);
        auto* left = new QWidget;
        auto* ll = new QVBoxLayout(left);
        ll->setContentsMargins(0, 0, 0, 0);
        ll->addWidget(new QLabel(QStringLiteral("源影像：Ctrl+左击采集源列/行")));
        sourceCanvas = new RasterCanvas;
        ll->addWidget(sourceCanvas, 1);

        auto* right = new QWidget;
        auto* rl = new QVBoxLayout(right);
        rl->setContentsMargins(0, 0, 0, 0);
        rl->addWidget(new QLabel(QStringLiteral("参考影像：Ctrl+左击采集参考列/行")));
        referenceCanvas = new RasterCanvas;
        rl->addWidget(referenceCanvas, 1);

        splitter->addWidget(left);
        splitter->addWidget(right);
        splitter->setMinimumHeight(240);
        layout->addWidget(splitter, 1);

        sourceCanvas->onPixelClicked = [this](double x, double y) { pick(true, x, y); };
        referenceCanvas->onPixelClicked = [this](double x, double y) { pick(false, x, y); };

        hover = new QLabel(QStringLiteral("鼠标滚轮缩放；普通左键拖动平移。"));
        hover->setProperty("role", QStringLiteral("hint"));
        layout->addWidget(hover);
        sourceCanvas->onPixelHovered = [this](int x, int y) {
            if (x >= 0) hover->setText(QStringLiteral("源像元中心：列 %1，行 %2；Ctrl+左击填入当前行。").arg(x).arg(y));
        };
        referenceCanvas->onPixelHovered = [this](int x, int y) {
            if (x >= 0) hover->setText(QStringLiteral("参考像元中心：列 %1，行 %2；Ctrl+左击填入当前行。").arg(x).arg(y));
        };

        table = new QTableWidget(0, 8);
        table->setHorizontalHeaderLabels({
            QStringLiteral("检查点"), QStringLiteral("源列"), QStringLiteral("源行"),
            QStringLiteral("参考列"), QStringLiteral("参考行"),
            QStringLiteral("列残差"), QStringLiteral("行残差"), QStringLiteral("残差长度")
        });
        table->setObjectName("geometryPoints");
        table->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
        table->setMaximumHeight(190);
        table->setAlternatingRowColors(true);
        table->verticalHeader()->setVisible(false);
        table->setSelectionBehavior(QAbstractItemView::SelectRows);
        layout->addWidget(table);
        QObject::connect(table, &QTableWidget::itemChanged, owner, [this](QTableWidgetItem*) { modelReady = false; });

        auto* operations = new QHBoxLayout;
        button(QStringLiteral("添加同名点"), operations, [this] { addRow(); });
        button(QStringLiteral("删除选中点"), operations, [this] {
            if (table->currentRow() >= 0) table->removeRow(table->currentRow());
            modelReady = false;
        });
        button(QStringLiteral("导入 CSV"), operations, [this] { importCsv(); });
        button(QStringLiteral("导出点及残差 CSV"), operations, [this] { exportCsv(); });
        button(QStringLiteral("拟合与精度评价"), operations, [this] { fit(); });
        button(QStringLiteral("自动匹配"), operations, [this] { autoMatch(); });
        button(QStringLiteral("双图适窗"), operations, [this] {
            sourceCanvas->fitToWindow();
            referenceCanvas->fitToWindow();
        });
        layout->addLayout(operations);
        tabs->addTab(page, QStringLiteral("人工/自动同名点配准"));

        auto* automaticOptions = new QHBoxLayout;
        autoPoints = new QSpinBox; autoPoints->setRange(6, 1000); autoPoints->setValue(120);
        autoSearch = new QSpinBox; autoSearch->setRange(1, 128); autoSearch->setValue(24);
        autoPatch = new QSpinBox; autoPatch->setRange(2, 12); autoPatch->setValue(4);
        autoCorrelation = spin(0.75, 0.5, 1.0, 2);
        autoThreshold = spin(1.5, 0.1, 20.0, 2);
        const std::array<std::pair<QString, QWidget*>, 5> fields{{
            {QStringLiteral("候选点数"), autoPoints},
            {QStringLiteral("搜索半径"), autoSearch},
            {QStringLiteral("窗口半径"), autoPatch},
            {QStringLiteral("NCC 阈值"), autoCorrelation},
            {QStringLiteral("RANSAC 阈值"), autoThreshold}
        }};
        for (const auto& field : fields) {
            automaticOptions->addWidget(new QLabel(field.first));
            automaticOptions->addWidget(field.second);
        }
        auto* autoHint = new QLabel(QStringLiteral("自动匹配搜索/窗口/鲁棒阈值单位为缩略图像元（最长边≤1000）；缩略图比例与实际残差见结果摘要。"));
        autoHint->setProperty("role", QStringLiteral("hint"));
        autoHint->setWordWrap(true);
        layout->addLayout(automaticOptions);
        layout->addWidget(autoHint);
    }

    void makeUavTab() {
        auto* page = new QWidget;
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(14, 12, 14, 12);
        layout->setSpacing(10);
        auto* note = new QLabel(QStringLiteral(
            "按中心投影共线方程将单幅航拍影像投影到指定高程基准面。采用 WGS84 经纬度与 UTM 平面坐标；"
            "高程须使用同一基准。姿态旋转顺序为 Rz(κ)Ry(φ)Rx(ω)，相机光轴朝向 -z。"
            "外方位元素 POS 文本最后三列按 ω、φ、κ 读取；此结果为平面粗校正，未补偿起伏地形与镜头畸变。"));
        note->setProperty("role", QStringLiteral("hint"));
        note->setWordWrap(true);
        layout->addWidget(note);

        auto* form = new QFormLayout;
        form->setHorizontalSpacing(14);
        form->setVerticalSpacing(8);
        form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
        const QStringList labels{
            QStringLiteral("相机经度（度）"),
            QStringLiteral("相机纬度（度）"),
            QStringLiteral("相机高程（米）"),
            QStringLiteral("地面平面高程（米，必须核实）"),
            QStringLiteral("ω 角（度）"),
            QStringLiteral("φ 角（度）"),
            QStringLiteral("κ 角（度）"),
            QStringLiteral("传感器宽度（毫米）"),
            QStringLiteral("传感器高度（毫米）"),
            QStringLiteral("焦距（毫米）"),
            QStringLiteral("输出像元（米，0 为自动）")
        };
        const double defaults[]{105.1847654, 30.6137365, 823.136, 500, -2.4, -5, 0.9, 36, 24, 35, 0};
        for (int i = 0; i < 11; ++i) {
            uav[i] = spin(defaults[i], i >= 7 ? 0 : -10000, i < 2 ? 180 : 100000, i < 2 ? 8 : 5);
            form->addRow(labels[i], uav[i]);
        }
        layout->addLayout(form);

        auto* row = new QHBoxLayout;
        button(QStringLiteral("从 POS 文件读取当前影像外方位参数…"), row, [this] {
            const QString path = QFileDialog::getOpenFileName(
                owner, QStringLiteral("选择 POS 外方位元素文件"),
                QFileInfo(sourcePath).dir().filePath(QStringLiteral("pos/pos.txt")),
                QStringLiteral("POS 文本 (*.txt *.csv);;所有文件 (*)"));
            if (path.isEmpty()) return;
            UavPlaneParameters p;
            QString error;
            if (!loadUavPos(path, sourcePath, &p, &error)) {
                showError(error);
                return;
            }
            const double values[]{
                p.longitude, p.latitude, p.cameraHeight, p.groundHeight,
                p.omegaDegrees, p.phiDegrees, p.kappaDegrees,
                p.sensorWidthMm, p.sensorHeightMm, p.focalLengthMm, p.outputResolution
            };
            for (int i = 0; i < 11; ++i) {
                if (i != 3) uav[i]->setValue(values[i]);
            }
            log->appendPlainText(QStringLiteral("已读取当前影像 POS 外方位元素；地面基准高程请按测区资料核实填写。"));
        });
        row->addStretch();
        layout->addLayout(row);
        layout->addStretch();
        tabs->addTab(page, QStringLiteral("无人机平面粗校正"));
    }

    void showError(const QString& error) {
        QMessageBox::warning(owner, QStringLiteral("几何配准"), error);
    }

    bool loadReference() {
        if (referenceEdit->text().trimmed().isEmpty()) return false;
        if (referenceDocument.isOpen() && referenceDocument.path() == referenceEdit->text().trimmed()) {
            return true;
        }
        QString error;
        if (!referenceDocument.open(referenceEdit->text().trimmed(), &error)) {
            showError(error);
            return false;
        }
        referenceCanvas->setDocument(&referenceDocument);
        if (referenceDocument.bandCount() >= 3) {
            referenceCanvas->setDisplay(DisplayMode::Rgb, {1, 2, 3});
        }
        modelReady = false;
        return true;
    }

    int addRow() {
        const int row = table->rowCount();
        table->insertRow(row);
        auto* check = new QTableWidgetItem;
        check->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
        check->setCheckState(Qt::Unchecked);
        table->setItem(row, 0, check);
        for (int col = 1; col < 8; ++col) {
            auto* item = new QTableWidgetItem;
            if (col >= 5) item->setFlags(Qt::ItemIsSelectable | Qt::ItemIsEnabled);
            table->setItem(row, col, item);
        }
        table->setCurrentCell(row, 1);
        modelReady = false;
        return row;
    }

    void pick(bool source, double x, double y) {
        if (busy) return;
        int row = table->currentRow();
        if (row < 0) row = addRow();
        const int column = source ? 1 : 3;
        table->item(row, column)->setText(QString::number(x, 'f', 3));
        table->item(row, column + 1)->setText(QString::number(y, 'f', 3));
    }

    bool readPoints(std::vector<GeometryPoint>* points, QString* error) {
        if (!loadReference()) {
            *error = QStringLiteral("请先选择有效参考影像。");
            return false;
        }
        points->clear();
        for (int row = 0; row < table->rowCount(); ++row) {
            double v[4];
            for (int i = 0; i < 4; ++i) {
                bool ok = false;
                v[i] = table->item(row, i + 1)->text().toDouble(&ok);
                if (!ok || !std::isfinite(v[i])) {
                    *error = QStringLiteral("第 %1 行坐标未填完整或不是有限数值。").arg(row + 1);
                    return false;
                }
            }
            if (v[0] < 0 || v[0] > sourceDocument.width() - 1 ||
                v[1] < 0 || v[1] > sourceDocument.height() - 1 ||
                v[2] < 0 || v[2] > referenceDocument.width() - 1 ||
                v[3] < 0 || v[3] > referenceDocument.height() - 1) {
                *error = QStringLiteral("第 %1 行有坐标超出影像的 0 起始像元中心范围。").arg(row + 1);
                return false;
            }
            points->push_back({v[0], v[1], v[2], v[3], table->item(row, 0)->checkState() == Qt::Checked});
        }
        return true;
    }

    void displayModel() {
        const bool previous = table->blockSignals(true);
        for (int row = 0; row < int(model.residuals.size()) && row < table->rowCount(); ++row) {
            const auto& r = model.residuals[row];
            table->item(row, 5)->setText(QString::number(r.dx, 'g', 8));
            table->item(row, 6)->setText(QString::number(r.dy, 'g', 8));
            table->item(row, 7)->setText(QString::number(r.length, 'g', 8));
        }
        table->blockSignals(previous);
        modelReady = true;
    }

    bool fit() {
        std::vector<GeometryPoint> points;
        QString error;
        if (!readPoints(&points, &error) || !fitAffinePoints(points, &model, &error)) {
            showError(error);
            return false;
        }
        displayModel();
        log->appendPlainText(affineGeometrySummary(model));
        return true;
    }

    void importCsv() {
        const QString path = QFileDialog::getOpenFileName(
            owner, QStringLiteral("导入同名点 CSV"), {}, QStringLiteral("CSV 文件 (*.csv)"));
        if (path.isEmpty()) return;
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            showError(QStringLiteral("无法读取 CSV。"));
            return;
        }
        std::vector<GeometryPoint> points;
        QTextStream stream(&file);
        int line = 0;
        while (!stream.atEnd()) {
            const QString text = stream.readLine().trimmed();
            ++line;
            if (text.isEmpty()) continue;
            const auto fields = text.split(',');
            if (line == 1 && (fields.value(0).contains("role", Qt::CaseInsensitive) ||
                              fields.value(0).contains(QStringLiteral("类型")))) {
                continue;
            }
            if (fields.size() < 5) {
                showError(QStringLiteral("CSV 第 %1 行需要类型、源列、源行、参考列、参考行，共 5 列。").arg(line));
                return;
            }
            double v[4];
            for (int i = 0; i < 4; ++i) {
                bool ok = false;
                v[i] = fields[i + 1].toDouble(&ok);
                if (!ok || !std::isfinite(v[i])) {
                    showError(QStringLiteral("CSV 第 %1 行坐标无效。").arg(line));
                    return;
                }
            }
            const auto role = fields[0].trimmed().toLower();
            const bool check = role == "check" || role == "1" || role == QStringLiteral("检查点");
            if (!check && role != "control" && role != "0" && role != QStringLiteral("控制点")) {
                showError(QStringLiteral("CSV 第 %1 行类型须为 control/check 或 控制点/检查点。").arg(line));
                return;
            }
            points.push_back({v[0], v[1], v[2], v[3], check});
        }
        if (points.empty()) {
            showError(QStringLiteral("CSV 没有同名点。"));
            return;
        }
        fillPoints(points);
        log->appendPlainText(QStringLiteral("已导入 %1 组同名点，点击拟合与精度评价核验。").arg(points.size()));
    }

    void fillPoints(const std::vector<GeometryPoint>& points) {
        table->setRowCount(0);
        for (const auto& p : points) {
            const int row = addRow();
            table->item(row, 0)->setCheckState(p.checkPoint ? Qt::Checked : Qt::Unchecked);
            const double values[]{p.sourceX, p.sourceY, p.referenceX, p.referenceY};
            for (int i = 0; i < 4; ++i) {
                table->item(row, i + 1)->setText(QString::number(values[i], 'g', 15));
            }
        }
        modelReady = false;
    }

    void exportCsv() {
        if (!fit()) return;
        const QString path = QFileDialog::getSaveFileName(
            owner, QStringLiteral("导出同名点与逐点残差"), {}, QStringLiteral("CSV 文件 (*.csv)"));
        if (path.isEmpty()) return;
        QFile file(path);
        if (!file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::NewOnly)) {
            showError(QStringLiteral("CSV 已存在或无法写入；为保护数据，请使用新文件名。"));
            return;
        }
        QTextStream stream(&file);
        stream << "role,source_x,source_y,reference_x,reference_y,dx,dy,residual\n";
        for (int row = 0; row < table->rowCount(); ++row) {
            stream << (table->item(row, 0)->checkState() == Qt::Checked ? "check" : "control");
            for (int column = 1; column < 8; ++column) {
                stream << ',' << table->item(row, column)->text();
            }
            stream << '\n';
        }
        log->appendPlainText(QStringLiteral("同名点及残差已导出：%1").arg(path));
    }

    GeometryResampling method() const {
        return static_cast<GeometryResampling>(interpolation->currentIndex());
    }

    void start(std::function<JobResult(GeometryProgress)> operation) {
        if (busy) return;
        cancelled = false;
        finished = false;
        percent = 0;
        busy = true;
        controls->setEnabled(false);
        runButton->setEnabled(false);
        cancelButton->setText(QStringLiteral("取消处理"));
        cancelButton->setEnabled(true);
        worker = std::thread([this, operation = std::move(operation)] {
            JobResult result;
            try {
                result = operation([this](double p) {
                    percent = int(std::clamp(p, 0.0, 1.0) * 100);
                    return !cancelled.load();
                });
            } catch (const std::exception&) {
                result.error = QStringLiteral("处理异常：内存不足或数据读取失败。请减小输出网格并检查输入。");
            } catch (...) {
                result.error = QStringLiteral("几何处理发生异常，未提交不完整结果。");
            }
            {
                std::lock_guard<std::mutex> lock(resultMutex);
                jobResult = std::move(result);
            }
            finished = true;
        });
        poll->start();
    }

    void pollJob() {
        progress->setValue(percent.load());
        if (!finished) return;
        poll->stop();
        if (worker.joinable()) worker.join();
        JobResult result;
        {
            std::lock_guard<std::mutex> lock(resultMutex);
            result = std::move(jobResult);
        }
        busy = false;
        controls->setEnabled(true);
        runButton->setEnabled(true);
        cancelButton->setText(QStringLiteral("关闭"));
        cancelButton->setEnabled(true);
        if (!result.ok) {
            log->appendPlainText(result.error);
            if (!cancelled) showError(result.error);
            return;
        }
        if (result.automatic) {
            fillPoints(result.points);
            model = result.fitted;
            displayModel();
            log->appendPlainText(result.summary);
            return;
        }
        resultPath = result.path;
        resultText = result.summary;
        owner->accept();
    }

    void autoMatch() {
        if (referenceEdit->text().trimmed().isEmpty()) {
            showError(QStringLiteral("请先选择参考影像，再执行自动匹配。"));
            return;
        }
        if (!loadReference()) return;
        const QString reference = referenceEdit->text().trimmed();
        const QString source = sourcePath;
        GeometryAutoOptions options;
        options.maximumPoints = autoPoints->value();
        options.searchRadius = autoSearch->value();
        options.patchRadius = autoPatch->value();
        options.minimumCorrelation = autoCorrelation->value();
        options.ransacThreshold = autoThreshold->value();
        start([source, reference, options](GeometryProgress progress) {
            JobResult result;
            result.automatic = true;
            result.ok = automaticRegistration(source, reference, &result.points, &result.fitted,
                                              &result.summary, &result.error, progress, options);
            return result;
        });
    }

    void run() {
        const QString output = outputEdit->text().trimmed();
        if (output.isEmpty()) {
            showError(QStringLiteral("请选择输出文件。"));
            return;
        }
        const QString source = sourcePath;
        const auto resampling = method();
        const int tab = tabs->currentIndex();
        if (tab == 0) {
            if (!fit()) return;
            const QString reference = referenceEdit->text().trimmed();
            const AffineGeometry fitted = model;
            start([source, reference, output, fitted, resampling](GeometryProgress progress) {
                JobResult result;
                result.path = output;
                result.ok = resampleAffineRaster(source, reference, output, fitted, resampling,
                                                 &result.summary, &result.error, progress);
                return result;
            });
        } else {
            UavPlaneParameters p;
            p.longitude = uav[0]->value();
            p.latitude = uav[1]->value();
            p.cameraHeight = uav[2]->value();
            p.groundHeight = uav[3]->value();
            p.omegaDegrees = uav[4]->value();
            p.phiDegrees = uav[5]->value();
            p.kappaDegrees = uav[6]->value();
            p.sensorWidthMm = uav[7]->value();
            p.sensorHeightMm = uav[8]->value();
            p.focalLengthMm = uav[9]->value();
            p.outputResolution = uav[10]->value();
            start([source, output, p, resampling](GeometryProgress progress) {
                JobResult result;
                result.path = output;
                result.ok = correctUavPlane(source, output, p, resampling,
                                            &result.summary, &result.error, progress);
                return result;
            });
        }
    }
};

GeometryDialog::GeometryDialog(const QString& sourcePath, QWidget* parent, int initialTab)
    : QDialog(parent), impl_(std::make_unique<Impl>(this, sourcePath, initialTab)) {}
GeometryDialog::~GeometryDialog() = default;
QString GeometryDialog::outputPath() const { return impl_->resultPath; }
QString GeometryDialog::resultSummary() const { return impl_->resultText; }
