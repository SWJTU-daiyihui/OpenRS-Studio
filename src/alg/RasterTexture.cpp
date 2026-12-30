// =========================================================================
// RasterTexture.cpp — 灰度共生矩阵（GLCM）局部纹理特征提取实现
// -------------------------------------------------------------------------
// 模块职责：
//   在奇数滑动窗口内统计四方向（0°/45°/90°/135°）对称化灰度共生矩阵联合概率，
//   逐像元计算角二阶矩（ASM）、对比度（CON）、逆差矩（IDM）与信息熵（ENT），
//   输出四波段 Float32 GeoTIFF，并通过线程私有共生矩阵缓冲实现 OpenMP 多核并行。
//
// 执行流程：
//   1. 校验参数与路径安全（窗口奇数、级数与距离范围、防覆盖已有文件）；
//   2. 以只读方式打开源影像，分块读取目标波段并分离有效掩膜（GDAL I/O 串行）；
//   3. 统计全图有效像元最值，将连续灰度用 floor 线性量化到 0..levels-1；
//   4. 使用 OpenMP 并行遍历内部完整窗口，跳过含缺测窗口，在四个偏移方向上
//      对称累加共生计数并按总像元对数归一化，计算 ASM、CON、IDM、ENT；
//   5. 通过临时文件 + OutputGuard 写出四波段 Float32 GeoTIFF（LZW 压缩），
//      刷盘后原子重命名提交，并汇总全图均值报告。
// =========================================================================

#include "RasterTexture.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// =========================================================================
// 一、内部数据结构
// =========================================================================

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct Failure : std::runtime_error {
    explicit Failure(const QString& message)
        : std::runtime_error(message.toUtf8().constData()) {}
};

// 临时输出文件 RAII 守卫：若处理中途报错或用户取消，析构时自动删除半成品及其旁车文件。
struct OutputGuard {
    QString path;

    ~OutputGuard() {
        if (!path.isEmpty()) {
            QFile::remove(path);
            QFile::remove(path + ".aux.xml");
            QFile::remove(path + ".msk");
        }
    }
};

// 单波段浮点缓存：value 保存原始像元值，valid（1=有效，0=缺测）标记是否参与统计。
struct Band {
    int width = 0;
    int height = 0;
    std::vector<double> value;
    std::vector<GByte> valid;
};

// 单个滑动窗口计算得到的 4 个 GLCM 二阶统计量。
struct GlcmMetrics {
    double asmValue = 0.0; // 角二阶矩（能量）
    double contrast = 0.0; // 对比度
    double idm = 0.0;      // 逆差矩
    double entropy = 0.0;  // 信息熵（以 2 为底）
};

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护）
// =========================================================================

void ensureGdalRegistered() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        GDALAllRegister();
    });
}

void require(bool condition, const QString& message) {
    if (!condition) {
        throw Failure(message);
    }
}

QString lastError(const QString& context) {
    const QString detail = QString::fromUtf8(CPLGetLastErrorMsg());
    return detail.isEmpty() ? context : context + QStringLiteral(": ") + detail;
}

// 始终以只读模式打开源遥感影像，保证原始输入数据不被误改。
Dataset openRaster(const QString& path) {
    auto* rawDataset = static_cast<GDALDataset*>(GDALOpenEx(
        path.toUtf8().constData(),
        GDAL_OF_RASTER | GDAL_OF_READONLY,
        nullptr,
        nullptr,
        nullptr));
    return Dataset(rawDataset, GDALClose);
}

void checkProgress(const std::function<bool(double)>& callback, double fraction) {
    require(!callback || callback(std::clamp(fraction, 0.0, 1.0)),
            QStringLiteral("处理已取消，未保留半成品。"));
}

// 复制源影像的地理参考信息（仿射变换或 GCP）、投影、像元语义及处理溯源元数据。
void writeHeaderDataset(GDALDataset* target,
                        GDALDataset* source,
                        const QFileInfo& sourceInfo,
                        const char* processing) {
    double geoTransform[6]{};
    const bool hasAffine = source->GetGeoTransform(geoTransform) == CE_None;
    if (hasAffine) {
        require(target->SetGeoTransform(geoTransform) == CE_None,
                QStringLiteral("写入仿射参数失败。"));
    }
    if (source->GetSpatialRef()) {
        require(target->SetSpatialRef(source->GetSpatialRef()) == CE_None,
                QStringLiteral("写入投影失败。"));
    }
    if (!hasAffine && source->GetGCPCount() > 0) {
        require(target->SetGCPs(source->GetGCPCount(),
                                source->GetGCPs(),
                                source->GetGCPSpatialRef()) == CE_None,
                QStringLiteral("写入地面控制点地理参考失败。"));
    }
    if (const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT")) {
        target->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }
    target->SetMetadataItem("SOURCE_DATASET", sourceInfo.absoluteFilePath().toUtf8().constData());
    target->SetMetadataItem("PROCESSING_METHOD", processing);
}

// 分块串行读取单个 GDAL 波段为双精度浮点缓存，并并行生成有效像元掩膜。
Band readBand(GDALRasterBand* band,
              const std::function<bool(double)>& progress,
              double from,
              double to) {
    Band data;
    data.width = band->GetXSize();
    data.height = band->GetYSize();
    require(data.width > 0 && data.height > 0, QStringLiteral("波段没有有效尺寸。"));
    require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
            QStringLiteral("暂不支持复数波段。"));

    const std::size_t total = static_cast<std::size_t>(data.width) * data.height;
    data.value.assign(total, 0.0);
    data.valid.assign(total, 0);

    int found = FALSE;
    const double noData = band->GetNoDataValue(&found);
    const bool hasNoData = found != FALSE;
    GDALRasterBand* maskBand =
        (band->GetMaskFlags() & GMF_ALL_VALID) ? nullptr : band->GetMaskBand();

    const int chunkRows = progress ? 64 : std::min(data.height, 256);
    std::vector<double> chunkValues(static_cast<std::size_t>(data.width) * chunkRows);
    std::vector<GByte> chunkMask(static_cast<std::size_t>(data.width) * chunkRows, 255);

    for (int y0 = 0; y0 < data.height; y0 += chunkRows) {
        const int rows = std::min(chunkRows, data.height - y0);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(rows) * data.width;
        require(band->RasterIO(GF_Read, 0, y0, data.width, rows, chunkValues.data(),
                               data.width, rows, GDT_Float64, 0, 0) == CE_None,
                lastError(QStringLiteral("读取像元失败")));
        if (maskBand) {
            std::fill_n(chunkMask.data(), static_cast<std::size_t>(count), GByte{255});
            require(maskBand->RasterIO(GF_Read, 0, y0, data.width, rows, chunkMask.data(),
                                       data.width, rows, GDT_Byte, 0, 0) == CE_None,
                    lastError(QStringLiteral("读取有效掩膜失败")));
        }

        const std::size_t baseOffset = static_cast<std::size_t>(y0) * data.width;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= 16384)
#endif
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double pixelValue = chunkValues[idx];
            const bool isValid = std::isfinite(pixelValue) &&
                                 (!hasNoData || pixelValue != noData) &&
                                 (!maskBand || chunkMask[idx] != 0);
            if (isValid) {
                data.value[baseOffset + idx] = pixelValue;
                data.valid[baseOffset + idx] = 1;
            }
        }
        checkProgress(progress, from + (to - from) * double(y0 + rows) / data.height);
    }
    return data;
}

// =========================================================================
// 三、核心算法实现
// =========================================================================

// 统计全图有效像元范围，并将灰度线性量化为离散等级 [0, levels - 1]。
std::vector<int> quantizeBand(const Band& band,
                              int levels,
                              double* outMinimum,
                              double* outMaximum) {
    const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(band.value.size());
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    qint64 validCount = 0;

#ifdef _OPENMP
#pragma omp parallel
    {
        double localMin = std::numeric_limits<double>::infinity();
        double localMax = -std::numeric_limits<double>::infinity();
        qint64 localCount = 0;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < total; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!band.valid[idx]) {
                continue;
            }
            const double v = band.value[idx];
            if (v < localMin) {
                localMin = v;
            }
            if (v > localMax) {
                localMax = v;
            }
            ++localCount;
        }
#pragma omp critical
        {
            if (localCount > 0) {
                minimum = std::min(minimum, localMin);
                maximum = std::max(maximum, localMax);
                validCount += localCount;
            }
        }
    }
#else
    for (std::ptrdiff_t i = 0; i < total; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (!band.valid[idx]) {
            continue;
        }
        minimum = std::min(minimum, band.value[idx]);
        maximum = std::max(maximum, band.value[idx]);
        ++validCount;
    }
#endif

    require(validCount > 0, QStringLiteral("影像没有有效像元。"));
    if (!(maximum > minimum)) {
        maximum = minimum + 1.0;
    }

    const double scale = (levels - 1) / (maximum - minimum);
    std::vector<int> quantized(static_cast<std::size_t>(total), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 16384)
#endif
    for (std::ptrdiff_t i = 0; i < total; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (!band.valid[idx]) {
            continue;
        }
        int level = static_cast<int>(std::floor((band.value[idx] - minimum) * scale));
        level = std::clamp(level, 0, levels - 1);
        quantized[idx] = level;
    }

    *outMinimum = minimum;
    *outMaximum = maximum;
    return quantized;
}

// 判断以 (centerX, centerY) 为中心、半径为 radius 的方形窗口内是否全部为有效像元。
bool isWindowAllValid(const Band& band, int centerX, int centerY, int radius) {
    for (int dy = -radius; dy <= radius; ++dy) {
        const GByte* rowValid =
            band.valid.data() + static_cast<std::size_t>(centerY + dy) * band.width;
        for (int dx = -radius; dx <= radius; ++dx) {
            if (!rowValid[centerX + dx]) {
                return false;
            }
        }
    }
    return true;
}

// 在单个完整有效窗口内构造四方向对称化灰度共生矩阵，并计算 4 个 Haralick 二阶纹理统计量。
// matrix 缓冲区由各线程独立持有并复用，杜绝并发数据竞争与伪共享。
bool computeWindowGlcmMetrics(const std::vector<int>& quantized,
                              int width,
                              int centerX,
                              int centerY,
                              int radius,
                              int levels,
                              const int (&offsets)[4][2],
                              const double (&squareDistance)[64][64],
                              std::vector<double>* matrix,
                              GlcmMetrics* metrics) {
    std::fill(matrix->begin(), matrix->end(), 0.0);
    double pairCount = 0.0;
    double* mat = matrix->data();

    for (const auto& offset : offsets) {
        const int dx = offset[0];
        const int dy = offset[1];
        const int wyMin = std::max(-radius, -radius - dy);
        const int wyMax = std::min(radius, radius - dy);
        const int wxMin = std::max(-radius, -radius - dx);
        const int wxMax = std::min(radius, radius - dx);
        for (int wy = wyMin; wy <= wyMax; ++wy) {
            const int wy2 = wy + dy;
            const int* row1 =
                quantized.data() + static_cast<std::size_t>(centerY + wy) * width + centerX;
            const int* row2 =
                quantized.data() + static_cast<std::size_t>(centerY + wy2) * width + centerX;
            for (int wx = wxMin; wx <= wxMax; ++wx) {
                const int i = row1[wx];
                const int j = row2[wx + dx];
                mat[static_cast<std::size_t>(i) * levels + j] += 1.0;
                mat[static_cast<std::size_t>(j) * levels + i] += 1.0;
                pairCount += 2.0;
            }
        }
    }

    if (pairCount <= 0.0) {
        return false;
    }

    const double invPairs = 1.0 / pairCount;
    GlcmMetrics result;
    for (int i = 0; i < levels; ++i) {
        const double* matRow = mat + static_cast<std::size_t>(i) * levels;
        const double* distRow = squareDistance[i];
        for (int j = 0; j < levels; ++j) {
            const double count = matRow[j];
            if (count <= 0.0) {
                continue;
            }
            const double prob = count * invPairs;
            const double sqDist = distRow[j];
            result.asmValue += prob * prob;
            result.contrast += sqDist * prob;
            result.idm += prob / (1.0 + sqDist);
            result.entropy -= prob * std::log2(prob);
        }
    }

    *metrics = result;
    return true;
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

QString glcmMetricName(GlcmMetric metric) {
    switch (metric) {
    case GlcmMetric::Asm:
        return QStringLiteral("角二阶矩 ASM");
    case GlcmMetric::Contrast:
        return QStringLiteral("对比度 CON");
    case GlcmMetric::Idm:
        return QStringLiteral("逆差矩 IDM");
    case GlcmMetric::Entropy:
        return QStringLiteral("熵 ENT");
    }
    return QString();
}

QString GlcmReport::summaryText() const {
    return lines.join(QLatin1Char('\n'));
}

bool computeGlcmTexture(const QString& input,
                        const QString& output,
                        const GlcmOptions& options,
                        GlcmReport* report,
                        QString* error,
                        std::function<bool(double)> progress) {
    if (error) {
        error->clear();
    }
    OutputGuard temporary;
    try {
        // 步骤 1：注册 GDAL 驱动并校验输入参数、路径与防覆盖条件。
        ensureGdalRegistered();
        require(!input.isEmpty() && !output.isEmpty(),
                QStringLiteral("请选择输入影像和输出文件。"));
        require(options.windowSize >= 3 && options.windowSize <= 15 &&
                    options.windowSize % 2 == 1,
                QStringLiteral("窗口边长须为 3～15 之间的奇数。"));
        require(options.levels >= 4 && options.levels <= 64,
                QStringLiteral("量化级数须在 4～64 之间。"));
        require(options.distance >= 1 && options.distance <= 4,
                QStringLiteral("共生距离 d 须在 1～4 之间。"));

        const QFileInfo sourceInfo(input);
        const QFileInfo outputInfo(output);
        require(sourceInfo.absoluteFilePath().compare(
                    outputInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0,
                QStringLiteral("输出不能覆盖输入影像。"));
        require(!outputInfo.exists() &&
                    !QFileInfo::exists(output + ".aux.xml") &&
                    !QFileInfo::exists(output + ".msk"),
                QStringLiteral("输出文件或同名辅助文件已存在，请选择新文件名。"));
        require(outputInfo.dir().exists(), QStringLiteral("输出目录不存在。"));
        checkProgress(progress, 0);

        // 步骤 2：以只读方式打开源影像，校验 1 起始波段号并串行读入像元与有效掩膜。
        CPLErrorReset();
        auto source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int bandCount = source->GetRasterCount();
        require(bandCount > 0, QStringLiteral("影像没有可用波段。"));
        require(options.band >= 1 && options.band <= bandCount,
                QStringLiteral("选择的波段 %1 超出 1～%2 的范围。")
                    .arg(options.band)
                    .arg(bandCount));

        const Band band = readBand(source->GetRasterBand(options.band), progress, 0.0, 0.25);
        const int width = band.width;
        const int height = band.height;
        const std::size_t total = static_cast<std::size_t>(width) * height;
        require(total <= 40ULL * 1000 * 1000,
                QStringLiteral("影像过大，纹理统计最多支持 4000 万像元。"));

        // 步骤 3：线性量化有效像元灰度到离散级 0..levels-1。
        double minimum = 0.0;
        double maximum = 0.0;
        const std::vector<int> quantized =
            quantizeBand(band, options.levels, &minimum, &maximum);
        checkProgress(progress, 0.35);

        // 步骤 4：预计算 (i - j)² 查表与四方向偏移，使用 OpenMP 多核并行滑窗统计。
        const int radius = options.windowSize / 2;
        const int levels = options.levels;
        std::vector<float> asmBuffer(total, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> contrastBuffer(total, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> idmBuffer(total, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> entropyBuffer(total, std::numeric_limits<float>::quiet_NaN());

        double squareDistance[64][64]{};
        for (int i = 0; i < levels; ++i) {
            for (int j = 0; j < levels; ++j) {
                const double delta = static_cast<double>(i - j);
                squareDistance[i][j] = delta * delta;
            }
        }

        const int offsets[4][2] = {
            {options.distance, 0},
            {options.distance, options.distance},
            {0, options.distance},
            {-options.distance, options.distance}
        };

        double asmSum = 0.0;
        double contrastSum = 0.0;
        double idmSum = 0.0;
        double entropySum = 0.0;
        qint64 computed = 0;
        qint64 skipped = 0;

        const int innerRows = std::max(0, height - 2 * radius);
        const int chunkRows = progress ? 32 : std::max(1, innerRows);
        for (int yStart = radius; yStart < height - radius; yStart += chunkRows) {
            const int yEnd = std::min(height - radius, yStart + chunkRows);
#ifdef _OPENMP
#pragma omp parallel if (width >= 16)
            {
                std::vector<double> localMatrix(static_cast<std::size_t>(levels) * levels, 0.0);
                double localAsm = 0.0;
                double localCon = 0.0;
                double localIdm = 0.0;
                double localEnt = 0.0;
                qint64 localComputed = 0;
                qint64 localSkipped = 0;

#pragma omp for schedule(dynamic, 4)
                for (int y = yStart; y < yEnd; ++y) {
                    for (int x = radius; x < width - radius; ++x) {
                        if (!isWindowAllValid(band, x, y, radius)) {
                            ++localSkipped;
                            continue;
                        }
                        GlcmMetrics metrics;
                        if (!computeWindowGlcmMetrics(quantized, width, x, y, radius, levels,
                                                      offsets, squareDistance, &localMatrix,
                                                      &metrics)) {
                            ++localSkipped;
                            continue;
                        }
                        const std::size_t center = static_cast<std::size_t>(y) * width + x;
                        asmBuffer[center] = static_cast<float>(metrics.asmValue);
                        contrastBuffer[center] = static_cast<float>(metrics.contrast);
                        idmBuffer[center] = static_cast<float>(metrics.idm);
                        entropyBuffer[center] = static_cast<float>(metrics.entropy);
                        localAsm += metrics.asmValue;
                        localCon += metrics.contrast;
                        localIdm += metrics.idm;
                        localEnt += metrics.entropy;
                        ++localComputed;
                    }
                }

#pragma omp critical
                {
                    asmSum += localAsm;
                    contrastSum += localCon;
                    idmSum += localIdm;
                    entropySum += localEnt;
                    computed += localComputed;
                    skipped += localSkipped;
                }
            }
#else
            std::vector<double> localMatrix(static_cast<std::size_t>(levels) * levels, 0.0);
            for (int y = yStart; y < yEnd; ++y) {
                for (int x = radius; x < width - radius; ++x) {
                    if (!isWindowAllValid(band, x, y, radius)) {
                        ++skipped;
                        continue;
                    }
                    GlcmMetrics metrics;
                    if (!computeWindowGlcmMetrics(quantized, width, x, y, radius, levels,
                                                  offsets, squareDistance, &localMatrix,
                                                  &metrics)) {
                        ++skipped;
                        continue;
                    }
                    const std::size_t center = static_cast<std::size_t>(y) * width + x;
                    asmBuffer[center] = static_cast<float>(metrics.asmValue);
                    contrastBuffer[center] = static_cast<float>(metrics.contrast);
                    idmBuffer[center] = static_cast<float>(metrics.idm);
                    entropyBuffer[center] = static_cast<float>(metrics.entropy);
                    asmSum += metrics.asmValue;
                    contrastSum += metrics.contrast;
                    idmSum += metrics.idm;
                    entropySum += metrics.entropy;
                    ++computed;
                }
            }
#endif
            checkProgress(progress, 0.35 + 0.45 * double(yEnd) / height);
        }

        require(computed > 0, QStringLiteral("没有可统计的完整窗口，请减小窗口边长。"));
        checkProgress(progress, 0.8);

        // 步骤 5：串行写入同目录 UUID 临时 GeoTIFF（LZW 分块压缩），刷盘关闭后再原子重命名提交。
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        temporary.path = outputInfo.absoluteFilePath() + ".glcm-" +
                         QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif";
        char** creationOptions = nullptr;
        creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
        creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
        creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
#ifdef _OPENMP
        const QByteArray numThreadsStr = QByteArray::number(std::max(1, omp_get_max_threads()));
        creationOptions = CSLSetNameValue(creationOptions, "NUM_THREADS", numThreadsStr.constData());
#endif
        Dataset target(
            driver->Create(temporary.path.toUtf8().constData(),
                           width, height, 4, GDT_Float32, creationOptions),
            GDALClose);
        CSLDestroy(creationOptions);
        require(target != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));

        writeHeaderDataset(target.get(), source.get(), sourceInfo, "GLCM_TEXTURE");
        target->SetMetadataItem("GLCM_WINDOW", QByteArray::number(options.windowSize).constData());
        target->SetMetadataItem("GLCM_LEVELS", QByteArray::number(options.levels).constData());
        target->SetMetadataItem("GLCM_DISTANCE", QByteArray::number(options.distance).constData());

        const std::vector<float>* buffers[4] = {
            &asmBuffer, &contrastBuffer, &idmBuffer, &entropyBuffer
        };
        const char* bandNames[4] = {
            "GLCM_ASM", "GLCM_CONTRAST", "GLCM_IDM", "GLCM_ENTROPY"
        };
        for (int b = 0; b < 4; ++b) {
            auto* outBand = target->GetRasterBand(b + 1);
            require(outBand != nullptr, QStringLiteral("输出波段创建失败。"));
            outBand->SetDescription(bandNames[b]);
            require(outBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) == CE_None,
                    QStringLiteral("设置输出 NoData 失败。"));
            require(outBand->RasterIO(GF_Write, 0, 0, width, height,
                                      const_cast<float*>(buffers[b]->data()),
                                      width, height, GDT_Float32, 0, 0) == CE_None,
                    lastError(QStringLiteral("写入纹理波段失败")));
        }
        require(target->FlushCache() == CE_None, lastError(QStringLiteral("保存输出失败")));
        target.reset();
        require(QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
                QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
        temporary.path.clear();
        checkProgress(progress, 1.0);

        // 步骤 6：整理全图统计均值与中文摘要报告。
        GlcmReport data;
        data.asmMean = asmSum / computed;
        data.contrastMean = contrastSum / computed;
        data.idmMean = idmSum / computed;
        data.entropyMean = entropySum / computed;
        data.computedPixels = computed;
        data.skippedPixels = skipped;
        data.quantizationMinimum = minimum;
        data.quantizationMaximum = maximum;
        data.lines << QStringLiteral("方法：GLCM；输入波段 %1；影像 %2×%3。")
                          .arg(options.band)
                          .arg(width)
                          .arg(height);
        data.lines << QStringLiteral("窗口 %1×%1，量化 %2 级，共生距离 d=%3，方向 0°/45°/90°/135°。")
                          .arg(options.windowSize)
                          .arg(options.levels)
                          .arg(options.distance);
        data.lines << QStringLiteral("量化区间 [%1, %2]；统计像元 %3，跳过 %4。")
                          .arg(minimum, 0, 'g', 8)
                          .arg(maximum, 0, 'g', 8)
                          .arg(computed)
                          .arg(skipped);
        data.lines << QStringLiteral("全图均值：ASM=%1 CON=%2 IDM=%3 ENT=%4。")
                          .arg(data.asmMean, 0, 'g', 6)
                          .arg(data.contrastMean, 0, 'g', 6)
                          .arg(data.idmMean, 0, 'g', 6)
                          .arg(data.entropyMean, 0, 'g', 6);
        if (report) {
            *report = data;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QString::fromUtf8(exception.what());
        }
        return false;
    }
}

// =========================================================================
// 五、内置合成数据自检
// =========================================================================

bool textureSelfTest(QString* report) {
    QStringList results;
    QTemporaryDir temp;
    auto fail = [&](const QString& message) {
        results << QStringLiteral("FAIL: %1").arg(message);
        if (report) {
            *report = results.join(QLatin1Char('\n'));
        }
        return false;
    };
    if (!temp.isValid()) {
        return fail(QStringLiteral("无法创建临时目录。"));
    }

    try {
        ensureGdalRegistered();
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));

        const int size = 96;
        double geoTransform[6]{0.0, 1.0, 0.0, static_cast<double>(size), 0.0, -1.0};
        const QString path = temp.filePath(QStringLiteral("texture.tif"));
        {
            Dataset image(
                driver->Create(path.toUtf8().constData(), size, size, 1, GDT_Byte, nullptr),
                GDALClose);
            require(image != nullptr, QStringLiteral("无法创建自检影像。"));
            require(image->SetGeoTransform(geoTransform) == CE_None,
                    QStringLiteral("自检写入仿射失败。"));
            std::vector<GByte> pixels(static_cast<std::size_t>(size) * size, 0);
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const std::size_t index = static_cast<std::size_t>(y) * size + x;
                    if (x < size / 2) {
                        pixels[index] = 100;
                    } else {
                        pixels[index] = ((x / 2 + y / 2) % 2 == 0) ? 0 : 200;
                    }
                }
            }
            require(image->GetRasterBand(1)->RasterIO(GF_Write, 0, 0, size, size, pixels.data(),
                                                      size, size, GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("自检写入像元失败。"));
        }

        GlcmOptions options;
        options.windowSize = 7;
        options.levels = 16;
        GlcmReport glcmReport;
        QString error;
        const QString outputPath = temp.filePath(QStringLiteral("texture_out.tif"));
        require(computeGlcmTexture(path, outputPath, options, &glcmReport, &error),
                QStringLiteral("GLCM 自检失败：%1").arg(error));

        Dataset outputDataset = openRaster(outputPath);
        require(outputDataset != nullptr, QStringLiteral("无法重开纹理结果。"));
        std::vector<float> asmPixels(static_cast<std::size_t>(size) * size);
        std::vector<float> contrastPixels(static_cast<std::size_t>(size) * size);
        require(outputDataset->GetRasterBand(1)->RasterIO(
                    GF_Read, 0, 0, size, size, asmPixels.data(),
                    size, size, GDT_Float32, 0, 0) == CE_None,
                QStringLiteral("读取 ASM 波段失败。"));
        require(outputDataset->GetRasterBand(2)->RasterIO(
                    GF_Read, 0, 0, size, size, contrastPixels.data(),
                    size, size, GDT_Float32, 0, 0) == CE_None,
                QStringLiteral("读取对比度波段失败。"));

        double smoothContrast = 0.0;
        double roughContrast = 0.0;
        double smoothAsm = 0.0;
        double roughAsm = 0.0;
        qint64 smoothCount = 0;
        qint64 roughCount = 0;
        for (int y = 5; y < size - 5; ++y) {
            for (int x = 5; x < size - 5; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * size + x;
                if (x < size / 2 - 5) {
                    smoothContrast += contrastPixels[index];
                    smoothAsm += asmPixels[index];
                    ++smoothCount;
                } else if (x > size / 2 + 5) {
                    roughContrast += contrastPixels[index];
                    roughAsm += asmPixels[index];
                    ++roughCount;
                }
            }
        }
        require(smoothCount > 0 && roughCount > 0, QStringLiteral("自检统计区域为空。"));

        smoothContrast /= smoothCount;
        roughContrast /= roughCount;
        smoothAsm /= smoothCount;
        roughAsm /= roughCount;
        require(roughContrast > smoothContrast * 3.0,
                QStringLiteral("棋盘区对比度 %1 未显著高于平滑区 %2。")
                    .arg(roughContrast)
                    .arg(smoothContrast));
        require(roughAsm < smoothAsm,
                QStringLiteral("棋盘区角二阶矩 %1 未低于平滑区 %2。")
                    .arg(roughAsm)
                    .arg(smoothAsm));

        results << QStringLiteral("PASS GLCM: contrast smooth=%1 rough=%2; ASM smooth=%3 rough=%4")
                       .arg(smoothContrast, 0, 'f', 4)
                       .arg(roughContrast, 0, 'f', 4)
                       .arg(smoothAsm, 0, 'f', 6)
                       .arg(roughAsm, 0, 'f', 6);
        results << QStringLiteral("PASS GLCM shape: %1 bands, %2x%3, computed=%4")
                       .arg(outputDataset->GetRasterCount())
                       .arg(size)
                       .arg(size)
                       .arg(glcmReport.computedPixels);
        if (report) {
            *report = results.join(QLatin1Char('\n'));
        }
        return true;
    } catch (const std::exception& exception) {
        return fail(QString::fromUtf8(exception.what()));
    }
}
