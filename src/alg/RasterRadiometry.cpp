// =========================================================================
// RasterRadiometry.cpp — 遥感传感器辐射定标与 DEM 地形 C 校正实现
// -------------------------------------------------------------------------
// 模块职责：
//   实现两种遥感辐射预处理算法：传感器线性辐射定标（单遍流式写出）与基于同网格
//   米制 DEM 的经验 C 地形校正（两遍流式处理：先在线回归求经验常数 C，再将坡面
//   辐亮度归一化到水平面受光条件）。
//
// 执行流程：
//   1. 校验路径防覆盖、方法参数范围（增益/偏置有限；太阳角合法）。
//   2. 只读打开源影像与待处理波段列表；若为 C 校正，则只读打开 DEM 并由 Terrain
//      严格核验尺寸、北向无旋转仿射网格、同一投影与米制单位。
//   3. 在输出目录创建唯一临时 Float32 GeoTIFF（由 OutputGuard 托管），复制仿射/
//      投影（或 GCP）、AREA_OR_POINT 与 RPC 元数据。
//   4. 逐波段流式处理——定标直接单遍计算 L = gain × DN + offset；C 校正第一遍用
//      受光像元 (cos(i) > 1e-8) 在线拟合 L = a·cos(i) + b 并求 C = b / a，
//      第二遍按 L_corr = L × (cos(z) + C) / (cos(i) + C) 写盘。
//   5. 写入处理元数据、刷盘关闭句柄，二次确认目标不存在后原子重命名提交。
// =========================================================================

#include "RasterRadiometry.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStringList>
#include <QTemporaryDir>
#include <QUuid>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal_priv.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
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
// 一、常量与内部数据结构
// =========================================================================

constexpr double kPi = 3.14159265358979323846;
constexpr double kIlluminationEpsilon = 1e-8;

using Dataset = std::unique_ptr<GDALDataset, decltype(&GDALClose)>;

struct Failure : std::runtime_error {
    explicit Failure(const QString& message)
        : std::runtime_error(message.toUtf8().constData()) {}
};

// 临时输出文件 RAII 守卫：析构时清理本次生成的唯一临时文件及其 GDAL 辅助文件。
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

// =========================================================================
// 二、通用工具函数（GDAL 读写、错误处理、进度回调、临时文件保护）
// =========================================================================

void require(bool condition, const QString& message) {
    if (!condition) {
        throw Failure(message);
    }
}

QString lastError(const QString& context) {
    const QString detail = QString::fromUtf8(CPLGetLastErrorMsg());
    return detail.isEmpty() ? context : context + QStringLiteral(": ") + detail;
}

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

void copyGeoReference(GDALDataset* source, GDALDataset* destination) {
    double geoTransform[6]{};
    const bool hasAffine = source->GetGeoTransform(geoTransform) == CE_None;
    if (hasAffine) {
        require(destination->SetGeoTransform(geoTransform) == CE_None,
                QStringLiteral("写入仿射参数失败。"));
    }
    if (source->GetSpatialRef()) {
        require(destination->SetSpatialRef(source->GetSpatialRef()) == CE_None,
                QStringLiteral("写入投影失败。"));
    }
    if (!hasAffine && source->GetGCPCount() > 0) {
        require(destination->SetGCPs(source->GetGCPCount(),
                                     source->GetGCPs(),
                                     source->GetGCPSpatialRef()) == CE_None,
                QStringLiteral("写入地面控制点地理参考失败。"));
    }
    if (const char* areaOrPoint = source->GetMetadataItem("AREA_OR_POINT")) {
        destination->SetMetadataItem("AREA_OR_POINT", areaOrPoint);
    }
    if (const auto rpc = source->GetMetadata("RPC")) {
        destination->SetMetadata(rpc, "RPC");
    }
}

// 按行读取单波段实值像元，并合并 GDAL 掩膜、NoData 与有限性检查。
struct BandReader {
    GDALRasterBand* band = nullptr;
    GDALRasterBand* mask = nullptr;
    bool hasNoData = false;
    double noData = 0.0;
    int width = 0;

    explicit BandReader(GDALRasterBand* rasterBand) : band(rasterBand) {
        require(band != nullptr, QStringLiteral("无法读取波段。"));
        require(!GDALDataTypeIsComplex(band->GetRasterDataType()),
                QStringLiteral("暂不支持复数波段。"));
        width = band->GetXSize();
        int found = FALSE;
        noData = band->GetNoDataValue(&found);
        hasNoData = found != FALSE;
        if (!(band->GetMaskFlags() & GMF_ALL_VALID)) {
            mask = band->GetMaskBand();
        }
    }

    void row(int y, std::vector<double>& values, std::vector<GByte>& valid) const {
        values.resize(static_cast<std::size_t>(width));
        valid.assign(static_cast<std::size_t>(width), 255);
        require(band->RasterIO(GF_Read, 0, y, width, 1, values.data(), width, 1,
                               GDT_Float64, 0, 0) == CE_None,
                lastError(QStringLiteral("读取像元失败")));
        if (mask) {
            require(mask->RasterIO(GF_Read, 0, y, width, 1, valid.data(), width, 1,
                                   GDT_Byte, 0, 0) == CE_None,
                    lastError(QStringLiteral("读取有效掩膜失败")));
        }
        for (int x = 0; x < width; ++x) {
            const std::size_t col = static_cast<std::size_t>(x);
            if (!std::isfinite(values[col]) || (hasNoData && values[col] == noData)) {
                valid[col] = 0;
            }
        }
    }
};

// =========================================================================
// 三、核心算法实现
// =========================================================================

// DEM 网格校验与坡面受光余弦计算（Terrain）
class Terrain {
public:
    Terrain(GDALDataset* source, GDALDataset* dem, const RadiometryOptions& options)
        : reader_(dem->GetRasterBand(1)),
          width_(source->GetRasterXSize()),
          height_(source->GetRasterYSize()) {
        require(width_ >= 3 && height_ >= 3, QStringLiteral("C 校正至少需要 3×3 像元。"));
        require(dem->GetRasterXSize() == width_ && dem->GetRasterYSize() == height_,
                QStringLiteral("DEM 必须先匹配源影像的行列数、投影和像元网格。"));

        double demGeoTransform[6]{};
        require(source->GetGeoTransform(geoTransform_) == CE_None &&
                    dem->GetGeoTransform(demGeoTransform) == CE_None,
                QStringLiteral("C 校正要求源影像和 DEM 都有仿射地理参考。"));
        require(geoTransform_[1] > 0 && geoTransform_[5] < 0 &&
                    std::abs(geoTransform_[2]) < 1e-12 &&
                    std::abs(geoTransform_[4]) < 1e-12,
                QStringLiteral("C 校正只接受北向、无旋转的网格；请先重投影并匹配 DEM。"));
        const double tolerance =
            std::max(1e-9, std::min(geoTransform_[1], -geoTransform_[5]) * 1e-7);
        for (int i = 0; i < 6; ++i) {
            require(std::abs(geoTransform_[i] - demGeoTransform[i]) <= tolerance,
                    QStringLiteral("DEM 仿射网格与源影像不同；请先重投影匹配。"));
        }

        const auto* sourceSrs = source->GetSpatialRef();
        const auto* demSrs = dem->GetSpatialRef();
        require(sourceSrs && demSrs && sourceSrs->IsSame(demSrs),
                QStringLiteral("源影像和 DEM 必须使用同一投影坐标系。"));
        require(sourceSrs->IsProjected() &&
                    std::abs(sourceSrs->GetLinearUnits() - 1.0) < 1e-8,
                QStringLiteral("C 校正要求投影坐标单位为米；经纬度或英尺网格须先转换。"));
        const QString unit =
            QString::fromUtf8(reader_.band->GetUnitType()).trimmed().toLower();
        require(unit.isEmpty() || unit == "m" || unit == "metre" || unit == "meter" ||
                    unit == "metres" || unit == "meters",
                QStringLiteral("DEM 高程单位必须为米；当前单位为 %1。").arg(unit));

        const double zenithRad = options.sunZenith * kPi / 180.0;
        const double azimuthRad = options.sunAzimuth * kPi / 180.0;
        cosZenith = std::cos(zenithRad);
        sunEast_ = std::sin(zenithRad) * std::sin(azimuthRad);
        sunNorth_ = std::sin(zenithRad) * std::cos(azimuthRad);
    }

    void illumination(int y, std::vector<double>& cosIncidence) {
        cosIncidence.assign(static_cast<std::size_t>(width_),
                            std::numeric_limits<double>::quiet_NaN());
        if (y <= 0 || y >= height_ - 1) {
            return;
        }
        for (int k = 0; k < 3; ++k) {
            reader_.row(y + k - 1, elevationRows_[k], validRows_[k]);
        }
        const double invDx = 1.0 / (2.0 * geoTransform_[1]);
        const double invDy = 1.0 / (2.0 * geoTransform_[5]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (width_ >= 2048)
#endif
        for (int x = 1; x < width_ - 1; ++x) {
            const std::size_t cx = static_cast<std::size_t>(x);
            if (!validRows_[1][cx] || !validRows_[1][cx - 1] || !validRows_[1][cx + 1] ||
                !validRows_[0][cx] || !validRows_[2][cx]) {
                continue;
            }
            const double p = (elevationRows_[1][cx + 1] - elevationRows_[1][cx - 1]) * invDx;
            const double q = (elevationRows_[2][cx] - elevationRows_[0][cx]) * invDy;
            const double value =
                (cosZenith - p * sunEast_ - q * sunNorth_) / std::sqrt(1.0 + p * p + q * q);
            if (std::isfinite(value)) {
                cosIncidence[cx] = value;
            }
        }
    }

    double cosZenith = 0.0;

private:
    BandReader reader_;
    int width_ = 0;
    int height_ = 0;
    double geoTransform_[6]{};
    double sunEast_ = 0.0;
    double sunNorth_ = 0.0;
    std::array<std::vector<double>, 3> elevationRows_;
    std::array<std::vector<GByte>, 3> validRows_;
};

// Welford 在线中心矩递推拟合 L = a·cos(i) + b 并计算经验常数 C = b / a。
struct Regression {
    uint64_t count = 0;
    double meanX = 0.0;
    double meanY = 0.0;
    double sxx = 0.0;
    double sxy = 0.0;

    void add(double x, double y) {
        ++count;
        const double dx = x - meanX;
        meanX += dx / static_cast<double>(count);
        meanY += (y - meanY) / static_cast<double>(count);
        sxx += dx * (x - meanX);
        sxy += dx * (y - meanY);
    }

    double coefficient(double cosZenith, double* slope, double* intercept) const {
        require(count >= 3 && sxx > 1e-12 * static_cast<double>(count),
                QStringLiteral("C 校正回归退化：有效受光样本不足或坡度/入射角缺乏变化。"));
        *slope = sxy / sxx;
        *intercept = meanY - *slope * meanX;
        require(std::isfinite(*slope) && std::isfinite(*intercept) &&
                    std::abs(*slope) > 1e-12 * std::max(1.0, std::abs(meanY)),
                QStringLiteral("C 校正回归斜率近零，无法可靠计算 C=b/a。"));
        const double c = *intercept / *slope;
        require(std::isfinite(c) && cosZenith + c > kIlluminationEpsilon,
                QStringLiteral("C 校正回归得到非物理补偿系数；请检查影像、DEM 和太阳角。"));
        return c;
    }
};

double estimateCCoefficient(const BandReader& reader,
                            Terrain& terrain,
                            int height,
                            const std::function<bool(double)>& progress,
                            double totalRows,
                            double& completedRows,
                            double* slope,
                            double* intercept,
                            uint64_t* sampleCount,
                            std::vector<double>& rowValues,
                            std::vector<double>& cosIncidence,
                            std::vector<GByte>& validMask) {
    Regression regression;
    for (int y = 0; y < height; ++y) {
        reader.row(y, rowValues, validMask);
        terrain.illumination(y, cosIncidence);
        for (int x = 0; x < reader.width; ++x) {
            const std::size_t cx = static_cast<std::size_t>(x);
            if (validMask[cx] && std::isfinite(cosIncidence[cx]) &&
                cosIncidence[cx] > kIlluminationEpsilon) {
                regression.add(cosIncidence[cx], rowValues[cx]);
            }
        }
        checkProgress(progress, ++completedRows / totalRows);
    }
    *sampleCount = regression.count;
    return regression.coefficient(terrain.cosZenith, slope, intercept);
}

} // namespace

// =========================================================================
// 四、对外入口函数
// =========================================================================

bool correctRadiometry(const QString& input, const QString& output,
                       const RadiometryOptions& options, QString* summary, QString* error,
                       std::function<bool(double)> progress) {
    if (summary) {
        summary->clear();
    }
    if (error) {
        error->clear();
    }
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] { GDALAllRegister(); });
        require(!input.isEmpty() && !output.isEmpty(),
                QStringLiteral("请选择输入影像和输出文件。"));
        require(options.method == RadiometryMethod::Calibration ||
                    options.method == RadiometryMethod::CCorrection,
                QStringLiteral("辐射处理方法无效。"));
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
        if (options.method == RadiometryMethod::Calibration) {
            require(std::isfinite(options.gain) && std::isfinite(options.offset),
                    QStringLiteral("增益和偏置必须为有限数值。"));
        }
        if (options.method == RadiometryMethod::CCorrection) {
            require(std::isfinite(options.sunZenith) &&
                        options.sunZenith >= 0 && options.sunZenith < 90 &&
                        std::isfinite(options.sunAzimuth) &&
                        options.sunAzimuth >= 0 && options.sunAzimuth < 360,
                    QStringLiteral("太阳天顶角须在 [0,90) 度，方位角须在 [0,360) 度。"));
        }
        checkProgress(progress, 0);
        CPLErrorReset();

        auto source = openRaster(input);
        require(source != nullptr, lastError(QStringLiteral("无法以只读方式打开源影像")));
        const int width = source->GetRasterXSize();
        const int height = source->GetRasterYSize();
        const int sourceBands = source->GetRasterCount();
        require(width > 0 && height > 0 && sourceBands > 0,
                QStringLiteral("影像没有有效尺寸或波段。"));
        require(options.band >= 0 && options.band <= sourceBands,
                QStringLiteral("选择的波段超出范围。"));
        std::vector<int> bands;
        if (options.band) {
            bands.push_back(options.band);
        } else {
            for (int b = 1; b <= sourceBands; ++b) {
                bands.push_back(b);
            }
        }

        Dataset dem(nullptr, GDALClose);
        std::unique_ptr<Terrain> terrain;
        if (options.method == RadiometryMethod::CCorrection) {
            require(!options.demPath.isEmpty(),
                    QStringLiteral("C 校正需要匹配网格且高程单位为米的 DEM。"));
            dem = openRaster(options.demPath);
            require(dem != nullptr && dem->GetRasterCount() > 0,
                    lastError(QStringLiteral("无法读取 DEM")));
            terrain = std::make_unique<Terrain>(source.get(), dem.get(), options);
        }

        OutputGuard temporary{
            outputInfo.absoluteFilePath() + ".radiometry-" +
            QUuid::createUuid().toString(QUuid::WithoutBraces) + ".tif"};
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver != nullptr, QStringLiteral("未找到 GeoTIFF 驱动。"));
        char** creationOptions = nullptr;
        creationOptions = CSLSetNameValue(creationOptions, "COMPRESS", "LZW");
        creationOptions = CSLSetNameValue(creationOptions, "TILED", "YES");
        creationOptions = CSLSetNameValue(creationOptions, "BIGTIFF", "IF_SAFER");
        Dataset result(driver->Create(temporary.path.toUtf8().constData(),
                                      width,
                                      height,
                                      static_cast<int>(bands.size()),
                                      GDT_Float32,
                                      creationOptions),
                       GDALClose);
        CSLDestroy(creationOptions);
        require(result != nullptr, lastError(QStringLiteral("无法创建输出 GeoTIFF")));
        copyGeoReference(source.get(), result.get());
        result->SetMetadataItem("SOURCE_DATASET",
                                sourceInfo.absoluteFilePath().toUtf8().constData());
        const char* methodTag = options.method == RadiometryMethod::Calibration
            ? "GAIN_OFFSET"
            : "C_CORRECTION";
        result->SetMetadataItem("RADIOMETRY_METHOD", methodTag);
        const QString methodName = options.method == RadiometryMethod::Calibration
            ? QStringLiteral("增益偏置辐射定标")
            : QStringLiteral("C 地形校正");

        QStringList summaryLines;
        summaryLines << QStringLiteral("方法：%1；输出 %2×%3，%4 个 Float32 波段。")
                            .arg(methodName)
                            .arg(width)
                            .arg(height)
                            .arg(bands.size());
        std::vector<double> rowValues;
        std::vector<double> cosIncidence;
        std::vector<GByte> validMask;
        std::vector<float> correctedRow(static_cast<std::size_t>(width));
        const float nanValue = std::numeric_limits<float>::quiet_NaN();

        const int passes = (options.method == RadiometryMethod::Calibration) ? 1 : 2;
        const double totalRows = static_cast<double>(bands.size()) * height * passes;
        double completedRows = 0.0;
        for (size_t bandIndex = 0; bandIndex < bands.size(); ++bandIndex) {
            const int sourceBandNumber = bands[bandIndex];
            BandReader reader(source->GetRasterBand(sourceBandNumber));
            auto* outputBand = result->GetRasterBand(static_cast<int>(bandIndex) + 1);
            require(outputBand->SetNoDataValue(std::numeric_limits<double>::quiet_NaN()) ==
                        CE_None,
                    QStringLiteral("设置输出 NoData 失败。"));
            outputBand->SetDescription(reader.band->GetDescription());
            outputBand->SetMetadataItem("SOURCE_BAND",
                                        QByteArray::number(sourceBandNumber).constData());
            if (reader.hasNoData) {
                outputBand->SetMetadataItem(
                    "SOURCE_NODATA", QByteArray::number(reader.noData, 'g', 17).constData());
            }

            double c = 0.0;
            double slope = 0.0;
            double intercept = 0.0;
            if (options.method == RadiometryMethod::CCorrection) {
                uint64_t sampleCount = 0;
                c = estimateCCoefficient(reader,
                                         *terrain,
                                         height,
                                         progress,
                                         totalRows,
                                         completedRows,
                                         &slope,
                                         &intercept,
                                         &sampleCount,
                                         rowValues,
                                         cosIncidence,
                                         validMask);
                outputBand->SetMetadataItem("C_COEFFICIENT",
                                            QByteArray::number(c, 'g', 17).constData());
                summaryLines << QStringLiteral("源波段 %1：受光回归样本=%2，a=%3，b=%4，C=%5。")
                                    .arg(sourceBandNumber)
                                    .arg(sampleCount)
                                    .arg(slope, 0, 'g', 12)
                                    .arg(intercept, 0, 'g', 12)
                                    .arg(c, 0, 'g', 12);
            }

            uint64_t writtenValid = 0;
            uint64_t writtenInvalid = 0;
            for (int y = 0; y < height; ++y) {
                reader.row(y, rowValues, validMask);
                if (terrain) {
                    terrain->illumination(y, cosIncidence);
                }
                int overflowCol = -1;
                for (int x = 0; x < width; ++x) {
                    const std::size_t cx = static_cast<std::size_t>(x);
                    correctedRow[cx] = nanValue;
                    const bool invalidIllumination =
                        terrain && (!std::isfinite(cosIncidence[cx]) ||
                                    cosIncidence[cx] <= kIlluminationEpsilon ||
                                    cosIncidence[cx] + c <= kIlluminationEpsilon);
                    if (!validMask[cx] || invalidIllumination) {
                        ++writtenInvalid;
                        continue;
                    }
                    double value = rowValues[cx];
                    if (options.method == RadiometryMethod::Calibration) {
                        value = options.gain * value + options.offset;
                    } else {
                        value *= (terrain->cosZenith + c) / (cosIncidence[cx] + c);
                    }
                    if (!std::isfinite(value) ||
                        std::abs(value) > std::numeric_limits<float>::max()) {
                        overflowCol = x;
                        break;
                    }
                    correctedRow[cx] = static_cast<float>(value);
                    ++writtenValid;
                }
                require(overflowCol < 0,
                        QStringLiteral("源波段 %1 的 (%2,%3) 运算溢出 Float32；未保留输出。")
                            .arg(sourceBandNumber)
                            .arg(overflowCol)
                            .arg(y));
                require(outputBand->RasterIO(GF_Write, 0, y, width, 1, correctedRow.data(),
                                             width, 1, GDT_Float32, 0, 0) == CE_None,
                        lastError(QStringLiteral("写入校正像元失败")));
                checkProgress(progress, ++completedRows / totalRows);
            }
            require(writtenValid > 0,
                    QStringLiteral("源波段 %1 校正后没有有效像元。").arg(sourceBandNumber));
            summaryLines << QStringLiteral("源波段 %1：输出有效=%2，NoData=%3。")
                                .arg(sourceBandNumber)
                                .arg(writtenValid)
                                .arg(writtenInvalid);
        }

        if (options.method == RadiometryMethod::Calibration) {
            result->SetMetadataItem("GAIN", QByteArray::number(options.gain, 'g', 17).constData());
            result->SetMetadataItem("OFFSET",
                                    QByteArray::number(options.offset, 'g', 17).constData());
            summaryLines << QStringLiteral(
                                "L = %1 × DN + %2。系数须来自传感器元数据；默认值仅作流程参考。")
                                .arg(options.gain, 0, 'g', 12)
                                .arg(options.offset, 0, 'g', 12);
        } else {
            result->SetMetadataItem(
                "SUN_ZENITH_DEG", QByteArray::number(options.sunZenith, 'g', 17).constData());
            result->SetMetadataItem(
                "SUN_AZIMUTH_DEG", QByteArray::number(options.sunAzimuth, 'g', 17).constData());
            result->SetMetadataItem(
                "DEM_DATASET",
                QFileInfo(options.demPath).absoluteFilePath().toUtf8().constData());
            summaryLines << QStringLiteral(
                "DEM 高程按米解释；边缘、无效邻域、背光像元和不稳定分母输出 NoData。 ");
        }
        require(result->FlushCache() == CE_None, lastError(QStringLiteral("保存 GeoTIFF 失败")));
        result.reset();

        require(!QFileInfo::exists(outputInfo.absoluteFilePath()) &&
                    !QFileInfo::exists(outputInfo.absoluteFilePath() + ".aux.xml") &&
                    !QFileInfo::exists(outputInfo.absoluteFilePath() + ".msk") &&
                    QFile::rename(temporary.path, outputInfo.absoluteFilePath()),
                QStringLiteral("无法提交输出文件，或处理期间同名文件已存在。"));
        temporary.path.clear();
        summaryLines << QStringLiteral("输入只读；源 NoData/掩膜在结果中统一编码为 NaN NoData。 ");
        if (summary) {
            *summary = summaryLines.join('\n');
        }
        return true;
    } catch (const std::exception& exception) {
        if (error) {
            *error = QString::fromUtf8(exception.what());
        }
        return false;
    } catch (...) {
        if (error) {
            *error = QStringLiteral("辐射处理发生未知异常；未保留半成品。 ");
        }
        return false;
    }
}

// =========================================================================
// 五、内置合成数据自检
// =========================================================================

bool radiometrySelfTest(QString* report) {
    QStringList results;
    try {
        GDALAllRegister();
        QTemporaryDir temporary;
        require(temporary.isValid(), QStringLiteral("无法建立辐射自检目录。"));
        auto* driver = GetGDALDriverManager()->GetDriverByName("GTiff");
        require(driver, QStringLiteral("没有 GeoTIFF 驱动。"));

        const QString input = temporary.filePath("source.tif");
        const QString demPath = temporary.filePath("dem.tif");
        double geoTransform[6]{500000, 10, 0, 3400000, 0, -10};
        OGRSpatialReference srs;
        require(srs.importFromEPSG(32648) == OGRERR_NONE, QStringLiteral("自检投影失败。"));
        const int width = 9;
        const int height = 9;

        const auto createFixture = [&](const QString& path, int bandCount) {
            Dataset dataset(driver->Create(path.toUtf8().constData(), width, height, bandCount,
                                           GDT_Float64, nullptr),
                            GDALClose);
            require(dataset != nullptr, QStringLiteral("自检建图失败。"));
            require(dataset->SetGeoTransform(geoTransform) == CE_None &&
                        dataset->SetSpatialRef(&srs) == CE_None,
                    QStringLiteral("自检写入空间参考失败。"));
            return dataset;
        };

        std::vector<double> values(width * height);
        for (int i = 0; i < width * height; ++i) {
            values[static_cast<std::size_t>(i)] = i + 10.0;
        }
        values[0] = -9999;
        {
            auto source = createFixture(input, 2);
            for (int b = 1; b <= 2; ++b) {
                require(source->GetRasterBand(b)->SetNoDataValue(-9999) == CE_None &&
                            source->GetRasterBand(b)->RasterIO(
                                GF_Write, 0, 0, width, height, values.data(), width, height,
                                GDT_Float64, 0, 0) == CE_None,
                        QStringLiteral("自检写入源影像失败。"));
            }
            require(source->CreateMaskBand(GMF_PER_DATASET) == CE_None,
                    QStringLiteral("自检创建掩膜失败。"));
            std::vector<GByte> mask(width * height, 255);
            mask[1] = 0;
            require(source->GetRasterBand(1)->GetMaskBand()->RasterIO(
                        GF_Write, 0, 0, width, height, mask.data(), width, height,
                        GDT_Byte, 0, 0) == CE_None,
                    QStringLiteral("自检写入掩膜失败。"));
        }

        const auto readValues = [&](const QString& path, int bandNumber) {
            auto dataset = openRaster(path);
            require(dataset != nullptr &&
                        dataset->GetRasterXSize() == width &&
                        dataset->GetRasterYSize() == height &&
                        dataset->GetSpatialRef() &&
                        dataset->GetSpatialRef()->IsSame(&srs),
                    QStringLiteral("自检输出空间参考失败。"));
            double actualGeoTransform[6]{};
            require(dataset->GetGeoTransform(actualGeoTransform) == CE_None,
                    QStringLiteral("自检输出仿射缺失。"));
            for (int i = 0; i < 6; ++i) {
                require(actualGeoTransform[i] == geoTransform[i],
                        QStringLiteral("自检输出网格不一致。"));
            }
            auto* band = dataset->GetRasterBand(bandNumber);
            require(band && band->GetRasterDataType() == GDT_Float32,
                    QStringLiteral("自检输出波段或类型错误。"));
            std::vector<double> outputValues(width * height);
            require(band->RasterIO(GF_Read, 0, 0, width, height, outputValues.data(),
                                   width, height, GDT_Float64, 0, 0) == CE_None,
                    QStringLiteral("自检读取结果失败。"));
            return outputValues;
        };

        QString summary;
        QString error;
        RadiometryOptions options;
        options.gain = 2;
        options.offset = 3;
        const QString calibration = temporary.filePath("calibration.tif");
        require(correctRadiometry(input, calibration, options, &summary, &error), error);
        auto calibrated = readValues(calibration, 2);
        require(std::isnan(calibrated[0]) && std::isnan(calibrated[1]) &&
                    calibrated[40] == 103.0,
                QStringLiteral("定标公式、掩膜或 NoData 断言失败。"));
        require(!correctRadiometry(input, calibration, options, &summary, &error),
                QStringLiteral("已存在输出未拒绝。"));
        require(!correctRadiometry(input, input, options, &summary, &error),
                QStringLiteral("覆盖源文件未拒绝。"));
        results << "PASS Calibration: two bands, 2*50+3=103, NoData+explicit mask, Float32, grid/CRS, no overwrite";

        options.method = RadiometryMethod::Calibration;
        options.band = 1;
        const QString cancelled = temporary.filePath("cancelled.tif");
        require(!correctRadiometry(input, cancelled, options, &summary, &error,
                                   [](double fraction) { return fraction < 0.3; }) &&
                    !QFileInfo::exists(cancelled),
                QStringLiteral("取消清理断言失败。"));
        require(QDir(temporary.path()).entryList({"*.radiometry-*"}, QDir::Files).isEmpty(),
                QStringLiteral("取消后残留临时文件。"));
        results << "PASS cancellation: no final or temporary raster survives";

        std::vector<double> elevation(width * height);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                elevation[static_cast<std::size_t>(y * width + x)] =
                    100.0 + 0.7 * x * x + 0.3 * y * y;
            }
        }
        {
            auto dem = createFixture(demPath, 1);
            require(dem->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, width, height, elevation.data(), width, height,
                        GDT_Float64, 0, 0) == CE_None,
                    QStringLiteral("自检写 DEM 失败。"));
            dem->GetRasterBand(1)->SetUnitType("m");
        }
        options.method = RadiometryMethod::CCorrection;
        options.band = 0;
        options.demPath = demPath;
        const QString terrainInput = temporary.filePath("terrain-source.tif");
        {
            auto source = createFixture(terrainInput, 1);
            const double zenithRad = options.sunZenith * kPi / 180.0;
            const double azimuthRad = options.sunAzimuth * kPi / 180.0;
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const double p = 0.14 * x;
                    const double q = -0.06 * y;
                    const double illumination =
                        (std::cos(zenithRad) -
                         p * std::sin(zenithRad) * std::sin(azimuthRad) -
                         q * std::sin(zenithRad) * std::cos(azimuthRad)) /
                        std::sqrt(1 + p * p + q * q);
                    values[static_cast<std::size_t>(y * width + x)] =
                        40.0 * illumination + 20.0;
                }
            }
            require(source->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, width, height, values.data(), width, height,
                        GDT_Float64, 0, 0) == CE_None,
                    QStringLiteral("自检写入受光影像失败。"));
        }
        const QString terrainOutput = temporary.filePath("terrain-corrected.tif");
        require(correctRadiometry(terrainInput, terrainOutput, options, &summary, &error), error);
        const auto terrainValues = readValues(terrainOutput, 1);
        const double target = 40.0 * std::cos(options.sunZenith * kPi / 180.0) + 20.0;
        for (int y = 1; y < height - 1; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                require(std::abs(terrainValues[static_cast<std::size_t>(y * width + x)] - target) <
                            1e-4,
                        QStringLiteral("C 校正恒值断言失败。"));
            }
        }
        require(std::isnan(terrainValues[0]), QStringLiteral("DEM 边界未掩膜。"));
        results << QStringLiteral(
                       "PASS C: L=40*cos(i)+20, fitted C=0.5, 49 interior pixels -> %1, edge NoData")
                       .arg(target, 0, 'f', 9);

        {
            auto dem = createFixture(temporary.filePath("flat-dem.tif"), 1);
            std::fill(elevation.begin(), elevation.end(), 100.0);
            require(dem->GetRasterBand(1)->RasterIO(
                        GF_Write, 0, 0, width, height, elevation.data(), width, height,
                        GDT_Float64, 0, 0) == CE_None,
                    QStringLiteral("自检平地 DEM 失败。"));
        }
        options.demPath = temporary.filePath("flat-dem.tif");
        require(!correctRadiometry(terrainInput, temporary.filePath("degenerate.tif"),
                                   options, &summary, &error),
                QStringLiteral("平地退化回归未拒绝。"));
        {
            auto dem = createFixture(temporary.filePath("mismatch-dem.tif"), 1);
            double shifted[6]{500001, 10, 0, 3400000, 0, -10};
            require(dem->SetGeoTransform(shifted) == CE_None,
                    QStringLiteral("自检错位 DEM 失败。"));
        }
        options.demPath = temporary.filePath("mismatch-dem.tif");
        require(!correctRadiometry(terrainInput, temporary.filePath("mismatch.tif"),
                                   options, &summary, &error),
                QStringLiteral("错位 DEM 未拒绝。"));
        results << "PASS C guards: constant illumination regression and mismatched DEM rejected";

        if (report) {
            *report = results.join('\n');
        }
        return true;
    } catch (const std::exception& exception) {
        results << QStringLiteral("FAIL: %1").arg(QString::fromUtf8(exception.what()));
        if (report) {
            *report = results.join('\n');
        }
        return false;
    }
}
