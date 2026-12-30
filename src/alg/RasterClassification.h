#pragma once

#include <QPointF>
#include <QString>
#include <QStringList>
#include <functional>
#include <vector>

/*
 * =========================================================================
 * RasterClassification.h — 遥感影像非监督/监督分类与样本可分离度评价模块
 * =========================================================================
 * 模块职责：
 *   提供多波段遥感影像非监督分类（K 均值聚类、ISODATA 迭代自组织动态聚类、
 *   高斯混合模型 GMM-EM 聚类）、监督分类（多元高斯最大似然分类），以及训练
 *   样本光谱可分离度（Bhattacharyya / Jeffries-Matusita 距离）与留一交叉验证
 *   混淆矩阵精度评价，并在重负载像元指派、EM 责任度归约与最大似然判别中支持
 *   OpenMP 多核并行加速。
 *
 * 关键约定：
 *   - 输入只读：所有接口以 GDAL_OF_READONLY 打开源影像，拒绝覆盖输入或已存在输出。
 *   - 波段编号：options.bands 使用 1 起始编号，内部会升序排序并检查去重与越界。
 *   - ROI 坐标：TrainingRegion 使用 0 起始像元坐标系；vertices 不少于 3 个顶点时按多边形
 *     射线法采样，vertices 为空时按 (x, y, width, height) 矩形采样；classIndex 为 1 起始
 *     且从 1 连续到 K。
 *   - 输出编码：单波段 Byte GeoTIFF（LZW 压缩、分块存储），0 设为 NoData 表示无效/
 *     未分类像元（任一所选波段非有限值或掩膜为 0），1..K 为类别编号。
 *   - 规模上限：整图最多 400,000,000 像元；类别数 2..32；特征波段数 1..8；
 *     留一交叉验证每类最多抽取 2,000 个像元。
 * =========================================================================
 */

// 分类方法枚举（样本评价不生成分类影像，单独由 evaluateTrainingSamples() 提供）。
enum class ClassificationMethod {
    KMeans,             // K 均值硬聚类（非监督）
    Isodata,            // ISODATA 动态分裂/合并迭代自组织聚类（非监督）
    Gmm,                // 高斯混合模型 EM 聚类并按最大后验概率硬划分（非监督）
    MaximumLikelihood   // 高斯最大似然分类（监督，需提供 trainingRegions）
};

// 训练样本区域（ROI）：支持任意多边形（vertices 至少 3 点）与轴对齐矩形（vertices 为空）。
// 坐标为 0 起始像元坐标系；多边形模式下 (x, y, width, height) 同步记录外接包围盒，兼顾窗口读取与兼容。
struct TrainingRegion {
    int classIndex = 1;            // 所属类别编号（1 起始，监督分类/评价要求 1..K 连续）
    int x = 0;                     // 外接框/矩形左上角列号（0 起始，采样时裁剪到 [0, width)）
    int y = 0;                     // 外接框/矩形左上角行号（0 起始，采样时裁剪到 [0, height)）
    int width = 0;                 // 外接框/矩形宽度（像元数，矩形模式必须 > 0）
    int height = 0;                // 外接框/矩形高度（像元数，矩形模式必须 > 0）
    std::vector<QPointF> vertices; // 多边形顶点列表（0 起始像元坐标）；为空表示矩形 ROI

    bool isPolygon() const { return vertices.size() >= 3; }
};

// 分类与训练样本评价共用参数。
struct ClassificationOptions {
    // 选用的分类算法（evaluateTrainingSamples 固定按最大似然模型评估，忽略此项）。
    ClassificationMethod method = ClassificationMethod::KMeans;
    // 参与特征向量的波段（1 起始，内部升序排列；要求 1..8 个且不重复、不越界）。
    std::vector<int> bands{1, 2, 3, 4};
    // K 均值 / ISODATA（期望类数）/ GMM（高斯分量数）目标聚类数，有效范围 2..32。
    int clusterCount = 4;
    // 非监督聚类最大迭代次数，有效范围 1..10000。
    int maxIterations = 50;
    // 收敛阈值：K 均值与 ISODATA 为中心各维最大绝对位移（L∞），
    // GMM 为每有效像元平均对数似然的相邻迭代绝对变化。
    double tolerance = 0.01;
    // ISODATA 动态类别数下界与上界（2 <= minClusters <= clusterCount <= maxClusters <= 32）。
    int minClusters = 2;
    int maxClusters = 8;
    // ISODATA 单类最少有效像元数 θ_N（像元数少于此阈值的过小类别在迭代中被删除）。
    int minSamplesPerClass = 20;
    // ISODATA 分裂标准差阈值 θ_S（某类在任一波段上的标准差大于 θ_S 且满足分裂条件时沿最大方差维分裂）。
    double splitStdDev = 120.0;
    // ISODATA 合并距离阈值 θ_C（两类中心欧氏距离小于 θ_C 时执行加权质心合并）。
    double mergeDistance = 50.0;
    // ISODATA 单轮迭代最多允许合并的类别对数 L（有效范围 1..16）。
    int maxMergePairs = 2;
    // 协方差对角正则化系数 λ（最大似然 / GMM / 样本评价共用）：
    // Σ' = Σ + max(λ·平均方差, 1e-9)·I，防止矩阵奇异。
    double covarianceRegularization = 0.01;
    // 训练区域采样步长，1 表示逐像元读取（classifyRaster 限定 1..32）。
    int sampleStride = 1;
    // 训练样本区域列表（仅最大似然分类与训练样本评价使用）。
    std::vector<TrainingRegion> trainingRegions;
};

// 通用结果表：标题、表头和数据单元格统一用字符串保存，便于界面展示与 Markdown 导出。
struct ClassificationTable {
    QString title;                           // 表格标题（如“类别统计”“混淆矩阵”）
    QStringList headers;                     // 列名列表
    std::vector<std::vector<QString>> rows;  // 逐行单元格文本
};

// 分类或训练样本评价的输出报告。
struct ClassificationReport {
    QString methodName;                           // 方法中文名或评价标题
    QString summaryText;                          // 单行摘要（写入日志、状态栏与处理记录）
    QString details;                              // 完整 Markdown 报告正文
    std::vector<ClassificationTable> tables;      // 结构化结果表集合
    int classCount = 0;                           // 最终类别数 K
    int validPixels = 0;                          // 分类时为有效像元数；评价时为参与混淆矩阵的像元数
    int invalidPixels = 0;                        // 分类时为无效/未分类像元数；评价时保持 0
    double overallAccuracy = -1.0;                // 总体精度 OA（0..1）；仅样本评价填写，分类保持 -1
    double kappa = -1.0;                          // Kappa 系数；仅样本评价填写，分类保持 -1
    std::vector<std::vector<double>> separability;// K×K 两两 JM 距离矩阵（对角线为 0）；分类时为空
};

// 返回分类方法对应的中文显示名称。
QString classificationMethodName(ClassificationMethod method);

// 经典射线法（Ray Casting）：判断像元中心 (px, py) 是否位于多边形内部（支持任意凸/凹多边形）。
bool pointInPolygon(const std::vector<QPointF>& vertices, double px, double py);

// 按给定影像尺寸与采样步长，计算单个 ROI 覆盖的网格像元总数（未剔除 NoData，供界面实时估算）。
int estimateRegionSamples(const TrainingRegion& region, int imageWidth, int imageHeight, int stride);

// 执行监督/非监督分类并写出单波段 Byte GeoTIFF（像元值 1..K，0 为 NoData/无效像元）。
// 先写入同目录临时文件并在刷盘关闭后改名；参数非法、样本不足、输出已存在或取消时返回 false。
bool classifyRaster(const QString& input,
                    const QString& output,
                    const ClassificationOptions& options,
                    ClassificationReport* report,
                    QString* error,
                    const std::function<bool(double)>& progress);

// 评估训练样本质量：按 ROI 窗口读取像元，计算两两 Bhattacharyya / JM 可分离度
// 以及最大似然留一交叉验证（LOO-CV）混淆矩阵与 OA/PA/UA/Kappa，不写出影像文件。
bool evaluateTrainingSamples(const QString& input,
                             const ClassificationOptions& options,
                             ClassificationReport* report,
                             QString* error,
                             const std::function<bool(double)>& progress);

// 基于临时目录中的合成三波段三类影像，依次验证 K 均值、ISODATA、GMM、最大似然、样本评价及精度公式。
bool classificationSelfTest(QString* details);
