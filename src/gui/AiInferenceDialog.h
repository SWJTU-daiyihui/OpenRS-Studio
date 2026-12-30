#pragma once

#include "RasterAiInference.h"
#include "RasterVectorize.h"

#include <QString>

class QWidget;

// ONNX Runtime 遥感语义分割交互推理结果（含可选同步置信度图与自动 OGR 矢量化结果）。
struct AiInferenceDialogResult {
    bool succeeded = false;
    QString outputClassRasterPath;
    QString confidenceRasterPath;
    bool autoVectorized = false;
    QString outputVectorPath;
    OnnxSegmentationReport segReport;
    VectorizeReport vectorReport;
};

// 打开 ONNX Runtime 大幅面遥感语义分割（镜像延拓 + 重叠滑窗二维汉宁余弦加权推理）参数与执行对话框。
AiInferenceDialogResult showAiInferenceDialog(const QString& inputRasterPath,
                                              int rasterBandCount,
                                              QWidget* parent = nullptr);
