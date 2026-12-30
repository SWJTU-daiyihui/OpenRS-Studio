#pragma once

#include "PipelineEngine.h"

#include <QString>

class QWidget;

// JSON 自动化流水线与文件夹批处理对话框返回结果。
struct PipelineDialogResult {
    bool executed = false;
    bool batchMode = false;
    bool loadFinalOutput = true;
    QString finalOutputPath;
    PipelineRunReport singleReport;
    BatchPipelineReport batchReport;
};

// 打开声明式 JSON 多算子流水线编排与批量目录处理工作台对话框。
PipelineDialogResult showPipelineDialog(const QString& currentRasterPath,
                                        QWidget* parent = nullptr);
