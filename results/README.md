# 模型结果文件说明

本目录包含贝叶斯逻辑回归模型的所有输出结果。

## 文件结构

```
results/
├── model_results.json       # 完整的模型结果（JSON格式）
├── predictions.json         # 个例预测结果
├── analysis_report.md       # Markdown格式分析报告
├── figures_metadata.json    # 图片目录元数据
└── figures/                 # 所有可视化图表
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── calibration_curve.png
    ├── trace_plot.png
    ├── rhat_diagnostics.png
    ├── feature_importance.png
    ├── odds_ratio.png
    ├── feature_ranking.png
    ├── prediction_distribution.png
    └── summary_dashboard.png
```

## 核心文件说明

### 1. model_results.json
包含以下内容：
- 模型配置信息（先验分布、MCMC参数）
- 后验参数估计（α和β的均值、标准差、HDI）
- 性能指标（准确率、F1分数、ROC-AUC等）
- 诊断信息（R-hat、有效样本量）

### 2. predictions.json
存储对特定乘客的预测结果：
- 预测生还概率
- 95%置信区间
- 输入特征值

### 3. analysis_report.md
详细的Markdown格式分析报告，可直接用于文档。

### 4. figures/
包含所有关键可视化图表，所有图片均为300 DPI高分辨率，适合直接插入论文或报告。

## 使用建议

1. **查看模型性能**: 打开 `summary_dashboard.png` 可快速了解模型整体表现
2. **详细分析**: 阅读 `analysis_report.md` 获取完整分析报告
3. **编程访问**: 使用 Python 加载 `model_results.json` 进行二次分析
4. **论文写作**: 直接使用 `figures/` 中的高清图表

---
*自动生成于模型训练完成后*
