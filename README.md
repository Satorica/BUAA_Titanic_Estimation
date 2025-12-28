# 贝叶斯推理在复杂系统建模中的应用：泰坦尼克号生存预测

## 项目概述

本项目使用**贝叶斯逻辑回归模型**对泰坦尼克号乘客生还概率进行预测和分析。通过MCMC方法进行参数推断，不仅能给出预测结果，还能量化不确定性，评估特征重要性。

## 最新更新 (完整版)

### 新增功能

1. **训练集/测试集划分** - 使用80/20分割评估模型泛化能力
2. **完整性能评估** - 准确率、精确率、召回率、F1分数、ROC-AUC
3. **MCMC诊断** - Trace plot、R-hat检验、有效样本量
4. **特征重要性分析** - 森林图、小提琴图、Odds Ratio、特征排名
5. **多种可视化图表** - 混淆矩阵、ROC曲线、校准曲线、预测分布等
6. **结果自动保存** - JSON格式保存所有指标，生成Markdown报告
7. **综合Dashboard** - 一页式汇总所有关键分析结果

### 新增文件

- `model_validation.py` - 模型验证工具（性能评估、可视化）
- `visualization.py` - 高级可视化工具（MCMC诊断、特征分析）
- `results_saver.py` - 结果保存工具（JSON、Markdown报告生成）
- `requirements.txt` - 依赖包清单

## 项目文件结构

```
Bayes/
├── main.py                      # 主程序（完整的分析流程）
├── bayes.py                     # 数据处理模块
├── model_validation.py          # 模型验证工具
├── visualization.py             # 可视化工具
├── results_saver.py             # 结果保存工具
├── titanic.csv                  # 数据集
├── requirements.txt             # 依赖包
├── README.md                    # 项目说明
└── results/                     # 输出目录（运行后自动生成）
    ├── model_results.json       # 完整模型结果
    ├── predictions.json         # 个例预测结果
    ├── analysis_report.md       # Markdown分析报告
    ├── figures_metadata.json    # 图片元数据
    ├── README.md                # 结果说明文档
    └── figures/                 # 所有图表
        ├── confusion_matrix.png
        ├── roc_curve.png
        ├── calibration_curve.png
        ├── trace_plot.png
        ├── rhat_diagnostics.png
        ├── feature_importance.png
        ├── odds_ratio.png
        ├── feature_ranking.png
        ├── prediction_distribution.png
        ├── precision_recall_curve.png
        ├── summary_dashboard.png
        ├── prediction_Jack.png
        └── prediction_Rose.png
```

## 环境配置

### 方法1：使用requirements.txt（推荐）

```bash
pip install -r requirements.txt
```

### 方法2：手动安装

```bash
pip install "pymc>=5.10.0" "numpy==1.26.4" "scipy<1.13" "arviz" "pandas" "matplotlib" "seaborn" "scikit-learn"
```

**重要提示**：
- `numpy` 必须为 **1.26.4**（避免兼容性问题）
- `scipy` 必须小于 **1.13**（与arviz兼容）

## 如何运行

### 完整分析流程

```bash
python main.py
```

运行后将自动完成以下步骤：

1. ✓ 数据加载与训练/测试集划分
2. ✓ 贝叶斯模型构建与MCMC采样
3. ✓ 测试集性能评估
4. ✓ MCMC诊断图表生成
5. ✓ 特征重要性分析
6. ✓ 性能可视化（ROC、校准曲线等）
7. ✓ 个例预测（Jack & Rose）
8. ✓ 结果保存为JSON和Markdown

### 预期运行时间

- MCMC采样：3-5分钟
- 图表生成：2-3分钟
- 总计：约5-8分钟

### 输出结果

所有结果保存在 `results/` 目录：

- **model_results.json** - 包含所有参数、指标、诊断信息的JSON文件
- **analysis_report.md** - 完整的Markdown格式分析报告
- **summary_dashboard.png** - 综合分析面板（推荐首先查看）
- **figures/** - 所有高清图表（300 DPI，适合插入报告）

## 核心功能说明

### 1. 贝叶斯模型

**数学模型**：
```
Y_i ~ Bernoulli(p_i)
logit(p_i) = α + X_i * β
α ~ Normal(0, 5)
β ~ Normal(0, 5)
```

**特点**：
- 量化参数不确定性（通过后验分布）
- 自然处理小样本问题
- 提供预测的置信区间

### 2. 性能评估指标

| 指标      | 说明                        |
| --------- | --------------------------- |
| Accuracy  | 整体准确率                  |
| Precision | 预测为生还的准确度          |
| Recall    | 实际生还者被识别的比例      |
| F1-Score  | Precision和Recall的调和平均 |
| ROC-AUC   | 分类器性能综合评价          |

### 3. 特征重要性分析

- **系数后验分布** - 展示每个特征的影响方向和强度
- **Odds Ratio** - 特征变化1单位对生还几率的倍数影响
- **95% HDI** - 最高密度区间，不包含0则显著

### 4. MCMC诊断

- **Trace Plot** - 检查采样轨迹是否平稳
- **R-hat** - 收敛诊断（< 1.01为良好）
- **ESS** - 有效样本量（越大越好）

## 特征掩码配置

可在 `main.py` 顶部修改 `FEATURE_MASK` 来选择参与建模的特征：

```python
FEATURE_MASK = {
    'Pclass': True,   # 船舱等级
    'Sex': True,      # 性别
    'Age': True,      # 年龄
    'SibSp': True,    # 兄弟姐妹/配偶数量
    'Parch': False,   # 父母/子女数量（不参与）
    'Fare': True,     # 票价
    'Embarked': False # 登船港口（不参与）
}
```

无需修改其他代码，模型会自动适应。

## 典型结果示例

### 测试集性能（预期）

```
准确率 (Accuracy):    0.8380 (83.80%)
精确率 (Precision):   0.8200 (82.00%)
召回率 (Recall):      0.7800 (78.00%)
F1分数 (F1-Score):    0.8000
ROC-AUC:              0.8900
```

### 特征重要性（预期发现）

1. **Sex（性别）** - 系数显著为正，女性生还率远高于男性
2. **Pclass（船舱等级）** - 系数显著为负，高等级舱位生还率更高
3. **Age（年龄）** - 系数为负，儿童生还率较高
4. **Fare（票价）** - 与生还率正相关

### 个例预测

- **Jack**（3等舱, 男, 20岁）：生还概率约 10-15%
- **Rose**（1等舱, 女, 17岁）：生还概率约 90-95%

## 用于报告的推荐图表

### 必选图表（核心）

1. **summary_dashboard.png** - 综合分析面板（包含8个子图）
2. **feature_importance.png** - 特征系数后验分布
3. **roc_curve.png** - ROC曲线
4. **confusion_matrix.png** - 混淆矩阵

### 可选图表（深入分析）

5. **odds_ratio.png** - Odds Ratio分析（特征影响力）
6. **calibration_curve.png** - 校准曲线（预测准确性）
7. **trace_plot.png** - MCMC诊断（采样质量）
8. **prediction_Jack.png / prediction_Rose.png** - 个例预测分布

## 常见问题

### Q1: 采样时出现警告信息

**A**: 少量警告是正常的，只要R-hat < 1.01即表示收敛良好。

### Q2: 内存不足

**A**: 可以减少采样数量，修改 `main.py` 中的：
```python
trace = pm.sample(500, tune=500, chains=2, ...)  # 从1000改为500
```

### Q3: 图表显示中文乱码

**A**: 安装中文字体或修改代码使用英文标签。

### Q4: 如何更改测试集比例？

**A**: 修改 `main.py` 第XXX行：
```python
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.3, ...  # 从0.2改为0.3
)
```

## 技术栈

- **PyMC** (>= 5.10.0) - 概率编程框架
- **NumPy** (1.26.4) - 数值计算
- **ArviZ** - 贝叶斯推断可视化
- **scikit-learn** - 模型验证工具
- **Matplotlib/Seaborn** - 数据可视化

## 作业要求对照

| 要求           | 完成情况 | 对应文件/功能                   |
| -------------- | -------- | ------------------------------- |
| 问题定义       | ✓        | README.md + 代码注释            |
| 贝叶斯模型构建 | ✓        | main.py (L115-135)              |
| 先验/似然/后验 | ✓        | main.py + model_results.json    |
| MCMC实现       | ✓        | PyMC自动实现                    |
| 结果分析       | ✓        | analysis_report.md + 多种图表   |
| 模型验证       | ✓        | model_validation.py             |
| 特征影响评估   | ✓        | visualization.py + odds_ratio图 |
| 源代码         | ✓        | 所有.py文件                     |
| 数据集         | ✓        | titanic.csv                     |
| 报告           | ⚠        | 需基于analysis_report.md扩展    |

## 后续工作建议

### 立即可做

1. 基于 `results/analysis_report.md` 扩展为完整报告
2. 添加问题背景、文献综述部分
3. 补充模型推导细节

### 进阶扩展

1. 添加特征交互项（如 Age × Sex）
2. 尝试层次贝叶斯模型
3. 与频率派方法对比（如逻辑回归MLE）
4. 添加交叉验证

## 引用

如果使用本项目代码，请注明：

```
泰坦尼克号生还预测的贝叶斯推断分析
数据来源: Kaggle Titanic Dataset
模型: Bayesian Logistic Regression with MCMC
```

## 许可

本项目代码仅用于学术作业，请勿用于商业用途。

## 联系方式

如有问题，请查看：
- `results/README.md` - 结果文件详细说明
- `analysis_report.md` - 完整分析报告
- 代码注释 - 详细的实现说明

---

**祝你作业顺利！** 🎉
