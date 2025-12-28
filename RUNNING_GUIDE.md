# 运行指南

## 快速开始（3步）

### 步骤1：安装依赖

```bash
pip install -r requirements.txt
```

### 步骤2：测试环境（可选但推荐）

```bash
python test_environment.py
```

如果所有检查通过，继续下一步。

### 步骤3：运行完整分析

```bash
python main.py
```

## 详细说明

### 运行流程

运行 `main.py` 后，程序将按以下顺序执行：

```
[1/8] 数据加载与预处理
      ↓ (几秒)
[2/8] 构建贝叶斯模型 + MCMC采样
      ↓ (3-5分钟) ← 最耗时的部分
[3/8] 模型性能评估
      ↓ (30秒)
[4/8] 生成MCMC诊断图表
      ↓ (30秒)
[5/8] 特征重要性分析
      ↓ (1分钟)
[6/8] 生成性能评估图表
      ↓ (1分钟)
[7/8] 个例预测 (Jack & Rose)
      ↓ (30秒)
[8/8] 保存所有结果
      ↓ (几秒)
完成！
```

**总耗时**：约5-8分钟（取决于计算机性能）

### 程序交互

程序运行过程中会：

1. **显示进度条** - MCMC采样时会显示进度
2. **弹出图表** - 每生成一张图表都会显示，关闭后继续
3. **打印日志** - 控制台显示当前进度和关键指标

**注意**：请关闭每个弹出的图表窗口，程序才会继续运行下一步。

### 预期输出

运行完成后，`results/` 目录将包含：

```
results/
├── model_results.json          # 完整结果数据
├── predictions.json            # 预测结果
├── analysis_report.md          # Markdown报告
├── figures_metadata.json       # 图片索引
├── README.md                   # 结果说明
└── figures/                    # 所有图表（13张）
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
    ├── summary_dashboard.png   ← 推荐首先查看
    ├── prediction_Jack.png
    └── prediction_Rose.png
```

## 如何使用结果

### 用于报告写作

#### 方案1：使用综合Dashboard（最快）

直接使用 `summary_dashboard.png`，这一张图包含了8个关键分析：
- 混淆矩阵
- ROC曲线
- 性能指标文本
- 特征系数
- Odds Ratio
- 预测分布
- 校准曲线
- R-hat诊断

#### 方案2：选择核心图表（推荐）

报告中建议包含：

1. **模型性能** - `roc_curve.png` + `confusion_matrix.png`
2. **特征分析** - `feature_importance.png` + `odds_ratio.png`
3. **模型诊断** - `trace_plot.png` + `rhat_diagnostics.png`
4. **个例预测** - `prediction_Jack.png` + `prediction_Rose.png`

#### 方案3：全面展示

使用 `figures/` 中的所有图表。

### 引用数据指标

打开 `model_results.json`，可以找到所有数值结果：

```json
{
  "performance_metrics": {
    "accuracy": 0.8380,
    "precision": 0.8200,
    "roc_auc": 0.8900,
    ...
  },
  "posterior_parameters": {
    "betas": {
      "Sex": {
        "mean": 2.45,
        "odds_ratio": 11.6,
        ...
      }
    }
  }
}
```

### 生成报告文本

`analysis_report.md` 包含了完整的分析报告框架，可以直接：

1. 复制内容到Word/LaTeX
2. 在此基础上扩展背景、讨论、结论部分
3. 添加图表引用

## 常见问题

### Q1: 采样时间过长

**解决方法**：减少采样数量

编辑 `main.py` 第XXX行：
```python
trace = pm.sample(500, tune=500, chains=2, ...)  # 从1000改为500
```

### Q2: 内存不足

**解决方法**：
1. 关闭其他程序
2. 减少采样数量（同上）
3. 减少链数：`chains=1`

### Q3: 图表不显示

**解决方法**：

```python
# 在 main.py 顶部添加
import matplotlib
matplotlib.use('Agg')  # 不显示图表，只保存
```

然后所有图表只会保存不会弹出。

### Q4: 想更改特征

编辑 `main.py` 顶部的 `FEATURE_MASK`：

```python
FEATURE_MASK = {
    'Pclass': True,   # 改为 False 可禁用
    'Sex': True,
    'Age': True,
    'SibSp': True,
    'Parch': True,    # 改为 True 可启用
    'Fare': True,
    'Embarked': True  # 改为 True 可启用
}
```

### Q5: 如何只运行部分代码

可以注释掉 `main.py` 中不需要的部分：

```python
# 例如，跳过个例预测：
# print("\n[7/8] 进行个例预测...")
# jack_prob = predict_new_passenger(...)
```

## 高级用法

### 加载已保存的结果

```python
import json

# 加载结果
with open('results/model_results.json', 'r') as f:
    results = json.load(f)

# 访问数据
print(results['performance_metrics']['accuracy'])
print(results['posterior_parameters']['betas']['Sex']['odds_ratio'])
```

### 自定义图表样式

编辑 `visualization.py` 或 `model_validation.py` 中的绘图函数：

```python
# 例如，更改颜色主题
sns.set_style("whitegrid")  # 'darkgrid', 'white', 'dark', 'ticks'
sns.set_palette("husl")     # 'deep', 'muted', 'bright', 'pastel', 'dark', 'colorblind'
```

### 批量运行不同配置

创建脚本 `batch_run.py`：

```python
import subprocess

configs = [
    {'Pclass': True, 'Sex': True, 'Age': True},
    {'Pclass': True, 'Sex': True, 'Age': True, 'Fare': True},
    # ... 更多配置
]

for i, config in enumerate(configs):
    # 修改 main.py 中的 FEATURE_MASK
    # 运行 main.py
    # 重命名 results 目录为 results_config_i
    pass
```

## 性能优化建议

### 加速采样

1. **减少采样数**：`sample(500, tune=500)`
2. **减少链数**：`chains=1`
3. **使用更简单的先验**：已经很简单了

### 减少内存占用

1. 删除不需要的图表生成代码
2. 在生成图表后立即关闭：`plt.close()`

### 并行化

PyMC已自动使用多核心（通过多链采样）。

## 调试技巧

### 查看中间结果

```python
# 在 main.py 任意位置添加
print(f"当前变量值: {变量名}")
import pdb; pdb.set_trace()  # 断点调试
```

### 检查采样质量

```python
import arviz as az

# 查看R-hat（< 1.01为好）
print(az.rhat(trace))

# 查看有效样本量（越大越好）
print(az.ess(trace))

# 查看详细摘要
print(az.summary(trace))
```

### 可视化诊断

```python
# 所有诊断图
az.plot_trace(trace)
az.plot_autocorr(trace)
az.plot_energy(trace)
```

## 获取帮助

如果遇到问题：

1. 检查 `test_environment.py` 输出
2. 查看控制台错误信息
3. 阅读 `README.md` 和代码注释
4. 检查 `results/README.md` 了解输出格式

---

**预祝运行顺利！** 如有问题，仔细阅读错误提示，大部分问题都能自行解决。

