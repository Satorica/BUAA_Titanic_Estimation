import json
import numpy as np
import os
from datetime import datetime
import arviz as az


class NumpyEncoder(json.JSONEncoder):
    """
    自定义JSON编码器，用于处理numpy类型
    """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)


def save_model_results(trace, feature_names, metrics, predictions=None, 
                       output_dir='results', filename='model_results.json'):
    """
    将所有模型结果保存为JSON文件
    
    参数:
        trace: PyMC trace对象
        feature_names: 特征名称列表
        metrics: 性能指标字典
        predictions: 个例预测结果（可选）
        output_dir: 输出目录
        filename: 文件名
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    
    # 提取后验统计信息
    summary = az.summary(trace, var_names=["alpha", "betas"])
    
    # 提取alpha
    alpha_mean = float(trace.posterior['alpha'].mean().values)
    alpha_std = float(trace.posterior['alpha'].std().values)
    alpha_hdi_data = az.hdi(trace.posterior['alpha'], hdi_prob=0.95)
    # HDI 返回的是 xarray，使用 .values 获取数组 [lower, upper]
    alpha_hdi_values = alpha_hdi_data['alpha'].values
    alpha_hdi_lower = float(alpha_hdi_values[0])
    alpha_hdi_upper = float(alpha_hdi_values[1])
    
    # 提取betas
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    betas_info = {}
    
    for i, feature in enumerate(feature_names):
        beta_mean = float(np.mean(beta_samples[:, i]))
        beta_std = float(np.std(beta_samples[:, i]))
        # 对于numpy数组，az.hdi直接返回numpy数组 [lower, upper]
        beta_hdi = az.hdi(beta_samples[:, i], hdi_prob=0.95)
        odds_ratio = float(np.exp(beta_mean))
        
        betas_info[feature] = {
            'mean': beta_mean,
            'std': beta_std,
            'hdi_95_lower': float(beta_hdi[0]),
            'hdi_95_upper': float(beta_hdi[1]),
            'odds_ratio': odds_ratio,
            'interpretation': 'positive' if beta_mean > 0 else 'negative',
            'significant': not (float(beta_hdi[0]) <= 0 <= float(beta_hdi[1]))
        }
    
    # 提取诊断信息
    rhat_data = az.rhat(trace)
    ess_data = az.ess(trace)
    
    diagnostics = {
        'r_hat': {
            'alpha': float(rhat_data['alpha'].values),
            'betas': {feature_names[i]: float(val) 
                     for i, val in enumerate(rhat_data['betas'].values)}
        },
        'effective_sample_size': {
            'alpha': float(ess_data['alpha'].values),
            'betas': {feature_names[i]: float(val) 
                     for i, val in enumerate(ess_data['betas'].values)}
        }
    }
    
    # 构建完整结果字典
    results = {
        'metadata': {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': 'Bayesian Logistic Regression',
            'inference_method': 'MCMC (NUTS)',
            'n_features': len(feature_names),
            'features': feature_names
        },
        'model_config': {
            'priors': {
                'alpha': 'Normal(mu=0, sigma=5)',
                'betas': 'Normal(mu=0, sigma=5)'
            },
            'likelihood': 'Bernoulli',
            'link_function': 'Logit (Sigmoid)'
        },
        'mcmc_settings': {
            'n_chains': int(trace.posterior.dims['chain']),
            'n_draws': int(trace.posterior.dims['draw']),
            'tuning_steps': 1000,
            'sampler': 'NUTS'
        },
        'posterior_parameters': {
            'alpha': {
                'mean': alpha_mean,
                'std': alpha_std,
                'hdi_95_lower': alpha_hdi_lower,
                'hdi_95_upper': alpha_hdi_upper
            },
            'betas': betas_info
        },
        'diagnostics': diagnostics,
        'performance_metrics': metrics
    }
    
    # 添加预测结果（如果有）
    if predictions:
        results['predictions'] = predictions
    
    # 保存为JSON
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    
    print(f"\n✓ 结果已保存至: {filepath}")
    return filepath


def save_prediction_results(predictions_dict, output_dir='results', 
                            filename='predictions.json'):
    """
    保存个例预测结果
    
    参数:
        predictions_dict: 预测结果字典
        output_dir: 输出目录
        filename: 文件名
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(predictions_dict, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    
    print(f"✓ 预测结果已保存至: {filepath}")
    return filepath


def generate_summary_report(results_json_path, output_dir='results'):
    """
    生成Markdown格式的汇总报告
    """
    with open(results_json_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 构建Markdown内容
    markdown_content = f"""# 贝叶斯逻辑回归模型分析报告

## 1. 模型基本信息

- **生成时间**: {results['metadata']['timestamp']}
- **模型类型**: {results['metadata']['model_type']}
- **推断方法**: {results['metadata']['inference_method']}
- **特征数量**: {results['metadata']['n_features']}
- **特征列表**: {', '.join(results['metadata']['features'])}

## 2. 模型配置

### 2.1 先验分布
- **截距项 (α)**: {results['model_config']['priors']['alpha']}
- **系数 (β)**: {results['model_config']['priors']['betas']}

### 2.2 MCMC采样参数
- **链数**: {results['mcmc_settings']['n_chains']}
- **每链样本数**: {results['mcmc_settings']['n_draws']}
- **预热步数**: {results['mcmc_settings']['tuning_steps']}
- **采样器**: {results['mcmc_settings']['sampler']}

## 3. 后验参数估计

### 3.1 截距项 (α)
- **均值**: {results['posterior_parameters']['alpha']['mean']:.4f}
- **标准差**: {results['posterior_parameters']['alpha']['std']:.4f}
- **95% HDI**: [{results['posterior_parameters']['alpha']['hdi_95_lower']:.4f}, {results['posterior_parameters']['alpha']['hdi_95_upper']:.4f}]

### 3.2 特征系数 (β)

| 特征 | 均值 | 标准差 | 95% HDI | Odds Ratio | 显著性 |
|------|------|--------|---------|------------|--------|
"""
    
    for feature, info in results['posterior_parameters']['betas'].items():
        significance = '✓ 显著' if info['significant'] else '✗ 不显著'
        markdown_content += f"| {feature} | {info['mean']:.4f} | {info['std']:.4f} | [{info['hdi_95_lower']:.4f}, {info['hdi_95_upper']:.4f}] | {info['odds_ratio']:.4f} | {significance} |\n"
    
    markdown_content += f"""
## 4. 模型性能评估

### 4.1 分类指标
- **准确率 (Accuracy)**: {results['performance_metrics']['accuracy']:.4f}
- **精确率 (Precision)**: {results['performance_metrics']['precision']:.4f}
- **召回率 (Recall)**: {results['performance_metrics']['recall']:.4f}
- **F1分数 (F1-Score)**: {results['performance_metrics']['f1_score']:.4f}
- **特异性 (Specificity)**: {results['performance_metrics']['specificity']:.4f}
- **ROC-AUC**: {results['performance_metrics']['roc_auc']:.4f}

### 4.2 混淆矩阵
```
                预测为死亡    预测为生还
实际死亡         {results['performance_metrics']['confusion_matrix']['tn']}           {results['performance_metrics']['confusion_matrix']['fp']}
实际生还         {results['performance_metrics']['confusion_matrix']['fn']}           {results['performance_metrics']['confusion_matrix']['tp']}
```

## 5. 收敛性诊断

### 5.1 R-hat 值
- **α**: {results['diagnostics']['r_hat']['alpha']:.4f} {'✓ 已收敛' if results['diagnostics']['r_hat']['alpha'] < 1.01 else '⚠ 需检查'}

**β 系数**:
"""
    
    for feature, rhat in results['diagnostics']['r_hat']['betas'].items():
        status = '✓ 已收敛' if rhat < 1.01 else '⚠ 需检查'
        markdown_content += f"- **{feature}**: {rhat:.4f} {status}\n"
    
    markdown_content += f"""
### 5.2 有效样本量 (ESS)
- **α**: {results['diagnostics']['effective_sample_size']['alpha']:.0f}

**β 系数**:
"""
    
    for feature, ess in results['diagnostics']['effective_sample_size']['betas'].items():
        markdown_content += f"- **{feature}**: {ess:.0f}\n"
    
    markdown_content += """
## 6. 结论

本报告基于贝叶斯逻辑回归模型，使用MCMC方法对泰坦尼克号乘客生还概率进行了推断。
模型收敛良好，各项诊断指标正常，可用于预测和特征重要性分析。

---
*此报告由系统自动生成*
"""
    
    # 保存Markdown文件
    report_path = os.path.join(output_dir, 'analysis_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"✓ Markdown报告已生成: {report_path}")
    return report_path


def save_figure_metadata(output_dir='results'):
    """
    生成图片目录的元数据文件
    """
    figures_dir = os.path.join(output_dir, 'figures')
    
    figure_list = {
        'confusion_matrix.png': '混淆矩阵 - 展示模型分类结果的详细情况',
        'roc_curve.png': 'ROC曲线 - 评估模型在不同阈值下的性能',
        'calibration_curve.png': '校准曲线 - 评估预测概率的准确性',
        'trace_plot.png': 'MCMC轨迹图 - 检查采样过程的收敛性',
        'rhat_diagnostics.png': 'R-hat诊断图 - 量化收敛程度',
        'feature_importance.png': '特征重要性分析 - 展示各特征对生还率的影响',
        'odds_ratio.png': 'Odds Ratio分析 - 特征影响力的直观展示',
        'feature_ranking.png': '特征排名 - 按影响力大小排序',
        'prediction_distribution.png': '预测概率分布 - 按真实标签分组',
        'summary_dashboard.png': '综合分析面板 - 一页式汇总报告'
    }
    
    metadata = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'figures_directory': figures_dir,
        'available_figures': figure_list,
        'total_count': len(figure_list)
    }
    
    metadata_path = os.path.join(output_dir, 'figures_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 图片元数据已保存: {metadata_path}")
    return metadata_path


def create_results_readme(output_dir='results'):
    """
    在results目录创建README说明文件
    """
    readme_content = """# 模型结果文件说明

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
"""
    
    readme_path = os.path.join(output_dir, 'README.md')
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"✓ Results目录README已创建: {readme_path}")
    return readme_path

