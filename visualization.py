import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import arviz as az
import pandas as pd
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_curve, auc


def plot_mcmc_diagnostics(trace, save_path=None):
    """
    绘制MCMC诊断图（trace plot + 后验分布）
    """
    az.plot_trace(trace, var_names=["alpha", "betas"], 
                  compact=True, figsize=(14, 10))
    plt.suptitle('MCMC Diagnostic Plots: Trace & Posterior Distribution', 
                 fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_rhat_diagnostics(trace, save_path=None):
    """
    绘制R-hat诊断图（收敛性检验）
    """
    rhat_data = az.rhat(trace)
    
    # 提取R-hat值
    rhat_values = []
    var_names = []
    
    if 'alpha' in rhat_data:
        rhat_values.append(float(rhat_data['alpha'].values))
        var_names.append('alpha')
    
    if 'betas' in rhat_data:
        for i, val in enumerate(rhat_data['betas'].values):
            rhat_values.append(float(val))
            var_names.append(f'beta[{i}]')
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['green' if r < 1.01 else 'orange' if r < 1.05 else 'red' 
              for r in rhat_values]
    
    bars = ax.barh(var_names, rhat_values, color=colors, edgecolor='black')
    ax.axvline(1.0, color='blue', linestyle='--', linewidth=2, label='Perfect (1.0)')
    ax.axvline(1.01, color='green', linestyle='--', linewidth=1.5, label='Good (<1.01)')
    ax.axvline(1.05, color='orange', linestyle='--', linewidth=1.5, label='Acceptable (<1.05)')
    
    ax.set_xlabel('R-hat Value', fontsize=12)
    ax.set_title('MCMC Convergence Diagnostics (R-hat)', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return rhat_values, var_names


def plot_feature_importance_detailed(trace, feature_names, save_path=None):
    """
    绘制特征重要性详细分析（森林图 + 小提琴图）
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 左图：森林图
    az.plot_forest(trace, var_names=["betas"], combined=True, 
                   hdi_prob=0.95, ax=axes[0])
    axes[0].set_title('Feature Coefficients (95% HDI)', 
                      fontsize=13, fontweight='bold')
    axes[0].set_yticklabels(feature_names)
    axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[0].grid(alpha=0.3)
    
    # 右图：小提琴图
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    beta_df = pd.DataFrame(beta_samples, columns=feature_names)
    
    axes[1].violinplot([beta_df[col].values for col in feature_names],
                       positions=range(len(feature_names)),
                       showmeans=True, showmedians=True)
    axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_xticks(range(len(feature_names)))
    axes[1].set_xticklabels(feature_names, rotation=45, ha='right')
    axes[1].set_ylabel('Coefficient Value', fontsize=11)
    axes[1].set_title('Posterior Distribution of Coefficients', 
                      fontsize=13, fontweight='bold')
    axes[1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_odds_ratio_analysis(trace, feature_names, save_path=None):
    """
    绘制Odds Ratio分析图（指数化后的系数）
    """
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    
    # 计算odds ratio (exp(beta))
    odds_ratios = np.exp(beta_samples)
    
    # 计算统计量
    or_mean = np.mean(odds_ratios, axis=0)
    or_hdi = np.percentile(odds_ratios, [2.5, 97.5], axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制点和误差线
    y_pos = np.arange(len(feature_names))
    ax.errorbar(or_mean, y_pos, 
                xerr=[or_mean - or_hdi[0], or_hdi[1] - or_mean],
                fmt='o', markersize=10, capsize=5, capthick=2,
                color='darkblue', ecolor='steelblue', linewidth=2)
    
    # 添加参考线
    ax.axvline(1.0, color='red', linestyle='--', linewidth=2, 
               label='Odds Ratio = 1 (No Effect)')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names)
    ax.set_xlabel('Odds Ratio (95% CI)', fontsize=12)
    ax.set_title('Feature Impact Analysis: Odds Ratios', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, axis='x')
    ax.set_xscale('log')  # 使用对数刻度更清晰
    
    # 添加数值标注
    for i, (mean_val, feature) in enumerate(zip(or_mean, feature_names)):
        ax.text(mean_val * 1.1, i, f'{mean_val:.2f}', 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return or_mean, or_hdi


def plot_feature_ranking(trace, feature_names, save_path=None):
    """
    绘制特征重要性排名（按绝对值排序）
    """
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    
    # 计算每个特征的平均绝对值
    abs_importance = np.mean(np.abs(beta_samples), axis=0)
    
    # 排序
    sorted_indices = np.argsort(abs_importance)[::-1]
    sorted_names = [feature_names[i] for i in sorted_indices]
    sorted_values = abs_importance[sorted_indices]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_names)))
    
    bars = ax.barh(sorted_names, sorted_values, color=colors, edgecolor='black')
    ax.set_xlabel('Mean Absolute Coefficient Value', fontsize=12)
    ax.set_title('Feature Importance Ranking', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='x')
    
    # 添加数值标注
    for bar, val in zip(bars, sorted_values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_posterior_predictive_check(trace, X_data, y_data, model, save_path=None):
    """
    后验预测检验（Posterior Predictive Check）
    """
    import pymc as pm
    
    with model:
        ppc = pm.sample_posterior_predictive(trace, random_seed=42)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：观测值 vs 预测值分布
    axes[0].hist(y_data, bins=2, alpha=0.5, label='Observed', 
                 color='blue', edgecolor='black', range=(-0.5, 1.5))
    
    # 绘制多个后验预测样本
    ppc_samples = ppc.posterior_predictive['y_obs'].values
    for i in range(min(50, ppc_samples.shape[1])):
        sample = ppc_samples[0, i, :]  # 取第一条链的样本
        axes[0].hist(sample, bins=2, alpha=0.02, color='red', 
                    range=(-0.5, 1.5))
    
    axes[0].set_xlabel('Survival Status', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('Posterior Predictive Check', fontweight='bold')
    axes[0].legend()
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(['Died', 'Survived'])
    
    # 右图：预测准确度分布
    accuracy_samples = []
    for i in range(ppc_samples.shape[1]):
        sample = ppc_samples[0, i, :]
        acc = np.mean(sample == y_data)
        accuracy_samples.append(acc)
    
    axes[1].hist(accuracy_samples, bins=30, color='green', 
                 alpha=0.7, edgecolor='black')
    axes[1].axvline(np.mean(y_data == y_data), color='red', 
                    linestyle='--', linewidth=2, label='Perfect Accuracy')
    axes[1].set_xlabel('Accuracy', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title('Distribution of Posterior Predictive Accuracy', 
                      fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_marginal_effects(trace, feature_names, feature_idx, 
                         X_data, other_features_mean, save_path=None):
    """
    绘制边际效应图（某个特征变化时，预测概率如何变化）
    
    参数:
        feature_idx: 要分析的特征索引
        other_features_mean: 其他特征的均值（用于固定）
    """
    feature_name = feature_names[feature_idx]
    
    # 提取系数
    alpha_samples = trace.posterior['alpha'].values.flatten()
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    
    # 创建特征值范围
    feature_range = np.linspace(X_data[:, feature_idx].min(), 
                               X_data[:, feature_idx].max(), 100)
    
    # 计算预测概率
    probs_all = []
    for feat_val in feature_range:
        # 构造输入向量（其他特征固定为均值）
        x_test = other_features_mean.copy()
        x_test[feature_idx] = feat_val
        
        # 计算概率（使用所有后验样本）
        mu = alpha_samples[:, np.newaxis] + beta_samples @ x_test
        probs = expit(mu)
        probs_all.append(probs)
    
    probs_all = np.array(probs_all)  # shape: (100, n_samples)
    
    # 计算均值和置信区间
    mean_probs = np.mean(probs_all, axis=1)
    hdi_lower = np.percentile(probs_all, 2.5, axis=1)
    hdi_upper = np.percentile(probs_all, 97.5, axis=1)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(feature_range, mean_probs, color='blue', linewidth=2.5, 
            label='Mean Probability')
    ax.fill_between(feature_range, hdi_lower, hdi_upper, 
                     alpha=0.3, color='lightblue', label='95% HDI')
    
    ax.set_xlabel(f'{feature_name} (Standardized)', fontsize=12)
    ax.set_ylabel('Predicted Survival Probability', fontsize=12)
    ax.set_title(f'Marginal Effect of {feature_name} on Survival', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_summary_dashboard(metrics, trace, feature_names, 
                            y_true, y_pred_proba, save_path=None):
    """
    创建综合汇总Dashboard（3x3布局）
    """
    fig = plt.figure(figsize=(18, 15))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. 混淆矩阵
    ax1 = fig.add_subplot(gs[0, 0])
    y_pred = (y_pred_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['Died', 'Survived'],
                yticklabels=['Died', 'Survived'])
    ax1.set_title('Confusion Matrix', fontweight='bold')
    
    # 2. ROC曲线
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, 'b-', lw=2, label=f'AUC={roc_auc:.3f}')
    ax2.plot([0,1], [0,1], 'k--')
    ax2.set_xlabel('FPR')
    ax2.set_ylabel('TPR')
    ax2.set_title('ROC Curve', fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. 性能指标文本
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    metrics_text = f"""
    Model Performance Metrics
    ━━━━━━━━━━━━━━━━━━━━━━━━
    Accuracy:    {metrics['accuracy']:.3f}
    Precision:   {metrics['precision']:.3f}
    Recall:      {metrics['recall']:.3f}
    F1-Score:    {metrics['f1_score']:.3f}
    Specificity: {metrics['specificity']:.3f}
    ROC-AUC:     {metrics['roc_auc']:.3f}
    
    Confusion Matrix:
    TN: {metrics['confusion_matrix']['tn']}  FP: {metrics['confusion_matrix']['fp']}
    FN: {metrics['confusion_matrix']['fn']}  TP: {metrics['confusion_matrix']['tp']}
    """
    ax3.text(0.1, 0.5, metrics_text, fontsize=11, 
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 4. 森林图（特征系数）
    ax4 = fig.add_subplot(gs[1, :2])
    az.plot_forest(trace, var_names=["betas"], combined=True, 
                   hdi_prob=0.95, ax=ax4)
    ax4.set_yticklabels(feature_names)
    ax4.axvline(0, color='red', linestyle='--')
    ax4.set_title('Feature Coefficients (95% HDI)', fontweight='bold')
    ax4.grid(alpha=0.3)
    
    # 5. Odds Ratio
    ax5 = fig.add_subplot(gs[1, 2])
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(feature_names))
    odds_ratios = np.exp(np.mean(beta_samples, axis=0))
    colors = ['green' if or_val > 1 else 'red' for or_val in odds_ratios]
    ax5.barh(feature_names, odds_ratios, color=colors, alpha=0.7, edgecolor='black')
    ax5.axvline(1, color='black', linestyle='--', linewidth=2)
    ax5.set_xlabel('Odds Ratio')
    ax5.set_title('Feature Odds Ratios', fontweight='bold')
    ax5.grid(alpha=0.3, axis='x')
    
    # 6. 预测概率分布
    ax6 = fig.add_subplot(gs[2, 0])
    died_probs = y_pred_proba[y_true == 0]
    survived_probs = y_pred_proba[y_true == 1]
    ax6.hist(died_probs, bins=20, alpha=0.6, label='Died', color='red')
    ax6.hist(survived_probs, bins=20, alpha=0.6, label='Survived', color='green')
    ax6.axvline(0.5, color='black', linestyle='--', linewidth=2)
    ax6.set_xlabel('Predicted Probability')
    ax6.set_ylabel('Frequency')
    ax6.set_title('Prediction Distribution', fontweight='bold')
    ax6.legend()
    
    # 7. 校准曲线
    ax7 = fig.add_subplot(gs[2, 1])
    from sklearn.calibration import calibration_curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=10
    )
    ax7.plot(mean_predicted_value, fraction_of_positives, 'o-', linewidth=2)
    ax7.plot([0, 1], [0, 1], 'k--')
    ax7.set_xlabel('Mean Predicted Prob')
    ax7.set_ylabel('Fraction of Positives')
    ax7.set_title('Calibration Curve', fontweight='bold')
    ax7.grid(alpha=0.3)
    
    # 8. R-hat收敛诊断
    ax8 = fig.add_subplot(gs[2, 2])
    rhat_data = az.rhat(trace)
    rhat_values = [float(rhat_data['alpha'].values)]
    var_names_list = ['alpha']
    for i in range(len(feature_names)):
        rhat_values.append(float(rhat_data['betas'].values[i]))
        var_names_list.append(f'β{i}')
    
    colors_rhat = ['green' if r < 1.01 else 'orange' for r in rhat_values]
    ax8.barh(var_names_list, rhat_values, color=colors_rhat, edgecolor='black')
    ax8.axvline(1.0, color='blue', linestyle='--', linewidth=2)
    ax8.axvline(1.01, color='green', linestyle='--', linewidth=1)
    ax8.set_xlabel('R-hat')
    ax8.set_title('Convergence Check', fontweight='bold')
    ax8.grid(alpha=0.3, axis='x')
    
    # 添加总标题
    fig.suptitle('Bayesian Logistic Regression: Complete Analysis Dashboard', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

