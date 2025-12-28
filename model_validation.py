import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.calibration import calibration_curve
import arviz as az


def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    """
    计算模型性能指标
    
    参数:
        y_true: 真实标签
        y_pred_proba: 预测概率
        threshold: 分类阈值
    
    返回:
        dict: 包含各种性能指标的字典
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # 计算指标
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # ROC-AUC
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'specificity': specificity,
        'roc_auc': roc_auc,
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp),
            'fn': int(fn), 'tp': int(tp)
        }
    }
    
    return metrics


def plot_confusion_matrix(y_true, y_pred_proba, threshold=0.5, save_path=None):
    """
    绘制混淆矩阵热力图
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Died', 'Survived'],
                yticklabels=['Died', 'Survived'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # 添加准确率信息
    accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
    plt.text(1, -0.15, f'Accuracy: {accuracy:.2%}', 
             ha='center', transform=plt.gca().transAxes, fontsize=11)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_roc_curve(y_true, y_pred_proba, save_path=None):
    """
    绘制ROC曲线
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return roc_auc


def plot_calibration_curve(y_true, y_pred_proba, n_bins=10, save_path=None):
    """
    绘制校准曲线（Calibration Curve）
    评估预测概率的准确性
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
    )
    
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, 
             marker='o', linewidth=2, label='Bayesian Model')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', 
             label='Perfect Calibration')
    
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Fraction of Positives', fontsize=12)
    plt.title('Calibration Curve (Reliability Diagram)', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_precision_recall_curve(y_true, y_pred_proba, save_path=None):
    """
    绘制精确率-召回率曲线
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    avg_precision = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='purple', lw=2,
             label=f'PR Curve (AP = {avg_precision:.3f})')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_prediction_distribution(y_true, y_pred_proba, save_path=None):
    """
    绘制预测概率分布（按真实标签分组）
    """
    plt.figure(figsize=(10, 6))
    
    # 分别绘制两组的分布
    died_probs = y_pred_proba[y_true == 0]
    survived_probs = y_pred_proba[y_true == 1]
    
    plt.hist(died_probs, bins=30, alpha=0.6, label='Actually Died', 
             color='red', edgecolor='black')
    plt.hist(survived_probs, bins=30, alpha=0.6, label='Actually Survived', 
             color='green', edgecolor='black')
    
    plt.axvline(0.5, color='black', linestyle='--', linewidth=2, 
                label='Decision Threshold (0.5)')
    plt.xlabel('Predicted Survival Probability', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Predicted Probabilities by True Label', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def generate_classification_report(y_true, y_pred_proba, threshold=0.5):
    """
    生成详细的分类报告
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    report = classification_report(y_true, y_pred, 
                                   target_names=['Died', 'Survived'],
                                   output_dict=True)
    return report


def plot_performance_summary(y_true, y_pred_proba, save_path=None):
    """
    生成性能指标汇总图表（4合1）
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. 混淆矩阵
    y_pred = (y_pred_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Died', 'Survived'],
                yticklabels=['Died', 'Survived'])
    axes[0, 0].set_title('Confusion Matrix', fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')
    
    # 2. ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'AUC = {roc_auc:.3f}')
    axes[0, 1].plot([0, 1], [0, 1], 'k--', lw=2)
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve', fontweight='bold')
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(alpha=0.3)
    
    # 3. 校准曲线
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=10
    )
    axes[1, 0].plot(mean_predicted_value, fraction_of_positives, 
                    marker='o', linewidth=2)
    axes[1, 0].plot([0, 1], [0, 1], 'k--')
    axes[1, 0].set_xlabel('Mean Predicted Probability')
    axes[1, 0].set_ylabel('Fraction of Positives')
    axes[1, 0].set_title('Calibration Curve', fontweight='bold')
    axes[1, 0].grid(alpha=0.3)
    
    # 4. 预测概率分布
    died_probs = y_pred_proba[y_true == 0]
    survived_probs = y_pred_proba[y_true == 1]
    axes[1, 1].hist(died_probs, bins=20, alpha=0.6, label='Died', color='red')
    axes[1, 1].hist(survived_probs, bins=20, alpha=0.6, label='Survived', color='green')
    axes[1, 1].axvline(0.5, color='black', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Prediction Distribution', fontweight='bold')
    axes[1, 1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

