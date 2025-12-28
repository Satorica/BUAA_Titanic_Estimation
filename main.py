import pymc as pm
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
from bayes import get_masked_titanic_data
from scipy.special import expit
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# 导入自定义模块
from model_validation import (
    calculate_metrics, plot_confusion_matrix, plot_roc_curve,
    plot_calibration_curve, plot_precision_recall_curve,
    plot_prediction_distribution, plot_performance_summary
)
from visualization import (
    plot_mcmc_diagnostics, plot_rhat_diagnostics,
    plot_feature_importance_detailed, plot_odds_ratio_analysis,
    plot_feature_ranking, create_summary_dashboard
)
from results_saver import (
    save_model_results, save_prediction_results,
    generate_summary_report, save_figure_metadata,
    create_results_readme
)

import warnings
warnings.filterwarnings('ignore')


FEATURE_MASK = {
    'Pclass': True,  # 船舱等级
    'Sex': True,  # 性别
    'Age': True,  # 年龄
    'SibSp': True,  # 兄弟姐妹/配偶
    'Parch': False,  # 父母/子女 (设为 False 表示不参与模型)
    'Fare': True,  # 票价
    'Embarked': False  # 登船港口
}


def predict_new_passenger(trace, raw_df, mask_config, new_passenger):
    """
    使用训练好的贝叶斯模型预测新乘客的生还概率
    
    返回:
        dict: 包含预测结果的字典
    """
    print(f"\n--- 正在预测新乘客: {new_passenger} ---")

    # 1. 准备输入向量 (需与训练时的标准化保持严格一致)
    input_vector = []
    active_features = []

    for feature, is_active in mask_config.items():
        if not is_active:
            continue

        active_features.append(feature)
        raw_val = new_passenger.get(feature)

        # 如果用户没填这个特征，报错
        if raw_val is None:
            raise ValueError(f"错误：模型需要特征 '{feature}'，但你没有提供！")

        # --- A. 数值特征标准化 (Age, Fare, Pclass, SibSp) ---
        if feature in ['Age', 'Fare', 'Pclass', 'SibSp', 'Parch']:
            # 必须用【原始训练集】的均值和方差来标准化新数据
            # 这样 30岁 在训练时是什么地位，现在就是什么地位
            mean_val = raw_df[feature].mean()
            std_val = raw_df[feature].std()
            scaled_val = (raw_val - mean_val) / std_val
            input_vector.append(scaled_val)

        # --- B. 类别特征编码 (Sex) ---
        elif feature == 'Sex':
            # 自动把 'female' 转 1, 'male' 转 0
            val = 1 if raw_val in ['female', '女'] else 0
            input_vector.append(val)

        # --- C. 其他特征 ---
        else:
            input_vector.append(raw_val)

    # 转为 numpy 数组
    input_vector = np.array(input_vector)

    # 2. 从后验分布中提取参数
    # trace.posterior['alpha'] 形状是 (chains, draws) -> 展平为 (N_samples,)
    alpha_samples = trace.posterior['alpha'].values.flatten()
    # beta_samples 形状是 (chains, draws, features) -> 展平为 (N_samples, features)
    beta_samples = trace.posterior['betas'].values.reshape(-1, len(input_vector))

    # 3. 计算线性预测值 (Linear Predictor)
    # mu = alpha + beta1*x1 + beta2*x2 ...
    # 利用矩阵乘法一次性算出几千个样本的预测值
    mu = alpha_samples + np.dot(beta_samples, input_vector)

    # 4. 转换为概率 (Sigmoid / Inverse Logit)
    # 这一步得到的是：几千个"生还概率"的可能性
    probs = expit(mu)

    # 5. 结果可视化与输出
    mean_prob = np.mean(probs)
    hdi = az.hdi(probs, hdi_prob=0.95)  # 95% 置信区间

    print(f"预测结果：")
    print(f"  平均生还概率: {mean_prob:.2%}")
    print(f"  95% 可能范围: [{hdi[0]:.2%}, {hdi[1]:.2%}]")

    # 绘制概率分布图
    plt.figure(figsize=(10, 5))
    sns.histplot(probs, kde=True, color='skyblue', stat='density')
    plt.axvline(mean_prob, color='red', linestyle='--', label=f'Average probability: {mean_prob:.2f}')
    plt.title(f"Bayesian prediction: The passenger's probability of survival\n(feature: {new_passenger})")
    plt.xlabel("Survival probability P(Survived=1)")
    plt.ylabel("Confidence (Density)")
    plt.legend()
    plt.xlim(0, 1)  # 概率肯定在 0-1 之间
    
    # 保存图片
    passenger_name = str(new_passenger.get('name', 'passenger')).replace(' ', '_')
    save_path = f'results/figures/prediction_{passenger_name}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # 返回结果字典
    result = {
        'input_features': new_passenger,
        'mean_probability': float(mean_prob),
        'hdi_95_lower': float(hdi[0]) if hasattr(hdi, '__getitem__') else float(hdi),
        'hdi_95_upper': float(hdi[1]) if hasattr(hdi, '__getitem__') else float(hdi),
        'predicted_class': 'Survived' if mean_prob >= 0.5 else 'Died',
        'confidence': 'High' if abs(mean_prob - 0.5) > 0.3 else 'Medium' if abs(mean_prob - 0.5) > 0.15 else 'Low'
    }
    
    return result

if __name__ == "__main__":
    print("="*70)
    print("  贝叶斯逻辑回归 - 泰坦尼克号生还预测模型")
    print("="*70)
    
    # ==================== 第一步：数据加载与划分 ====================
    print("\n[1/8] 数据加载与预处理...")
    X_data, y_data, feature_names = get_masked_titanic_data(FEATURE_MASK)
    
    print(f"  - 参与推断的特征: {feature_names}")
    print(f"  - 输入矩阵形状: {X_data.shape}")
    print(f"  - 样本总数: {len(y_data)} (生还: {sum(y_data)}, 遇难: {len(y_data)-sum(y_data)})")
    
    # 划分训练集和测试集 (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )
    print(f"  - 训练集大小: {len(y_train)}")
    print(f"  - 测试集大小: {len(y_test)}")
    
    # ==================== 第二步：构建贝叶斯模型 ====================
    print("\n[2/8] 构建贝叶斯模型...")
    coords = {"coeffs": feature_names, "obs_id": np.arange(len(y_train))}
    
    with pm.Model(coords=coords) as dynamic_model:
        # 数据容器
        X = pm.Data("X", X_train, mutable=True)
        y = pm.Data("y", y_train, mutable=True)
        
        # 先验分布
        alpha = pm.Normal("alpha", mu=0, sigma=5)
        betas = pm.Normal("betas", mu=0, sigma=5, dims="coeffs")
        
        # 线性组合
        mu = alpha + pm.math.dot(X, betas)
        
        # 概率映射
        p = pm.math.sigmoid(mu)
        
        # 似然函数（不使用dims以避免尺寸冲突）
        y_obs = pm.Bernoulli("y_obs", p=p, observed=y)
        
        # MCMC采样
        print("  - 开始MCMC采样（这可能需要几分钟）...")
        trace = pm.sample(1000, tune=1000, chains=4, return_inferencedata=True,
                         random_seed=42, progressbar=True)
    
    print("  [OK] MCMC采样完成")
    
    # ==================== 第三步：模型验证（测试集） ====================
    print("\n[3/8] 模型性能评估...")
    
    # 在测试集上预测
    with dynamic_model:
        pm.set_data({"X": X_test, "y": np.zeros(len(y_test), dtype=np.int32)})
        posterior_predictive = pm.sample_posterior_predictive(
            trace, random_seed=42, progressbar=False
        )
    
    # 提取预测概率
    y_pred_samples = posterior_predictive.posterior_predictive['y_obs'].values
    # 平均所有后验样本
    y_pred_proba = y_pred_samples.mean(axis=(0, 1))
    
    # 计算性能指标
    metrics = calculate_metrics(y_test, y_pred_proba)
    
    print(f"\n  测试集性能指标:")
    print(f"  +{'-'*50}+")
    print(f"  | 准确率 (Accuracy):    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)  |")
    print(f"  | 精确率 (Precision):   {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)  |")
    print(f"  | 召回率 (Recall):      {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)  |")
    print(f"  | F1分数 (F1-Score):    {metrics['f1_score']:.4f}              |")
    print(f"  | 特异性 (Specificity): {metrics['specificity']:.4f} ({metrics['specificity']*100:.2f}%)  |")
    print(f"  | ROC-AUC:              {metrics['roc_auc']:.4f}              |")
    print(f"  +{'-'*50}+")
    
    # ==================== 第四步：生成诊断图表 ====================
    print("\n[4/8] 生成MCMC诊断图表...")
    
    # MCMC轨迹图
    plot_mcmc_diagnostics(trace, save_path='results/figures/trace_plot.png')
    
    # R-hat诊断
    plot_rhat_diagnostics(trace, save_path='results/figures/rhat_diagnostics.png')
    
    print("  [OK] 诊断图表已生成")
    
    # ==================== 第五步：特征重要性分析 ====================
    print("\n[5/8] 特征重要性分析...")
    
    # 详细特征分析
    plot_feature_importance_detailed(trace, feature_names, 
                                     save_path='results/figures/feature_importance.png')
    
    # Odds Ratio分析
    plot_odds_ratio_analysis(trace, feature_names,
                            save_path='results/figures/odds_ratio.png')
    
    # 特征排名
    plot_feature_ranking(trace, feature_names,
                        save_path='results/figures/feature_ranking.png')
    
    print("  [OK] 特征分析图表已生成")
    
    # ==================== 第六步：模型性能可视化 ====================
    print("\n[6/8] 生成性能评估图表...")
    
    # 混淆矩阵
    plot_confusion_matrix(y_test, y_pred_proba,
                         save_path='results/figures/confusion_matrix.png')
    
    # ROC曲线
    plot_roc_curve(y_test, y_pred_proba,
                   save_path='results/figures/roc_curve.png')
    
    # 校准曲线
    plot_calibration_curve(y_test, y_pred_proba,
                          save_path='results/figures/calibration_curve.png')
    
    # 预测概率分布
    plot_prediction_distribution(y_test, y_pred_proba,
                                save_path='results/figures/prediction_distribution.png')
    
    # Precision-Recall曲线
    plot_precision_recall_curve(y_test, y_pred_proba,
                               save_path='results/figures/precision_recall_curve.png')
    
    print("  [OK] 性能图表已生成")
    
    # ==================== 第七步：个例预测 ====================
    print("\n[7/8] 进行个例预测...")
    
    # 重新加载原始数据用于标准化
    raw_df = pd.read_csv('titanic.csv')
    raw_df['Age'] = raw_df['Age'].fillna(raw_df['Age'].mean())
    raw_df['Fare'] = raw_df['Fare'].fillna(raw_df['Fare'].mean())
    
    # 案例1：杰克 (3等舱, 男, 20岁)
    jack = {
        'name': 'Jack',
        'Pclass': 3,
        'Sex': 'male',
        'Age': 20,
        'SibSp': 0,
        'Fare': 7.25
    }
    
    # 案例2：露丝 (1等舱, 女, 17岁)
    rose = {
        'name': 'Rose',
        'Pclass': 1,
        'Sex': 'female',
        'Age': 17,
        'SibSp': 1,
        'Fare': 100
    }
    
    # 预测并保存结果
    predictions_results = {}
    
    print("\n  预测案例1: Jack")
    jack_prob = predict_new_passenger(trace, raw_df, FEATURE_MASK, jack)
    predictions_results['Jack'] = jack_prob
    
    print("\n  预测案例2: Rose")
    rose_prob = predict_new_passenger(trace, raw_df, FEATURE_MASK, rose)
    predictions_results['Rose'] = rose_prob
    
    print("  [OK] 个例预测完成")
    
    # ==================== 第八步：保存所有结果 ====================
    print("\n[8/8] 保存结果文件...")
    
    # 保存模型结果JSON
    save_model_results(trace, feature_names, metrics, predictions_results,
                      output_dir='results', filename='model_results.json')
    
    # 保存预测结果
    save_prediction_results(predictions_results, output_dir='results',
                           filename='predictions.json')
    
    # 生成Markdown报告
    generate_summary_report('results/model_results.json', output_dir='results')
    
    # 保存图片元数据
    save_figure_metadata(output_dir='results')
    
    # 创建README
    create_results_readme(output_dir='results')
    
    # 生成综合Dashboard
    print("\n  生成综合分析Dashboard...")
    create_summary_dashboard(metrics, trace, feature_names, y_test, y_pred_proba,
                            save_path='results/figures/summary_dashboard.png')
    
    print("\n" + "="*70)
    print("  [OK] 所有任务完成！")
    print("="*70)
    print("\n结果文件位置:")
    print("  - JSON结果: results/model_results.json")
    print("  - 分析报告: results/analysis_report.md")
    print("  - 图表目录: results/figures/")
    print("  - 汇总面板: results/figures/summary_dashboard.png")
    print("\n请查看 results/README.md 了解详细说明。")
    print("="*70)