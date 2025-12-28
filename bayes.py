import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

def get_masked_titanic_data(mask_config, filepath='titanic.csv'):
    """
    根据 mask_config 动态加载并筛选数据的函数
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, filepath)

    # 1. 读取原始数据
    try:
        df = pd.read_csv(full_path)
    except FileNotFoundError:
        return None, None, None

    # 2. 预处理：数值化所有的列 (Encoding)
    # Sex: male=0, female=1
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # Embarked: 简单起见，映射为数字，或者你可以选择丢弃
    # C=0, Q=1, S=2. 填充 NaN 为众数
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})

    # 3. 处理缺失值 (Age 填充平均值，避免丢弃太多行)
    # 注意：这里为了保留更多数据用于多特征分析，我们用均值填充 Age
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df.dropna(inplace=True)  # 丢弃剩下的极少数缺失行

    # 4. 准备候选特征池
    # 这里列出所有你想要让老师选择的特征
    feature_pool = {
        'Pclass': df['Pclass'].values,
        'Sex': df['Sex'].values,
        'Age': df['Age'].values,
        'SibSp': df['SibSp'].values,
        'Parch': df['Parch'].values,
        'Fare': df['Fare'].values,
        'Embarked': df['Embarked'].values
    }

    # 5. 根据掩码 (Mask) 组装输入矩阵 X
    selected_features = []
    feature_names = []

    for name, is_active in mask_config.items():
        if is_active and name in feature_pool:
            # 获取数据
            data = feature_pool[name]
            # --- 关键步骤：标准化 (Standardization) ---
            # 对所有参与贝叶斯的特征进行标准化，保证系数尺度一致
            # 如果是二分类(0/1)如Sex，标准化也可以，或者保持0/1
            # 为了简单统一，我们这里对连续变量标准化，分类变量保持原样
            if name in ['Age', 'Fare', 'Pclass', 'SibSp', 'Parch']:
                scaler = StandardScaler()
                data = scaler.fit_transform(data.reshape(-1, 1)).flatten()

            selected_features.append(data)
            feature_names.append(name)

    if not selected_features:
        raise ValueError("错误：你必须至少选择一个特征！")

    # 堆叠成矩阵 X: 形状 (N_samples, N_features)
    X = np.stack(selected_features, axis=1)
    y = df['Survived'].values

    return X, y, feature_names