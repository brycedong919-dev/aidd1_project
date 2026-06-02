"""
QSAR完整流程 - 第2步：描述符计算与数据准备
使用Mordred计算1600+个分子描述符
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 检查Mordred是否可用
try:
    from mordred import Calculator, descriptors
    MORDRED_AVAILABLE = True
    print("✅ Mordred已加载")
except ImportError:
    MORDRED_AVAILABLE = False
    print("⚠️ Mordred未安装，将使用基础描述符")
    print("   如需安装: pip install mordred -i https://pypi.tuna.tsinghua.edu.cn/simple")

# 加载之前保存的预处理数据
print("\n" + "="*60)
print("📂 加载预处理数据")
print("="*60)

# 读取之前保存的数据
df = pd.read_csv('qsar_processed_data.csv')
print(f"✅ 数据加载成功: {df.shape[0]} 个分子, {df.shape[1]} 列")
print(f"   列名: {list(df.columns)}")

# ========== 1. 使用Mordred计算描述符 ==========
print("\n" + "="*60)
print("🔬 计算Mordred分子描述符")
print("="*60)

def calculate_mordred_descriptors(smiles_list):
    """
    使用Mordred计算完整的分子描述符集
    """
    # 转换为RDKit分子对象
    mols = []
    valid_indices = []
    
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mols.append(mol)
            valid_indices.append(i)
        else:
            print(f"   警告: 无效SMILES被跳过: {smiles[:50]}...")
    
    print(f"   有效分子数: {len(mols)}/{len(smiles_list)}")
    
    if MORDRED_AVAILABLE and len(mols) > 0:
        # 初始化计算器（忽略3D描述符以加快速度）
        calc = Calculator(descriptors, ignore_3D=True)
        
        # 批量计算描述符
        print("   正在计算描述符（这可能需要1-2分钟）...")
        df_descriptors = calc.pandas(mols)
        
        # 删除包含NaN的列
        before_cols = df_descriptors.shape[1]
        df_descriptors = df_descriptors.dropna(axis=1)
        after_cols = df_descriptors.shape[1]
        print(f"   删除NaN列: {before_cols} -> {after_cols} (删除 {before_cols - after_cols} 列)")
        
        # 删除方差为0的列（所有分子值相同）
        zero_var_cols = []
        for col in df_descriptors.columns:
            if df_descriptors[col].var() == 0:
                zero_var_cols.append(col)
        
        if zero_var_cols:
            df_descriptors = df_descriptors.drop(columns=zero_var_cols)
            print(f"   删除零方差列: {len(zero_var_cols)} 列")
        
        print(f"   ✅ 最终描述符数量: {df_descriptors.shape[1]}")
        
        return df_descriptors, valid_indices
    else:
        print("   ⚠️ 使用基础描述符作为替代...")
        return None, valid_indices

# 获取SMILES列表
smiles_list = df['canonical_smiles'].tolist()

# 计算描述符
df_mordred, valid_indices = calculate_mordred_descriptors(smiles_list)

# 只保留有效分子的毒性值
if len(valid_indices) < len(df):
    df = df.iloc[valid_indices].reset_index(drop=True)

# 合并描述符和毒性值
if df_mordred is not None:
    df_final = pd.concat([df[['canonical_smiles', 'Toxicity']], df_mordred], axis=1)
else:
    # 如果Mordred不可用，使用之前的基础描述符
    df_final = df.copy()
    print("   使用之前计算的基础描述符")

print(f"\n✅ 最终数据形状: {df_final.shape}")
print(f"   分子数: {df_final.shape[0]}")
print(f"   特征数（描述符）: {df_final.shape[1] - 2}")  # 减去SMILES和Toxicity列

# ========== 2. 划分训练集和测试集 ==========
print("\n" + "="*60)
print("📊 数据集划分")
print("="*60)

# 准备特征（X）和目标变量（y）
X = df_final.drop(['canonical_smiles', 'Toxicity'], axis=1)
y = df_final['Toxicity']

print(f"特征矩阵形状: {X.shape}")
print(f"目标变量形状: {y.shape}")
print(f"特征数量: {X.shape[1]}")

# 划分数据集（80%训练，20%测试）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    shuffle=True
)

print(f"\n划分结果：")
print(f"  训练集: {X_train.shape[0]} 个分子")
print(f"  测试集: {X_test.shape[0]} 个分子")
print(f"  训练集毒性范围: [{y_train.min():.2f}, {y_train.max():.2f}]")
print(f"  测试集毒性范围: [{y_test.min():.2f}, {y_test.max():.2f}]")

# 可视化划分结果
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 训练集和测试集的毒性分布对比
axes[0].hist(y_train, bins=15, alpha=0.5, label='Training Set', color='blue', edgecolor='black')
axes[0].hist(y_test, bins=15, alpha=0.5, label='Test Set', color='orange', edgecolor='black')
axes[0].set_xlabel('Toxicity (-log value)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('Toxicity Distribution: Training vs Test', fontsize=12)
axes[0].legend()

# 箱线图对比
data_to_plot = [y_train, y_test]
bp = axes[1].boxplot(data_to_plot, labels=['Training Set', 'Test Set'], patch_artist=True)
bp['boxes'][0].set_facecolor('lightblue')
bp['boxes'][1].set_facecolor('lightcoral')
axes[1].set_ylabel('Toxicity (-log value)', fontsize=11)
axes[1].set_title('Toxicity Range Comparison', fontsize=12)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('02_train_test_split.png', dpi=150)
print("\n✅ 数据划分可视化已保存: 02_train_test_split.png")
plt.show()

# ========== 3. 特征标准化 ==========
print("\n" + "="*60)
print("📏 特征标准化")
print("="*60)

# 标准化（使所有特征在同一尺度上）
scaler = StandardScaler()

# 只在训练集上拟合，然后转换训练集和测试集
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转换回DataFrame以便保留列名
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print("✅ 特征标准化完成")
print(f"   训练集均值: {X_train_scaled.mean().mean():.2e}")
print(f"   训练集标准差: {X_train_scaled.std().mean():.2f}")
print(f"   测试集均值: {X_test_scaled.mean().mean():.2e}")
print(f"   测试集标准差: {X_test_scaled.std().mean():.2f}")

# 可视化标准化效果（选择前5个特征）
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 标准化前
sample_features = X_train.columns[:5]
X_train_before = X_train[sample_features]
axes[0].boxplot(X_train_before.values)
axes[0].set_xticklabels(sample_features, rotation=45, ha='right')
axes[0].set_ylabel('Original Values', fontsize=11)
axes[0].set_title('Before Standardization', fontsize=12)

# 标准化后
X_train_after = X_train_scaled[sample_features]
axes[1].boxplot(X_train_after.values)
axes[1].set_xticklabels(sample_features, rotation=45, ha='right')
axes[1].set_ylabel('Standardized Values', fontsize=11)
axes[1].set_title('After Standardization', fontsize=12)

plt.tight_layout()
plt.savefig('02_standardization.png', dpi=150)
print("✅ 标准化效果图已保存: 02_standardization.png")
plt.show()

# ========== 4. 保存处理后的数据 ==========
print("\n" + "="*60)
print("💾 保存建模数据")
print("="*60)

# 保存训练集和测试集
train_data = pd.concat([X_train_scaled, y_train.reset_index(drop=True)], axis=1)
test_data = pd.concat([X_test_scaled, y_test.reset_index(drop=True)], axis=1)

train_data.to_csv('qsar_training_data.csv', index=False)
test_data.to_csv('qsar_test_data.csv', index=False)

# 保存标准化器（用于后续预测新分子）
import joblib
joblib.dump(scaler, 'feature_scaler.pkl')

print("✅ 数据保存完成：")
print(f"   - qsar_training_data.csv (训练集: {X_train_scaled.shape[0]} × {X_train_scaled.shape[1]})")
print(f"   - qsar_test_data.csv (测试集: {X_test_scaled.shape[0]} × {X_test_scaled.shape[1]})")
print(f"   - feature_scaler.pkl (标准化器)")

# 数据摘要
print("\n" + "="*60)
print("📊 第二阶段完成 - 数据准备摘要")
print("="*60)
print(f"""
原始数据: {df_final.shape[0]} 个分子
特征数量: {X.shape[1]} 个Mordred描述符
训练集: {X_train_scaled.shape[0]} 个分子
测试集: {X_test_scaled.shape[0]} 个分子

生成的描述符类型包括:
- 组成描述符 (原子计数、键计数等)
- 拓扑描述符 (分子连接性等)
- 几何描述符 (分子形状、表面积等)
- 电子描述符 (电荷分布等)
- 物理化学描述符 (logP、折射率等)

保存的文件:
- qsar_training_data.csv: 标准化后的训练数据
- qsar_test_data.csv: 标准化后的测试数据  
- feature_scaler.pkl: 标准化器（用于新数据）
- 02_train_test_split.png: 数据划分可视化
- 02_standardization.png: 标准化效果图
""")

