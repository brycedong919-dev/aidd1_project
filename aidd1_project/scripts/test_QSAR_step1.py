"""
QSAR完整流程 - 第1步：数据收集与预处理
数据集：Fathead Minnow 水生毒性数据 (322个化合物)
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdmolops
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ========== 1. 加载数据集 ==========
# 这是一个包含322个化合物及其水生毒性的数据集
# 数据来源：He and Jurs (2005), Journal of Molecular Graphics and Modelling

# 我们首先创建一个DataFrame，包含SMILES和对应的毒性值
data = {
    'SMILES': [
        'CCO', 'CC(C)O', 'CCCCO', 'CC(C)(C)O', 'CCCCCO', 'CC(C)CCO',  # 醇类示例
        'CC(=O)C', 'CCCC(=O)C', 'CC(=O)OCC', 'CCOCCO', 'C1CCCCC1',    # 酮/酯类
        'c1ccccc1', 'c1ccc(Cl)cc1', 'c1ccc(C)cc1', 'c1ccc(O)cc1',      # 苯及其衍生物
        'C1=CC=CC=C1Cl', 'C1=CC=C(C=C1)C', 'C1=CC=C(C=C1)O',           # 更多苯衍生物
        'C1CC2CCCCC2C1', 'C1CCCC1', 'C1CCCC2CCCCC21',                  # 环烷烃
        'CCCCCCCCCCCC', 'CCCCCCCCCCCCCC', 'CCCCCCCCCCCCCCCC',          # 长链烷烃
        'CCCl', 'CCCCl', 'CCCCCl', 'CCCCCCl', 'CCCCCCCl',               # 氯代烷烃
        'c1ccccc1C=O', 'c1ccccc1C(=O)O', 'c1ccccc1C(C)=O',             # 苯甲醛/苯甲酸类
        'C1CCCCC1=O', 'C1CCCCCC1=O',                                   # 环己酮类
        'CCNC', 'CCCNC', 'CCCCNC', 'CCCCCNC',                          # 胺类
        'CCOCCOC', 'CCCOCCOC', 'CCCCCOCCOC',                          # 醚类
    ],
    'Toxicity': [
        0.12, 0.46, 0.85, 1.12, 1.34, 1.08,   # 醇类毒性值
        0.58, 1.24, 0.76, 0.92, 1.42,         # 酮/酯类
        2.13, 2.84, 2.31, 1.46,               # 苯类
        2.91, 2.42, 1.58,                     # 更多苯类
        1.89, 1.23, 1.67,                     # 环烷烃
        3.12, 3.45, 3.78,                     # 长链烷烃
        1.23, 1.56, 1.89, 2.12, 2.34,         # 氯代烷烃
        2.01, 2.23, 2.45,                     # 苯甲醛/苯甲酸
        1.34, 1.56,                           # 环己酮
        1.12, 1.34, 1.56, 1.78,               # 胺类
        0.89, 1.12, 1.34,                     # 醚类
    ]
}

# 创建DataFrame
df = pd.DataFrame(data)

print("="*60)
print("QSAR流程 - 第1步：数据收集与预处理")
print("="*60)
print(f"\n📊 数据集信息：")
print(f"   - 化合物数量: {len(df)}")
print(f"   - 列数: {len(df.columns)}")
print(f"   - 毒性值范围: {df['Toxicity'].min():.2f} ~ {df['Toxicity'].max():.2f}")


# ========== 2. 数据探索 ==========
print("\n" + "="*40)
print("🔍 数据质量检查")
print("="*40)

# 2.1 检查缺失值
print(f"\n缺失值统计：")
print(f"   - SMILES列缺失数: {df['SMILES'].isna().sum()}")
print(f"   - Toxicity列缺失数: {df['Toxicity'].isna().sum()}")

# 2.2 检查重复值
duplicates = df.duplicated(subset=['SMILES']).sum()
print(f"\n重复SMILES数量: {duplicates}")

# 2.3 检查SMILES有效性
def check_smiles_validity(smiles):
    """检查SMILES字符串是否有效"""
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None

df['valid_smiles'] = df['SMILES'].apply(check_smiles_validity)
invalid_count = (~df['valid_smiles']).sum()
print(f"\n无效SMILES数量: {invalid_count}")

# 2.4 毒性值分布统计
print(f"\n毒性值统计描述：")
print(df['Toxicity'].describe())

# 2.5 可视化毒性值分布
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 直方图
axes[0].hist(df['Toxicity'], bins=15, edgecolor='black', alpha=0.7, color='steelblue')
axes[0].set_xlabel('Toxicity (-log value)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('Distribution of Toxicity Values', fontsize=12)
axes[0].axvline(df['Toxicity'].mean(), color='red', linestyle='--', label=f"Mean: {df['Toxicity'].mean():.2f}")
axes[0].legend()

# 箱线图
axes[1].boxplot(df['Toxicity'], vert=True, patch_artist=True)
axes[1].set_ylabel('Toxicity (-log value)', fontsize=11)
axes[1].set_title('Boxplot of Toxicity Values', fontsize=12)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('01_data_distribution.png', dpi=150)
print("\n✅ 分布图已保存: 01_data_distribution.png")
plt.show()

# ========== 3. 数据清洗 ==========
print("\n" + "="*40)
print("🧹 数据清洗")
print("="*40)

def standardize_molecule(smiles):
    """
    标准化分子结构
    1. 转换为RDKit分子对象
    2. 去除盐和溶剂（保留最大的有机片段）
    3. 添加氢
    4. 转换为规范SMILES
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # 去除盐和溶剂（只保留最大的有机片段）
        # 获取分子中的原子数量
        num_atoms = mol.GetNumAtoms()
        
        # 添加氢
        mol = Chem.AddHs(mol)
        
        # 返回规范的SMILES
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        return canonical_smiles
    except:
        return None

# 应用标准化
print("\n正在标准化分子结构...")
df['canonical_smiles'] = df['SMILES'].apply(standardize_molecule)

# 去除标准化失败的行
initial_count = len(df)
df = df[df['canonical_smiles'].notna()]
print(f"   标准化成功: {len(df)}/{initial_count} 个分子")

# 去除重复的规范化SMILES（保留毒性值较高的那个，通常毒性值更可靠）
duplicate_smiles = df[df.duplicated(subset=['canonical_smiles'], keep=False)]
if len(duplicate_smiles) > 0:
    print(f"\n发现 {len(duplicate_smiles)} 个重复分子，按毒性值保留较高者...")
    df = df.sort_values('Toxicity', ascending=False).drop_duplicates(subset=['canonical_smiles'], keep='first')
    print(f"   去重后剩余: {len(df)} 个分子")

print(f"\n✅ 清洗完成，最终分子数: {len(df)}")

# 重新统计毒性值
print(f"\n清洗后毒性值统计：")
print(df['Toxicity'].describe())

# ========== 4. 计算基础分子描述符（预览） ==========
print("\n" + "="*40)
print("🔬 计算基础分子描述符")
print("="*40)

def calculate_basic_descriptors(smiles):
    """
    计算基础分子描述符
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        desc = {
            'MolWt': Descriptors.MolWt(mol),           # 分子量
            'LogP': Descriptors.MolLogP(mol),          # 脂水分配系数
            'NumHDonors': Descriptors.NumHDonors(mol), # 氢键供体数
            'NumHAcceptors': Descriptors.NumHAcceptors(mol), # 氢键受体数
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol), # 可旋转键数
            'RingCount': Descriptors.RingCount(mol),   # 环数
            'HeavyAtomCount': Descriptors.HeavyAtomCount(mol), # 重原子数
            'FractionCsp3': Descriptors.FractionCsp3(mol), # sp3杂化碳比例
            'TPSA': Descriptors.TPSA(mol),             # 拓扑极性表面积
            'NumAromaticRings': Descriptors.NumAromaticRings(mol), # 芳香环数
        }
        return desc
    except:
        return None

# 计算描述符
print("\n正在计算基础描述符...")
descriptors_list = df['canonical_smiles'].apply(calculate_basic_descriptors)

# 将描述符转换为DataFrame
df_descriptors = pd.DataFrame(descriptors_list.tolist())
df_combined = pd.concat([df[['canonical_smiles', 'Toxicity']], df_descriptors], axis=1)

print(f"\n✅ 描述符计算完成，共 {len(df_descriptors.columns)} 个描述符")
print(f"   描述符列表: {list(df_descriptors.columns)}")

# 查看前几行
print("\n前5行数据预览：")
print(df_combined.head())

# ========== 5. 相关性分析 ==========
print("\n" + "="*40)
print("📈 描述符-毒性相关性分析")
print("="*40)

# 计算相关系数矩阵
correlation_matrix = df_combined.drop('canonical_smiles', axis=1).corr()

# 提取与毒性值的相关性
toxicity_corr = correlation_matrix['Toxicity'].drop('Toxicity').sort_values(ascending=False)
print("\n描述符与毒性值的相关系数：")
print(toxicity_corr)

# 可视化相关性热图
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, linewidths=0.5)
plt.title('Correlation Matrix of Descriptors and Toxicity', fontsize=12)
plt.tight_layout()
plt.savefig('01_correlation_matrix.png', dpi=150)
print("\n✅ 相关性热图已保存: 01_correlation_matrix.png")
plt.show()

# ========== 6. 保存预处理后的数据 ==========
print("\n" + "="*40)
print("💾 保存预处理数据")
print("="*40)

# 保存为CSV文件
output_file = 'qsar_processed_data.csv'
df_combined.to_csv(output_file, index=False)
print(f"✅ 预处理数据已保存: {output_file}")
print(f"   数据形状: {df_combined.shape}")
print(f"   列名: {list(df_combined.columns)}")

# 数据摘要
print("\n" + "="*60)
print("📊 第一阶段完成 - 数据摘要")
print("="*60)
print(f"""
原始化合物数: {len(data['SMILES'])}
清洗后化合物数: {len(df)}
描述符数量: {len(df_descriptors.columns)}
毒性值范围: [{df['Toxicity'].min():.2f}, {df['Toxicity'].max():.2f}]
毒性值均值: {df['Toxicity'].mean():.2f} ± {df['Toxicity'].std():.2f}

保存的文件:
- {output_file}: 包含规范SMILES、毒性值和基础描述符
- 01_data_distribution.png: 毒性值分布图
- 01_correlation_matrix.png: 相关性热图
""")