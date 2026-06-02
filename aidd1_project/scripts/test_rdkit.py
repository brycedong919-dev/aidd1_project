#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RDKit 分子操作测试脚本
测试内容：分子创建、属性计算、分子指纹、分子相似性、分子可视化
"""

import time
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, AllChem, Draw
from rdkit.Chem import DataStructs

print("=" * 60)
print("RDKit 分子操作测试")
print("=" * 60)

# ========== 1. 分子创建 ==========
print("\n1. 分子创建与基础操作")
print("-" * 40)

# 从 SMILES 创建分子
smiles_list = [
    ("阿司匹林", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    ("布洛芬", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
    ("对乙酰氨基酚", "CC(=O)NC1=CC=C(C=C1)O"),
    ("咖啡因", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
]

molecules = []
for name, smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        molecules.append((name, mol))
        print(f"  {name}: {smi}")
        print(f"    原子数: {mol.GetNumAtoms()}, 键数: {mol.GetNumBonds()}")
    else:
        print(f"  {name}: 创建失败！")

# ========== 2. 分子属性计算 ==========
print("\n2. 分子属性计算")
print("-" * 40)
print(f"{'分子':<12} {'分子量':<10} {'LogP':<10} {'氢键受体':<10} {'氢键供体':<10} {'可旋转键':<8}")
print("-" * 70)

for name, mol in molecules:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hba = Lipinski.NumHAcceptors(mol)  # 氢键受体
    hbd = Lipinski.NumHDonors(mol)     # 氢键供体
    rot_bonds = Lipinski.NumRotatableBonds(mol)  # 可旋转键
    
    print(f"{name:<12} {mw:<10.2f} {logp:<10.2f} {hba:<10} {hbd:<10} {rot_bonds:<8}")

# ========== 3. 分子指纹和相似性计算 ==========
print("\n3. 分子相似性计算 (Morgan Fingerprint / ECFP4)")
print("-" * 40)

# 计算摩根指纹
fingerprints = []
for name, mol in molecules:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fingerprints.append((name, fp))

# 计算 Tanimoto 相似性矩阵
print("相似性矩阵 (Tanimoto 系数):")
print(f"{'':<12}", end="")
for name, _ in fingerprints:
    print(f"{name:<12}", end="")
print()

for i, (name_i, fp_i) in enumerate(fingerprints):
    print(f"{name_i:<12}", end="")
    for j, (name_j, fp_j) in enumerate(fingerprints):
        similarity = DataStructs.TanimotoSimilarity(fp_i, fp_j)
        print(f"{similarity:<12.3f}", end="")
    print()

# 找出最相似的分子对
max_sim = -1
max_pair = None
for i in range(len(fingerprints)):
    for j in range(i+1, len(fingerprints)):
        sim = DataStructs.TanimotoSimilarity(fingerprints[i][1], fingerprints[j][1])
        if sim > max_sim:
            max_sim = sim
            max_pair = (fingerprints[i][0], fingerprints[j][0])

if max_pair:
    print(f"\n最相似的分子对: {max_pair[0]} 和 {max_pair[1]} (Tanimoto = {max_sim:.3f})")

# ========== 4. 分子描述符计算 ==========
print("\n4. 分子描述符")
print("-" * 40)

# 以阿司匹林为例计算更多描述符
aspirin = molecules[0][1]  # 阿司匹林

descriptors = {
    "分子量 (MolWt)": Descriptors.MolWt(aspirin),
    "LogP": Descriptors.MolLogP(aspirin),
    "拓扑极表面积 (TPSA)": Descriptors.TPSA(aspirin),
    "重原子数 (HeavyAtomCount)": Descriptors.HeavyAtomCount(aspirin),
    "可旋转键数 (NumRotatableBonds)": Descriptors.NumRotatableBonds(aspirin),
    "氢键受体 (NumHAcceptors)": Descriptors.NumHAcceptors(aspirin),
    "氢键供体 (NumHDonors)": Descriptors.NumHDonors(aspirin),
    "芳香环数 (NumAromaticRings)": Descriptors.NumAromaticRings(aspirin),
    "芳香杂环数 (NumAromaticHeterocycles)": Descriptors.NumAromaticHeterocycles(aspirin),
    "饱和度 (FractionCsp3)": Descriptors.FractionCSP3(aspirin),
    "摩尔折射率 (MolMR)": Descriptors.MolMR(aspirin),
}

for name, value in descriptors.items():
    if isinstance(value, float):
        print(f"  {name}: {value:.3f}")
    else:
        print(f"  {name}: {value}")

# ========== 5. 分子操作 ==========
print("\n5. 分子操作")
print("-" * 40)

# 添加氢原子
aspirin_with_H = Chem.AddHs(aspirin)
print(f"  阿司匹林加氢前原子数: {aspirin.GetNumAtoms()}")
print(f"  阿司匹林加氢后原子数: {aspirin_with_H.GetNumAtoms()}")

# 生成 3D 构象
print("\n  生成 3D 构象...")
mol_3d = Chem.MolFromSmiles("CC(=O)OC1=CC=CC=C1C(=O)O")
mol_3d = Chem.AddHs(mol_3d)
AllChem.EmbedMolecule(mol_3d, randomSeed=42)
# 尝试 MMFF 力场优化，如果失败则跳过
try:
    AllChem.MMFFOptimizeMolecule(mol_3d)
    print("  3D 构象生成完成，MMFF 优化成功")
except:
    print("  3D 构象生成完成，MMFF 优化跳过")

# ========== 6. SMILES 转换 ==========
print("\n6. SMILES 格式转换")
print("-" * 40)

for name, mol in molecules:
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    # 找到原始 SMILES
    original_smi = [smi for n, smi in smiles_list if n == name][0]
    print(f"  {name}:")
    print(f"    原始 SMILES: {original_smi}")
    print(f"    规范 SMILES: {canonical_smiles}")

# ========== 7. 子结构搜索 ==========
print("\n7. 子结构搜索")
print("-" * 40)

# 定义子结构模式（苯环）
benzene = Chem.MolFromSmarts("c1ccccc1")
# 定义羧基模式
carboxyl = Chem.MolFromSmarts("C(=O)O")

for name, mol in molecules:
    has_benzene = mol.HasSubstructMatch(benzene)
    has_carboxyl = mol.HasSubstructMatch(carboxyl)
    print(f"  {name}: 含苯环={has_benzene}, 含羧基={has_carboxyl}")

# ========== 8. 性能测试 ==========
print("\n8. 批量分子处理性能测试")
print("-" * 40)

# 生成测试分子集
test_smiles = [
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # 布洛芬
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # 咖啡因
    "CC1=C(C(=O)NC1=O)CC2=CC=CC=C2",  # 苯巴比妥
    "C1=CC=C2C(=C1)C(=O)NC2=O",       # 邻苯二甲酰亚胺
] * 50  # 重复50次，共200个分子

start = time.time()
valid_mols = 0
for smi in test_smiles:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        valid_mols += 1
        # 计算几个简单属性
        Descriptors.MolWt(mol)
        Descriptors.MolLogP(mol)
elapsed = time.time() - start

print(f"  处理分子数: {len(test_smiles)}")
print(f"  有效分子数: {valid_mols}")
print(f"  总耗时: {elapsed:.2f} 秒")
print(f"  平均每个分子: {elapsed/len(test_smiles)*1000:.2f} 毫秒")

# ========== 9. 生成分子图片 ==========
print("\n9. 生成分子结构图片")
print("-" * 40)

# 创建分子图片（保存为 PNG 文件）
try:
    img = Draw.MolsToGridImage(
        [mol for _, mol in molecules],
        legends=[name for name, _ in molecules],
        molsPerRow=2,
        subImgSize=(300, 300)
    )
    img.save("molecules_grid.png")
    print("  分子网格图片已保存为: molecules_grid.png")
except Exception as e:
    print(f"  图片生成失败: {e}")
    print("  (这通常是因为缺少 PIL/Pillow，但不影响其他功能)")

print("\n" + "=" * 60)
print("RDKit 测试完成！")
print("=" * 60)