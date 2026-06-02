#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tox21 毒性预测示例 - 使用随机森林 + RDKit 分子指纹
无需 DGL，只依赖 RDKit 和 scikit-learn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

import deepchem as dc
from rdkit import Chem
from rdkit.Chem import AllChem

print("=" * 60)
print("Tox21 毒性预测 - 随机森林 + ECFP 分子指纹")
print("=" * 60)

# ========== 1. 加载数据 ==========
print("\n1. 加载 Tox21 数据集...")
print("-" * 40)

# 使用基础的分子指纹特征化器
featurizer = dc.feat.CircularFingerprint(size=2048)

tasks, datasets, transformers = dc.molnet.load_tox21(
    featurizer=featurizer,
    splitter='random',
    reload=True
)

train_dataset, valid_dataset, test_dataset = datasets

print(f"  任务列表 ({len(tasks)} 个毒性类型):")
for i, task in enumerate(tasks[:6]):
    print(f"    - {task}")
if len(tasks) > 6:
    print(f"    ... 共 {len(tasks)} 个任务")

print(f"\n  训练集大小: {len(train_dataset)} 个分子")
print(f"  验证集大小: {len(valid_dataset)} 个分子")
print(f"  测试集大小: {len(test_dataset)} 个分子")
print(f"  分子指纹维度: {train_dataset.X.shape[1]}")

# ========== 2. 准备训练数据 ==========
print("\n2. 准备训练数据...")
print("-" * 40)

# 获取特征和标签
X_train = train_dataset.X
y_train = train_dataset.y

X_valid = valid_dataset.X
y_valid = valid_dataset.y

X_test = test_dataset.X
y_test = test_dataset.y

# 处理缺失值 (-1 表示缺失)，用 0 填充
y_train = np.where(y_train == -1, 0, y_train)
y_valid = np.where(y_valid == -1, 0, y_valid)
y_test = np.where(y_test == -1, 0, y_test)

print(f"  训练集特征形状: {X_train.shape}")
print(f"  训练集标签形状: {y_train.shape}")

# ========== 3. 训练模型（为每个任务训练一个分类器）==========
print("\n3. 训练随机森林模型...")
print("-" * 40)

models = {}
scores = {}

for i, task in enumerate(tasks):
    print(f"  训练任务 {i+1}/{len(tasks)}: {task}")
    
    # 获取该任务的标签
    y_task_train = y_train[:, i]
    y_task_valid = y_valid[:, i]
    
    # 检查是否有正样本
    if np.sum(y_task_train) > 0:
        # 创建并训练随机森林
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        rf.fit(X_train, y_task_train)
        models[task] = rf
        
        # 验证集评估
        y_pred_valid = rf.predict_proba(X_valid)[:, 1]
        auc = roc_auc_score(y_task_valid, y_pred_valid)
        scores[task] = auc
        print(f"      验证集 AUC: {auc:.4f}")
    else:
        print(f"      跳过: 无正样本")
        scores[task] = 0.0

# ========== 4. 测试集评估 ==========
print("\n4. 测试集评估...")
print("-" * 40)

test_scores = []
for i, task in enumerate(tasks):
    if task in models:
        rf = models[task]
        y_pred_test = rf.predict_proba(X_test)[:, 1]
        y_task_test = y_test[:, i]
        auc = roc_auc_score(y_task_test, y_pred_test)
        test_scores.append(auc)
        print(f"  {task}: AUC = {auc:.4f}")

avg_auc = np.mean(test_scores)
print(f"\n  平均 ROC-AUC: {avg_auc:.4f}")

# ========== 5. 可视化结果 ==========
print("\n5. 生成可视化图表...")
print("-" * 40)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 图1: 各任务 AUC 条形图
ax1 = axes[0]
tasks_with_score = [t for t in tasks if t in models and scores[t] > 0]
scores_list = [scores[t] for t in tasks_with_score]
colors = ['green' if s >= 0.7 else 'orange' if s >= 0.6 else 'red' for s in scores_list]
bars = ax1.barh(tasks_with_score, scores_list, color=colors)
ax1.set_xlabel('ROC-AUC', fontsize=12)
ax1.set_title('验证集各任务性能', fontsize=14)
ax1.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)
ax1.axvline(x=0.7, color='green', linestyle='--', alpha=0.5, label='Good (≥0.7)')
ax1.axvline(x=0.6, color='orange', linestyle='--', alpha=0.5, label='Moderate (≥0.6)')
ax1.legend(fontsize=10)

# 添加数值标签
for bar, score in zip(bars, scores_list):
    ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{score:.3f}', va='center', fontsize=9)

# 图2: 预测分布示例（以第一个任务为例）
ax2 = axes[1]
first_task = tasks_with_score[0] if tasks_with_score else tasks[0]
if first_task in models:
    y_pred = models[first_task].predict_proba(X_test)[:, 1]
    y_true = y_test[:, tasks.index(first_task)]
    
    # 分为有毒和无毒两组
    toxic_probs = y_pred[y_true == 1]
    non_toxic_probs = y_pred[y_true == 0]
    
    ax2.hist([non_toxic_probs, toxic_probs], bins=30, alpha=0.7, 
             label=['无毒', '有毒'], color=['blue', 'red'])
    ax2.set_xlabel('预测毒性概率', fontsize=12)
    ax2.set_ylabel('频次', fontsize=12)
    ax2.set_title(f'{first_task} 预测概率分布', fontsize=14)
    ax2.legend(fontsize=10)

plt.tight_layout()
plt.savefig('tox21_rf_results.png', dpi=150, bbox_inches='tight')
print("  结果图表已保存为: tox21_rf_results.png")

# ========== 6. 对新分子进行预测 ==========
print("\n6. 对新分子进行毒性预测...")
print("-" * 40)

# 示例分子
test_smiles = [
    ("阿司匹林", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    ("布洛芬", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
    ("对乙酰氨基酚", "CC(=O)NC1=CC=C(C=C1)O"),
    ("咖啡因", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("乙醇", "CCO"),
]

print("\n  预测结果 (毒性概率，>0.5 表示有潜在毒性):")
print(f"{'分子':<12}", end="")
for task in list(models.keys())[:5]:
    print(f"{task[:18]:<18}", end="")
print()

for name, smi in test_smiles:
    # 计算分子指纹
    mol = Chem.MolFromSmiles(smi)
    if mol:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fp_array = np.array(fp).reshape(1, -1)
        
        print(f"{name:<12}", end="")
        for task in list(models.keys())[:5]:
            prob = models[task].predict_proba(fp_array)[0, 1]
            marker = "🔴" if prob >= 0.5 else "🟢"
            print(f"{prob:.3f}{marker:<14}", end="")
        print()
    else:
        print(f"{name:<12} 无效分子")

# ========== 7. 保存模型 ==========
print("\n7. 保存模型...")
print("-" * 40)

import joblib
joblib.dump(models, 'tox21_rf_models.joblib')
print("  模型已保存为: tox21_rf_models.joblib")

print("\n" + "=" * 60)
print("✅ Tox21 毒性预测完成！")
print("=" * 60)

print("\n📊 性能总结:")
print(f"  - 平均 ROC-AUC (验证集): {np.mean(scores_list):.4f}")
print(f"  - 平均 ROC-AUC (测试集): {avg_auc:.4f}")
if len(test_scores) > 0:
    best_idx = np.argmax(test_scores)
    print(f"  - 最佳任务: {tasks_with_score[best_idx]} ({test_scores[best_idx]:.4f})")

print(f"\n📁 生成的文件:")
print(f"  - 模型文件: tox21_rf_models.joblib")
print(f"  - 结果图表: tox21_rf_results.png")