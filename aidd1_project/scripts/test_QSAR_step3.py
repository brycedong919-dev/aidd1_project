"""
QSAR完整流程 - 第3步：模型构建与评估
使用随机森林、PLS等多种算法建立QSAR模型
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from xgboost import XGBRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（避免绘图乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
print("="*60)
print("📂 加载准备好的数据")
print("="*60)

train_data = pd.read_csv('qsar_training_data.csv')
test_data = pd.read_csv('qsar_test_data.csv')

# 分离特征和目标变量
X_train = train_data.drop('Toxicity', axis=1)
y_train = train_data['Toxicity']
X_test = test_data.drop('Toxicity', axis=1)
y_test = test_data['Toxicity']

print(f"✅ 数据加载成功")
print(f"   训练集: {X_train.shape[0]} 个分子, {X_train.shape[1]} 个特征")
print(f"   测试集: {X_test.shape[0]} 个分子, {X_test.shape[1]} 个特征")
print(f"   训练集毒性范围: [{y_train.min():.2f}, {y_train.max():.2f}]")
print(f"   测试集毒性范围: [{y_test.min():.2f}, {y_test.max():.2f}]")

# ========== 1. 定义多个QSAR模型 ==========
print("\n" + "="*60)
print("🎯 定义要比较的模型")
print("="*60)

# 定义模型字典
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'PLS Regression': PLSRegression(n_components=10),
    'SVM (RBF)': SVR(kernel='rbf', C=1.0, epsilon=0.1),
    'KNN': KNeighborsRegressor(n_neighbors=5, weights='distance'),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, silent=True)
}

print("待比较的模型:")
for name in models.keys():
    print(f"   - {name}")

# ========== 2. 训练并评估模型 ==========
print("\n" + "="*60)
print("🏋️ 模型训练与评估")
print("="*60)

# 存储结果
results = []
predictions = {}

# 5折交叉验证
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n正在训练: {name}...")
    
    # 训练模型
    model.fit(X_train, y_train)
    
    # 训练集预测
    y_train_pred = model.predict(X_train)
    train_r2 = r2_score(y_train, y_train_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    
    # 测试集预测
    y_test_pred = model.predict(X_test)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # 交叉验证
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='r2')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
    except:
        cv_mean = np.nan
        cv_std = np.nan
    
    # 存储结果
    results.append({
        'Model': name,
        'Train R²': train_r2,
        'Test R²': test_r2,
        'Train MAE': train_mae,
        'Test MAE': test_mae,
        'Train RMSE': train_rmse,
        'Test RMSE': test_rmse,
        'CV R² (mean)': cv_mean,
        'CV R² (std)': cv_std
    })
    
    predictions[name] = y_test_pred
    
    # 打印结果
    print(f"   训练集 R²: {train_r2:.3f}, MAE: {train_mae:.3f}, RMSE: {train_rmse:.3f}")
    print(f"   测试集 R²: {test_r2:.3f}, MAE: {test_mae:.3f}, RMSE: {test_rmse:.3f}")
    if not np.isnan(cv_mean):
        print(f"   交叉验证 R²: {cv_mean:.3f} ± {cv_std:.3f}")

# 转换为DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Test R²', ascending=False)

print("\n" + "="*40)
print("📊 模型性能汇总")
print("="*40)
print(results_df.to_string(index=False))

# ========== 3. 可视化模型性能对比 ==========
print("\n" + "="*60)
print("📈 可视化模型性能对比")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 图1：R²对比（训练集 vs 测试集）
ax = axes[0, 0]
x = np.arange(len(results_df))
width = 0.35
ax.bar(x - width/2, results_df['Train R²'], width, label='Training Set', alpha=0.8)
ax.bar(x + width/2, results_df['Test R²'], width, label='Test Set', alpha=0.8)
ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('R² Score', fontsize=11)
ax.set_title('Model Performance: R² Comparison', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend()
ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='R² = 0.7')

# 图2：RMSE对比
ax = axes[0, 1]
ax.bar(x - width/2, results_df['Train RMSE'], width, label='Training Set', alpha=0.8)
ax.bar(x + width/2, results_df['Test RMSE'], width, label='Test Set', alpha=0.8)
ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('RMSE', fontsize=11)
ax.set_title('Model Performance: RMSE Comparison', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend()

# 图3：预测值 vs 实测值散点图（最佳模型）
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]
y_test_pred_best = predictions[best_model_name]

ax = axes[1, 0]
ax.scatter(y_test, y_test_pred_best, alpha=0.6, edgecolors='k', linewidth=0.5)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('实测毒性值', fontsize=11)
ax.set_ylabel('预测毒性值', fontsize=11)
ax.set_title(f'最佳模型: {best_model_name}\n测试集 R² = {results_df.iloc[0]["Test R²"]:.3f}', fontsize=12)
ax.legend()
ax.grid(alpha=0.3)

# 添加R²和RMSE文本
text = f"R² = {results_df.iloc[0]['Test R²']:.3f}\nRMSE = {results_df.iloc[0]['Test RMSE']:.3f}\nMAE = {results_df.iloc[0]['Test MAE']:.3f}"
ax.text(0.05, 0.95, text, transform=ax.transAxes, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 图4：残差分布（最佳模型）
residuals = y_test - y_test_pred_best
ax = axes[1, 1]
ax.scatter(y_test_pred_best, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
ax.axhline(y=0, color='r', linestyle='--', lw=2)
ax.set_xlabel('预测值', fontsize=11)
ax.set_ylabel('残差', fontsize=11)
ax.set_title('残差分析 (最佳模型)', fontsize=12)
ax.grid(alpha=0.3)

# 添加残差统计
ax.text(0.05, 0.95, f'残差均值: {residuals.mean():.3f}\n残差标准差: {residuals.std():.3f}', 
        transform=ax.transAxes, verticalalignment='top', 
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('03_model_comparison.png', dpi=150)
print("✅ 模型对比图已保存: 03_model_comparison.png")
plt.show()

# ========== 4. 超参数优化 ==========
print("\n" + "="*60)
print("🔧 超参数优化（最佳模型）")
print("="*60)

# 选择最佳模型进行优化
best_model_name = results_df.iloc[0]['Model']
print(f"正在优化模型: {best_model_name}")

if best_model_name == 'Random Forest':
    # 随机森林超参数网格
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    
elif best_model_name == 'XGBoost':
    # XGBoost超参数网格
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1, 0.3],
        'subsample': [0.8, 1.0]
    }
    base_model = XGBRegressor(random_state=42, silent=True)
    
elif best_model_name == 'SVM (RBF)':
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'epsilon': [0.01, 0.1, 0.5],
        'gamma': ['scale', 'auto', 0.1, 1]
    }
    base_model = SVR(kernel='rbf')
    
elif best_model_name == 'PLS Regression':
    param_grid = {
        'n_components': [5, 10, 15, 20, 25, 30]
    }
    base_model = PLSRegression()
    
else:  # KNN
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'p': [1, 2]  # 1:曼哈顿距离, 2:欧氏距离
    }
    base_model = KNeighborsRegressor()

# 网格搜索
print("正在进行网格搜索（可能需要几分钟）...")
grid_search = GridSearchCV(
    base_model, param_grid, 
    cv=5, scoring='r2', 
    n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)

print(f"\n✅ 最佳参数: {grid_search.best_params_}")
print(f"   最佳交叉验证 R²: {grid_search.best_score_:.3f}")

# 使用最佳参数重新训练
best_model_optimized = grid_search.best_estimator_
best_model_optimized.fit(X_train, y_train)

# 评估优化后的模型
y_train_pred_opt = best_model_optimized.predict(X_train)
y_test_pred_opt = best_model_optimized.predict(X_test)

train_r2_opt = r2_score(y_train, y_train_pred_opt)
test_r2_opt = r2_score(y_test, y_test_pred_opt)
test_mae_opt = mean_absolute_error(y_test, y_test_pred_opt)
test_rmse_opt = np.sqrt(mean_squared_error(y_test, y_test_pred_opt))

print(f"\n优化后模型性能:")
print(f"   训练集 R²: {train_r2_opt:.3f}")
print(f"   测试集 R²: {test_r2_opt:.3f} (优化前: {results_df.iloc[0]['Test R²']:.3f})")
print(f"   测试集 MAE: {test_mae_opt:.3f}")
print(f"   测试集 RMSE: {test_rmse_opt:.3f}")

# 性能提升
improvement = test_r2_opt - results_df.iloc[0]['Test R²']
print(f"   R² 提升: {improvement:.3f}")

# ========== 5. 特征重要性分析 ==========
print("\n" + "="*60)
print("🎯 特征重要性分析")
print("="*60)

# 检查最佳模型是否支持特征重要性
if hasattr(best_model_optimized, 'feature_importances_'):
    # 获取特征重要性
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model_optimized.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    print("\nTop 20 重要特征:")
    print(feature_importance.to_string(index=False))
    
    # 可视化特征重要性
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 水平条形图
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
    ax.barh(range(len(feature_importance)), feature_importance['importance'], color=colors)
    ax.set_yticks(range(len(feature_importance)))
    ax.set_yticklabels(feature_importance['feature'])
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.set_ylabel('Descriptors', fontsize=11)
    ax.set_title('Top 20 Most Important Molecular Descriptors', fontsize=12)
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('03_feature_importance.png', dpi=150)
    print("\n✅ 特征重要性图已保存: 03_feature_importance.png")
    plt.show()
    
else:
    print("当前最佳模型不支持特征重要性分析")
    print("建议使用随机森林或XGBoost以获得更好的可解释性")

# ========== 6. 保存最终模型 ==========
print("\n" + "="*60)
print("💾 保存最终模型")
print("="*60)

# 保存优化后的最佳模型
model_filename = f'qsar_best_model_{best_model_name.lower().replace(" ", "_")}.pkl'
joblib.dump(best_model_optimized, model_filename)
print(f"✅ 最佳模型已保存: {model_filename}")

# 保存模型性能报告
performance_report = f"""
================================================================================
QSAR模型最终报告
================================================================================

数据集信息:
- 训练集大小: {X_train.shape[0]} 个分子
- 测试集大小: {X_test.shape[0]} 个分子
- 描述符数量: {X_train.shape[1]} 个

最佳模型: {best_model_name} (优化后)

模型性能:
- 训练集 R²: {train_r2_opt:.3f}
- 测试集 R²: {test_r2_opt:.3f}
- 测试集 MAE: {test_mae_opt:.3f}
- 测试集 RMSE: {test_rmse_opt:.3f}

优化参数: {grid_search.best_params_}

模型评估标准:
- R² > 0.7: 良好
- R² > 0.8: 优秀
- R² > 0.9: 卓越

================================================================================
"""

# 保存报告
with open('qsar_model_report.txt', 'w') as f:
    f.write(performance_report)

print("✅ 模型报告已保存: qsar_model_report.txt")
print(performance_report)

# ========== 7. 模型应用示例 ==========
print("\n" + "="*60)
print("🔮 模型应用：预测新分子毒性")
print("="*60)

def predict_toxicity(smiles_list, model, scaler):
    """
    预测新分子的毒性值
    """
    from rdkit import Chem
    from mordred import Calculator, descriptors
    
    # 转换为RDKit分子
    mols = []
    valid_smiles = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mols.append(mol)
            valid_smiles.append(smiles)
        else:
            print(f"警告: 无效SMILES: {smiles}")
    
    if len(mols) == 0:
        return None
    
    # 计算Mordred描述符
    calc = Calculator(descriptors, ignore_3D=True)
    df_desc = calc.pandas(mols)
    
    # 确保列匹配（用0填充缺失列）
    for col in X_train.columns:
        if col not in df_desc.columns:
            df_desc[col] = 0
    
    # 只保留训练集使用的列
    df_desc = df_desc[X_train.columns]
    
    # 标准化
    X_scaled = scaler.transform(df_desc)
    
    # 预测
    predictions = model.predict(X_scaled)
    
    return predictions

# 示例：预测几个新分子的毒性
new_molecules = [
    'CCCCCCCCCCCC',  # 十二烷（长链烷烃）
    'c1ccc(Cl)cc1Cl', # 1,2-二氯苯
    'CCOCCOCCOCCO'    # 四乙二醇单甲醚
]

print("预测新分子毒性:")
print("-"*40)

try:
    # 加载标准化器
    scaler = joblib.load('feature_scaler.pkl')
    
    # 预测
    predictions = predict_toxicity(new_molecules, best_model_optimized, scaler)
    
    if predictions is not None:
        for smiles, pred in zip(new_molecules, predictions):
            print(f"SMILES: {smiles}")
            print(f"预测毒性值: {pred:.3f}")
            print(f"毒性等级: {'高' if pred > 3 else '中' if pred > 1.5 else '低'}")
            print("-"*40)
    else:
        print("预测失败，请检查SMILES格式")
        
except Exception as e:
    print(f"预测时出错: {e}")
    print("请确保Mordred已正确安装")

print("\n" + "="*60)
print("✅ QSAR全流程完成！")
print("="*60)
print("""
生成的文件总结:
1. qsar_processed_data.csv - 预处理后的数据
2. qsar_training_data.csv - 训练集（标准化后）
3. qsar_test_data.csv - 测试集（标准化后）
4. feature_scaler.pkl - 标准化器
5. qsar_best_model_*.pkl - 最佳QSAR模型
6. qsar_model_report.txt - 模型性能报告
7. 03_model_comparison.png - 模型对比图
8. 03_feature_importance.png - 特征重要性图
""")

