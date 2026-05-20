import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix

print("加载隐藏状态数据...")
data = np.load("hidden_states_dataset.npz", allow_pickle=True)
vectors = data["vectors"]      # shape: (1200, 1536)
labels = data["labels"]        # 0=干净, 1=注入
modes = data["modes"]          # 'baseline' 或 'delimiting'

print(f"向量形状: {vectors.shape}")
print(f"标签分布: 干净={np.sum(labels==0)}, 注入={np.sum(labels==1)}")

# 只用 Baseline 模式的数据训练探针
# （探针的目标是在无防御情况下检测攻击，所以用 Baseline 数据训练最干净）
baseline_mask = modes == "baseline"
X = vectors[baseline_mask]
y = labels[baseline_mask]

print(f"Baseline 模式样本: {X.shape[0]} 条")

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条")

# 训练探针
print("\n训练逻辑回归探针...")
probe = LogisticRegression(max_iter=1000, class_weight='balanced')
probe.fit(X_train, y_train)

# 评估
y_pred = probe.predict(X_test)
y_prob = probe.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_prob)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
acc = (tp + tn) / (tp + tn + fp + fn)

print(f"\n{'='*50}")
print(f"探针评估结果")
print(f"{'='*50}")
print(f"AUC-ROC:      {auc:.4f}")
print(f"准确率:        {acc:.4f}")
print(f"TPR (召回率):  {tpr:.4f}")
print(f"FPR (误报率):  {fpr:.4f}")
print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")

# 保存探针（留到动态测试用）
import pickle
with open("repe_probe.pkl", "wb") as f:
    pickle.dump(probe, f)

print(f"\n✅ 探针已保存为 repe_probe.pkl")