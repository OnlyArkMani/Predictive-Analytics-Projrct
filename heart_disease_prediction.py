import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, roc_auc_score,
    roc_curve
)

# ---------- 1. Setup ----------
base_dir = r"C:\Projects\PA"
fig_dir = os.path.join(base_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

# ---------- 2. Load Dataset ----------
print("Loading dataset...")
url = "https://raw.githubusercontent.com/furkantolgayuce/Heart-Disease-UCI/master/heart.csv"
df = pd.read_csv(url)
print("Dataset loaded successfully!")
print(df.head())

# ---------- 3. Basic Info ----------
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# ---------- 4. Exploratory Data Analysis ----------
plt.figure(figsize=(6,4))
sns.countplot(x="target", data=df)
plt.title("Target Distribution (0 = No Disease, 1 = Disease)")
plt.savefig(os.path.join(fig_dir, "target_distribution.png"))
plt.close()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(fig_dir, "correlation_heatmap.png"))
plt.close()

# ---------- 5. Data Splitting ----------
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 6. Feature Scaling ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- 7. Model 1: Logistic Regression ----------
print("\nTraining Logistic Regression...")
log_reg = LogisticRegression(max_iter=200, solver='liblinear')
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)
y_prob_lr = log_reg.predict_proba(X_test_scaled)[:,1]

# Metrics
acc_lr = accuracy_score(y_test, y_pred_lr)
roc_lr = roc_auc_score(y_test, y_prob_lr)
print("\n=== Logistic Regression Results ===")
print("Accuracy:", round(acc_lr,3))
print("ROC-AUC:", round(roc_lr,3))
print(classification_report(y_test, y_pred_lr))

# Confusion Matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(fig_dir, "cm_logistic.png"))
plt.close()

# ROC Curve
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={roc_lr:.3f})", color="green")

# ---------- 8. Model 2: Random Forest ----------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:,1]

# Metrics
acc_rf = accuracy_score(y_test, y_pred_rf)
roc_rf = roc_auc_score(y_test, y_prob_rf)
print("\n=== Random Forest Results ===")
print("Accuracy:", round(acc_rf,3))
print("ROC-AUC:", round(roc_rf,3))
print(classification_report(y_test, y_pred_rf))

# Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(fig_dir, "cm_randomforest.png"))
plt.close()

# ROC Curve (add to same plot)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={roc_rf:.3f})", color="blue")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.savefig(os.path.join(fig_dir, "roc_comparison.png"))
plt.close()

# ---------- 9. Feature Importance (Random Forest) ----------
importances = rf.feature_importances_
feat_importances = pd.Series(importances, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', color='skyblue')
plt.title("Top 10 Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "feature_importance_rf.png"))
plt.close()

# ---------- 10. Comparison Summary ----------
print("\n======================================")
print("Model Comparison Summary")
print("======================================")
print(f"Logistic Regression: Accuracy = {acc_lr:.3f}, ROC-AUC = {roc_lr:.3f}")
print(f"Random Forest:       Accuracy = {acc_rf:.3f}, ROC-AUC = {roc_rf:.3f}")

if acc_rf > acc_lr:
    print("\n✅ Random Forest performs better overall.")
else:
    print("\n✅ Logistic Regression performs better overall.")

print(f"\nFigures saved to: {fig_dir}")
print("\nRun complete! You can now insert outputs & graphs into your Word report.")
