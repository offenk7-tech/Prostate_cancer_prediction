

import os
import json
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

warnings.filterwarnings('ignore')
np.random.seed(42)

# ---------------------------------------------------------------- paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Prostate_Cancer.csv')
OUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)


def out(filename):
    return os.path.join(OUT_DIR, filename)


# ------------------------------------------------------------ load data ---
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(df['diagnosis_result'].value_counts())
print("Missing values per column:")
print(df.isnull().sum())

# Encode target: M=1 (Malignant), B=0 (Benign)
df['target'] = df['diagnosis_result'].map({'M': 1, 'B': 0})

feature_cols = [
    'radius', 'texture', 'perimeter', 'area',
    'smoothness', 'compactness', 'symmetry', 'fractal_dimension',
]
X = df[feature_cols]
y = df['target']

# ------------------------------------------------------ train/test split --
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --------------------------------------------------------------- models ---
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    cv_scores = cross_val_score(
        model, StandardScaler().fit_transform(X), y,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
    )

    results[name] = {
        'model': model,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'y_pred': y_pred,
    }

    print(f"\n{name}")
    print(f"  Test Accuracy: {acc:.3f}  Precision: {prec:.3f}  Recall: {rec:.3f}  F1: {f1:.3f}")
    print(f"  5-fold CV accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

best_name = max(results, key=lambda k: results[k]['f1'])
print(f"\nBest model by F1-score: {best_name}")

# ------------------------------------------------- Plot 1: class balance --
fig, ax = plt.subplots(figsize=(5, 4))
df['diagnosis_result'].value_counts().plot(kind='bar', ax=ax, color=['#4C72B0', '#DD8452'])
ax.set_title('Class Distribution')
ax.set_xlabel('Diagnosis (M=Malignant, B=Benign)')
ax.set_ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(out('class_dist.png'), dpi=150)
plt.close()

# --------------------------------------------- Plot 2: correlation heatmap
fig, ax = plt.subplots(figsize=(6, 5))
corr = X.corr()
im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(feature_cols)))
ax.set_yticks(range(len(feature_cols)))
ax.set_xticklabels(feature_cols, rotation=45, ha='right')
ax.set_yticklabels(feature_cols)
for i in range(len(feature_cols)):
    for j in range(len(feature_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', fontsize=7)
plt.colorbar(im)
ax.set_title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(out('corr_heatmap.png'), dpi=150)
plt.close()

# ------------------------------------------- Plot 3: model comparison bar -
fig, ax = plt.subplots(figsize=(6, 4))
names = list(results.keys())
accs = [results[n]['accuracy'] for n in names]
f1s = [results[n]['f1'] for n in names]
x = np.arange(len(names))
w = 0.35
ax.bar(x - w / 2, accs, w, label='Accuracy', color='#4C72B0')
ax.bar(x + w / 2, f1s, w, label='F1-score', color='#DD8452')
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha='right')
ax.set_ylim(0, 1)
ax.legend()
ax.set_title('Model Performance Comparison (Test Set)')
plt.tight_layout()
plt.savefig(out('model_comparison.png'), dpi=150)
plt.close()

# --------------------------------- Plot 4: confusion matrix (best model) --
cm = confusion_matrix(y_test, results[best_name]['y_pred'])
fig, ax = plt.subplots(figsize=(4, 4))
im = ax.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=14,
                 color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Benign', 'Malignant']); ax.set_yticklabels(['Benign', 'Malignant'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix - {best_name}')
plt.tight_layout()
plt.savefig(out('confusion_matrix.png'), dpi=150)
plt.close()

# --------------------------------- Plot 5: feature importance (RF) --------
rf = results['Random Forest']['model']
importances = rf.feature_importances_
idx = np.argsort(importances)[::-1]
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(range(len(feature_cols)), importances[idx], color='#55A868')
ax.set_xticks(range(len(feature_cols)))
ax.set_xticklabels([feature_cols[i] for i in idx], rotation=45, ha='right')
ax.set_title('Random Forest Feature Importance')
plt.tight_layout()
plt.savefig(out('feature_importance.png'), dpi=150)
plt.close()

# --------------------------------------------------- Plot 6: ROC curves ---
fig, ax = plt.subplots(figsize=(5, 5))
for name, model in models.items():
    y_prob = model.predict_proba(X_test_s)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.2f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(out('roc_curves.png'), dpi=150)
plt.close()

print("\nAll plots saved to ./outputs/")
print("\nClassification report for best model:")
print(classification_report(y_test, results[best_name]['y_pred'], target_names=['Benign', 'Malignant']))

# ------------------------------------------------------------- save json --
summary = {name: {k: v for k, v in r.items() if k not in ('model', 'y_pred')} for name, r in results.items()}
summary['best_model'] = best_name
with open(out('results_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, default=float)

print(f"\nBest model: {best_name}")
