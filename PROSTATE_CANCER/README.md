# Prostate Cancer Diagnosis Prediction using Machine Learning

Artificial Intelligence (Machine Learning) group project. This repository applies
supervised machine learning classification algorithms to a dataset of prostate
cell nucleus measurements in order to predict whether a diagnosis is
**Malignant (M)** or **Benign (B)**.



## Dataset

`Prostate_Cancer.csv` — sourced from [Kaggle](https://www.kaggle.com/) — contains
100 patient records with 8 numeric features describing cell nucleus morphology,
plus a `diagnosis_result` label (`M` = Malignant, `B` = Benign).

| Feature | Description |
|---|---|
| `radius` | Mean distance from the center to points on the perimeter of the cell nucleus |
| `texture` | Standard deviation of gray-scale intensity values |
| `perimeter` | Perimeter of the nucleus |
| `area` | Area of the nucleus |
| `smoothness` | Local variation in radius lengths |
| `compactness` | perimeter² / area − 1.0 |
| `symmetry` | Symmetry of the nucleus shape |
| `fractal_dimension` | "Coastline approximation" − 1 |

Class balance: 62 Malignant, 38 Benign. 

## Approach

1. Encode target (`M` → 1, `B` → 0).
2. Standardize the 8 numeric features (`StandardScaler`).
3. Stratified 75/25 train/test split.
4. Train and compare three classifiers:
   - Logistic Regression
   - Random Forest (200 trees)
   - SVM (RBF kernel)
5. Evaluate with accuracy, precision, recall, F1-score, and 5-fold stratified
   cross-validation.
6. Visualize class balance, feature correlations, model comparison,
   confusion matrix, feature importance, and ROC curves.

## Results

| Model | Accuracy | Precision | Recall | F1-score | 5-fold CV Acc. |
|---|---|---|---|---|---|
| Logistic Regression | 0.840 | 0.824 | 0.933 | 0.875 | 0.860 ± 0.037 |
| **Random Forest** | **0.880** | **0.875** | **0.933** | **0.903** | 0.850 ± 0.055 |
| SVM (RBF) | 0.760 | 0.800 | 0.800 | 0.800 | 0.850 ± 0.000 |

**Random Forest** was the best-performing model. Nucleus size-related features
(`area`, `perimeter`, `radius`) were the strongest predictors of malignancy.

Full write-up, methodology, and discussion are in
[`report/ML_Project_Report.docx`](report/ML_Project_Report.docx).

## Project Structure

```
prostate-cancer-ml/
├── Prostate_Cancer.csv        # dataset
├── analysis.py                 # full training / evaluation / plotting pipeline
├── requirements.txt
├── README.md
├── report/
│   └── ML_Project_Report.docx  # full written report
└── outputs/                    # generated charts + results (created on run)
    ├── class_dist.png
    ├── corr_heatmap.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── feature_importance.png
    ├── roc_curves.png
    └── results_summary.json
```

## How to Run

```bash
git clone https://github.com/<your-username>/prostate-cancer-ml.git
cd prostate-cancer-ml
pip install -r requirements.txt
python analysis.py
```


