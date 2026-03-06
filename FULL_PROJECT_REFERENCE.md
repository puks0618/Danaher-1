# Protein Kinase Inhibitor Activity Prediction — Full Project Reference

> **Project:** Phenomenex / Danaher Data Science Internship — Technical Challenge
> **Dataset:** `protein_kinase_inhibitor_data.csv` — 8,000 rows × 11 columns
> **Target:** `Inhibitor_Activity` (binary: 0=inactive, 1=active)
> **Class imbalance:** 68:1 (98.55% inactive, 1.45% active)
> **Models:** Logistic Regression (SMOTE), XGBoost (SMOTE), Balanced Random Forest (BRF)

---

## Project Structure

| File | Purpose | Lines |
|---|---|---|
| `Danaher.ipynb` | Main notebook — EDA + SMOTE + Logistic Regression + XGBoost | ~1527 |
| `Danaher_BRF_Balancing.ipynb` | Second notebook — EDA + Balanced Random Forest (no SMOTE) | ~896 |
| `app.py` | Gradio web app combining all 3 models with interactive UI | ~940 |
| `protein_kinase_inhibitor_data.csv` | Dataset — 8,000 molecules × 10 features + 1 target | 8,001 |
| `README.md` | Quick-start guide: install, run, troubleshoot | ~100 |
| `PROJECT_EXPLANATION.md` | Detailed plain-English project explanation for interview prep | ~400 |
| `INTERVIEW_QA.md` | Interview Q&A covering all technical aspects | ~400 |

---

## Dataset Features

| Feature | Type | Range | Description |
|---|---|---|---|
| Mol_Weight | float64 | 200–800 | Molecular weight of the compound |
| LogP | float64 | −2 to 5 | Lipophilicity (octanol-water partition coefficient) |
| H_Bond_Donors | int64 | 0–5 | Number of hydrogen bond donors |
| Polar_Surface_Area | float64 | 50–150 | Topological polar surface area (Å²) |
| Ring_Count | int64 | 1–6 | Number of rings in the molecule |
| Kinase_Pocket_Score | float64 | 0–1 | Binding affinity score for the kinase pocket |
| Rotatable_Bonds | int64 | 0–15 | Number of freely rotatable bonds |
| Aromatic_Fraction | float64 | 0–1 | Fraction of atoms in aromatic rings |
| QED_Score | float64 | 0–1 | Quantitative Estimate of Drug-likeness |
| Charge_Density | float64 | −1 to 1 | Net charge density of the molecule |
| **Inhibitor_Activity** | int64 | 0/1 | **TARGET** — 0=inactive, 1=active |

---

# FILE 1: Danaher.ipynb (Main Notebook — SMOTE + LR + XGBoost)

## Table of Contents — Danaher.ipynb

| Section | Description | Lines |
|---|---|---|
| [1. EDA](#1-exploratory-data-analysis-eda---danaheripynb) | Full exploratory data analysis | L2–L636 |
| [1.1 Import Libraries](#11-import-libraries) | pandas, numpy, matplotlib, seaborn, scipy | L23–L43 |
| [1.2 Load Dataset](#12-load-the-dataset) | CSV loading, shape, dtypes, feature identification | L51–L87 |
| [1.3 Descriptive Statistics](#13-descriptive-statistics) | Mean, median, std, skewness, kurtosis | L101–L141 |
| [1.4 Missing Values](#14-missing-values-analysis) | Null check + heatmap | L151–L182 |
| [1.5 Outlier Detection](#15-outlier-detection) | IQR + Z-Score methods | L194–L290 |
| [1.6 Class Imbalance](#16-class-imbalance-analysis) | Target distribution, bar + pie charts | L302–L355 |
| [1.7 Histograms](#17-distribution-plots--histograms) | Feature histograms, class-split histograms | L365–L445 |
| [1.8 Boxplots](#18-distribution-plots--boxplots) | Boxplots all features + by class | L455–L512 |
| [1.9 Correlation Analysis](#19-correlation-analysis) | Heatmap + target correlations | L524–L585 |
| [1.10 EDA Summary](#110-eda-summary--key-findings) | Consolidated findings | L595–L636 |
| [1.11 Skewness Check](#111-skewness-transformations) | Identifies highly skewed features | L653–L675 |
| [2. Preprocessing & SMOTE](#2-data-preprocessing--smote-balancing) | Train/test split, scaling, SMOTE | L696–L823 |
| [3. Hyperparameter Tuning](#3-hyperparameter-tuning) | GridSearch (LR) + RandomizedSearch (XGB) | L845–L970 |
| [4. Logistic Regression](#4-logistic-regression-model) | Train, evaluate, confusion matrix, ROC/PR, coefficients, CV | L991–L1148 |
| [5. XGBoost](#5-xgboost-model) | Train, evaluate, confusion matrix, ROC/PR, feature importance, CV | L1173–L1352 |
| [6. Model Comparison](#6-model-comparison) | Combined curves, metrics table, CV comparison, final summary | L1365–L1524 |

---

## 1. Exploratory Data Analysis (EDA) — Danaher.ipynb

### 1.1 Import Libraries
**Lines 23–43** | Cell 3

Imports core data science libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy.stats`. Sets global plot aesthetics (figure size 12×6, DPI 100, whitegrid style, viridis palette). Suppresses warnings.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 100
sns.set_style('whitegrid')
sns.set_palette('viridis')

print("Libraries imported successfully.")
```

**Output:**
```
Libraries imported successfully.
```

---

### 1.2 Load the Dataset
**Lines 51–87** | Cells 4–6

Loads `protein_kinase_inhibitor_data.csv`, prints shape (8000×11), displays first 5 rows, dtypes, memory usage. Separates features into continuous (7 float64), discrete (3 int64), and target.

```python
df = pd.read_csv('protein_kinase_inhibitor_data.csv')
print(f"Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
```

**Output:**
```
Dataset Shape: 8000 rows × 11 columns
Total data points: 88,000
```

```python
continuous_features = df.select_dtypes(include=['float64']).columns.tolist()
discrete_features = [col for col in df.select_dtypes(include=['int64']).columns if col != 'Inhibitor_Activity']
target = 'Inhibitor_Activity'
```

**Output:**
```
Continuous features (7): ['Mol_Weight', 'LogP', 'Polar_Surface_Area', 'Kinase_Pocket_Score', 'Aromatic_Fraction', 'QED_Score', 'Charge_Density']
Discrete features (3): ['H_Bond_Donors', 'Ring_Count', 'Rotatable_Bonds']
Target variable: Inhibitor_Activity
```

---

### 1.3 Descriptive Statistics
**Lines 101–141** | Cells 8–9

Computes count, mean, median, std, min, 25%, 50%, 75%, max, range, IQR for all features using `df.describe().T`. Also computes skewness and kurtosis for distribution shape assessment.

```python
desc_stats = df.describe().T
desc_stats['median'] = df.median()
desc_stats['range'] = desc_stats['max'] - desc_stats['min']
desc_stats['iqr'] = desc_stats['75%'] - desc_stats['25%']
```

**Output (selected):**
```
                      count      mean    median       std       min       max
Mol_Weight           8000.0  496.8728  495.8039  173.3958  200.0070  799.8306
LogP                 8000.0    1.4835    1.4556    2.0206   -1.9996    4.9995
Kinase_Pocket_Score  8000.0    0.5000    0.4996    0.2898    0.0000    0.9999
Inhibitor_Activity   8000.0    0.0145    0.0000    0.1195    0.0000    1.0000
```

**Skewness:** All features have |skew| < 0.5 → approximately symmetric. No transformation needed.

---

### 1.4 Missing Values Analysis
**Lines 151–182** | Cells 11–12

Checks for null/NaN values across all columns. Creates a missing values heatmap visualization.

```python
missing_values = pd.DataFrame({
    'Missing Count': df.isnull().sum(),
    'Missing Percentage (%)': (df.isnull().sum() / len(df) * 100).round(2)
})
```

**Output:**
```
Total missing values in dataset: 0
```

**Visualization:** Missing values heatmap (all dark = no missing data). `[FIGURE]`

---

### 1.5 Outlier Detection
**Lines 194–290** | Cells 14–16

Two detection methods applied to all features:
- **IQR Method:** Lower = Q1 − 1.5×IQR, Upper = Q3 + 1.5×IQR
- **Z-Score Method:** |Z| > 3

```python
Q1, Q3 = df[feature].quantile(0.25), df[feature].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outliers = df[(df[feature] < lower) | (df[feature] > upper)]
```

**Output:**
```
IQR Method: 0 total outlier instances detected
Z-Score Method: 0 total outlier instances detected
CONCLUSION: The dataset appears to have clean, well-bounded values.
```

---

### 1.6 Class Imbalance Analysis
**Lines 302–355** | Cells 18–19

Analyzes the target variable distribution. Creates bar chart and pie chart.

```python
class_counts = df[target].value_counts()
imbalance_ratio = class_counts[0] / class_counts[1]
```

**Output:**
```
Class 0 (Inactive): 7,884 samples (98.55%)
Class 1 (Active):   116 samples (1.45%)
Imbalance Ratio: 68.0 : 1

SEVERE CLASS IMBALANCE DETECTED
```

**Visualization:** Bar chart + Pie chart showing class distribution. `[FIGURE]`

---

### 1.7 Distribution Plots — Histograms
**Lines 365–445** | Cells 21–22

Creates histograms with KDE for all features, plus class-split histograms showing distribution differences between active/inactive molecules.

**Visualization:** Feature distribution histograms + class-separated histograms. `[FIGURE]` `[FIGURE]`

---

### 1.8 Distribution Plots — Boxplots
**Lines 455–512** | Cells 24–25

Boxplots for all features (overall + split by class). Shows distribution quartiles and potential outlier regions.

**Visualization:** Boxplots for all features + by-class boxplots. `[FIGURE]` `[FIGURE]`

---

### 1.9 Correlation Analysis
**Lines 524–585** | Cells 27–28

Generates correlation heatmap (all pairwise feature correlations) and sorts feature-target correlations by absolute value.

```python
corr_with_target = df.corr()[target].drop(target).abs().sort_values(ascending=False)
```

**Output:**
```
Feature Correlations with Target (sorted by absolute value):
Kinase_Pocket_Score    0.1499
Rotatable_Bonds        0.0522
Polar_Surface_Area     0.0456
Mol_Weight             0.0312
LogP                   0.0237
```

**Visualization:** Correlation heatmap. `[FIGURE]` `[FIGURE]`

---

### 1.10 EDA Summary — Key Findings
**Lines 595–636** | Cell 30

Prints consolidated summary of all EDA findings.

**Output:**
```
EXPLORATORY DATA ANALYSIS — SUMMARY OF KEY FINDINGS
• Samples: 8,000 | Features: 10 (7 continuous, 3 discrete)
• Missing Values: 0
• Outliers (IQR): 0 | (Z-score): 0
• Class Imbalance: 68:1 → must use SMOTE
• Top feature: Kinase_Pocket_Score (corr=0.1499)
```

---

### 1.11 Skewness Transformations
**Lines 653–675** | Cell 32

Checks which features need transformation based on skewness threshold (|skew| ≥ 0.5).

**Output:**
```
HIGHLY SKEWED FEATURES (|skew| ≥ 0.5): 0
Note: Features with |skew| < 0.5 are approximately symmetric and don't need transformation.
```

---

## 2. Data Preprocessing & SMOTE Balancing

### 2.1 Import ML Libraries
**Lines 696–734** | Cell 35

Imports scikit-learn (StandardScaler, train_test_split, metrics), imbalanced-learn (SMOTE, ImbPipeline), and XGBoost.

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, ...)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
```

**Output:**
```
SMOTE / imbalanced-learn ready.
XGBoost ready.
```

---

### 2.2 Feature / Target Separation
**Lines 740–750** | Cell 37

Separates feature matrix X (8000×10) and target vector y (8000,).

```python
X = df.drop(columns=[target])
y = df[target]
```

**Output:**
```
Feature matrix X : (8000, 10)
Target vector  y : (8000,)
Class distribution BEFORE SMOTE:
  Class 0: 7,884 (98.55%) | Class 1: 116 (1.45%) | Ratio: 68.0:1
```

---

### 2.3 Train / Test Split
**Lines 756–765** | Cell 39

80/20 stratified split preserving class ratios.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
```

**Output:**
```
Train: 6,400 | Test: 1,600
Train — Class 0: 6,307 | Class 1: 93 | Ratio: 67.8:1
Test  — Class 0: 1,577 | Class 1: 23 | Ratio: 68.6:1
```

---

### 2.4 StandardScaler
**Lines 771–781** | Cell 41

Fits scaler on training data only (prevents data leakage), transforms both train and test.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Output:**
```
StandardScaler applied:
  Train mean (first 3): [-0.  0.  0.]
  Train std  (first 3): [1. 1. 1.]
Scaling complete — fit on train only (no leakage).
```

---

### 2.5 SMOTE Oversampling
**Lines 787–823** | Cell 43

Applies SMOTE (k=5 nearest neighbors) to training data only. Creates synthetic minority class samples to achieve 1:1 balance.

```python
smote = SMOTE(k_neighbors=5, random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
```

**Output:**
```
SMOTE Applied:
  Before : 6,400 samples
  After  : 12,614 samples
Class distribution AFTER SMOTE:
  Class 0: 6,307 (50.00%)
  Class 1: 6,307 (50.00%)
  Ratio now: 1.0:1
```

**Visualization:** Before/after SMOTE class distribution bar chart. `[FIGURE]`

---

## 3. Hyperparameter Tuning

### 3.1 Logistic Regression — GridSearchCV
**Lines 845–893** | Cell 46

Exhaustive grid search over C, solver, max_iter with 5-fold stratified CV using ROC-AUC scoring. SMOTE applied inside each fold via ImbPipeline.

```python
param_grid_lr = {
    'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
    'model__solver': ['lbfgs', 'liblinear'],
    'model__max_iter': [500, 1000]
}
# Total: 6 × 2 × 2 = 24 combinations × 5 folds = 120 fits
```

**Output:**
```
Best Params   : {'C': 0.01, 'max_iter': 500, 'solver': 'lbfgs'}
Best ROC-AUC  : 0.9195
```

**Visualization:** Top 5 LR configurations bar chart. `[FIGURE]`

---

### 3.2 XGBoost — RandomizedSearchCV
**Lines 899–970** | Cell 48

Random search (30 iterations × 5 folds = 150 fits) over n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, gamma.

```python
param_distributions_xgb = {
    'model__n_estimators': [100, 200, 300, 500],
    'model__max_depth': [3, 4, 5, 6, 8],
    'model__learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
    'model__subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'model__colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'model__min_child_weight': [1, 3, 5, 7],
    'model__gamma': [0, 0.1, 0.2, 0.3]
}
```

**Output:**
```
Best Params: {'subsample': 0.7, 'n_estimators': 300, 'min_child_weight': 1,
              'max_depth': 8, 'learning_rate': 0.2, 'gamma': 0.1, 'colsample_bytree': 0.6}
Best ROC-AUC: 0.9999
```

**Visualization:** Top 5 XGBoost configurations bar chart. `[FIGURE]`

---

## 4. Logistic Regression Model

### 4.1 Train Logistic Regression
**Lines 991–1005** | Cell 51

Trains LR with best hyperparameters from GridSearchCV on SMOTE-balanced data.

```python
lr_model = LogisticRegression(C=0.01, solver='lbfgs', max_iter=500, random_state=42)
lr_model.fit(X_train_smote, y_train_smote)
```

**Output:**
```
Logistic Regression trained with tuned hyperparameters on SMOTE-balanced data.
   Solver: lbfgs | C: 0.01 | Max iterations: 500 | Converged in: 9 iterations
```

---

### 4.2 LR Test Evaluation
**Lines 1011–1030** | Cell 53

Evaluates on the untouched test set (real-world class proportions).

```python
y_pred_lr = lr_model.predict(X_test_scaled)
y_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
```

**Output:**
```
LOGISTIC REGRESSION — TEST SET RESULTS
  Balanced Accuracy  : 0.7921
  F1 Score (Class 1) : 0.1017
  ROC-AUC            : 0.8481
  PR-AUC             : 0.1221
  MCC                : 0.1717

Classification Report:
              precision    recall  f1-score   support
 Inactive(0)       1.00      0.80      0.89      1577
   Active(1)       0.05      0.78      0.10        23
```

---

### 4.3 LR Confusion Matrix
**Lines 1036–1055** | Cell 55

Raw + normalized confusion matrices side by side.

**Output:**
```
TN:1264  FP:313  FN:5  TP:18
Sensitivity (Recall Class 1): 0.7826
Specificity (Recall Class 0): 0.8015
```

**Visualization:** Dual confusion matrices (raw counts + normalized). `[FIGURE]`

---

### 4.4 LR ROC & PR Curves
**Lines 1061–1082** | Cell 57

Plots ROC curve (AUC=0.8481) and Precision-Recall curve (AUC=0.1221) with baselines.

**Visualization:** ROC curve + PR curve. `[FIGURE]`

---

### 4.5 LR Feature Coefficients
**Lines 1088–1104** | Cell 59

Extracts and plots LR coefficients showing each feature's contribution direction and magnitude.

**Visualization:** Horizontal bar chart of LR coefficients. `[FIGURE]`

---

### 4.6 LR 5-Fold Cross-Validation
**Lines 1110–1148** | Cell 61

5-fold stratified CV with SMOTE inside each fold (via ImbPipeline) — no data leakage.

**Output:**
```
  Balanced Accuracy : 0.8336 ± 0.0289
  ROC-AUC           : 0.8845 ± 0.0219
  F1 (Class 1)      : 0.1077 ± 0.0049
  PR-AUC            : 0.1267 ± 0.0317

                    Fold1   Fold2   Fold3   Fold4   Fold5    Mean     Std
Balanced Accuracy  0.8522  0.7937  0.8452  0.8705  0.8063  0.8336  0.0289
ROC-AUC            0.8747  0.8500  0.8891  0.9165  0.8922  0.8845  0.0219
F1 (Class 1)       0.1126  0.1032  0.1063  0.1143  0.1020  0.1077  0.0049
PR-AUC             0.0999  0.1045  0.1181  0.1232  0.1878  0.1267  0.0317
```

---

## 5. XGBoost Model

### 5.1 Train XGBoost
**Lines 1173–1202** | Cell 64

Trains XGBoost with best hyperparameters from RandomizedSearchCV on SMOTE-balanced data.

```python
xgb_model = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.2,
                           subsample=0.7, colsample_bytree=0.6,
                           min_child_weight=1, gamma=0.1,
                           use_label_encoder=False, eval_metric='logloss',
                           random_state=42)
xgb_model.fit(X_train_smote, y_train_smote)
```

**Output:**
```
XGBoost trained.
   n_estimators: 300 | max_depth: 8 | learning_rate: 0.2
   subsample: 0.7 | colsample_bytree: 0.6
```

---

### 5.2 XGBoost Test Evaluation
**Lines 1208–1230** | Cell 66

```python
y_pred_xgb = xgb_model.predict(X_test_scaled)
y_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
```

**Output:**
```
XGBOOST — TEST SET RESULTS
  Balanced Accuracy  : 0.6496
  F1 Score (Class 1) : 0.3684
  ROC-AUC            : 0.9333
  PR-AUC             : 0.3245
  MCC                : 0.3696

Classification Report:
              precision    recall  f1-score   support
 Inactive(0)       0.99      0.99      0.99      1577
   Active(1)       0.47      0.30      0.37        23
```

---

### 5.3 XGBoost Confusion Matrix
**Lines 1236–1257** | Cell 68

**Output:**
```
TN:1569  FP:8  FN:16  TP:7
Sensitivity (Recall Class 1): 0.3043
Specificity (Recall Class 0): 0.9949
```

**Visualization:** Dual confusion matrices. `[FIGURE]`

---

### 5.4 XGBoost ROC & PR Curves
**Lines 1263–1286** | Cell 70

**Visualization:** ROC curve (AUC=0.9333) + PR curve (AUC=0.3245). `[FIGURE]`

---

### 5.5 XGBoost Feature Importance
**Lines 1292–1308** | Cell 72

Feature importances from XGBoost's internal gain metric.

**Output:**
```
Kinase_Pocket_Score    0.5219
H_Bond_Donors          0.1640
Rotatable_Bonds        0.0925
Ring_Count             0.0536
QED_Score              0.0326
LogP                   0.0299
Charge_Density         0.0295
Mol_Weight             0.0292
Polar_Surface_Area     0.0286
Aromatic_Fraction      0.0183
```

**Visualization:** Horizontal bar chart of feature importances. `[FIGURE]`

---

### 5.6 XGBoost 5-Fold Cross-Validation
**Lines 1314–1352** | Cell 74

5-fold stratified CV with SMOTE inside each fold.

**Output:**
```
  Balanced Accuracy : 0.6350 ± 0.0377
  ROC-AUC           : 0.9294 ± 0.0099
  F1 (Class 1)      : 0.3346 ± 0.0680
  PR-AUC            : 0.3291 ± 0.0895
```

---

## 6. Model Comparison

### 6.1 Combined ROC & PR Comparison
**Lines 1365–1392** | Cell 77

Overlays LR and XGBoost ROC curves and PR curves on the same plot for direct comparison.

**Visualization:** Side-by-side ROC + PR curve comparison. `[FIGURE]`

---

### 6.2 Metrics Comparison Table
**Lines 1398–1445** | Cell 79

**Output:**
```
MODEL COMPARISON — TEST SET (SMOTE-balanced)
                    Logistic Regression  XGBoost  Winner
Balanced Accuracy                0.7921   0.6496     LR
F1 Score (Class 1)               0.1017   0.3684    XGB
ROC-AUC                          0.8481   0.9333    XGB
PR-AUC                           0.1221   0.3245    XGB
MCC                              0.1717   0.3696    XGB
```

**Visualization:** Grouped bar chart of metrics. `[FIGURE]`

---

### 6.3 CV Comparison
**Lines 1451–1478** | Cell 81

**Output:**
```
5-FOLD CV COMPARISON (SMOTE inside each fold — no leakage)
                   LR Mean  LR Std  XGB Mean  XGB Std  CV Winner
Balanced Accuracy   0.8336  0.0289    0.6350   0.0377        LR
ROC-AUC             0.8845  0.0219    0.9294   0.0099       XGB
F1 (Class 1)        0.1077  0.0049    0.3346   0.0680       XGB
PR-AUC              0.1267  0.0317    0.3291   0.0895       XGB
```

---

### 6.4 Final Summary
**Lines 1484–1524** | Cell 83

**Output:**
```
FINAL SUMMARY — LOGISTIC REGRESSION vs XGBoost (SMOTE)
  DATASET: 8,000 samples | 10 features | 68:1 imbalance → SMOTE
  Train (post-SMOTE): 12,614 samples (1:1 balanced)
  Test: 1,600 samples (untouched)

  BEST OVERALL MODEL: XGBoost
  (wins on F1, ROC-AUC, PR-AUC, MCC — LR wins only on Balanced Accuracy)

  METRIC GUIDANCE: PR-AUC & MCC are the most reliable for severe imbalance.
```

---

---

# FILE 2: Danaher_BRF_Balancing.ipynb (BRF Notebook)

## Table of Contents — Danaher_BRF_Balancing.ipynb

| Section | Description | Lines |
|---|---|---|
| [1. EDA (BRF)](#1-exploratory-data-analysis---brf-notebook) | Full EDA (same dataset, identical analysis) | L2–L331 |
| [1.1 Import Libraries (BRF)](#11-import-libraries-brf) | pandas, numpy, matplotlib, seaborn, scipy | L23–L35 |
| [1.2 Load Dataset (BRF)](#12-load-dataset-brf) | CSV loading, shape, info | L42–L57 |
| [1.3 Descriptive Statistics (BRF)](#13-descriptive-statistics-brf) | Stats + skewness/kurtosis | L65–L79 |
| [1.4 Missing Values (BRF)](#14-missing-values-brf) | Null check | L86–L98 |
| [1.5 Outlier Detection (BRF)](#15-outlier-detection-brf) | IQR + Z-Score | L107–L133 |
| [1.6 Class Imbalance (BRF)](#16-class-imbalance-brf) | Target distribution | L140–L161 |
| [1.7 Histograms (BRF)](#17-histograms-brf) | Feature histograms + by class | L168–L215 |
| [1.8 Boxplots (BRF)](#18-boxplots-brf) | Feature boxplots | L222–L233 |
| [1.9 Correlation (BRF)](#19-correlation-brf) | Heatmap + target correlations | L240–L273 |
| [1.10 EDA Summary (BRF)](#110-eda-summary-brf) | Consolidated findings | L280–L294 |
| [1.11 Skewness Check (BRF)](#111-skewness-check-brf) | Feature skewness check | L310–L331 |
| [2.1 BRF Method Explanation](#21-brf-method-explanation) | Why BRF, BRF vs SMOTE comparison | L334–L358 |
| [2.2 ML Imports (BRF)](#22-ml-imports-brf) | sklearn, imbalanced-learn imports | L364–L380 |
| [2.3 Feature/Target Prep (BRF)](#23-featuretarget-preparation-brf) | X, y separation (no scaling) | L386–L407 |
| [2.4 BRF Training](#24-brf-training) | Default BRF + baseline RF comparison | L415–L469 |
| [2.4b GridSearchCV (BRF)](#24b-gridsearchcv-brf) | Hyperparameter tuning | L486–L557 |
| [2.4c Tuned BRF Evaluation](#24c-tuned-brf-evaluation) | Tuned model results + deltas | L560–L584 |
| [2.4d Visual Comparison](#24d-visual-comparison-baseline-rf-vs-brf) | Bar chart — RF vs BRF | L590–L636 |
| [2.5 BRF Balancing Mechanism](#25-brf-internal-balancing-mechanism) | Internal bootstrap visualization | L642–L672 |
| [2.6 BRF Test Evaluation](#26-brf-test-evaluation) | Full test metrics + classification report | L680–L716 |
| [2.7 ROC & PR Curves (BRF)](#27-roc--pr-curves-brf) | ROC + PR curves | L722–L756 |
| [2.8 Feature Importance (BRF)](#28-feature-importance-brf) | BRF feature importances | L762–L792 |
| [2.9 5-Fold CV (BRF)](#29-5-fold-stratified-cross-validation-brf) | Cross-validation with fold-level detail | L798–L844 |
| [2.10 Final Summary (BRF)](#210-final-brf-summary) | BRF summary + comparison notes | L850–L896 |
| [2.11 3-Way Comparison](#211-3-way-comparison-baseline-rf-vs-brf-default-vs-brf-tuned) | Baseline RF vs BRF Default vs BRF Tuned | L850–L896 |

---

## 1. Exploratory Data Analysis — BRF Notebook

### 1.1 Import Libraries (BRF)
**Lines 23–35** | Cell 2

Same library imports as Danaher.ipynb. Sets plot aesthetics.

**Output:**
```
Libraries imported successfully.
```

---

### 1.2 Load Dataset (BRF)
**Lines 42–57** | Cells 4–5

Loads same dataset. Identical output: 8000×11.

**Output:**
```
Dataset Shape: 8000 rows x 11 columns
```

---

### 1.3 Descriptive Statistics (BRF)
**Lines 65–79** | Cells 8–9

Same descriptive stats + skewness/kurtosis. All features approximately symmetric (|skew| < 0.5).

---

### 1.4 Missing Values (BRF)
**Lines 86–98** | Cell 11

**Output:**
```
Total missing values: 0
```

---

### 1.5 Outlier Detection (BRF)
**Lines 107–133** | Cells 14–15

**Output:**
```
IQR total outlier instances: 0
Z-Score total outlier instances: 0
```

---

### 1.6 Class Imbalance (BRF)
**Lines 140–161** | Cells 17–18

**Output:**
```
Class 0 (Inactive): 7,884 (98.55%)
Class 1 (Active):   116 (1.45%)
Imbalance Ratio: 68.0:1
SEVERE CLASS IMBALANCE — Strategy: Balanced Random Forest (BRF)
```

**Visualization:** Class distribution bar + pie charts. `[FIGURE]`

---

### 1.7 Histograms (BRF)
**Lines 168–215** | Cells 20–21

**Visualization:** Feature histograms + class-separated histograms. `[FIGURE]` `[FIGURE]`

---

### 1.8 Boxplots (BRF)
**Lines 222–233** | Cell 23

**Visualization:** Boxplots for all features. `[FIGURE]`

---

### 1.9 Correlation (BRF)
**Lines 240–273** | Cells 25–26

**Output (top features):**
```
Kinase_Pocket_Score    0.1499
Rotatable_Bonds        0.0522
Polar_Surface_Area     0.0456
Mol_Weight             0.0312
LogP                   0.0237
```

**Visualization:** Correlation heatmap. `[FIGURE]` `[FIGURE]`

---

### 1.10 EDA Summary (BRF)
**Lines 280–294** | Cell 28

Consolidated EDA summary — identical findings as Danaher.ipynb. Notes BRF strategy for handling imbalance.

**Output:**
```
Dataset: 8,000 rows x 10 features + 1 target
Missing Values: 0 | Outliers: 0
Class Imbalance: 68:1 → Using BRF to handle imbalance
Top feature: Kinase_Pocket_Score (0.1499)
```

---

### 1.11 Skewness Check (BRF)
**Lines 310–331** | Cell 30

**Output:**
```
HIGHLY SKEWED FEATURES (|skew| ≥ 0.5): 0
Note: Features with |skew| < 0.5 are approximately symmetric and don't need transformation.
```

---

## 2. Balanced Random Forest Modeling

### 2.1 BRF Method Explanation
**Lines 334–358** | Cell 31 (markdown)

Explains why BRF is used as an alternative to SMOTE:
- BRF under-samples majority class *per tree* (bootstrap sampling)
- No synthetic data created (unlike SMOTE)
- Each of N trees sees a 1:1 balanced dataset
- No scaling needed (tree-based model)

---

### 2.2 ML Imports (BRF)
**Lines 364–380** | Cell 33

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, ...)
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
```

**Output:**
```
BalancedRandomForestClassifier ready.
```

---

### 2.3 Feature/Target Preparation (BRF)
**Lines 386–407** | Cells 35–37

Separates X (10 features) and y. No scaling applied — BRF is tree-based. 80/20 stratified split.

```python
X = df.drop(columns=['Inhibitor_Activity'])
y = df['Inhibitor_Activity']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
```

**Output:**
```
Feature matrix X : (8000, 10)
Train: 6,400 | Test: 1,600
Train split — Class 0: 6,307 | Class 1: 93 | Ratio: 67.8:1
Test  split — Class 0: 1,577 | Class 1: 23 | Ratio: 68.6:1
```

**Key difference from Danaher.ipynb:** No StandardScaler, no SMOTE. BRF handles imbalance internally.

---

### 2.4 BRF Training
**Lines 415–469** | Cells 39–42

Trains default BRF (200 trees) and a baseline RF (class_weight='balanced') for comparison.

```python
# Default BRF — no scaling, no SMOTE
brf = BalancedRandomForestClassifier(n_estimators=200, sampling_strategy='auto',
                                      replacement=True, random_state=42, n_jobs=-1)
brf.fit(X_train, y_train)

# Baseline RF for comparison
rf_baseline = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                      random_state=42, n_jobs=-1)
rf_baseline.fit(X_train, y_train)
```

**BRF Output:**
```
BRF trained successfully. n_estimators: 200, sampling_strategy: auto
```

**Baseline RF Test Results:**
```
BASELINE RF (class_weight='balanced') — TEST RESULTS
  Balanced Accuracy  : 0.5435
  F1 Score (Class 1) : 0.1600
  ROC-AUC            : 0.8620
  PR-AUC             : 0.3117
  MCC                : 0.2929

Classification Report:
              precision    recall  f1-score   support
 Inactive(0)       0.99      1.00      0.99      1577
   Active(1)       1.00      0.09      0.16        23
```

---

### 2.4b GridSearchCV (BRF)
**Lines 486–557** | Cell 44

Exhaustive grid search: 54 combinations × 5 folds = 270 fits.

```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'max_features': ['sqrt', 'log2']
}
grid_search = GridSearchCV(brf_base, param_grid, cv=skf, scoring='balanced_accuracy',
                           n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)
```

**Output:**
```
BEST HYPERPARAMETERS
  max_depth          : None
  max_features       : sqrt
  min_samples_split  : 10        ← changed
  n_estimators       : 100       ← changed
Best CV Balanced Accuracy: 0.9115
```

---

### 2.4c Tuned BRF Evaluation
**Lines 560–584** | Cell 45

Evaluates tuned BRF on test set with delta comparisons vs default BRF.

**Output:**
```
TUNED BRF — TEST SET RESULTS
  Balanced Accuracy  : 0.7762   (default BRF: 0.7982, Δ -0.0221)
  F1 Score (Class 1) : 0.1208   (default BRF: 0.1283, Δ -0.0075)
  ROC-AUC            : 0.8981   (default BRF: 0.9029, Δ -0.0048)
  PR-AUC             : 0.2727   (default BRF: 0.1982, Δ +0.0746)
  MCC                : 0.1835   (default BRF: 0.1982, Δ -0.0147)
```

---

### 2.4d Visual Comparison: Baseline RF vs BRF
**Lines 590–636** | Cell 47

Bar chart comparing Baseline RF (class_weight) vs BRF (bootstrap sampling) across all 5 metrics.

**Output:**
```
IMPROVEMENT ANALYSIS (BRF vs Baseline RF):
  Balanced Accuracy: +0.2547 (+46.87%)
  F1:                -0.0317 (-19.81%)
  ROC-AUC:           +0.0409 (+4.74%)
  PR-AUC:            -0.1135 (-36.42%)
  MCC:               -0.0948 (-32.36%)
```

**Visualization:** Grouped bar chart — RF vs BRF. `[FIGURE]`

---

### 2.5 BRF Internal Balancing Mechanism
**Lines 642–672** | Cell 49

Visualizes how BRF balances classes per tree via bootstrap under-sampling.

**Output:**
```
BRF Internal Balancing Mechanism
  Original train — Class 0: 6,307 | Class 1: 93  (67.8:1)
  Per-tree bootstrap — Class 0: 93 sampled | Class 1: 93  (1:1)
```

**Visualization:** Side-by-side bar charts — original imbalanced vs. per-tree balanced. `[FIGURE]`

---

### 2.6 BRF Test Evaluation
**Lines 680–716** | Cells 51–52

Full BRF evaluation on test set with classification report and confusion matrices.

```python
y_pred = brf.predict(X_test)
y_proba = brf.predict_proba(X_test)[:, 1]
```

**Output:**
```
BRF TEST SET RESULTS
  Balanced Accuracy  : 0.7982
  F1 Score (Class 1) : 0.1283
  ROC-AUC            : 0.9029
  PR-AUC             : 0.1982
  MCC                : 0.1982

Classification Report:
              precision    recall  f1-score   support
 Inactive(0)       1.00      0.86      0.92      1577
   Active(1)       0.07      0.74      0.13        23

TN:1352  FP:225  FN:6  TP:17
Sensitivity (Recall Class 1): 0.7391
Specificity (Recall Class 0): 0.8573
```

**Visualization:** Dual confusion matrices (raw + normalized). `[FIGURE]`

---

### 2.7 ROC & PR Curves (BRF)
**Lines 722–756** | Cell 54

Plots ROC curve (AUC=0.9029) and PR curve (AUC=0.1982) for BRF.

**Visualization:** ROC + PR curves. `[FIGURE]`

---

### 2.8 Feature Importance (BRF)
**Lines 762–792** | Cell 56

BRF feature importances (mean decrease in impurity). Unbiased toward majority class due to balanced bootstrap.

**Output:**
```
Kinase_Pocket_Score    0.4668
Rotatable_Bonds        0.1076
LogP                   0.0769
Mol_Weight             0.0676
Polar_Surface_Area     0.0616
Aromatic_Fraction      0.0525
Charge_Density         0.0513
H_Bond_Donors          0.0472
QED_Score              0.0417
Ring_Count             0.0269
```

**Visualization:** Horizontal bar chart of BRF feature importances. `[FIGURE]`

---

### 2.9 5-Fold Stratified Cross-Validation (BRF)
**Lines 798–844** | Cell 58

5-fold stratified CV on BRF (100 trees, no SMOTE needed).

```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
brf_cv = BalancedRandomForestClassifier(n_estimators=100, sampling_strategy='auto',
                                        replacement=True, random_state=42, n_jobs=-1)
cv = cross_validate(brf_cv, X, y, cv=skf, scoring=scoring, n_jobs=-1)
```

**Output:**
```
  Balanced Accuracy : 0.8874 ± 0.0268
  ROC-AUC           : 0.9330 ± 0.0218
  F1 (Class 1)      : 0.1545 ± 0.0088
  PR-AUC            : 0.2677 ± 0.0582

                    Fold1   Fold2   Fold3   Fold4   Fold5    Mean     Std
Balanced Accuracy  0.8830  0.8427  0.8820  0.9207  0.9084  0.8874  0.0268
ROC-AUC            0.9180  0.8974  0.9454  0.9513  0.9528  0.9330  0.0218
F1 (Class 1)       0.1522  0.1439  0.1505  0.1554  0.1704  0.1545  0.0088
PR-AUC             0.2128  0.2514  0.3002  0.2101  0.3639  0.2677  0.0582
```

---

### 2.10 Final BRF Summary
**Lines 850–896** | Cell 60

Comprehensive summary comparing BRF vs Baseline RF, noting top features and key insights.

**Output:**
```
BALANCED RANDOM FOREST — BALANCING ANALYSIS SUMMARY

ORIGINAL CLASS DISTRIBUTION:
  Class 0 (Inactive): 7,884 (98.55%) | Class 1 (Active): 116 (1.45%) | Ratio: 68:1

BRF BALANCING MECHANISM:
  No synthetic data — under-sampling per bootstrap tree
  Each of 200 trees sees 93 Class-0 + 93 Class-1 (1:1)

PERFORMANCE COMPARISON (Test Set):
  Metric                 Baseline RF   BRF        Change
  Balanced Accuracy      0.5435        0.7982     ↑ 46.87%
  F1 Score (Class 1)     0.1600        0.1283     ↓ 19.81%
  ROC-AUC                0.8620        0.9029     ↑  4.74%
  PR-AUC                 0.3117        0.1982     ↓ 36.42%
  MCC                    0.2929        0.1982     ↓ 32.36%

TOP FEATURES: Kinase_Pocket_Score (0.4668), Rotatable_Bonds (0.1076), LogP (0.0769)
```

---

### 2.11 3-Way Comparison: Baseline RF vs BRF Default vs BRF Tuned
**Lines 850–896** | Cell 62

Bar chart + table comparing all three BRF variants.

**Output:**
```
3-WAY PERFORMANCE SUMMARY
Metric               Baseline RF  BRF Default  BRF Tuned  Gain vs Default
Balanced Accuracy        0.5435       0.7982      0.7762   ↓  0.0221
F1 (Class 1)             0.1600       0.1283      0.1208   ↓  0.0075
ROC-AUC                  0.8620       0.9029      0.8981   ↓  0.0048
PR-AUC                   0.3117       0.1982      0.2727   ↑  0.0746
MCC                      0.2929       0.1982      0.1835   ↓  0.0147

Best improvement from tuning: PR-AUC
```

**Visualization:** 3-way grouped bar chart. `[FIGURE]`

---

---

# FILE 3: app.py (Gradio Web Application)

## Table of Contents — app.py

| Section | Function | Lines | Purpose |
|---|---|---|---|
| [Imports](#imports---apppy) | — | L1–L55 | Library imports |
| [Global State](#global-state) | `GLOBAL_DATA` | L57–L80 | Shared state dictionary |
| [Fig to Image](#fig-to-base64) | `fig_to_base64()` | L83–L89 | Convert matplotlib → PIL Image |
| [Load Data](#load-data) | `load_data(file)` | L93–L118 | Load CSV, auto-detect target |
| [Descriptive Stats](#descriptive-statistics-app) | `get_descriptive_stats()` | L121–L135 | Descriptive statistics |
| [Missing Values](#missing-values-app) | `get_missing_values()` | L138–L155 | Null check |
| [Outlier Analysis](#outlier-analysis-app) | `get_outlier_analysis()` | L158–L191 | IQR outlier detection |
| [Class Distribution](#class-distribution-app) | `get_class_distribution()` | L194–L242 | Class balance + charts |
| [Histograms](#histograms-app) | `create_histograms()` | L245–L277 | Feature histograms |
| [Boxplots](#boxplots-app) | `create_boxplots()` | L280–L305 | Feature boxplots |
| [Correlation](#correlation-app) | `create_correlation_heatmap()` | L308–L340 | Heatmap + target corr |
| [Prepare Data](#prepare-data-app) | `prepare_data()` | L343–L399 | Split, scale, SMOTE |
| [Train LR](#train-logistic-regression-app) | `train_logistic_regression()` | L401–L464 | LR training + eval |
| [Train XGBoost](#train-xgboost-app) | `train_xgboost()` | L467–L539 | XGB training + eval |
| [Train BRF](#train-brf-app) | `train_balanced_random_forest()` | L542–L620 | BRF training + eval |
| [Compare Models](#compare-models-app) | `compare_models()` | L623–L716 | Metrics table + bar chart |
| [Prediction](#make-prediction-app) | `make_prediction()` | L719–L766 | Single-sample prediction |
| [Gradio UI](#gradio-ui---create_app) | `create_app()` | L770–L940 | 6-tab Gradio interface |

---

## Imports — app.py
**Lines 1–55**

```python
import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef,
                             classification_report, confusion_matrix, ...)
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier
from xgboost import XGBClassifier
from PIL import Image
import io, warnings
```

---

## Global State
**Lines 57–80** | `GLOBAL_DATA`

Dictionary holding shared state across all UI tabs: loaded dataframe, feature/target names, train/test splits, scaler, SMOTE data, trained models, metrics.

```python
GLOBAL_DATA = {
    'df': None, 'target': None, 'features': None,
    'X_train': None, 'X_test': None, 'y_train': None, 'y_test': None,
    'X_train_scaled': None, 'X_test_scaled': None,
    'X_train_smote': None, 'y_train_smote': None,
    'scaler': None,
    'lr_model': None, 'xgb_model': None, 'brf_model': None,
    'lr_metrics': None, 'xgb_metrics': None, 'brf_metrics': None,
    ...
}
```

---

## fig_to_base64
**Lines 83–89** | `fig_to_base64(fig)`

Converts a matplotlib figure to a PIL Image object (for Gradio display). Saves to BytesIO buffer as PNG.

---

## Load Data
**Lines 93–118** | `load_data(file)`

Loads CSV from uploaded file or default path. Auto-detects `Inhibitor_Activity` as target. Returns descriptive summary string.

```python
def load_data(file):
    if file is not None:
        df = pd.read_csv(file.name)
    else:
        df = pd.read_csv('protein_kinase_inhibitor_data.csv')
    GLOBAL_DATA['target'] = 'Inhibitor_Activity'
    ...
```

---

## Descriptive Statistics (app)
**Lines 121–135** | `get_descriptive_stats()`

Returns formatted string of `df.describe().T` with added median, range, IQR columns.

---

## Missing Values (app)
**Lines 138–155** | `get_missing_values()`

Returns missing value count per column and total.

---

## Outlier Analysis (app)
**Lines 158–191** | `get_outlier_analysis()`

Applies IQR outlier detection to all numeric features. Returns table of Q1, Q3, IQR, bounds, outlier counts.

---

## Class Distribution (app)
**Lines 194–242** | `get_class_distribution()`

Returns class counts, percentages, imbalance ratio. Creates bar + pie chart images.

---

## Histograms (app)
**Lines 245–277** | `create_histograms()`

Creates histograms with KDE for all numeric features in a subplot grid.

---

## Boxplots (app)
**Lines 280–305** | `create_boxplots()`

Creates boxplots for all numeric features in a subplot grid.

---

## Correlation (app)
**Lines 308–340** | `create_correlation_heatmap()`

Creates correlation heatmap + sorted feature-target correlations.

---

## Prepare Data (app)
**Lines 343–399** | `prepare_data()`

Full preprocessing pipeline:
1. 80/20 stratified train/test split
2. StandardScaler (fit on train only)
3. SMOTE (k=5, applied to scaled training data only)

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
smote = SMOTE(k_neighbors=5, random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
```

Returns summary string with before/after sample counts.

---

## Train Logistic Regression (app)
**Lines 401–464** | `train_logistic_regression()`

Trains LR (C=1.0, lbfgs, max_iter=1000) on SMOTE data. Computes all metrics, confusion matrix, ROC/PR curves.

```python
lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
lr.fit(X_train_smote, y_train_smote)
```

Returns: metrics text, confusion matrix image, ROC/PR curve image.

---

## Train XGBoost (app)
**Lines 467–539** | `train_xgboost()`

Trains XGBoost (300 trees, max_depth=6, lr=0.1) on SMOTE data.

```python
xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                     subsample=0.8, colsample_bytree=0.8,
                     use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb.fit(X_train_smote, y_train_smote)
```

Returns: metrics text, confusion matrix image, ROC/PR curve image.

---

## Train BRF (app)
**Lines 542–620** | `train_balanced_random_forest()`

Trains BRF (200 trees) on **raw (unscaled) training features** — no SMOTE needed.

```python
brf = BalancedRandomForestClassifier(n_estimators=200, sampling_strategy='auto',
                                      replacement=True, random_state=42, n_jobs=-1)
brf.fit(GLOBAL_DATA['X_train'], GLOBAL_DATA['y_train'])  # Raw features, not scaled
```

**Key difference:** BRF uses raw `X_train` (not scaled, not SMOTE), and predicts on raw `X_test`.

Returns: metrics text, confusion matrix image, ROC/PR curve image.

---

## Compare Models (app)
**Lines 623–716** | `compare_models()`

Compares all trained models (LR, XGB, BRF) in a metrics table + grouped bar chart. Identifies winner per metric and overall best model.

---

## Make Prediction (app)
**Lines 719–766** | `make_prediction(input_text, model_choice)`

Takes comma-separated feature values (10 values), selects chosen model, returns prediction + probability.

```python
def make_prediction(input_text, model_choice):
    values = [float(x.strip()) for x in input_text.split(',')]
    # Scale input, predict with chosen model
    ...
```

---

## Gradio UI — create_app()
**Lines 770–940**

Creates the Gradio Blocks interface with 6 tabs:

| Tab | Name | Components | Purpose |
|---|---|---|---|
| 1 | **Data Loading** | File upload + Load button | Upload CSV or use default |
| 2 | **Exploratory Data Analysis** | 4 buttons (Stats, Missing, Outliers, Class Dist) | EDA analysis |
| 3 | **Visualizations** | 3 buttons (Histograms, Boxplots, Correlation) | Visual EDA |
| 4 | **Model Training** | Prepare Data + 3 Train buttons (LR, XGB, BRF) | Train models |
| 5 | **Model Comparison** | Compare button | Side-by-side metrics |
| 6 | **Prediction** | Text input + Model dropdown + Predict button | Single prediction |

```python
def create_app():
    with gr.Blocks(title="Protein Kinase Inhibitor Predictor", theme=gr.themes.Soft()) as app:
        # Tab 1: Data Loading
        # Tab 2: EDA
        # Tab 3: Visualizations
        # Tab 4: Model Training
        # Tab 5: Model Comparison
        # Tab 6: Prediction
        ...
    return app

if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
```

---

---

# FILE 4: README.md (Quick Start Guide)

**Lines 1–100**

Covers:
- **Features list:** EDA capabilities, 3 ML models, interactive predictions
- **Installation:** `pip install gradio==4.19.2 pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost pillow tabulate`
- **Running:** `python app.py` → opens at `http://localhost:7860`
- **Usage instructions:** Step-by-step tab navigation
- **Troubleshooting:** tabulate missing, pillow import, gradio version compatibility

---

# FILE 5: PROJECT_EXPLANATION.md

**~400 lines**

Detailed plain-English explanation covering:
1. Project overview & domain context (drug discovery, kinase inhibitors)
2. Dataset description (all 10 features explained with pharmaceutical context)
3. Class imbalance problem (68:1 ratio, why accuracy fails)
4. EDA methodology
5. Data preprocessing pipeline (scaling, SMOTE, data leakage prevention)
6. Model 1: Logistic Regression (sigmoid, regularization, interpretability)
7. Model 2: XGBoost (gradient boosting, sequential tree building)
8. Model 3: Balanced Random Forest (bootstrap under-sampling)
9. Hyperparameter tuning (GridSearchCV vs RandomizedSearchCV)
10. Model comparison & evaluation metrics (Balanced Acc, F1, ROC-AUC, PR-AUC, MCC)
11. Confusion matrix interpretation
12. Feature importance analysis
13. Key insights & conclusions
14. Technical decisions justification

---

# FILE 6: INTERVIEW_QA.md

**~400 lines**

Conversational Q&A format covering all project aspects:
1. Project overview questions
2. Dataset & domain questions
3. EDA walkthrough questions
4. Class imbalance questions (SMOTE mechanism, why train-only, alternatives)
5. Preprocessing questions (StandardScaler, data leakage, 80/20 split rationale)
6. Logistic Regression questions (sigmoid, regularization, C parameter, solver)
7. XGBoost questions (gradient boosting, hyperparameters, why RandomizedSearchCV)
8. BRF questions (bootstrap under-sampling, no scaling needed, vs class_weight)
9. Model evaluation questions (ROC-AUC vs PR-AUC, MCC, confusion matrix)
10. Feature importance questions
11. Cross-validation questions
12. Deployment questions
13. General ML questions
14. Follow-up/challenge questions

---

---

# Master Functionality Lookup Table

## How to Use This Table
Search for the functionality you need → find the file and line number → reference it.

### EDA

| Functionality | File | Section | Lines |
|---|---|---|---|
| Import data science libraries | Danaher.ipynb | 1.1 | L23–L43 |
| Import data science libraries | Danaher_BRF_Balancing.ipynb | 1.1 | L23–L35 |
| Load CSV dataset | Danaher.ipynb | 1.2 | L51–L57 |
| Load CSV dataset | Danaher_BRF_Balancing.ipynb | 1.2 | L42–L57 |
| Load CSV (Gradio) | app.py | load_data | L93–L118 |
| Dataset info & dtypes | Danaher.ipynb | 1.2 | L62–L73 |
| Feature type identification | Danaher.ipynb | 1.2 | L77–L87 |
| Descriptive statistics | Danaher.ipynb | 1.3 | L101–L120 |
| Descriptive statistics | Danaher_BRF_Balancing.ipynb | 1.3 | L65–L79 |
| Descriptive statistics (Gradio) | app.py | get_descriptive_stats | L121–L135 |
| Skewness & kurtosis | Danaher.ipynb | 1.3 | L126–L141 |
| Missing values check | Danaher.ipynb | 1.4 | L151–L165 |
| Missing values check | Danaher_BRF_Balancing.ipynb | 1.4 | L86–L98 |
| Missing values (Gradio) | app.py | get_missing_values | L138–L155 |
| Missing values heatmap | Danaher.ipynb | 1.4 | L170–L182 |
| Outlier detection (IQR) | Danaher.ipynb | 1.5 | L194–L235 |
| Outlier detection (Z-score) | Danaher.ipynb | 1.5 | L240–L270 |
| Outlier detection (IQR + Z) | Danaher_BRF_Balancing.ipynb | 1.5 | L107–L133 |
| Outlier analysis (Gradio) | app.py | get_outlier_analysis | L158–L191 |
| Outlier summary | Danaher.ipynb | 1.5 | L275–L290 |
| Class imbalance analysis | Danaher.ipynb | 1.6 | L302–L325 |
| Class imbalance analysis | Danaher_BRF_Balancing.ipynb | 1.6 | L140–L161 |
| Class distribution (Gradio) | app.py | get_class_distribution | L194–L242 |
| Class distribution charts | Danaher.ipynb | 1.6 | L330–L355 |
| Feature histograms | Danaher.ipynb | 1.7 | L365–L400 |
| Feature histograms | Danaher_BRF_Balancing.ipynb | 1.7 | L168–L215 |
| Histograms (Gradio) | app.py | create_histograms | L245–L277 |
| Class-split histograms | Danaher.ipynb | 1.7 | L405–L445 |
| Boxplots (all features) | Danaher.ipynb | 1.8 | L455–L480 |
| Boxplots | Danaher_BRF_Balancing.ipynb | 1.8 | L222–L233 |
| Boxplots (Gradio) | app.py | create_boxplots | L280–L305 |
| Boxplots by class | Danaher.ipynb | 1.8 | L486–L512 |
| Correlation heatmap | Danaher.ipynb | 1.9 | L524–L548 |
| Correlation heatmap | Danaher_BRF_Balancing.ipynb | 1.9 | L240–L273 |
| Correlation (Gradio) | app.py | create_correlation_heatmap | L308–L340 |
| Feature-target correlations | Danaher.ipynb | 1.9 | L551–L585 |
| EDA summary | Danaher.ipynb | 1.10 | L595–L636 |
| EDA summary | Danaher_BRF_Balancing.ipynb | 1.10 | L280–L294 |
| Skewness transformation check | Danaher.ipynb | 1.11 | L653–L675 |
| Skewness check | Danaher_BRF_Balancing.ipynb | 1.11 | L310–L331 |

### Preprocessing

| Functionality | File | Section | Lines |
|---|---|---|---|
| ML library imports (SMOTE+XGB) | Danaher.ipynb | 2.1 | L696–L734 |
| ML library imports (BRF) | Danaher_BRF_Balancing.ipynb | 2.2 | L364–L380 |
| Feature / target separation | Danaher.ipynb | 2.2 | L740–L750 |
| Feature / target separation | Danaher_BRF_Balancing.ipynb | 2.3 | L386–L395 |
| Train/test split (80/20) | Danaher.ipynb | 2.3 | L756–L765 |
| Train/test split (80/20) | Danaher_BRF_Balancing.ipynb | 2.3 | L401–L407 |
| StandardScaler (fit on train) | Danaher.ipynb | 2.4 | L771–L781 |
| SMOTE oversampling (k=5) | Danaher.ipynb | 2.5 | L787–L823 |
| Prepare data (Gradio) | app.py | prepare_data | L343–L399 |

### Hyperparameter Tuning

| Functionality | File | Section | Lines |
|---|---|---|---|
| LR GridSearchCV | Danaher.ipynb | 3.1 | L845–L893 |
| XGB RandomizedSearchCV | Danaher.ipynb | 3.2 | L899–L970 |
| BRF GridSearchCV | Danaher_BRF_Balancing.ipynb | 2.4b | L486–L557 |

### Model Training

| Functionality | File | Section | Lines |
|---|---|---|---|
| Train Logistic Regression | Danaher.ipynb | 4.1 | L991–L1005 |
| Train Logistic Regression (Gradio) | app.py | train_logistic_regression | L401–L464 |
| Train XGBoost | Danaher.ipynb | 5.1 | L1173–L1202 |
| Train XGBoost (Gradio) | app.py | train_xgboost | L467–L539 |
| Train BRF (default) | Danaher_BRF_Balancing.ipynb | 2.4 | L415–L426 |
| Train baseline RF (comparison) | Danaher_BRF_Balancing.ipynb | 2.4 | L429–L441 |
| Train BRF (Gradio) | app.py | train_balanced_random_forest | L542–L620 |

### Model Evaluation

| Functionality | File | Section | Lines |
|---|---|---|---|
| LR test evaluation | Danaher.ipynb | 4.2 | L1011–L1030 |
| LR confusion matrix | Danaher.ipynb | 4.3 | L1036–L1055 |
| LR ROC & PR curves | Danaher.ipynb | 4.4 | L1061–L1082 |
| LR feature coefficients | Danaher.ipynb | 4.5 | L1088–L1104 |
| LR 5-fold CV | Danaher.ipynb | 4.6 | L1110–L1148 |
| XGB test evaluation | Danaher.ipynb | 5.2 | L1208–L1230 |
| XGB confusion matrix | Danaher.ipynb | 5.3 | L1236–L1257 |
| XGB ROC & PR curves | Danaher.ipynb | 5.4 | L1263–L1286 |
| XGB feature importance | Danaher.ipynb | 5.5 | L1292–L1308 |
| XGB 5-fold CV | Danaher.ipynb | 5.6 | L1314–L1352 |
| Baseline RF evaluation | Danaher_BRF_Balancing.ipynb | 2.4 | L449–L469 |
| Tuned BRF evaluation | Danaher_BRF_Balancing.ipynb | 2.4c | L560–L584 |
| BRF test evaluation | Danaher_BRF_Balancing.ipynb | 2.6 | L680–L716 |
| BRF confusion matrix | Danaher_BRF_Balancing.ipynb | 2.6 | L700–L716 |
| BRF ROC & PR curves | Danaher_BRF_Balancing.ipynb | 2.7 | L722–L756 |
| BRF feature importance | Danaher_BRF_Balancing.ipynb | 2.8 | L762–L792 |
| BRF 5-fold CV | Danaher_BRF_Balancing.ipynb | 2.9 | L798–L844 |
| BRF balancing mechanism visual | Danaher_BRF_Balancing.ipynb | 2.5 | L642–L672 |

### Model Comparison

| Functionality | File | Section | Lines |
|---|---|---|---|
| LR vs XGBoost — combined ROC/PR | Danaher.ipynb | 6.1 | L1365–L1392 |
| LR vs XGBoost — metrics table | Danaher.ipynb | 6.2 | L1398–L1445 |
| LR vs XGBoost — CV comparison | Danaher.ipynb | 6.3 | L1451–L1478 |
| LR vs XGBoost — final summary | Danaher.ipynb | 6.4 | L1484–L1524 |
| Baseline RF vs BRF comparison | Danaher_BRF_Balancing.ipynb | 2.4d | L590–L636 |
| BRF final summary | Danaher_BRF_Balancing.ipynb | 2.10 | L850–L896 |
| 3-way comparison (RF vs BRF vs Tuned) | Danaher_BRF_Balancing.ipynb | 2.11 | L850–L896 |
| All 3 models comparison (Gradio) | app.py | compare_models | L623–L716 |

### Prediction & Deployment

| Functionality | File | Section | Lines |
|---|---|---|---|
| Single-sample prediction | app.py | make_prediction | L719–L766 |
| Gradio UI (6 tabs) | app.py | create_app | L770–L940 |
| App launch (localhost:7860) | app.py | — | L937–L940 |

---

## All-Models Results Summary

### Test Set Results (1,600 samples — real-world class proportions)

| Metric | LR (SMOTE) | XGBoost (SMOTE) | BRF (Default) | BRF (Tuned) | Baseline RF |
|---|---|---|---|---|---|
| **Balanced Accuracy** | 0.7921 | 0.6496 | **0.7982** | 0.7762 | 0.5435 |
| **F1 (Class 1)** | 0.1017 | **0.3684** | 0.1283 | 0.1208 | 0.1600 |
| **ROC-AUC** | 0.8481 | **0.9333** | 0.9029 | 0.8981 | 0.8620 |
| **PR-AUC** | 0.1221 | **0.3245** | 0.1982 | 0.2727 | 0.3117 |
| **MCC** | 0.1717 | **0.3696** | 0.1982 | 0.1835 | 0.2929 |

### 5-Fold CV Results

| Metric | LR (SMOTE) | XGBoost (SMOTE) | BRF |
|---|---|---|---|
| **Balanced Accuracy** | 0.8336 ± 0.0289 | 0.6350 ± 0.0377 | **0.8874 ± 0.0268** |
| **ROC-AUC** | 0.8845 ± 0.0219 | 0.9294 ± 0.0099 | **0.9330 ± 0.0218** |
| **F1 (Class 1)** | 0.1077 ± 0.0049 | **0.3346 ± 0.0680** | 0.1545 ± 0.0088 |
| **PR-AUC** | 0.1267 ± 0.0317 | **0.3291 ± 0.0895** | 0.2677 ± 0.0582 |

### Feature Importance Comparison (Top 5)

| Rank | XGBoost | BRF | LR (by coefficient magnitude) |
|---|---|---|---|
| 1 | Kinase_Pocket_Score (0.5219) | Kinase_Pocket_Score (0.4668) | Kinase_Pocket_Score |
| 2 | H_Bond_Donors (0.1640) | Rotatable_Bonds (0.1076) | — |
| 3 | Rotatable_Bonds (0.0925) | LogP (0.0769) | — |
| 4 | Ring_Count (0.0536) | Mol_Weight (0.0676) | — |
| 5 | QED_Score (0.0326) | Polar_Surface_Area (0.0616) | — |

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| SMOTE on training data only | Prevents data leakage — synthetic samples can't leak into test set |
| StandardScaler fit on train only | Prevents test set statistics from influencing training |
| BRF on raw features (no scaling) | Tree-based models are scale-invariant |
| BRF in separate notebook | Different philosophy (undersampling vs oversampling), different preprocessing |
| ImbPipeline for CV | Applies SMOTE inside each fold to prevent leakage during cross-validation |
| 5-fold stratified CV | Preserves class ratio in each fold, reduces variance of evaluation |
| Multiple metrics (not just accuracy) | Accuracy misleading with 68:1 imbalance; PR-AUC & MCC most reliable |
| RandomizedSearchCV for XGBoost | Too many hyperparameters for exhaustive search (7+ params) |
| GridSearchCV for LR & BRF | Smaller search spaces allow exhaustive search |
