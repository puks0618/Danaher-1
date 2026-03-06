"""
Protein Kinase Inhibitor Activity Prediction — Gradio GUI
Combines EDA, SMOTE + Logistic Regression/XGBoost, and Balanced Random Forest approaches.
"""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import Counter
import warnings
import io
import base64
from PIL import Image

warnings.filterwarnings('ignore')

# ============================================================
# ML Libraries
# ============================================================
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score,
    matthews_corrcoef, f1_score, balanced_accuracy_score,
    roc_curve
)

# Imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.ensemble import BalancedRandomForestClassifier
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    print("imbalanced-learn not installed. Run: pip install imbalanced-learn")

# XGBoost (optional)
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except (ImportError, Exception):
    XGB_AVAILABLE = False
    print("XGBoost not available")

# Set plot style
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100
sns.set_style('whitegrid')

# ============================================================
# Global state
# ============================================================
GLOBAL_DATA = {
    'df': None,
    'X_train': None, 'X_test': None,
    'y_train': None, 'y_test': None,
    'X_train_scaled': None, 'X_test_scaled': None,
    'X_train_smote': None, 'y_train_smote': None,
    'scaler': None,
    'lr_model': None,
    'xgb_model': None,
    'brf_model': None,
    'target': 'Inhibitor_Activity',
    'features': []
}


def fig_to_base64(fig):
    """Convert matplotlib figure to PIL Image for Gradio."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


# ============================================================
# DATA LOADING
# ============================================================
def load_data(file):
    """Load CSV data from file upload or use default dataset."""
    if file is None:
        # Try to load default dataset
        try:
            df = pd.read_csv('protein_kinase_inhibitor_data.csv')
            msg = "Loaded default dataset: protein_kinase_inhibitor_data.csv"
        except FileNotFoundError:
            return None, " Please upload a CSV file or ensure 'protein_kinase_inhibitor_data.csv' exists."
    else:
        df = pd.read_csv(file.name)
        msg = f"Loaded uploaded file: {file.name}"
    
    GLOBAL_DATA['df'] = df
    
    # Auto-detect target and features
    if 'Inhibitor_Activity' in df.columns:
        GLOBAL_DATA['target'] = 'Inhibitor_Activity'
    else:
        # Use last column as target
        GLOBAL_DATA['target'] = df.columns[-1]
    
    GLOBAL_DATA['features'] = [c for c in df.columns if c != GLOBAL_DATA['target']]
    
    info = f"{msg}\n\n"
    info += f"**Dataset Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns\n\n"
    info += f"**Target Variable:** {GLOBAL_DATA['target']}\n\n"
    info += f"**Features:** {len(GLOBAL_DATA['features'])}\n\n"
    info += f"**Feature Names:**\n{', '.join(GLOBAL_DATA['features'])}\n"
    
    return df.head(), info


# ============================================================
# EDA FUNCTIONS
# ============================================================
def get_descriptive_stats():
    """Return descriptive statistics."""
    df = GLOBAL_DATA['df']
    if df is None:
        return "Please load data first."
    
    desc = df.describe().T
    desc['median'] = df.median()
    desc['range'] = desc['max'] - desc['min']
    desc['iqr'] = desc['75%'] - desc['25%']
    desc = desc[['count', 'mean', 'median', 'std', 'min', '25%', '50%', '75%', 'max', 'range', 'iqr']]
    
    return desc.round(4).to_markdown()


def get_missing_values():
    """Check for missing values."""
    df = GLOBAL_DATA['df']
    if df is None:
        return " Please load data first."
    
    missing = pd.DataFrame({
        'Missing Count': df.isnull().sum(),
        'Missing %': (df.isnull().sum() / len(df) * 100).round(2)
    })
    
    total = df.isnull().sum().sum()
    result = f"**Total Missing Values:** {total}\n\n"
    if total == 0:
        result += " No missing values detected. Dataset is complete.\n\n"
    
    result += missing.to_markdown()
    return result


def get_outlier_analysis():
    """Detect outliers using IQR and Z-score methods."""
    df = GLOBAL_DATA['df']
    if df is None:
        return " Please load data first."
    
    features = GLOBAL_DATA['features']
    
    # IQR method
    outlier_summary = []
    for col in features:
        if df[col].dtype in ['float64', 'int64']:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            cnt = ((df[col] < lower) | (df[col] > upper)).sum()
            outlier_summary.append({
                'Feature': col,
                'IQR': round(IQR, 4),
                'Outlier Count': cnt,
                'Outlier %': round(cnt / len(df) * 100, 2)
            })
    
    outlier_df = pd.DataFrame(outlier_summary)
    total_outliers = outlier_df['Outlier Count'].sum()
    
    result = f"**IQR Method - Total Outlier Instances:** {total_outliers}\n\n"
    result += outlier_df.to_markdown(index=False)
    
    return result


def get_class_distribution():
    """Analyze class distribution."""
    df = GLOBAL_DATA['df']
    target = GLOBAL_DATA['target']
    
    if df is None:
        return " Please load data first.", None
    
    class_counts = df[target].value_counts()
    class_pct = df[target].value_counts(normalize=True) * 100
    
    if len(class_counts) >= 2:
        imbalance_ratio = class_counts.iloc[0] / class_counts.iloc[1]
    else:
        imbalance_ratio = 1.0
    
    result = f"**Class Distribution:**\n\n"
    for cls in class_counts.index:
        result += f"- **Class {cls}:** {class_counts[cls]:,} samples ({class_pct[cls]:.2f}%)\n"
    result += f"\n**Imbalance Ratio:** {imbalance_ratio:.1f}:1\n"
    
    if imbalance_ratio > 3:
        result += "\n **Severe Class Imbalance Detected!**\n"
        result += "Recommended strategies:\n"
        result += "1. SMOTE (Synthetic Minority Over-sampling)\n"
        result += "2. Balanced Random Forest\n"
        result += "3. Class weights in models\n"
    
    # Create pie chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#2ecc71', '#e74c3c']
    
    bars = axes[0].bar([f'Class {c}' for c in class_counts.index], 
                       class_counts.values, color=colors[:len(class_counts)], 
                       edgecolor='black')
    axes[0].set_title('Class Distribution — Bar Plot', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Number of Samples')
    for bar, cnt, pct in zip(bars, class_counts.values, class_pct.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                     f'{cnt:,}\n({pct:.1f}%)', ha='center', fontsize=10, fontweight='bold')
    
    axes[1].pie(class_counts.values, labels=[f'Class {c}' for c in class_counts.index],
                autopct='%1.1f%%', colors=colors[:len(class_counts)],
                explode=(0, 0.1) if len(class_counts) == 2 else None, shadow=True)
    axes[1].set_title('Class Distribution — Pie Chart', fontsize=13, fontweight='bold')
    
    plt.suptitle(f'Target Distribution (Imbalance Ratio: {imbalance_ratio:.0f}:1)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return result, fig_to_base64(fig)


def create_histograms():
    """Create histograms for all features."""
    df = GLOBAL_DATA['df']
    features = GLOBAL_DATA['features']
    
    if df is None:
        return None
    
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
    
    for i, col in enumerate(features):
        if df[col].dtype in ['float64', 'int64']:
            ax = axes[i]
            sns.histplot(df[col], bins=40, kde=True, ax=ax, color='steelblue', alpha=0.7)
            ax.axvline(df[col].mean(), color='red', linestyle='--', lw=1.5, label=f'Mean: {df[col].mean():.2f}')
            ax.axvline(df[col].median(), color='green', linestyle='-', lw=1.5, label=f'Median: {df[col].median():.2f}')
            ax.set_title(col, fontsize=11, fontweight='bold')
            ax.legend(fontsize=8)
    
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.suptitle('Feature Distributions (with Mean & Median)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig_to_base64(fig)


def create_boxplots():
    """Create boxplots for all features."""
    df = GLOBAL_DATA['df']
    features = GLOBAL_DATA['features']
    
    if df is None:
        return None
    
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
    
    for i, col in enumerate(features):
        if df[col].dtype in ['float64', 'int64']:
            ax = axes[i]
            sns.boxplot(data=df, x=col, ax=ax, color='skyblue',
                        flierprops={'marker': 'o', 'markerfacecolor': 'red', 'markersize': 4})
            ax.set_title(col, fontsize=11, fontweight='bold')
    
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.suptitle('Boxplots (Red dots = Potential Outliers)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig_to_base64(fig)


def create_correlation_heatmap():
    """Create correlation heatmap."""
    df = GLOBAL_DATA['df']
    
    if df is None:
        return None, " Please load data first."
    
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={'label': 'Pearson Correlation'}, vmin=-1, vmax=1,
                annot_kws={'size': 8})
    
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Feature correlations with target
    target = GLOBAL_DATA['target']
    if target in corr_matrix.columns:
        target_corr = corr_matrix[target].drop(target).sort_values(ascending=False)
        corr_text = "**Feature Correlations with Target:**\n\n"
        for feat, val in target_corr.items():
            corr_text += f"- {feat}: {val:.4f}\n"
    else:
        corr_text = ""
    
    return fig_to_base64(fig), corr_text


# ============================================================
# MODEL TRAINING
# ============================================================
def prepare_data():
    """Prepare train/test split and apply scaling."""
    df = GLOBAL_DATA['df']
    target = GLOBAL_DATA['target']
    
    if df is None:
        return " Please load data first."
    
    X = df.drop(columns=[target])
    y = df[target]
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    GLOBAL_DATA['X_train'] = X_train
    GLOBAL_DATA['X_test'] = X_test
    GLOBAL_DATA['y_train'] = y_train
    GLOBAL_DATA['y_test'] = y_test
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    GLOBAL_DATA['scaler'] = scaler
    GLOBAL_DATA['X_train_scaled'] = X_train_scaled
    GLOBAL_DATA['X_test_scaled'] = X_test_scaled
    
    # Apply SMOTE
    if IMBLEARN_AVAILABLE:
        smote = SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
        GLOBAL_DATA['X_train_smote'] = X_train_smote
        GLOBAL_DATA['y_train_smote'] = y_train_smote
        
        c_before = Counter(y_train)
        c_after = Counter(y_train_smote)
        
        result = f" **Data Preparation Complete**\n\n"
        result += f"**Train Size:** {X_train.shape[0]:,} samples\n"
        result += f"**Test Size:** {X_test.shape[0]:,} samples\n\n"
        result += f"**Before SMOTE:**\n"
        for cls, cnt in sorted(c_before.items()):
            result += f"- Class {cls}: {cnt:,}\n"
        result += f"\n**After SMOTE:**\n"
        for cls, cnt in sorted(c_after.items()):
            result += f"- Class {cls}: {cnt:,}\n"
        result += f"\n Data is now balanced for training."
    else:
        result = " imbalanced-learn not available. SMOTE cannot be applied."
    
    return result


def train_logistic_regression():
    """Train Logistic Regression on SMOTE-balanced data."""
    if GLOBAL_DATA['X_train_smote'] is None:
        return " Please prepare data first.", None, None
    
    lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
    lr.fit(GLOBAL_DATA['X_train_smote'], GLOBAL_DATA['y_train_smote'])
    GLOBAL_DATA['lr_model'] = lr
    
    # Evaluate
    y_pred = lr.predict(GLOBAL_DATA['X_test_scaled'])
    y_proba = lr.predict_proba(GLOBAL_DATA['X_test_scaled'])[:, 1]
    y_test = GLOBAL_DATA['y_test']
    
    metrics = {
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'F1 Score (Class 1)': f1_score(y_test, y_pred, pos_label=1),
        'ROC-AUC': roc_auc_score(y_test, y_proba),
        'PR-AUC': average_precision_score(y_test, y_proba),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
    
    result = " **Logistic Regression (SMOTE-balanced) — Test Results**\n\n"
    for name, val in metrics.items():
        result += f"- **{name}:** {val:.4f}\n"
    
    result += f"\n**Classification Report:**\n```\n{classification_report(y_test, y_pred)}\n```"
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig1, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Inactive', 'Active'], yticklabels=['Inactive', 'Active'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix — Logistic Regression', fontweight='bold')
    plt.tight_layout()
    
    # ROC & PR Curves
    fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0].plot(fpr, tpr, color='royalblue', lw=2, label=f'LR (AUC={metrics["ROC-AUC"]:.4f})')
    axes[0].plot([0, 1], [0, 1], 'navy', lw=1, linestyle='--', label='Random')
    axes[0].fill_between(fpr, tpr, alpha=0.1, color='royalblue')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve', fontweight='bold')
    axes[0].legend()
    
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    baseline = y_test.sum() / len(y_test)
    axes[1].plot(rec, prec, color='green', lw=2, label=f'LR (PR-AUC={metrics["PR-AUC"]:.4f})')
    axes[1].axhline(baseline, color='navy', linestyle='--', lw=1, label=f'Random ({baseline:.4f})')
    axes[1].fill_between(rec, prec, alpha=0.1, color='green')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve', fontweight='bold')
    axes[1].legend()
    
    plt.suptitle('Logistic Regression — Performance Curves', fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    return result, fig_to_base64(fig1), fig_to_base64(fig2)


def train_xgboost():
    """Train XGBoost on SMOTE-balanced data."""
    if not XGB_AVAILABLE:
        return " XGBoost is not available. Install with: pip install xgboost", None, None
    
    if GLOBAL_DATA['X_train_smote'] is None:
        return " Please prepare data first.", None, None
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    
    xgb_model.fit(GLOBAL_DATA['X_train_smote'], GLOBAL_DATA['y_train_smote'])
    GLOBAL_DATA['xgb_model'] = xgb_model
    
    # Evaluate
    y_pred = xgb_model.predict(GLOBAL_DATA['X_test_scaled'])
    y_proba = xgb_model.predict_proba(GLOBAL_DATA['X_test_scaled'])[:, 1]
    y_test = GLOBAL_DATA['y_test']
    
    metrics = {
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'F1 Score (Class 1)': f1_score(y_test, y_pred, pos_label=1),
        'ROC-AUC': roc_auc_score(y_test, y_proba),
        'PR-AUC': average_precision_score(y_test, y_proba),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
    
    result = " **XGBoost (SMOTE-balanced) — Test Results**\n\n"
    for name, val in metrics.items():
        result += f"- **{name}:** {val:.4f}\n"
    
    result += f"\n**Classification Report:**\n```\n{classification_report(y_test, y_pred)}\n```"
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig1, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax,
                xticklabels=['Inactive', 'Active'], yticklabels=['Inactive', 'Active'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix — XGBoost', fontweight='bold')
    plt.tight_layout()
    
    # ROC & PR Curves
    fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'XGB (AUC={metrics["ROC-AUC"]:.4f})')
    axes[0].plot([0, 1], [0, 1], 'navy', lw=1, linestyle='--', label='Random')
    axes[0].fill_between(fpr, tpr, alpha=0.1, color='darkorange')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve', fontweight='bold')
    axes[0].legend()
    
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    baseline = y_test.sum() / len(y_test)
    axes[1].plot(rec, prec, color='firebrick', lw=2, label=f'XGB (PR-AUC={metrics["PR-AUC"]:.4f})')
    axes[1].axhline(baseline, color='navy', linestyle='--', lw=1, label=f'Random ({baseline:.4f})')
    axes[1].fill_between(rec, prec, alpha=0.1, color='firebrick')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve', fontweight='bold')
    axes[1].legend()
    
    plt.suptitle('XGBoost — Performance Curves', fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    return result, fig_to_base64(fig1), fig_to_base64(fig2)


def train_balanced_random_forest():
    """Train Balanced Random Forest (no SMOTE needed)."""
    if not IMBLEARN_AVAILABLE:
        return " imbalanced-learn not available. Install with: pip install imbalanced-learn", None, None
    
    if GLOBAL_DATA['X_train'] is None:
        return " Please prepare data first.", None, None
    
    brf = BalancedRandomForestClassifier(
        n_estimators=200,
        sampling_strategy='auto',
        replacement=True,
        random_state=42,
        n_jobs=-1
    )
    
    # BRF uses raw features (handles imbalance internally)
    brf.fit(GLOBAL_DATA['X_train'], GLOBAL_DATA['y_train'])
    GLOBAL_DATA['brf_model'] = brf
    
    # Evaluate on raw test data (not scaled, BRF is tree-based)
    y_pred = brf.predict(GLOBAL_DATA['X_test'])
    y_proba = brf.predict_proba(GLOBAL_DATA['X_test'])[:, 1]
    y_test = GLOBAL_DATA['y_test']
    
    metrics = {
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'F1 Score (Class 1)': f1_score(y_test, y_pred, pos_label=1),
        'ROC-AUC': roc_auc_score(y_test, y_proba),
        'PR-AUC': average_precision_score(y_test, y_proba),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
    
    result = " **Balanced Random Forest — Test Results**\n\n"
    result += " *BRF handles imbalance internally (no SMOTE needed)*\n\n"
    for name, val in metrics.items():
        result += f"- **{name}:** {val:.4f}\n"
    
    result += f"\n**Classification Report:**\n```\n{classification_report(y_test, y_pred)}\n```"
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig1, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                xticklabels=['Inactive', 'Active'], yticklabels=['Inactive', 'Active'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix — Balanced Random Forest', fontweight='bold')
    plt.tight_layout()
    
    # ROC & PR Curves
    fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0].plot(fpr, tpr, color='forestgreen', lw=2, label=f'BRF (AUC={metrics["ROC-AUC"]:.4f})')
    axes[0].plot([0, 1], [0, 1], 'navy', lw=1, linestyle='--', label='Random')
    axes[0].fill_between(fpr, tpr, alpha=0.1, color='forestgreen')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve', fontweight='bold')
    axes[0].legend()
    
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    baseline = y_test.sum() / len(y_test)
    axes[1].plot(rec, prec, color='seagreen', lw=2, label=f'BRF (PR-AUC={metrics["PR-AUC"]:.4f})')
    axes[1].axhline(baseline, color='navy', linestyle='--', lw=1, label=f'Random ({baseline:.4f})')
    axes[1].fill_between(rec, prec, alpha=0.1, color='seagreen')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve', fontweight='bold')
    axes[1].legend()
    
    plt.suptitle('Balanced Random Forest — Performance Curves', fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    return result, fig_to_base64(fig1), fig_to_base64(fig2)


def compare_models():
    """Compare all trained models."""
    y_test = GLOBAL_DATA['y_test']
    
    if y_test is None:
        return " Please train at least one model first.", None
    
    results = []
    model_names = []
    colors = []
    
    # Logistic Regression
    if GLOBAL_DATA['lr_model'] is not None:
        y_proba = GLOBAL_DATA['lr_model'].predict_proba(GLOBAL_DATA['X_test_scaled'])[:, 1]
        y_pred = GLOBAL_DATA['lr_model'].predict(GLOBAL_DATA['X_test_scaled'])
        results.append({
            'Model': 'Logistic Regression (SMOTE)',
            'Balanced Acc': balanced_accuracy_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred, pos_label=1),
            'ROC-AUC': roc_auc_score(y_test, y_proba),
            'PR-AUC': average_precision_score(y_test, y_proba),
            'MCC': matthews_corrcoef(y_test, y_pred)
        })
        model_names.append('LR')
        colors.append('royalblue')
    
    # XGBoost
    if GLOBAL_DATA['xgb_model'] is not None:
        y_proba = GLOBAL_DATA['xgb_model'].predict_proba(GLOBAL_DATA['X_test_scaled'])[:, 1]
        y_pred = GLOBAL_DATA['xgb_model'].predict(GLOBAL_DATA['X_test_scaled'])
        results.append({
            'Model': 'XGBoost (SMOTE)',
            'Balanced Acc': balanced_accuracy_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred, pos_label=1),
            'ROC-AUC': roc_auc_score(y_test, y_proba),
            'PR-AUC': average_precision_score(y_test, y_proba),
            'MCC': matthews_corrcoef(y_test, y_pred)
        })
        model_names.append('XGB')
        colors.append('darkorange')
    
    # BRF
    if GLOBAL_DATA['brf_model'] is not None:
        y_proba = GLOBAL_DATA['brf_model'].predict_proba(GLOBAL_DATA['X_test'])[:, 1]
        y_pred = GLOBAL_DATA['brf_model'].predict(GLOBAL_DATA['X_test'])
        results.append({
            'Model': 'Balanced Random Forest',
            'Balanced Acc': balanced_accuracy_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred, pos_label=1),
            'ROC-AUC': roc_auc_score(y_test, y_proba),
            'PR-AUC': average_precision_score(y_test, y_proba),
            'MCC': matthews_corrcoef(y_test, y_pred)
        })
        model_names.append('BRF')
        colors.append('forestgreen')
    
    if not results:
        return " No models trained yet. Please train at least one model.", None
    
    df_results = pd.DataFrame(results).set_index('Model')
    
    # Find best model per metric
    comparison = df_results.round(4).to_markdown()
    
    best_by_prauc = df_results['PR-AUC'].idxmax()
    comparison += f"\n\n **Best Model by PR-AUC:** {best_by_prauc}"
    
    # Create comparison bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(5)
    width = 0.25
    
    metrics = ['Balanced Acc', 'F1', 'ROC-AUC', 'PR-AUC', 'MCC']
    
    for i, (idx, row) in enumerate(df_results.iterrows()):
        offset = width * (i - len(results)/2 + 0.5)
        bars = ax.bar(x + offset, [row[m] for m in metrics], width, 
                      label=idx, color=colors[i], edgecolor='black', alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — All Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    return comparison, fig_to_base64(fig)


def make_prediction(input_text, model_choice):
    """Make prediction on new sample."""
    if GLOBAL_DATA['df'] is None:
        return " Please load data and train a model first."
    
    features = GLOBAL_DATA['features']
    
    try:
        values = [float(x.strip()) for x in input_text.split(',')]
        if len(values) != len(features):
            return f" Expected {len(features)} values, got {len(values)}.\n\nFeatures: {features}"
        
        sample = pd.DataFrame([values], columns=features)
    except ValueError as e:
        return f" Error parsing input: {e}\n\nPlease enter comma-separated numeric values."
    
    # Select model
    if model_choice == "Logistic Regression":
        model = GLOBAL_DATA['lr_model']
        sample_scaled = GLOBAL_DATA['scaler'].transform(sample)
        use_scaled = True
    elif model_choice == "XGBoost":
        model = GLOBAL_DATA['xgb_model']
        sample_scaled = GLOBAL_DATA['scaler'].transform(sample)
        use_scaled = True
    else:
        model = GLOBAL_DATA['brf_model']
        sample_scaled = sample
        use_scaled = False
    
    if model is None:
        return f" {model_choice} model not trained yet."
    
    if use_scaled:
        prediction = model.predict(sample_scaled)[0]
        probability = model.predict_proba(sample_scaled)[0]
    else:
        prediction = model.predict(sample)[0]
        probability = model.predict_proba(sample)[0]
    
    result = f"## Prediction Result ({model_choice})\n\n"
    result += f"**Predicted Class:** {int(prediction)} "
    result += "(**Active** )" if prediction == 1 else "(**Inactive** )"
    result += f"\n\n**Class Probabilities:**\n"
    result += f"- Inactive (0): {probability[0]:.4f} ({probability[0]*100:.2f}%)\n"
    result += f"- Active (1): {probability[1]:.4f} ({probability[1]*100:.2f}%)\n"
    
    return result


# ============================================================
# GRADIO INTERFACE
# ============================================================
def create_app():
    """Create the Gradio application."""
    
    with gr.Blocks(title="Protein Kinase Inhibitor Prediction", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        #  Protein Kinase Inhibitor Activity Prediction
        
        This application combines **Exploratory Data Analysis (EDA)** with **Machine Learning** models 
        for predicting protein kinase inhibitor activity. It integrates:
        
        - **SMOTE-based approach**: Logistic Regression & XGBoost
        - **Balanced Random Forest**: Handles imbalance internally
        
        ---
        """)
        
        # ========== DATA LOADING ==========
        with gr.Tab("Data Loading"):
            gr.Markdown("### Load Dataset")
            with gr.Row():
                file_input = gr.File(label="Upload CSV (or leave empty for default)", file_types=[".csv"])
                load_btn = gr.Button("Load Data", variant="primary")
            
            data_info = gr.Markdown(label="Dataset Info")
            data_preview = gr.Dataframe(label="Data Preview (First 5 Rows)", wrap=True)
            
            load_btn.click(load_data, inputs=[file_input], outputs=[data_preview, data_info])
        
        # ========== EDA ==========
        with gr.Tab("Exploratory Data Analysis"):
            gr.Markdown("### Comprehensive EDA")
            
            with gr.Accordion("Descriptive Statistics", open=True):
                stats_btn = gr.Button("Calculate Statistics")
                stats_output = gr.Markdown()
                stats_btn.click(get_descriptive_stats, outputs=[stats_output])
            
            with gr.Accordion("Missing Values Analysis", open=False):
                missing_btn = gr.Button("Check Missing Values")
                missing_output = gr.Markdown()
                missing_btn.click(get_missing_values, outputs=[missing_output])
            
            with gr.Accordion("Outlier Detection", open=False):
                outlier_btn = gr.Button("Detect Outliers")
                outlier_output = gr.Markdown()
                outlier_btn.click(get_outlier_analysis, outputs=[outlier_output])
            
            with gr.Accordion("Class Distribution", open=False):
                class_btn = gr.Button("Analyze Class Distribution")
                class_output = gr.Markdown()
                class_plot = gr.Image(label="Class Distribution Plot")
                class_btn.click(get_class_distribution, outputs=[class_output, class_plot])
        
        # ========== VISUALIZATIONS ==========
        with gr.Tab("Visualizations"):
            gr.Markdown("### Data Visualizations")
            
            with gr.Accordion("Feature Histograms", open=True):
                hist_btn = gr.Button("Generate Histograms")
                hist_plot = gr.Image(label="Histograms")
                hist_btn.click(create_histograms, outputs=[hist_plot])
            
            with gr.Accordion("Boxplots", open=False):
                box_btn = gr.Button("Generate Boxplots")
                box_plot = gr.Image(label="Boxplots")
                box_btn.click(create_boxplots, outputs=[box_plot])
            
            with gr.Accordion("Correlation Heatmap", open=False):
                corr_btn = gr.Button("Generate Correlation Heatmap")
                corr_plot = gr.Image(label="Correlation Heatmap")
                corr_text = gr.Markdown()
                corr_btn.click(create_correlation_heatmap, outputs=[corr_plot, corr_text])
        
        # ========== MODEL TRAINING ==========
        with gr.Tab("Model Training"):
            gr.Markdown("### Train Machine Learning Models")
            
            with gr.Accordion("1. Prepare Data", open=True):
                gr.Markdown("Split data (80/20), apply StandardScaler, and SMOTE balancing.")
                prep_btn = gr.Button("Prepare Data", variant="primary")
                prep_output = gr.Markdown()
                prep_btn.click(prepare_data, outputs=[prep_output])
            
            with gr.Accordion("2. Logistic Regression (SMOTE)", open=False):
                lr_btn = gr.Button("Train Logistic Regression", variant="primary")
                lr_output = gr.Markdown()
                with gr.Row():
                    lr_cm = gr.Image(label="Confusion Matrix")
                    lr_curves = gr.Image(label="ROC & PR Curves")
                lr_btn.click(train_logistic_regression, outputs=[lr_output, lr_cm, lr_curves])
            
            with gr.Accordion("3. XGBoost (SMOTE)", open=False):
                xgb_btn = gr.Button("Train XGBoost", variant="primary")
                xgb_output = gr.Markdown()
                with gr.Row():
                    xgb_cm = gr.Image(label="Confusion Matrix")
                    xgb_curves = gr.Image(label="ROC & PR Curves")
                xgb_btn.click(train_xgboost, outputs=[xgb_output, xgb_cm, xgb_curves])
            
            with gr.Accordion("4. Balanced Random Forest", open=False):
                brf_btn = gr.Button("Train BRF", variant="primary")
                brf_output = gr.Markdown()
                with gr.Row():
                    brf_cm = gr.Image(label="Confusion Matrix")
                    brf_curves = gr.Image(label="ROC & PR Curves")
                brf_btn.click(train_balanced_random_forest, outputs=[brf_output, brf_cm, brf_curves])
        
        # ========== MODEL COMPARISON ==========
        with gr.Tab("Model Comparison"):
            gr.Markdown("### Compare All Trained Models")
            compare_btn = gr.Button("Compare Models", variant="primary")
            compare_output = gr.Markdown()
            compare_plot = gr.Image(label="Comparison Chart")
            compare_btn.click(compare_models, outputs=[compare_output, compare_plot])
        
        # ========== PREDICTION ==========
        with gr.Tab("Prediction"):
            gr.Markdown("### Make Predictions on New Samples")
            gr.Markdown("""
            Enter feature values as comma-separated numbers in the order:
            `Mol_Weight, LogP, H_Bond_Donors, H_Bond_Acceptors, Rotatable_Bonds, Ring_Count, TPSA, pIC50, Kinase_Selectivity_Score, Kinase_Pocket_Score`
            """)
            
            with gr.Row():
                pred_input = gr.Textbox(
                    label="Feature Values (comma-separated)",
                    placeholder="e.g., 450.5, 3.2, 2, 6, 5, 3, 95.0, 7.5, 0.75, 0.82"
                )
                model_select = gr.Dropdown(
                    choices=["Logistic Regression", "XGBoost", "Balanced Random Forest"],
                    label="Select Model",
                    value="Logistic Regression"
                )
            
            pred_btn = gr.Button("Predict", variant="primary")
            pred_output = gr.Markdown()
            pred_btn.click(make_prediction, inputs=[pred_input, model_select], outputs=[pred_output])
            
            gr.Markdown("""
            ---
            **Example inputs:**
            - `450.5, 3.2, 2, 6, 5, 3, 95.0, 7.5, 0.75, 0.82`
            - `380.2, 2.8, 1, 4, 3, 2, 75.5, 6.8, 0.45, 0.65`
            """)
        
        gr.Markdown("""
        ---
        ### About This Application
        
        This Gradio GUI integrates two analysis approaches:
        
        | Approach | Method | Description |
        |----------|--------|-------------|
        | **SMOTE** | Synthetic Minority Over-sampling | Creates synthetic samples to balance classes |
        | **BRF** | Balanced Random Forest | Under-samples majority class per tree (no synthetic data) |
        
        **Recommended metrics for imbalanced data:** PR-AUC and MCC are most reliable.
        """)
    
    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(share=False)
