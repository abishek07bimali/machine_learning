"""
Comprehensive Model Evaluation and Infographics Generator
==========================================================
This script generates:
1. ROC Curves (One-vs-Rest for multi-class)
2. Precision-Recall Curves
3. Model Performance Radar Charts
4. Enhanced Feature Importance Visualizations
5. Learning Curves
6. Comprehensive Summary Report with Infographics

Author: Abishek Bimali (Student ID: 210326)
Subject: STW7072CEM - Machine Learning
Institution: Softwarica College of IT and E-Commerce
"""

import pandas as pd
import numpy as np
import warnings
import json
import joblib
from pathlib import Path
from datetime import datetime

# Visualization
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Machine Learning
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold,
    cross_val_predict, learning_curve
)
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, roc_auc_score
)
from sklearn.impute import SimpleImputer
from itertools import cycle

warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Configuration
BASE_DIR = Path('/home/digitech/Desktop/pro/Machine-Learning-Approach-to-Classify-the-Agricultural-Vulnerability-Zones-in-Nepal')
OUTPUT_DIR = BASE_DIR / 'output'
MODELS_DIR = BASE_DIR / 'trained_models'
INFOGRAPHICS_DIR = OUTPUT_DIR / 'infographics'
INFOGRAPHICS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Color palettes
COLORS = {
    'primary': '#3498db',
    'secondary': '#2ecc71',
    'danger': '#e74c3c',
    'warning': '#f39c12',
    'info': '#17a2b8',
    'dark': '#2c3e50',
    'light': '#ecf0f1'
}

MODEL_COLORS = {
    'Random Forest': '#27ae60',
    'Support Vector Machine': '#3498db',
    'Gradient Boosting': '#e74c3c',
    'Logistic Regression': '#9b59b6'
}

print("=" * 80)
print("COMPREHENSIVE MODEL EVALUATION AND INFOGRAPHICS GENERATOR")
print("=" * 80)
print(f"Author: Abishek Bimali (Student ID: 210326)")
print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)

# ============================================================================
# SECTION 1: LOAD DATA AND MODELS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 1: LOADING DATA AND MODELS")
print("=" * 80)

# Load master data
master_df = pd.read_csv(OUTPUT_DIR / 'dual_approach_master_data.csv')
print(f"Loaded master dataset: {len(master_df)} districts, {len(master_df.columns)} columns")

# Load model metadata
with open(MODELS_DIR / 'model_metadata.json', 'r') as f:
    model_metadata = json.load(f)
print(f"Loaded model metadata")

# Load scaler and feature columns
scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
feature_cols = joblib.load(MODELS_DIR / 'feature_columns.pkl')
print(f"Loaded scaler and {len(feature_cols)} feature columns")

# Define models (recreate for fresh training with probability support)
MODELS = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, multi_class='ovr')
}

# Prepare features
X = master_df[feature_cols].copy()
X_scaled = scaler.fit_transform(X)

# Prepare targets
le_vuln = LabelEncoder()
le_suit = LabelEncoder()

y_vuln = le_vuln.fit_transform(master_df['vulnerability_class'])
y_suit = le_suit.fit_transform(master_df['suitability_class'])

class_names_vuln = le_vuln.classes_
class_names_suit = le_suit.classes_

n_classes = 3

print(f"Vulnerability classes: {list(class_names_vuln)}")
print(f"Suitability classes: {list(class_names_suit)}")

# ============================================================================
# SECTION 2: TRAIN MODELS AND GENERATE PREDICTIONS/PROBABILITIES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 2: TRAINING MODELS FOR EVALUATION")
print("=" * 80)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def train_models_for_evaluation(X, y, class_names, approach_name):
    """Train models and collect probabilities for ROC curves"""
    results = {}

    # Binarize labels for ROC curve computation
    y_bin = label_binarize(y, classes=[0, 1, 2])

    for name, model in MODELS.items():
        print(f"   Training {name} for {approach_name}...")

        # Cross-validation predictions
        y_pred_cv = cross_val_predict(model, X, y, cv=cv)

        # Get probability predictions via cross-validation
        y_proba_cv = cross_val_predict(model, X, y, cv=cv, method='predict_proba')

        # Cross-validation scores
        cv_acc = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        cv_f1 = cross_val_score(model, X, y, cv=cv, scoring='f1_weighted')
        cv_prec = cross_val_score(model, X, y, cv=cv, scoring='precision_weighted')
        cv_rec = cross_val_score(model, X, y, cv=cv, scoring='recall_weighted')

        # Fit final model
        model.fit(X, y)

        # Compute ROC curves for each class
        fpr = {}
        tpr = {}
        roc_auc = {}

        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_proba_cv[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # Compute micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_proba_cv.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        # Compute macro-average ROC
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

        # Compute Precision-Recall curves
        precision = {}
        recall = {}
        avg_precision = {}

        for i in range(n_classes):
            precision[i], recall[i], _ = precision_recall_curve(y_bin[:, i], y_proba_cv[:, i])
            avg_precision[i] = average_precision_score(y_bin[:, i], y_proba_cv[:, i])

        results[name] = {
            'model': model,
            'y_pred': y_pred_cv,
            'y_proba': y_proba_cv,
            'cv_accuracy': cv_acc.mean(),
            'cv_accuracy_std': cv_acc.std(),
            'cv_f1': cv_f1.mean(),
            'cv_f1_std': cv_f1.std(),
            'cv_precision': cv_prec.mean(),
            'cv_precision_std': cv_prec.std(),
            'cv_recall': cv_rec.mean(),
            'cv_recall_std': cv_rec.std(),
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc,
            'precision_curve': precision,
            'recall_curve': recall,
            'avg_precision': avg_precision
        }

        print(f"      Accuracy: {cv_acc.mean():.4f}, F1: {cv_f1.mean():.4f}, ROC-AUC (macro): {roc_auc['macro']:.4f}")

    return results, y_bin

print("\n--- Training for VULNERABILITY ---")
vuln_results, y_vuln_bin = train_models_for_evaluation(X_scaled, y_vuln, class_names_vuln, "Vulnerability")

print("\n--- Training for SUITABILITY ---")
suit_results, y_suit_bin = train_models_for_evaluation(X_scaled, y_suit, class_names_suit, "Suitability")

# ============================================================================
# SECTION 3: ROC CURVES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 3: GENERATING ROC CURVES")
print("=" * 80)

def plot_roc_curves(results, class_names, approach_name, filename):
    """Plot ROC curves for all models and all classes"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    colors_class = ['#e74c3c', '#f39c12', '#27ae60']

    for idx, (model_name, res) in enumerate(results.items()):
        ax = axes[idx // 2, idx % 2]

        # Plot ROC for each class
        for i, color in zip(range(n_classes), colors_class):
            ax.plot(res['fpr'][i], res['tpr'][i], color=color, lw=2,
                   label=f'{class_names[i]} (AUC = {res["roc_auc"][i]:.3f})')

        # Plot macro-average
        ax.plot(res['fpr']['macro'], res['tpr']['macro'], color='navy', lw=3, linestyle='--',
               label=f'Macro-avg (AUC = {res["roc_auc"]["macro"]:.3f})')

        # Plot micro-average
        ax.plot(res['fpr']['micro'], res['tpr']['micro'], color='deeppink', lw=3, linestyle=':',
               label=f'Micro-avg (AUC = {res["roc_auc"]["micro"]:.3f})')

        # Diagonal line
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{model_name}\n{approach_name} Classification', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'ROC Curves - {approach_name} Approach\n(One-vs-Rest Multi-class Classification)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

# Generate ROC curves
plot_roc_curves(vuln_results, class_names_vuln, "Vulnerability",
                INFOGRAPHICS_DIR / 'roc_curves_vulnerability.png')
plot_roc_curves(suit_results, class_names_suit, "Suitability",
                INFOGRAPHICS_DIR / 'roc_curves_suitability.png')

# Combined ROC comparison
def plot_combined_roc(vuln_results, suit_results, filename):
    """Plot combined ROC comparison for all models"""

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, results, title in zip(axes, [vuln_results, suit_results], ['Vulnerability', 'Suitability']):
        for name, res in results.items():
            color = MODEL_COLORS[name]
            ax.plot(res['fpr']['macro'], res['tpr']['macro'], color=color, lw=2.5,
                   label=f'{name} (AUC = {res["roc_auc"]["macro"]:.3f})')

        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{title} - Model Comparison\n(Macro-Average ROC)', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.suptitle('ROC Curve Comparison - All Models', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_combined_roc(vuln_results, suit_results, INFOGRAPHICS_DIR / 'roc_curves_combined.png')

# ============================================================================
# SECTION 4: PRECISION-RECALL CURVES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 4: GENERATING PRECISION-RECALL CURVES")
print("=" * 80)

def plot_precision_recall_curves(results, class_names, approach_name, filename):
    """Plot Precision-Recall curves for all models"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    colors_class = ['#e74c3c', '#f39c12', '#27ae60']

    for idx, (model_name, res) in enumerate(results.items()):
        ax = axes[idx // 2, idx % 2]

        for i, color in zip(range(n_classes), colors_class):
            ax.plot(res['recall_curve'][i], res['precision_curve'][i], color=color, lw=2,
                   label=f'{class_names[i]} (AP = {res["avg_precision"][i]:.3f})')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'{model_name}\n{approach_name} Classification', fontsize=13, fontweight='bold')
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Precision-Recall Curves - {approach_name} Approach',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_precision_recall_curves(vuln_results, class_names_vuln, "Vulnerability",
                            INFOGRAPHICS_DIR / 'precision_recall_vulnerability.png')
plot_precision_recall_curves(suit_results, class_names_suit, "Suitability",
                            INFOGRAPHICS_DIR / 'precision_recall_suitability.png')

# ============================================================================
# SECTION 5: MODEL PERFORMANCE RADAR CHART
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 5: GENERATING RADAR CHARTS")
print("=" * 80)

def plot_radar_chart(results, approach_name, filename):
    """Create radar chart for model performance comparison"""

    categories = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'ROC-AUC']
    N = len(categories)

    # Compute angles for radar chart
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the loop

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for name, res in results.items():
        values = [
            res['cv_accuracy'],
            res['cv_f1'],
            res['cv_precision'],
            res['cv_recall'],
            res['roc_auc']['macro']
        ]
        values += values[:1]  # Complete the loop

        color = MODEL_COLORS[name]
        ax.plot(angles, values, 'o-', linewidth=2, label=name, color=color)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_title(f'{approach_name} - Model Performance Comparison',
                 fontsize=14, fontweight='bold', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_radar_chart(vuln_results, "Vulnerability", INFOGRAPHICS_DIR / 'radar_vulnerability.png')
plot_radar_chart(suit_results, "Suitability", INFOGRAPHICS_DIR / 'radar_suitability.png')

# Combined radar chart
def plot_combined_radar(vuln_results, suit_results, filename):
    """Create combined radar chart for both approaches"""

    categories = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'ROC-AUC']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(polar=True))

    for ax, results, title in zip(axes, [vuln_results, suit_results], ['Vulnerability', 'Suitability']):
        for name, res in results.items():
            values = [
                res['cv_accuracy'],
                res['cv_f1'],
                res['cv_precision'],
                res['cv_recall'],
                res['roc_auc']['macro']
            ]
            values += values[:1]

            color = MODEL_COLORS[name]
            ax.plot(angles, values, 'o-', linewidth=2, label=name, color=color)
            ax.fill(angles, values, alpha=0.15, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title(f'{title}', fontsize=13, fontweight='bold', y=1.08)
        ax.grid(True, alpha=0.3)

    axes[1].legend(loc='upper right', bbox_to_anchor=(1.4, 1.0), fontsize=10)

    plt.suptitle('Model Performance Comparison - Radar Charts', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_combined_radar(vuln_results, suit_results, INFOGRAPHICS_DIR / 'radar_combined.png')

# ============================================================================
# SECTION 6: ENHANCED FEATURE IMPORTANCE
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 6: GENERATING FEATURE IMPORTANCE VISUALIZATIONS")
print("=" * 80)

def plot_enhanced_feature_importance(results, approach_name, filename):
    """Create enhanced feature importance visualization"""

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # Get Random Forest and Gradient Boosting importances
    rf_model = results['Random Forest']['model']
    gb_model = results['Gradient Boosting']['model']

    # Random Forest importance
    rf_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=True).tail(15)

    # Gradient Boosting importance
    gb_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': gb_model.feature_importances_
    }).sort_values('importance', ascending=True).tail(15)

    # Plot 1: Random Forest Horizontal Bar
    ax1 = axes[0, 0]
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.8, len(rf_importance)))
    bars = ax1.barh(range(len(rf_importance)), rf_importance['importance'], color=colors)
    ax1.set_yticks(range(len(rf_importance)))
    ax1.set_yticklabels([f[:25] + '...' if len(f) > 25 else f for f in rf_importance['feature']], fontsize=9)
    ax1.set_xlabel('Importance', fontsize=11)
    ax1.set_title(f'Random Forest - Top 15 Features\n({approach_name})', fontsize=12, fontweight='bold')

    # Add value labels
    for bar, val in zip(bars, rf_importance['importance']):
        ax1.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

    # Plot 2: Gradient Boosting Horizontal Bar
    ax2 = axes[0, 1]
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.8, len(gb_importance)))
    bars = ax2.barh(range(len(gb_importance)), gb_importance['importance'], color=colors)
    ax2.set_yticks(range(len(gb_importance)))
    ax2.set_yticklabels([f[:25] + '...' if len(f) > 25 else f for f in gb_importance['feature']], fontsize=9)
    ax2.set_xlabel('Importance', fontsize=11)
    ax2.set_title(f'Gradient Boosting - Top 15 Features\n({approach_name})', fontsize=12, fontweight='bold')

    for bar, val in zip(bars, gb_importance['importance']):
        ax2.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

    # Plot 3: Feature importance comparison (dot plot)
    ax3 = axes[1, 0]

    # Merge and get top features
    merged = pd.merge(
        rf_importance.rename(columns={'importance': 'RF'}),
        gb_importance.rename(columns={'importance': 'GB'}),
        on='feature', how='outer'
    ).fillna(0).tail(12)

    y_pos = range(len(merged))
    ax3.scatter(merged['RF'], y_pos, s=100, c='#27ae60', label='Random Forest', marker='o', zorder=3)
    ax3.scatter(merged['GB'], y_pos, s=100, c='#e74c3c', label='Gradient Boosting', marker='s', zorder=3)

    for i, (rf, gb) in enumerate(zip(merged['RF'], merged['GB'])):
        ax3.plot([rf, gb], [i, i], 'k-', alpha=0.3, lw=1)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f[:20] + '...' if len(f) > 20 else f for f in merged['feature']], fontsize=9)
    ax3.set_xlabel('Importance', fontsize=11)
    ax3.set_title('Feature Importance Comparison\n(RF vs GB)', fontsize=12, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='x')

    # Plot 4: Top 10 Features Heatmap
    ax4 = axes[1, 1]

    # Get top 10 features by average importance
    all_features = pd.DataFrame({
        'feature': feature_cols,
        'RF': rf_model.feature_importances_,
        'GB': gb_model.feature_importances_
    })
    all_features['avg'] = (all_features['RF'] + all_features['GB']) / 2
    top_10 = all_features.nlargest(10, 'avg')

    heatmap_data = top_10[['RF', 'GB']].values
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd',
               xticklabels=['Random Forest', 'Gradient Boosting'],
               yticklabels=[f[:18] + '...' if len(f) > 18 else f for f in top_10['feature']],
               ax=ax4, cbar_kws={'label': 'Importance'})
    ax4.set_title('Top 10 Features - Importance Heatmap', fontsize=12, fontweight='bold')

    plt.suptitle(f'Feature Importance Analysis - {approach_name}', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_enhanced_feature_importance(vuln_results, "Vulnerability",
                                 INFOGRAPHICS_DIR / 'feature_importance_vulnerability.png')
plot_enhanced_feature_importance(suit_results, "Suitability",
                                 INFOGRAPHICS_DIR / 'feature_importance_suitability.png')

# ============================================================================
# SECTION 7: LEARNING CURVES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 7: GENERATING LEARNING CURVES")
print("=" * 80)

def plot_learning_curves(X, y, approach_name, filename):
    """Generate learning curves for all models"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    train_sizes = np.linspace(0.2, 1.0, 8)

    for idx, (name, model) in enumerate(MODELS.items()):
        ax = axes[idx // 2, idx % 2]

        # Clone model for fresh training
        from sklearn.base import clone
        model_clone = clone(model)

        train_sizes_abs, train_scores, test_scores = learning_curve(
            model_clone, X, y, train_sizes=train_sizes, cv=5,
            scoring='f1_weighted', n_jobs=-1
        )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        test_mean = test_scores.mean(axis=1)
        test_std = test_scores.std(axis=1)

        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std,
                       alpha=0.2, color='#3498db')
        ax.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std,
                       alpha=0.2, color='#e74c3c')

        ax.plot(train_sizes_abs, train_mean, 'o-', color='#3498db', lw=2, label='Training Score')
        ax.plot(train_sizes_abs, test_mean, 's-', color='#e74c3c', lw=2, label='Cross-validation Score')

        ax.set_xlabel('Training Examples', fontsize=11)
        ax.set_ylabel('F1 Score', fontsize=11)
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.4, 1.05)

    plt.suptitle(f'Learning Curves - {approach_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_learning_curves(X_scaled, y_vuln, "Vulnerability", INFOGRAPHICS_DIR / 'learning_curves_vulnerability.png')
plot_learning_curves(X_scaled, y_suit, "Suitability", INFOGRAPHICS_DIR / 'learning_curves_suitability.png')

# ============================================================================
# SECTION 8: ENHANCED CONFUSION MATRICES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 8: GENERATING ENHANCED CONFUSION MATRICES")
print("=" * 80)

def plot_enhanced_confusion_matrices(results, y_true, class_names, approach_name, filename):
    """Create enhanced confusion matrix visualizations"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    for idx, (name, res) in enumerate(results.items()):
        ax = axes[idx // 2, idx % 2]

        cm = confusion_matrix(y_true, res['y_pred'])

        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # Create annotation labels with both count and percentage
        annot_labels = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot_labels[i, j] = f'{cm[i, j]}\n({cm_normalized[i, j]*100:.1f}%)'

        sns.heatmap(cm_normalized, annot=annot_labels, fmt='', cmap='Blues',
                   xticklabels=[c.split()[0] for c in class_names],
                   yticklabels=[c.split()[0] for c in class_names],
                   ax=ax, vmin=0, vmax=1,
                   cbar_kws={'label': 'Proportion'})

        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('Actual', fontsize=11)
        ax.set_title(f'{name}\nF1: {res["cv_f1"]:.3f} | Acc: {res["cv_accuracy"]:.3f}',
                    fontsize=12, fontweight='bold')

    plt.suptitle(f'Confusion Matrices - {approach_name}\n(Values show count and percentage)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_enhanced_confusion_matrices(vuln_results, y_vuln, class_names_vuln, "Vulnerability",
                                INFOGRAPHICS_DIR / 'confusion_matrices_vulnerability.png')
plot_enhanced_confusion_matrices(suit_results, y_suit, class_names_suit, "Suitability",
                                INFOGRAPHICS_DIR / 'confusion_matrices_suitability.png')

# ============================================================================
# SECTION 9: MODEL COMPARISON BAR CHARTS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 9: GENERATING MODEL COMPARISON CHARTS")
print("=" * 80)

def plot_model_comparison(vuln_results, suit_results, filename):
    """Create comprehensive model comparison visualization"""

    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    metrics = ['cv_accuracy', 'cv_f1', 'cv_precision', 'cv_recall']
    metric_names = ['Accuracy', 'F1 Score', 'Precision', 'Recall']

    # Plot 1-4: Bar charts for each metric
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])

        x = np.arange(len(MODELS))
        width = 0.35

        vuln_vals = [vuln_results[m][metric] for m in MODELS.keys()]
        suit_vals = [suit_results[m][metric] for m in MODELS.keys()]
        vuln_stds = [vuln_results[m][f'{metric}_std'] for m in MODELS.keys()]
        suit_stds = [suit_results[m][f'{metric}_std'] for m in MODELS.keys()]

        bars1 = ax.bar(x - width/2, vuln_vals, width, yerr=vuln_stds, label='Vulnerability',
                      color='#e74c3c', capsize=5, alpha=0.8)
        bars2 = ax.bar(x + width/2, suit_vals, width, yerr=suit_stds, label='Suitability',
                      color='#3498db', capsize=5, alpha=0.8)

        ax.set_ylabel(metric_name, fontsize=11)
        ax.set_title(f'{metric_name} Comparison', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([n[:12] for n in MODELS.keys()], rotation=15, ha='right', fontsize=9)
        ax.legend(fontsize=9)
        ax.set_ylim(0.4, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    # Plot 5: ROC-AUC comparison
    ax5 = fig.add_subplot(gs[0, 2])

    vuln_auc = [vuln_results[m]['roc_auc']['macro'] for m in MODELS.keys()]
    suit_auc = [suit_results[m]['roc_auc']['macro'] for m in MODELS.keys()]

    x = np.arange(len(MODELS))
    bars1 = ax5.bar(x - width/2, vuln_auc, width, label='Vulnerability', color='#e74c3c', alpha=0.8)
    bars2 = ax5.bar(x + width/2, suit_auc, width, label='Suitability', color='#3498db', alpha=0.8)

    ax5.set_ylabel('ROC-AUC (Macro)', fontsize=11)
    ax5.set_title('ROC-AUC Comparison', fontsize=12, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels([n[:12] for n in MODELS.keys()], rotation=15, ha='right', fontsize=9)
    ax5.legend(fontsize=9)
    ax5.set_ylim(0.7, 1.0)
    ax5.grid(True, alpha=0.3, axis='y')

    for bar in bars1:
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    # Plot 6: Summary table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    # Create summary table
    best_vuln = max(vuln_results.items(), key=lambda x: x[1]['cv_f1'])
    best_suit = max(suit_results.items(), key=lambda x: x[1]['cv_f1'])

    summary_text = f"""
    BEST MODELS SUMMARY
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    VULNERABILITY:
    Best Model: {best_vuln[0]}
    F1 Score: {best_vuln[1]['cv_f1']:.4f}
    Accuracy: {best_vuln[1]['cv_accuracy']:.4f}
    ROC-AUC: {best_vuln[1]['roc_auc']['macro']:.4f}

    SUITABILITY:
    Best Model: {best_suit[0]}
    F1 Score: {best_suit[1]['cv_f1']:.4f}
    Accuracy: {best_suit[1]['cv_accuracy']:.4f}
    ROC-AUC: {best_suit[1]['roc_auc']['macro']:.4f}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Total Districts: 77
    Features Used: {len(feature_cols)}
    Cross-validation: 5-fold
    """

    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#ecf0f1', edgecolor='#34495e'))

    plt.suptitle('Comprehensive Model Performance Comparison', fontsize=18, fontweight='bold', y=0.98)
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_model_comparison(vuln_results, suit_results, INFOGRAPHICS_DIR / 'model_comparison_comprehensive.png')

# ============================================================================
# SECTION 10: CLASSIFICATION DISTRIBUTION INFOGRAPHICS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 10: GENERATING DISTRIBUTION INFOGRAPHICS")
print("=" * 80)

def plot_distribution_infographic(master_df, filename):
    """Create comprehensive distribution infographic"""

    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    # Plot 1: Vulnerability Distribution (Pie)
    ax1 = fig.add_subplot(gs[0, 0])
    vuln_counts = master_df['vulnerability_class'].value_counts()
    colors_vuln = ['#2ecc71', '#f1c40f', '#e74c3c']
    wedges, texts, autotexts = ax1.pie(vuln_counts, labels=vuln_counts.index, autopct='%1.1f%%',
                                        colors=colors_vuln, explode=[0.02, 0, 0.02],
                                        shadow=True, startangle=90)
    ax1.set_title('Vulnerability Distribution\n(What\'s at Risk)', fontsize=13, fontweight='bold')

    # Plot 2: Suitability Distribution (Pie)
    ax2 = fig.add_subplot(gs[0, 1])
    suit_counts = master_df['suitability_class'].value_counts()
    colors_suit = ['#e74c3c', '#f1c40f', '#2ecc71']
    wedges, texts, autotexts = ax2.pie(suit_counts, labels=suit_counts.index, autopct='%1.1f%%',
                                        colors=colors_suit, explode=[0.02, 0, 0.02],
                                        shadow=True, startangle=90)
    ax2.set_title('Suitability Distribution\n(How Good for Farming)', fontsize=13, fontweight='bold')

    # Plot 3: Cross-tabulation Heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    cross_tab = pd.crosstab(master_df['vulnerability_class'], master_df['suitability_class'])
    sns.heatmap(cross_tab, annot=True, fmt='d', cmap='YlOrRd', ax=ax3,
               cbar_kws={'label': 'Number of Districts'})
    ax3.set_title('Vulnerability vs Suitability\nCross-tabulation', fontsize=13, fontweight='bold')
    ax3.set_xlabel('Suitability Class')
    ax3.set_ylabel('Vulnerability Class')

    # Plot 4: Score Distribution (Histogram)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(master_df['vulnerability_score'], bins=15, alpha=0.7, color='#e74c3c',
            label='Vulnerability', edgecolor='white')
    ax4.hist(master_df['suitability_score'], bins=15, alpha=0.7, color='#3498db',
            label='Suitability', edgecolor='white')
    ax4.set_xlabel('Score', fontsize=11)
    ax4.set_ylabel('Number of Districts', fontsize=11)
    ax4.set_title('Score Distribution', fontsize=13, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Plot 5: Score Box Plot
    ax5 = fig.add_subplot(gs[1, 1])
    data_to_plot = [master_df['vulnerability_score'], master_df['suitability_score']]
    bp = ax5.boxplot(data_to_plot, labels=['Vulnerability', 'Suitability'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#e74c3c')
    bp['boxes'][1].set_facecolor('#3498db')
    ax5.set_ylabel('Score', fontsize=11)
    ax5.set_title('Score Distribution (Box Plot)', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # Plot 6: Score Scatter Plot
    ax6 = fig.add_subplot(gs[1, 2])

    # Color by vulnerability class
    colors = master_df['vulnerability_class'].map({
        'Low Vulnerability': '#2ecc71',
        'Medium Vulnerability': '#f1c40f',
        'High Vulnerability': '#e74c3c'
    })

    scatter = ax6.scatter(master_df['vulnerability_score'], master_df['suitability_score'],
                         c=colors, alpha=0.7, s=80, edgecolors='white')

    ax6.set_xlabel('Vulnerability Score', fontsize=11)
    ax6.set_ylabel('Suitability Score', fontsize=11)
    ax6.set_title('Vulnerability vs Suitability Scores', fontsize=13, fontweight='bold')
    ax6.grid(True, alpha=0.3)

    # Add legend
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Low Vulnerability'),
        Patch(facecolor='#f1c40f', label='Medium Vulnerability'),
        Patch(facecolor='#e74c3c', label='High Vulnerability')
    ]
    ax6.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.suptitle('Agricultural Classification Distribution Analysis', fontsize=18, fontweight='bold', y=0.98)
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   Saved: {filename.name}")

plot_distribution_infographic(master_df, INFOGRAPHICS_DIR / 'distribution_infographic.png')

# ============================================================================
# SECTION 11: GENERATE COMPREHENSIVE MODEL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 11: GENERATING COMPREHENSIVE MODEL SUMMARY")
print("=" * 80)

# Create comprehensive summary JSON
def create_model_summary():
    """Create comprehensive model summary"""

    best_vuln = max(vuln_results.items(), key=lambda x: x[1]['cv_f1'])
    best_suit = max(suit_results.items(), key=lambda x: x[1]['cv_f1'])

    summary = {
        'metadata': {
            'title': 'Agricultural Vulnerability Zone Classification - Model Evaluation',
            'author': 'Abishek Bimali (Student ID: 210326)',
            'subject': 'STW7072CEM - Machine Learning',
            'institution': 'Softwarica College of IT and E-Commerce',
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_districts': len(master_df),
            'total_features': len(feature_cols),
            'cross_validation_folds': 5
        },
        'vulnerability_analysis': {
            'description': 'Measures what agricultural assets and population are at risk',
            'best_model': {
                'name': best_vuln[0],
                'accuracy': round(best_vuln[1]['cv_accuracy'], 4),
                'f1_score': round(best_vuln[1]['cv_f1'], 4),
                'precision': round(best_vuln[1]['cv_precision'], 4),
                'recall': round(best_vuln[1]['cv_recall'], 4),
                'roc_auc_macro': round(best_vuln[1]['roc_auc']['macro'], 4)
            },
            'class_distribution': dict(master_df['vulnerability_class'].value_counts()),
            'all_models': {
                name: {
                    'accuracy': round(res['cv_accuracy'], 4),
                    'accuracy_std': round(res['cv_accuracy_std'], 4),
                    'f1_score': round(res['cv_f1'], 4),
                    'f1_std': round(res['cv_f1_std'], 4),
                    'precision': round(res['cv_precision'], 4),
                    'recall': round(res['cv_recall'], 4),
                    'roc_auc_macro': round(res['roc_auc']['macro'], 4),
                    'roc_auc_micro': round(res['roc_auc']['micro'], 4),
                    'roc_auc_per_class': {
                        class_names_vuln[i]: round(res['roc_auc'][i], 4) for i in range(n_classes)
                    }
                } for name, res in vuln_results.items()
            }
        },
        'suitability_analysis': {
            'description': 'Measures how suitable conditions are for agriculture',
            'best_model': {
                'name': best_suit[0],
                'accuracy': round(best_suit[1]['cv_accuracy'], 4),
                'f1_score': round(best_suit[1]['cv_f1'], 4),
                'precision': round(best_suit[1]['cv_precision'], 4),
                'recall': round(best_suit[1]['cv_recall'], 4),
                'roc_auc_macro': round(best_suit[1]['roc_auc']['macro'], 4)
            },
            'class_distribution': dict(master_df['suitability_class'].value_counts()),
            'all_models': {
                name: {
                    'accuracy': round(res['cv_accuracy'], 4),
                    'accuracy_std': round(res['cv_accuracy_std'], 4),
                    'f1_score': round(res['cv_f1'], 4),
                    'f1_std': round(res['cv_f1_std'], 4),
                    'precision': round(res['cv_precision'], 4),
                    'recall': round(res['cv_recall'], 4),
                    'roc_auc_macro': round(res['roc_auc']['macro'], 4),
                    'roc_auc_micro': round(res['roc_auc']['micro'], 4),
                    'roc_auc_per_class': {
                        class_names_suit[i]: round(res['roc_auc'][i], 4) for i in range(n_classes)
                    }
                } for name, res in suit_results.items()
            }
        },
        'feature_importance': {
            'vulnerability': {
                'random_forest_top_10': [
                    {'feature': f, 'importance': round(i, 4)}
                    for f, i in zip(feature_cols, vuln_results['Random Forest']['model'].feature_importances_)
                ][:10],
                'gradient_boosting_top_10': [
                    {'feature': f, 'importance': round(i, 4)}
                    for f, i in zip(feature_cols, vuln_results['Gradient Boosting']['model'].feature_importances_)
                ][:10]
            },
            'suitability': {
                'random_forest_top_10': [
                    {'feature': f, 'importance': round(i, 4)}
                    for f, i in zip(feature_cols, suit_results['Random Forest']['model'].feature_importances_)
                ][:10],
                'gradient_boosting_top_10': [
                    {'feature': f, 'importance': round(i, 4)}
                    for f, i in zip(feature_cols, suit_results['Gradient Boosting']['model'].feature_importances_)
                ][:10]
            }
        },
        'generated_visualizations': [
            'roc_curves_vulnerability.png',
            'roc_curves_suitability.png',
            'roc_curves_combined.png',
            'precision_recall_vulnerability.png',
            'precision_recall_suitability.png',
            'radar_vulnerability.png',
            'radar_suitability.png',
            'radar_combined.png',
            'feature_importance_vulnerability.png',
            'feature_importance_suitability.png',
            'learning_curves_vulnerability.png',
            'learning_curves_suitability.png',
            'confusion_matrices_vulnerability.png',
            'confusion_matrices_suitability.png',
            'model_comparison_comprehensive.png',
            'distribution_infographic.png'
        ]
    }

    # Sort feature importance
    for approach in ['vulnerability', 'suitability']:
        for model in ['random_forest_top_10', 'gradient_boosting_top_10']:
            summary['feature_importance'][approach][model] = sorted(
                summary['feature_importance'][approach][model],
                key=lambda x: x['importance'],
                reverse=True
            )[:10]

    return summary

summary = create_model_summary()

# Save JSON summary
with open(INFOGRAPHICS_DIR / 'model_summary_comprehensive.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)
print(f"   Saved: model_summary_comprehensive.json")

# ============================================================================
# SECTION 12: GENERATE HTML REPORT
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 12: GENERATING HTML REPORT")
print("=" * 80)

def generate_html_report(summary, filename):
    """Generate comprehensive HTML report"""

    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Evaluation Report - Agricultural Vulnerability Classification</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        .header .subtitle {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        .header .meta {{
            margin-top: 20px;
            font-size: 0.95em;
            opacity: 0.8;
        }}
        .content {{
            padding: 40px;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .section-title {{
            font-size: 1.8em;
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-bottom: 25px;
        }}
        .cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 25px;
            margin-bottom: 30px;
        }}
        .card {{
            background: #f8f9fa;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }}
        .card:hover {{
            transform: translateY(-5px);
        }}
        .card-title {{
            font-size: 1.3em;
            color: #2c3e50;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
        }}
        .card-title .icon {{
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-right: 12px;
            font-size: 1.2em;
        }}
        .vulnerability .icon {{
            background: linear-gradient(135deg, #e74c3c, #c0392b);
            color: white;
        }}
        .suitability .icon {{
            background: linear-gradient(135deg, #27ae60, #2ecc71);
            color: white;
        }}
        .metric {{
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #e0e0e0;
        }}
        .metric:last-child {{
            border-bottom: none;
        }}
        .metric-label {{
            color: #666;
        }}
        .metric-value {{
            font-weight: bold;
            color: #2c3e50;
        }}
        .highlight {{
            background: linear-gradient(135deg, #3498db, #2980b9);
            color: white;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.9em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #e0e0e0;
        }}
        th {{
            background: linear-gradient(135deg, #2c3e50, #34495e);
            color: white;
            font-weight: 600;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .best-model {{
            background: #d4edda !important;
        }}
        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 25px;
            margin: 25px 0;
        }}
        .image-card {{
            background: white;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 5px 20px rgba(0,0,0,0.15);
        }}
        .image-card img {{
            width: 100%;
            height: auto;
            display: block;
        }}
        .image-card .caption {{
            padding: 15px;
            text-align: center;
            font-weight: 500;
            color: #2c3e50;
            background: #f8f9fa;
        }}
        .footer {{
            background: #2c3e50;
            color: white;
            padding: 30px;
            text-align: center;
        }}
        .footer a {{
            color: #3498db;
        }}
        .badge {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 500;
            margin: 2px;
        }}
        .badge-success {{ background: #d4edda; color: #155724; }}
        .badge-warning {{ background: #fff3cd; color: #856404; }}
        .badge-danger {{ background: #f8d7da; color: #721c24; }}
        .badge-info {{ background: #d1ecf1; color: #0c5460; }}
        .stats-row {{
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 15px;
            margin: 25px 0;
        }}
        .stat-item {{
            text-align: center;
            padding: 20px;
            color: white;
        }}
        .stat-value {{
            font-size: 2.5em;
            font-weight: bold;
        }}
        .stat-label {{
            font-size: 1em;
            opacity: 0.9;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Model Evaluation Report</h1>
            <div class="subtitle">Agricultural Vulnerability Zone Classification - Nepal</div>
            <div class="meta">
                <p><strong>Author:</strong> {summary['metadata']['author']}</p>
                <p><strong>Subject:</strong> {summary['metadata']['subject']}</p>
                <p><strong>Generated:</strong> {summary['metadata']['generation_date']}</p>
            </div>
        </div>

        <div class="content">
            <!-- Key Statistics -->
            <div class="stats-row">
                <div class="stat-item">
                    <div class="stat-value">{summary['metadata']['total_districts']}</div>
                    <div class="stat-label">Districts Analyzed</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{summary['metadata']['total_features']}</div>
                    <div class="stat-label">Features Used</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">4</div>
                    <div class="stat-label">ML Models</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{summary['metadata']['cross_validation_folds']}</div>
                    <div class="stat-label">CV Folds</div>
                </div>
            </div>

            <!-- Best Models Summary -->
            <div class="section">
                <h2 class="section-title">Best Models Summary</h2>
                <div class="cards">
                    <div class="card vulnerability">
                        <div class="card-title">
                            <div class="icon">V</div>
                            Vulnerability Classification
                        </div>
                        <div class="metric">
                            <span class="metric-label">Best Model</span>
                            <span class="metric-value highlight">{summary['vulnerability_analysis']['best_model']['name']}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">F1 Score</span>
                            <span class="metric-value">{summary['vulnerability_analysis']['best_model']['f1_score']:.4f}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Accuracy</span>
                            <span class="metric-value">{summary['vulnerability_analysis']['best_model']['accuracy']:.4f}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">ROC-AUC (Macro)</span>
                            <span class="metric-value">{summary['vulnerability_analysis']['best_model']['roc_auc_macro']:.4f}</span>
                        </div>
                    </div>

                    <div class="card suitability">
                        <div class="card-title">
                            <div class="icon">S</div>
                            Suitability Classification
                        </div>
                        <div class="metric">
                            <span class="metric-label">Best Model</span>
                            <span class="metric-value highlight">{summary['suitability_analysis']['best_model']['name']}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">F1 Score</span>
                            <span class="metric-value">{summary['suitability_analysis']['best_model']['f1_score']:.4f}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Accuracy</span>
                            <span class="metric-value">{summary['suitability_analysis']['best_model']['accuracy']:.4f}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">ROC-AUC (Macro)</span>
                            <span class="metric-value">{summary['suitability_analysis']['best_model']['roc_auc_macro']:.4f}</span>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Vulnerability Model Comparison -->
            <div class="section">
                <h2 class="section-title">Vulnerability Model Performance</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>F1 Score</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>ROC-AUC</th>
                        </tr>
                    </thead>
                    <tbody>
"""

    best_vuln_model = summary['vulnerability_analysis']['best_model']['name']
    for model_name, metrics in summary['vulnerability_analysis']['all_models'].items():
        is_best = 'best-model' if model_name == best_vuln_model else ''
        html_content += f"""
                        <tr class="{is_best}">
                            <td><strong>{model_name}</strong></td>
                            <td>{metrics['accuracy']:.4f} ± {metrics['accuracy_std']:.4f}</td>
                            <td>{metrics['f1_score']:.4f} ± {metrics['f1_std']:.4f}</td>
                            <td>{metrics['precision']:.4f}</td>
                            <td>{metrics['recall']:.4f}</td>
                            <td>{metrics['roc_auc_macro']:.4f}</td>
                        </tr>
"""

    html_content += """
                    </tbody>
                </table>
            </div>

            <!-- Suitability Model Comparison -->
            <div class="section">
                <h2 class="section-title">Suitability Model Performance</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>F1 Score</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>ROC-AUC</th>
                        </tr>
                    </thead>
                    <tbody>
"""

    best_suit_model = summary['suitability_analysis']['best_model']['name']
    for model_name, metrics in summary['suitability_analysis']['all_models'].items():
        is_best = 'best-model' if model_name == best_suit_model else ''
        html_content += f"""
                        <tr class="{is_best}">
                            <td><strong>{model_name}</strong></td>
                            <td>{metrics['accuracy']:.4f} ± {metrics['accuracy_std']:.4f}</td>
                            <td>{metrics['f1_score']:.4f} ± {metrics['f1_std']:.4f}</td>
                            <td>{metrics['precision']:.4f}</td>
                            <td>{metrics['recall']:.4f}</td>
                            <td>{metrics['roc_auc_macro']:.4f}</td>
                        </tr>
"""

    html_content += """
                    </tbody>
                </table>
            </div>

            <!-- Visualizations -->
            <div class="section">
                <h2 class="section-title">Model Evaluation Visualizations</h2>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">ROC Curves</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="roc_curves_vulnerability.png" alt="ROC Curves - Vulnerability">
                        <div class="caption">ROC Curves - Vulnerability Classification</div>
                    </div>
                    <div class="image-card">
                        <img src="roc_curves_suitability.png" alt="ROC Curves - Suitability">
                        <div class="caption">ROC Curves - Suitability Classification</div>
                    </div>
                </div>

                <div class="image-grid">
                    <div class="image-card">
                        <img src="roc_curves_combined.png" alt="Combined ROC Curves">
                        <div class="caption">Combined ROC Curve Comparison</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Model Performance Radar Charts</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="radar_combined.png" alt="Radar Charts">
                        <div class="caption">Model Performance Radar Comparison</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Comprehensive Model Comparison</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="model_comparison_comprehensive.png" alt="Model Comparison">
                        <div class="caption">Comprehensive Model Performance Comparison</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Confusion Matrices</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="confusion_matrices_vulnerability.png" alt="Confusion Matrices - Vulnerability">
                        <div class="caption">Confusion Matrices - Vulnerability</div>
                    </div>
                    <div class="image-card">
                        <img src="confusion_matrices_suitability.png" alt="Confusion Matrices - Suitability">
                        <div class="caption">Confusion Matrices - Suitability</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Learning Curves</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="learning_curves_vulnerability.png" alt="Learning Curves - Vulnerability">
                        <div class="caption">Learning Curves - Vulnerability</div>
                    </div>
                    <div class="image-card">
                        <img src="learning_curves_suitability.png" alt="Learning Curves - Suitability">
                        <div class="caption">Learning Curves - Suitability</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Feature Importance Analysis</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="feature_importance_vulnerability.png" alt="Feature Importance - Vulnerability">
                        <div class="caption">Feature Importance - Vulnerability</div>
                    </div>
                    <div class="image-card">
                        <img src="feature_importance_suitability.png" alt="Feature Importance - Suitability">
                        <div class="caption">Feature Importance - Suitability</div>
                    </div>
                </div>

                <h3 style="margin: 25px 0 15px 0; color: #2c3e50;">Distribution Analysis</h3>
                <div class="image-grid">
                    <div class="image-card">
                        <img src="distribution_infographic.png" alt="Distribution Infographic">
                        <div class="caption">Classification Distribution Analysis</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="footer">
            <p>Agricultural Vulnerability Zone Classification - Nepal</p>
            <p>Machine Learning Project Report</p>
            <p style="margin-top: 15px; opacity: 0.8;">
                Generated on {summary['metadata']['generation_date']}
            </p>
        </div>
    </div>
</body>
</html>
"""

    with open(filename, 'w') as f:
        f.write(html_content)
    print(f"   Saved: {filename.name}")

generate_html_report(summary, INFOGRAPHICS_DIR / 'model_evaluation_report.html')

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("MODEL EVALUATION AND INFOGRAPHICS GENERATION COMPLETE!")
print("=" * 80)

print(f"\nAll outputs saved to: {INFOGRAPHICS_DIR}")
print("\nGenerated Files:")
print("-" * 50)

for viz in summary['generated_visualizations']:
    print(f"   - {viz}")

print(f"   - model_summary_comprehensive.json")
print(f"   - model_evaluation_report.html")

print("\n" + "=" * 80)
print("SUMMARY OF RESULTS")
print("=" * 80)

print(f"""
VULNERABILITY CLASSIFICATION:
   Best Model: {summary['vulnerability_analysis']['best_model']['name']}
   F1 Score: {summary['vulnerability_analysis']['best_model']['f1_score']:.4f}
   Accuracy: {summary['vulnerability_analysis']['best_model']['accuracy']:.4f}
   ROC-AUC: {summary['vulnerability_analysis']['best_model']['roc_auc_macro']:.4f}

SUITABILITY CLASSIFICATION:
   Best Model: {summary['suitability_analysis']['best_model']['name']}
   F1 Score: {summary['suitability_analysis']['best_model']['f1_score']:.4f}
   Accuracy: {summary['suitability_analysis']['best_model']['accuracy']:.4f}
   ROC-AUC: {summary['suitability_analysis']['best_model']['roc_auc_macro']:.4f}
""")

print("\nTo view the report, open:")
print(f"   {INFOGRAPHICS_DIR / 'model_evaluation_report.html'}")
