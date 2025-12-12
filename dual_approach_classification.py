"""
Dual-Approach Agricultural Zone Classification for Nepal
=========================================================
This model implements TWO classification approaches:

1. VULNERABILITY APPROACH: Measures what's at risk
   - High Vulnerability = More agricultural assets/people at risk
   - Terai (high production) = High Vulnerability (more at stake)

2. SUITABILITY APPROACH: Measures how suitable for farming
   - High Suitability = Better conditions for agriculture
   - Terai (good soil, climate) = High Suitability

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
import seaborn as sns
from matplotlib.patches import Patch

# Machine Learning - Only specified algorithms
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif

# Geospatial
import geopandas as gpd
import folium

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')

# Configuration
BASE_DIR = Path('/home/digitech/Desktop/pro/Machine-Learning-Approach-to-Classify-the-Agricultural-Vulnerability-Zones-in-Nepal')
DATASET_DIR = BASE_DIR / 'dataset'
SOILDATA_DIR = BASE_DIR / 'soildata'
OUTPUT_DIR = BASE_DIR / 'output'
MODELS_DIR = BASE_DIR / 'trained_models'
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("=" * 80)
print("DUAL-APPROACH AGRICULTURAL ZONE CLASSIFICATION FOR NEPAL")
print("=" * 80)
print(f"Author: Abishek Bimali (Student ID: 210326)")
print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)

# ============================================================================
# SECTION 1: DATA LOADING
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 1: DATA LOADING")
print("=" * 80)


def load_all_data():
    """Load all data sources"""

    print("\n1.1 Loading Climate Data...")
    # Temperature
    temp_file = DATASET_DIR / '2.1-annual-minimum-and-maximum-temperature-by-stations-.csv'
    df_temp = pd.read_csv(temp_file, skiprows=1)
    df_temp.columns = df_temp.columns.str.strip()
    df_temp.replace(['NA', 'NA ', ' NA', '', ' '], np.nan, inplace=True)

    for col in df_temp.columns:
        if col not in ['station', 'district', 'S.N.']:
            df_temp[col] = pd.to_numeric(df_temp[col], errors='coerce')

    df_temp['district'] = df_temp['district'].astype(str).str.strip().str.title()

    max_cols = [c for c in df_temp.columns if 'max' in c.lower() and df_temp[c].dtype in ['float64', 'int64']]
    min_cols = [c for c in df_temp.columns if 'min' in c.lower() and df_temp[c].dtype in ['float64', 'int64']]

    df_temp['avg_max_temp'] = df_temp[max_cols].mean(axis=1) if max_cols else np.nan
    df_temp['avg_min_temp'] = df_temp[min_cols].mean(axis=1) if min_cols else np.nan
    df_temp['temp_range'] = df_temp['avg_max_temp'] - df_temp['avg_min_temp']
    df_temp['temp_mean'] = (df_temp['avg_max_temp'] + df_temp['avg_min_temp']) / 2

    elev_col = [c for c in df_temp.columns if 'elevation' in c.lower() or 'masl' in c.lower()]
    df_temp['elevation'] = pd.to_numeric(df_temp[elev_col[0]], errors='coerce') if elev_col else np.nan

    temp_by_district = df_temp.groupby('district').agg({
        'avg_max_temp': 'mean',
        'avg_min_temp': 'mean',
        'temp_range': 'mean',
        'temp_mean': 'mean',
        'elevation': 'mean'
    }).reset_index()

    print(f"   Temperature: {len(temp_by_district)} districts")

    print("\n1.2 Loading Soil Data...")
    # Soil degradation
    soil_deg_file = DATASET_DIR / 'table-20-soil-degradation.csv'
    df_soil_deg = pd.read_csv(soil_deg_file)
    df_soil_deg_t = df_soil_deg.set_index('District').T.reset_index()
    df_soil_deg_t.columns = ['district'] + list(df_soil_deg_t.columns[1:])

    # Comprehensive soil data
    soil_files = list(SOILDATA_DIR.glob('*.csv'))
    all_soil = []
    for f in soil_files:
        try:
            all_soil.append(pd.read_csv(f))
        except:
            pass

    if all_soil:
        df_soil = pd.concat(all_soil, ignore_index=True)

        # Clean numeric columns
        for col in ['ph', 'organic_matter', 'total_nitrogen', 'potassium', 'p2o5', 'boron', 'zinc', 'sand', 'clay', 'slit']:
            if col in df_soil.columns:
                df_soil[col] = pd.to_numeric(df_soil[col].astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')

        if 'slit' in df_soil.columns:
            df_soil = df_soil.rename(columns={'slit': 'silt'})

        # Filter valid
        df_soil = df_soil[(df_soil['ph'].notna()) & (df_soil['ph'] >= 3) & (df_soil['ph'] <= 10)]
        df_soil['district'] = df_soil['district'].astype(str).str.strip().str.title()

        # Aggregate
        soil_agg = df_soil.groupby('district').agg({
            'ph': 'mean',
            'organic_matter': 'mean',
            'total_nitrogen': 'mean',
            'potassium': 'mean',
            'p2o5': 'mean'
        }).reset_index()
        soil_agg.columns = ['district', 'soil_ph', 'soil_om', 'soil_nitrogen', 'soil_potassium', 'soil_phosphorus']

        print(f"   Soil properties: {len(soil_agg)} districts, {len(df_soil)} samples")
    else:
        soil_agg = None

    print("\n1.3 Loading Agricultural Data...")
    # Paddy
    df_paddy = pd.read_csv(DATASET_DIR / 'table-8.1-paddy-production-seeds-and-pesticides.csv')
    df_paddy_t = df_paddy.set_index('District').T.reset_index()
    df_paddy_t.columns = ['district'] + [f'paddy_{c}' for c in df_paddy_t.columns[1:]]

    print(f"   Agricultural: {len(df_paddy_t)} districts")

    print("\n1.4 Loading Population Data...")
    df_pop = pd.read_csv(DATASET_DIR / 'table-26.1-farm-population-by-age-and-sex.csv')
    df_pop_t = df_pop.set_index('District').T.reset_index()
    df_pop_t.columns = ['district'] + [f'pop_{c}' for c in df_pop_t.columns[1:]]

    print(f"   Population: {len(df_pop_t)} districts")

    return temp_by_district, df_soil_deg_t, soil_agg, df_paddy_t, df_pop_t


temp_data, soil_deg_data, soil_props, agri_data, pop_data = load_all_data()

# ============================================================================
# SECTION 2: CREATE MASTER DATASET
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 2: CREATING MASTER DATASET")
print("=" * 80)


def standardize_district(name):
    if pd.isna(name):
        return name
    name = str(name).strip().title()
    replacements = {
        'Kavrepalanchok': 'Kabhrepalanchok',
        'Chitwan': 'Chitawan',
    }
    return replacements.get(name, name)


# Start with soil degradation (77 districts)
master_df = soil_deg_data.copy()
master_df['district'] = master_df['district'].apply(standardize_district)

# Convert all columns to numeric except district
for col in master_df.columns:
    if col != 'district':
        master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

# Merge temperature
temp_data['district'] = temp_data['district'].apply(standardize_district)
master_df = master_df.merge(temp_data, on='district', how='left')

# Merge soil properties
if soil_props is not None:
    soil_props['district'] = soil_props['district'].apply(standardize_district)
    master_df = master_df.merge(soil_props, on='district', how='left')

# Merge agricultural data (select key columns)
agri_data['district'] = agri_data['district'].apply(standardize_district)
agri_cols = ['district'] + [c for c in agri_data.columns if 'Total' in c][:5]
master_df = master_df.merge(agri_data[agri_cols], on='district', how='left')

# Merge population data (select key columns)
pop_data['district'] = pop_data['district'].apply(standardize_district)
pop_cols = ['district'] + [c for c in pop_data.columns if 'Total' in c][:5]
master_df = master_df.merge(pop_data[pop_cols], on='district', how='left')

# Convert all to numeric and impute
for col in master_df.columns:
    if col != 'district':
        master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

imputer = SimpleImputer(strategy='median')
numeric_cols = master_df.select_dtypes(include=[np.number]).columns
master_df[numeric_cols] = imputer.fit_transform(master_df[numeric_cols])

print(f"Master dataset: {len(master_df)} districts, {len(master_df.columns)} columns")

# ============================================================================
# SECTION 3: CREATE DUAL INDICES
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 3: CREATING DUAL CLASSIFICATION INDICES")
print("=" * 80)


def normalize(series):
    """Normalize to 0-1 range"""
    min_val, max_val = series.min(), series.max()
    if max_val - min_val == 0:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


# -------------------------------------------------------------------------
# APPROACH 1: VULNERABILITY INDEX (What's at Risk)
# High value = More agricultural assets/production at risk
# -------------------------------------------------------------------------
print("\n--- APPROACH 1: VULNERABILITY INDEX ---")
print("Logic: High Vulnerability = More at risk (Terai = High)")

# Component 1: Agricultural Exposure (more production = more at risk)
agri_intensity_cols = [c for c in master_df.columns if 'paddy' in c.lower() or 'holding' in c.lower() or 'area' in c.lower()]
if agri_intensity_cols:
    master_df['agri_exposure'] = master_df[agri_intensity_cols].apply(normalize).mean(axis=1)
else:
    master_df['agri_exposure'] = 0.5

# Component 2: Population Exposure (more farm population = more at risk)
pop_cols = [c for c in master_df.columns if 'pop_' in c.lower()]
if pop_cols:
    master_df['pop_exposure'] = master_df[pop_cols].apply(normalize).mean(axis=1)
else:
    master_df['pop_exposure'] = 0.5

# Component 3: Climate Risk (higher temp variability = more risk)
if 'temp_range' in master_df.columns:
    master_df['climate_risk'] = normalize(master_df['temp_range'])
else:
    master_df['climate_risk'] = 0.5

# Component 4: Soil Degradation Risk
deg_cols = [c for c in master_df.columns if 'degradation' in c.lower() or 'erosion' in c.lower()]
if deg_cols:
    master_df['soil_deg_risk'] = master_df[deg_cols].apply(normalize).mean(axis=1)
else:
    master_df['soil_deg_risk'] = 0.5

# VULNERABILITY SCORE (Higher = More at Risk)
master_df['vulnerability_score'] = (
    0.30 * master_df['agri_exposure'] +      # More production at stake
    0.25 * master_df['pop_exposure'] +        # More people dependent
    0.25 * master_df['climate_risk'] +        # Climate exposure
    0.20 * master_df['soil_deg_risk']         # Soil degradation
)

# Classification
master_df['vulnerability_class'] = pd.qcut(
    master_df['vulnerability_score'], q=3,
    labels=['Low Vulnerability', 'Medium Vulnerability', 'High Vulnerability']
)

print(f"Vulnerability Distribution: {master_df['vulnerability_class'].value_counts().to_dict()}")

# -------------------------------------------------------------------------
# APPROACH 2: SUITABILITY INDEX (How Good for Farming)
# High value = Better conditions for agriculture
# -------------------------------------------------------------------------
print("\n--- APPROACH 2: SUITABILITY INDEX ---")
print("Logic: High Suitability = Better for farming (Terai = High)")

# Component 1: Soil Quality (higher = better)
if 'soil_ph' in master_df.columns:
    # Optimal pH is 5.5-7.0, score based on proximity
    master_df['soil_ph_score'] = 1 - abs(master_df['soil_ph'] - 6.25) / 3
    master_df['soil_ph_score'] = master_df['soil_ph_score'].clip(0, 1)
else:
    master_df['soil_ph_score'] = 0.5

if 'soil_om' in master_df.columns:
    master_df['soil_om_score'] = normalize(master_df['soil_om'])
else:
    master_df['soil_om_score'] = 0.5

if 'soil_nitrogen' in master_df.columns:
    master_df['soil_n_score'] = normalize(master_df['soil_nitrogen'])
else:
    master_df['soil_n_score'] = 0.5

master_df['soil_quality'] = (master_df['soil_ph_score'] + master_df['soil_om_score'] + master_df['soil_n_score']) / 3

# Component 2: Climate Suitability (moderate temp = better, low elevation = better for crops)
if 'temp_mean' in master_df.columns:
    # Optimal temp around 20-25C for most crops
    master_df['temp_suitability'] = 1 - abs(master_df['temp_mean'] - 22.5) / 15
    master_df['temp_suitability'] = master_df['temp_suitability'].clip(0, 1)
else:
    master_df['temp_suitability'] = 0.5

if 'elevation' in master_df.columns:
    # Lower elevation = better for most agriculture (Terai is low)
    master_df['elevation_suitability'] = 1 - normalize(master_df['elevation'])
else:
    master_df['elevation_suitability'] = 0.5

master_df['climate_suitability'] = (master_df['temp_suitability'] + master_df['elevation_suitability']) / 2

# Component 3: Agricultural Productivity (proxy for good conditions)
if agri_intensity_cols:
    # High production indicates suitable conditions
    master_df['productivity_indicator'] = master_df[agri_intensity_cols].apply(normalize).mean(axis=1)
else:
    master_df['productivity_indicator'] = 0.5

# Component 4: Low Degradation (inverse of degradation = good condition)
master_df['soil_health'] = 1 - master_df['soil_deg_risk']

# SUITABILITY SCORE (Higher = Better for Farming)
master_df['suitability_score'] = (
    0.30 * master_df['soil_quality'] +           # Good soil
    0.25 * master_df['climate_suitability'] +    # Good climate
    0.25 * master_df['productivity_indicator'] + # Proven productivity
    0.20 * master_df['soil_health']              # Low degradation
)

# Classification
master_df['suitability_class'] = pd.qcut(
    master_df['suitability_score'], q=3,
    labels=['Low Suitability', 'Medium Suitability', 'High Suitability']
)

print(f"Suitability Distribution: {master_df['suitability_class'].value_counts().to_dict()}")

# Save processed data
master_df.to_csv(OUTPUT_DIR / 'dual_approach_master_data.csv', index=False)

# ============================================================================
# SECTION 4: MACHINE LEARNING CLASSIFICATION
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 4: MACHINE LEARNING CLASSIFICATION")
print("=" * 80)
print("Models: Random Forest, SVM, Gradient Boosting, Logistic Regression")

# Define models (only the 4 specified)
MODELS = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
}

# Cross-validation setup
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

# Feature columns (exclude target and index columns)
exclude_cols = ['district', 'vulnerability_score', 'vulnerability_class',
                'suitability_score', 'suitability_class',
                'agri_exposure', 'pop_exposure', 'climate_risk', 'soil_deg_risk',
                'soil_quality', 'climate_suitability', 'productivity_indicator', 'soil_health',
                'soil_ph_score', 'soil_om_score', 'soil_n_score', 'temp_suitability', 'elevation_suitability']

feature_cols = [c for c in master_df.columns if c not in exclude_cols and master_df[c].dtype in ['float64', 'int64']]

X = master_df[feature_cols].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Store results for both approaches
all_results = {}


def train_and_evaluate(approach_name, y_series, class_labels):
    """Train and evaluate all models for a given approach"""
    print(f"\n--- Training for {approach_name} ---")

    le = LabelEncoder()
    y = le.fit_transform(y_series)

    results = {}

    for name, model in MODELS.items():
        print(f"\n   {name}...")

        # Cross-validation
        cv_acc = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
        cv_f1 = cross_val_score(model, X_scaled, y, cv=cv, scoring='f1_weighted')
        y_pred_cv = cross_val_predict(model, X_scaled, y, cv=cv)

        # Fit final model
        model.fit(X_scaled, y)

        results[name] = {
            'model': model,
            'cv_accuracy': cv_acc.mean(),
            'cv_accuracy_std': cv_acc.std(),
            'cv_f1': cv_f1.mean(),
            'cv_f1_std': cv_f1.std(),
            'predictions': le.inverse_transform(y_pred_cv),
            'label_encoder': le
        }

        print(f"      CV Accuracy: {cv_acc.mean():.4f} (+/- {cv_acc.std()*2:.4f})")
        print(f"      CV F1 Score: {cv_f1.mean():.4f} (+/- {cv_f1.std()*2:.4f})")

    return results


# Train for VULNERABILITY approach
vuln_results = train_and_evaluate(
    "VULNERABILITY (What's at Risk)",
    master_df['vulnerability_class'],
    ['Low Vulnerability', 'Medium Vulnerability', 'High Vulnerability']
)
all_results['vulnerability'] = vuln_results

# Train for SUITABILITY approach
suit_results = train_and_evaluate(
    "SUITABILITY (How Good for Farming)",
    master_df['suitability_class'],
    ['Low Suitability', 'Medium Suitability', 'High Suitability']
)
all_results['suitability'] = suit_results

# ============================================================================
# SECTION 5: SELECT BEST MODELS AND CREATE FINAL PREDICTIONS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 5: MODEL COMPARISON AND SELECTION")
print("=" * 80)


def get_best_model(results):
    """Get best model based on CV F1 score"""
    best_name = max(results, key=lambda x: results[x]['cv_f1'])
    return best_name, results[best_name]


# Best models
best_vuln_name, best_vuln = get_best_model(vuln_results)
best_suit_name, best_suit = get_best_model(suit_results)

print(f"\nBest Vulnerability Model: {best_vuln_name} (CV F1: {best_vuln['cv_f1']:.4f})")
print(f"Best Suitability Model: {best_suit_name} (CV F1: {best_suit['cv_f1']:.4f})")

# Create comparison table
print("\n--- Model Comparison ---")
comparison_data = []

for approach, results in [('Vulnerability', vuln_results), ('Suitability', suit_results)]:
    for model_name, res in results.items():
        comparison_data.append({
            'Approach': approach,
            'Model': model_name,
            'CV Accuracy': f"{res['cv_accuracy']:.4f}",
            'CV F1': f"{res['cv_f1']:.4f}",
            'CV F1 Std': f"{res['cv_f1_std']:.4f}"
        })

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))
comparison_df.to_csv(OUTPUT_DIR / 'dual_approach_model_comparison.csv', index=False)

# ============================================================================
# SECTION 5.5: SAVE TRAINED MODELS
# ============================================================================

print("\n" + "=" * 80)
print("SAVING TRAINED MODELS")
print("=" * 80)

# Save scaler
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
print(f"   Saved: scaler.pkl")

# Save feature columns list
joblib.dump(feature_cols, MODELS_DIR / 'feature_columns.pkl')
print(f"   Saved: feature_columns.pkl")

# Save all vulnerability models
print("\n   Vulnerability Models:")
for model_name, res in vuln_results.items():
    safe_name = model_name.lower().replace(' ', '_')
    model_path = MODELS_DIR / f'vulnerability_{safe_name}.pkl'
    joblib.dump(res['model'], model_path)
    print(f"      Saved: vulnerability_{safe_name}.pkl")

# Save vulnerability label encoder
joblib.dump(vuln_results[best_vuln_name]['label_encoder'], MODELS_DIR / 'vulnerability_label_encoder.pkl')
print(f"   Saved: vulnerability_label_encoder.pkl")

# Save all suitability models
print("\n   Suitability Models:")
for model_name, res in suit_results.items():
    safe_name = model_name.lower().replace(' ', '_')
    model_path = MODELS_DIR / f'suitability_{safe_name}.pkl'
    joblib.dump(res['model'], model_path)
    print(f"      Saved: suitability_{safe_name}.pkl")

# Save suitability label encoder
joblib.dump(suit_results[best_suit_name]['label_encoder'], MODELS_DIR / 'suitability_label_encoder.pkl')
print(f"   Saved: suitability_label_encoder.pkl")

# Save model metadata
model_metadata = {
    'best_vulnerability_model': best_vuln_name,
    'best_suitability_model': best_suit_name,
    'vulnerability_models': list(vuln_results.keys()),
    'suitability_models': list(suit_results.keys()),
    'feature_count': len(feature_cols),
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'model_performances': {
        'vulnerability': {name: {'cv_f1': res['cv_f1'], 'cv_accuracy': res['cv_accuracy']}
                          for name, res in vuln_results.items()},
        'suitability': {name: {'cv_f1': res['cv_f1'], 'cv_accuracy': res['cv_accuracy']}
                        for name, res in suit_results.items()}
    }
}

with open(MODELS_DIR / 'model_metadata.json', 'w') as f:
    json.dump(model_metadata, f, indent=2)
print(f"\n   Saved: model_metadata.json")

print(f"\n   All models saved to: {MODELS_DIR}")

# ============================================================================
# SECTION 6: CREATE FINAL CLASSIFICATION RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 6: FINAL CLASSIFICATION RESULTS")
print("=" * 80)

# Create results dataframe
final_results = master_df[['district']].copy()

# Vulnerability results
final_results['vulnerability_score'] = master_df['vulnerability_score']
final_results['vulnerability_class'] = best_vuln['predictions']

# Suitability results
final_results['suitability_score'] = master_df['suitability_score']
final_results['suitability_class'] = best_suit['predictions']

# Add component scores for detailed analysis
final_results['agri_exposure'] = master_df['agri_exposure']
final_results['pop_exposure'] = master_df['pop_exposure']
final_results['climate_risk'] = master_df['climate_risk']
final_results['soil_quality'] = master_df['soil_quality']
final_results['climate_suitability'] = master_df['climate_suitability']

# Sort by vulnerability score
final_results = final_results.sort_values('vulnerability_score', ascending=False)

print("\n--- VULNERABILITY Classification (What's at Risk) ---")
print("High Vulnerability = More at risk if disaster occurs")
print("\nTop 10 HIGH VULNERABILITY (Most at Risk):")
high_vuln = final_results[final_results['vulnerability_class'] == 'High Vulnerability']
print(high_vuln[['district', 'vulnerability_score', 'suitability_class']].head(10).to_string(index=False))

print("\nTop 10 LOW VULNERABILITY (Least at Risk):")
low_vuln = final_results[final_results['vulnerability_class'] == 'Low Vulnerability']
print(low_vuln[['district', 'vulnerability_score', 'suitability_class']].tail(10).to_string(index=False))

print("\n--- SUITABILITY Classification (How Good for Farming) ---")
print("High Suitability = Better conditions for agriculture")

final_results_suit = final_results.sort_values('suitability_score', ascending=False)
print("\nTop 10 HIGH SUITABILITY (Best for Farming):")
high_suit = final_results_suit[final_results_suit['suitability_class'] == 'High Suitability']
print(high_suit[['district', 'suitability_score', 'vulnerability_class']].head(10).to_string(index=False))

print("\nTop 10 LOW SUITABILITY (Challenging for Farming):")
low_suit = final_results_suit[final_results_suit['suitability_class'] == 'Low Suitability']
print(low_suit[['district', 'suitability_score', 'vulnerability_class']].tail(10).to_string(index=False))

# Save results
final_results.to_csv(OUTPUT_DIR / 'dual_approach_classification_results.csv', index=False)

# ============================================================================
# SECTION 7: VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 7: CREATING VISUALIZATIONS")
print("=" * 80)

# 7.1 Model Comparison Plot
print("\n7.1 Creating Model Comparison Plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (approach, results) in enumerate([('Vulnerability', vuln_results), ('Suitability', suit_results)]):
    ax = axes[idx]
    models = list(results.keys())
    f1_scores = [results[m]['cv_f1'] for m in models]
    f1_stds = [results[m]['cv_f1_std'] for m in models]

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
    bars = ax.bar(models, f1_scores, yerr=f1_stds, color=colors, capsize=5, alpha=0.8)

    ax.set_ylabel('CV F1 Score', fontsize=12)
    ax.set_title(f'{approach} Approach\nModel Performance', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_xticklabels(models, rotation=15, ha='right')

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{score:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'dual_approach_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: dual_approach_model_comparison.png")

# 7.2 Confusion Matrices
print("\n7.2 Creating Confusion Matrices...")
fig, axes = plt.subplots(2, 4, figsize=(16, 10))

for row_idx, (approach, results, y_true) in enumerate([
    ('Vulnerability', vuln_results, master_df['vulnerability_class']),
    ('Suitability', suit_results, master_df['suitability_class'])
]):
    for col_idx, model_name in enumerate(MODELS.keys()):
        ax = axes[row_idx, col_idx]
        y_pred = results[model_name]['predictions']
        le = results[model_name]['label_encoder']

        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Low', 'Med', 'High'], yticklabels=['Low', 'Med', 'High'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'{approach[:4]}: {model_name[:10]}...\nF1={results[model_name]["cv_f1"]:.3f}')

plt.suptitle('Confusion Matrices: Vulnerability (Top) vs Suitability (Bottom)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'dual_approach_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: dual_approach_confusion_matrices.png")

# 7.3 Distribution Comparison
print("\n7.3 Creating Distribution Plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Vulnerability Distribution
vuln_counts = final_results['vulnerability_class'].value_counts()
colors_vuln = ['#2ecc71', '#f1c40f', '#e74c3c']
axes[0].pie(vuln_counts, labels=vuln_counts.index, autopct='%1.1f%%', colors=colors_vuln, explode=[0.02, 0, 0.02])
axes[0].set_title('Vulnerability Distribution\n(What\'s at Risk)', fontsize=14, fontweight='bold')

# Suitability Distribution
suit_counts = final_results['suitability_class'].value_counts()
colors_suit = ['#e74c3c', '#f1c40f', '#2ecc71']
axes[1].pie(suit_counts, labels=suit_counts.index, autopct='%1.1f%%', colors=colors_suit, explode=[0.02, 0, 0.02])
axes[1].set_title('Suitability Distribution\n(How Good for Farming)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'dual_approach_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: dual_approach_distribution.png")

# 7.4 Feature Importance
print("\n7.4 Creating Feature Importance Plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 8))

for idx, (approach, results) in enumerate([('Vulnerability', vuln_results), ('Suitability', suit_results)]):
    ax = axes[idx]
    rf_model = results['Random Forest']['model']

    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=True).tail(15)

    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.8, len(importance_df)))
    ax.barh(importance_df['feature'], importance_df['importance'], color=colors)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(f'{approach} Approach\nTop 15 Features', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'dual_approach_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: dual_approach_feature_importance.png")

# ============================================================================
# SECTION 8: CREATE GEOSPATIAL MAPS
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 8: CREATING GEOSPATIAL MAPS")
print("=" * 80)

try:
    geojson_path = BASE_DIR / 'nepal_vulnerability_map' / 'data' / 'nepal_districts_final.geojson'
    nepal_gdf = gpd.read_file(geojson_path)

    # Clean district names
    nepal_gdf['district_clean'] = nepal_gdf['DISTRICT'].str.strip().str.title().str.replace(' ', '')
    final_results['district_clean'] = final_results['district'].str.strip().str.title().str.replace(' ', '')

    # Merge
    nepal_gdf = nepal_gdf.merge(final_results, on='district_clean', how='left')

    # Fill missing
    nepal_gdf['vulnerability_class'] = nepal_gdf['vulnerability_class'].fillna('Medium Vulnerability')
    nepal_gdf['suitability_class'] = nepal_gdf['suitability_class'].fillna('Medium Suitability')
    nepal_gdf['vulnerability_score'] = nepal_gdf['vulnerability_score'].fillna(0.5)
    nepal_gdf['suitability_score'] = nepal_gdf['suitability_score'].fillna(0.5)

    # 8.1 Static Maps
    print("\n8.1 Creating Static Maps...")
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Vulnerability Map
    color_map_vuln = {
        'Low Vulnerability': '#2ecc71',
        'Medium Vulnerability': '#f1c40f',
        'High Vulnerability': '#e74c3c'
    }
    nepal_gdf['color_vuln'] = nepal_gdf['vulnerability_class'].map(color_map_vuln)
    nepal_gdf.plot(ax=axes[0], color=nepal_gdf['color_vuln'], edgecolor='black', linewidth=0.5)
    axes[0].set_title('VULNERABILITY: What\'s at Risk\n(High = More at stake, e.g., Terai)', fontsize=14, fontweight='bold')
    axes[0].set_axis_off()

    legend_vuln = [
        Patch(facecolor='#2ecc71', edgecolor='black', label='Low Vulnerability'),
        Patch(facecolor='#f1c40f', edgecolor='black', label='Medium Vulnerability'),
        Patch(facecolor='#e74c3c', edgecolor='black', label='High Vulnerability')
    ]
    axes[0].legend(handles=legend_vuln, loc='lower left')

    # Suitability Map
    color_map_suit = {
        'Low Suitability': '#e74c3c',
        'Medium Suitability': '#f1c40f',
        'High Suitability': '#2ecc71'
    }
    nepal_gdf['color_suit'] = nepal_gdf['suitability_class'].map(color_map_suit)
    nepal_gdf.plot(ax=axes[1], color=nepal_gdf['color_suit'], edgecolor='black', linewidth=0.5)
    axes[1].set_title('SUITABILITY: How Good for Farming\n(High = Better conditions, e.g., Terai)', fontsize=14, fontweight='bold')
    axes[1].set_axis_off()

    legend_suit = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='Low Suitability'),
        Patch(facecolor='#f1c40f', edgecolor='black', label='Medium Suitability'),
        Patch(facecolor='#2ecc71', edgecolor='black', label='High Suitability')
    ]
    axes[1].legend(handles=legend_suit, loc='lower left')

    plt.suptitle('Dual-Approach Agricultural Zone Classification of Nepal', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'dual_approach_maps.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: dual_approach_maps.png")

    # 8.2 Interactive Map with Toggle
    print("\n8.2 Creating Interactive Map with Approach Toggle...")

    center_lat = nepal_gdf.geometry.centroid.y.mean()
    center_lon = nepal_gdf.geometry.centroid.x.mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles='CartoDB positron')

    # Add Vulnerability Layer
    def style_vuln(feature):
        vuln_class = feature['properties'].get('vulnerability_class', 'Medium Vulnerability')
        colors = {
            'Low Vulnerability': '#2ecc71',
            'Medium Vulnerability': '#f1c40f',
            'High Vulnerability': '#e74c3c'
        }
        return {'fillColor': colors.get(vuln_class, '#cccccc'), 'color': 'black', 'weight': 1, 'fillOpacity': 0.7}

    vuln_layer = folium.FeatureGroup(name='Vulnerability (What\'s at Risk)', show=True)
    folium.GeoJson(
        nepal_gdf,
        style_function=style_vuln,
        tooltip=folium.GeoJsonTooltip(
            fields=['DISTRICT', 'vulnerability_class', 'vulnerability_score', 'suitability_class'],
            aliases=['District:', 'Vulnerability:', 'Vuln. Score:', 'Suitability:']
        )
    ).add_to(vuln_layer)
    vuln_layer.add_to(m)

    # Add Suitability Layer
    def style_suit(feature):
        suit_class = feature['properties'].get('suitability_class', 'Medium Suitability')
        colors = {
            'Low Suitability': '#e74c3c',
            'Medium Suitability': '#f1c40f',
            'High Suitability': '#2ecc71'
        }
        return {'fillColor': colors.get(suit_class, '#cccccc'), 'color': 'black', 'weight': 1, 'fillOpacity': 0.7}

    suit_layer = folium.FeatureGroup(name='Suitability (How Good for Farming)', show=False)
    folium.GeoJson(
        nepal_gdf,
        style_function=style_suit,
        tooltip=folium.GeoJsonTooltip(
            fields=['DISTRICT', 'suitability_class', 'suitability_score', 'vulnerability_class'],
            aliases=['District:', 'Suitability:', 'Suit. Score:', 'Vulnerability:']
        )
    ).add_to(suit_layer)
    suit_layer.add_to(m)

    # Add Layer Control
    folium.LayerControl(collapsed=False).add_to(m)

    # Add Legend
    legend_html = '''
    <div style="position: fixed; bottom: 50px; left: 50px; z-index: 1000; background-color: white;
                padding: 15px; border: 2px solid grey; border-radius: 5px; font-size: 13px; max-width: 280px;">
        <h4 style="margin: 0 0 10px 0; font-size: 14px;">Dual Classification Legend</h4>

        <p style="margin: 5px 0; font-weight: bold;">VULNERABILITY (What's at Risk):</p>
        <p style="margin: 3px 0;"><span style="background-color: #e74c3c; padding: 2px 10px;"></span> High (More at stake)</p>
        <p style="margin: 3px 0;"><span style="background-color: #f1c40f; padding: 2px 10px;"></span> Medium</p>
        <p style="margin: 3px 0;"><span style="background-color: #2ecc71; padding: 2px 10px;"></span> Low (Less at stake)</p>

        <hr style="margin: 10px 0;">

        <p style="margin: 5px 0; font-weight: bold;">SUITABILITY (How Good for Farming):</p>
        <p style="margin: 3px 0;"><span style="background-color: #2ecc71; padding: 2px 10px;"></span> High (Good conditions)</p>
        <p style="margin: 3px 0;"><span style="background-color: #f1c40f; padding: 2px 10px;"></span> Medium</p>
        <p style="margin: 3px 0;"><span style="background-color: #e74c3c; padding: 2px 10px;"></span> Low (Challenging)</p>

        <hr style="margin: 10px 0;">
        <p style="font-size: 11px; color: #666;">Use layer control (top right) to switch views</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    m.save(str(OUTPUT_DIR / 'dual_approach_interactive_map.html'))
    print(f"   Saved: dual_approach_interactive_map.html")

    # Save GeoJSON for frontend
    nepal_gdf_export = nepal_gdf.copy()
    nepal_gdf_export = nepal_gdf_export.drop(columns=['color_vuln', 'color_suit'], errors='ignore')
    nepal_gdf_export.to_file(OUTPUT_DIR / 'dual_approach_districts.geojson', driver='GeoJSON')
    print(f"   Saved: dual_approach_districts.geojson")

except Exception as e:
    print(f"   Error creating maps: {e}")

# ============================================================================
# SECTION 9: CREATE JSON DATA FOR FRONTEND
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 9: CREATING DATA FOR FRONTEND")
print("=" * 80)

# Create comprehensive JSON for frontend
frontend_data = {
    'metadata': {
        'title': 'Dual-Approach Agricultural Zone Classification',
        'author': 'Abishek Bimali (Student ID: 210326)',
        'date': datetime.now().strftime('%Y-%m-%d'),
        'total_districts': len(final_results),
        'models_used': list(MODELS.keys())
    },
    'approaches': {
        'vulnerability': {
            'description': "Measures what's at risk - High means more agricultural assets/people at stake",
            'interpretation': {
                'high': 'High Vulnerability = More at risk (Terai regions)',
                'low': 'Low Vulnerability = Less at risk (Hilly regions)'
            },
            'best_model': best_vuln_name,
            'model_performance': {name: {'cv_f1': res['cv_f1'], 'cv_accuracy': res['cv_accuracy']}
                                 for name, res in vuln_results.items()},
            'distribution': dict(final_results['vulnerability_class'].value_counts())
        },
        'suitability': {
            'description': 'Measures how suitable for farming - High means better conditions',
            'interpretation': {
                'high': 'High Suitability = Good for farming (Terai regions)',
                'low': 'Low Suitability = Challenging for farming (Mountain regions)'
            },
            'best_model': best_suit_name,
            'model_performance': {name: {'cv_f1': res['cv_f1'], 'cv_accuracy': res['cv_accuracy']}
                                 for name, res in suit_results.items()},
            'distribution': dict(final_results['suitability_class'].value_counts())
        }
    },
    'districts': final_results.to_dict('records')
}

with open(OUTPUT_DIR / 'dual_approach_frontend_data.json', 'w') as f:
    json.dump(frontend_data, f, indent=2, default=str)
print(f"   Saved: dual_approach_frontend_data.json")

# ============================================================================
# SECTION 10: SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 10: SUMMARY REPORT")
print("=" * 80)

report = f"""
================================================================================
DUAL-APPROACH AGRICULTURAL ZONE CLASSIFICATION - NEPAL
SUMMARY REPORT
================================================================================

Author: Abishek Bimali (Student ID: 210326)
Subject: STW7072CEM - Machine Learning
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

================================================================================
APPROACH 1: VULNERABILITY (What's at Risk)
================================================================================
Definition: Measures how much agricultural assets and population are at stake
Logic: High Vulnerability = More at risk if disaster/stress occurs

Best Model: {best_vuln_name}
CV F1 Score: {best_vuln['cv_f1']:.4f}
CV Accuracy: {best_vuln['cv_accuracy']:.4f}

Distribution:
{dict(final_results['vulnerability_class'].value_counts())}

Most Vulnerable (Most at Risk):
- Terai districts with high production and population
- Examples: {', '.join(high_vuln['district'].head(5).tolist())}

Least Vulnerable (Least at Risk):
- Hill/Mountain districts with less agricultural activity
- Examples: {', '.join(low_vuln['district'].tail(5).tolist())}

================================================================================
APPROACH 2: SUITABILITY (How Good for Farming)
================================================================================
Definition: Measures how suitable conditions are for agriculture
Logic: High Suitability = Better conditions for farming

Best Model: {best_suit_name}
CV F1 Score: {best_suit['cv_f1']:.4f}
CV Accuracy: {best_suit['cv_accuracy']:.4f}

Distribution:
{dict(final_results['suitability_class'].value_counts())}

Most Suitable (Best for Farming):
- Terai districts with good soil, climate, infrastructure
- Examples: {', '.join(high_suit['district'].head(5).tolist())}

Least Suitable (Challenging for Farming):
- Mountain districts with harsh conditions
- Examples: {', '.join(low_suit['district'].tail(5).tolist())}

================================================================================
MODEL COMPARISON (All 4 Models)
================================================================================
{comparison_df.to_string(index=False)}

================================================================================
KEY INSIGHT
================================================================================
The same district can have DIFFERENT classifications depending on the approach:

Example: TERAI DISTRICTS (e.g., Dhanusha, Morang)
- Vulnerability: HIGH (More at risk - lots of production/people at stake)
- Suitability: HIGH (Best conditions for farming)

Example: MOUNTAIN DISTRICTS (e.g., Rasuwa, Manang)
- Vulnerability: LOW (Less at risk - minimal agricultural activity)
- Suitability: LOW (Challenging conditions for farming)

================================================================================
OUTPUT FILES GENERATED
================================================================================
Data Files:
- dual_approach_master_data.csv
- dual_approach_classification_results.csv
- dual_approach_model_comparison.csv
- dual_approach_frontend_data.json
- dual_approach_districts.geojson

Visualizations:
- dual_approach_model_comparison.png
- dual_approach_confusion_matrices.png
- dual_approach_distribution.png
- dual_approach_feature_importance.png
- dual_approach_maps.png
- dual_approach_interactive_map.html

================================================================================
"""

print(report)

with open(OUTPUT_DIR / 'dual_approach_report.txt', 'w') as f:
    f.write(report)

print("\n" + "=" * 80)
print("DUAL-APPROACH CLASSIFICATION COMPLETE!")
print("=" * 80)
print(f"\nAll outputs saved to: {OUTPUT_DIR}")
print("\nTo view interactive map with toggle:")
print(f"   Open: {OUTPUT_DIR / 'dual_approach_interactive_map.html'}")
