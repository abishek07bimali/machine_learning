"""
Create Detailed Interactive Map with Comprehensive District Analysis
=====================================================================
Generates an interactive map with detailed popups showing soil, climate,
population data and explanations for each district.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import warnings
import geopandas as gpd
import folium
from folium import plugins

warnings.filterwarnings('ignore')

# Configuration
BASE_DIR = Path('/home/digitech/Desktop/pro/Machine-Learning-Approach-to-Classify-the-Agricultural-Vulnerability-Zones-in-Nepal')
OUTPUT_DIR = BASE_DIR / 'output'
DATASET_DIR = BASE_DIR / 'dataset'
SOILDATA_DIR = BASE_DIR / 'soildata'

print("=" * 80)
print("CREATING DETAILED INTERACTIVE MAP")
print("=" * 80)

# ============================================================================
# LOAD ALL DATA
# ============================================================================

print("\n[1/4] Loading all district data...")

# Load classification results
classification_df = pd.read_csv(OUTPUT_DIR / 'dual_approach_classification_results.csv')

# Load temperature data
temp_file = DATASET_DIR / '2.1-annual-minimum-and-maximum-temperature-by-stations-.csv'
df_temp = pd.read_csv(temp_file, skiprows=1)
df_temp.columns = df_temp.columns.str.strip()
df_temp['district'] = df_temp['district'].astype(str).str.strip().str.title()

for col in df_temp.columns:
    if col not in ['station', 'district', 'S.N.']:
        df_temp[col] = pd.to_numeric(df_temp[col], errors='coerce')

max_cols = [c for c in df_temp.columns if 'max' in c.lower() and df_temp[c].dtype in ['float64', 'int64']]
min_cols = [c for c in df_temp.columns if 'min' in c.lower() and df_temp[c].dtype in ['float64', 'int64']]
elev_col = [c for c in df_temp.columns if 'elevation' in c.lower() or 'masl' in c.lower()]

df_temp['max_temp'] = df_temp[max_cols].mean(axis=1) if max_cols else np.nan
df_temp['min_temp'] = df_temp[min_cols].mean(axis=1) if min_cols else np.nan
df_temp['elevation_m'] = pd.to_numeric(df_temp[elev_col[0]], errors='coerce') if elev_col else np.nan

temp_by_dist = df_temp.groupby('district').agg({
    'max_temp': 'mean',
    'min_temp': 'mean',
    'elevation_m': 'mean'
}).reset_index()

# Load soil data
soil_files = list(SOILDATA_DIR.glob('*.csv'))
all_soil = []
for f in soil_files:
    try:
        all_soil.append(pd.read_csv(f))
    except:
        pass

if all_soil:
    df_soil = pd.concat(all_soil, ignore_index=True)
    for col in ['ph', 'organic_matter', 'total_nitrogen', 'potassium', 'p2o5', 'boron', 'zinc']:
        if col in df_soil.columns:
            df_soil[col] = pd.to_numeric(df_soil[col].astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')

    df_soil['district'] = df_soil['district'].astype(str).str.strip().str.title()
    df_soil = df_soil[(df_soil['ph'].notna()) & (df_soil['ph'] >= 3) & (df_soil['ph'] <= 10)]

    soil_by_dist = df_soil.groupby('district').agg({
        'ph': 'mean',
        'organic_matter': 'mean',
        'total_nitrogen': 'mean',
        'potassium': 'mean',
        'p2o5': 'mean'
    }).reset_index()
    soil_by_dist.columns = ['district', 'soil_ph', 'soil_om', 'soil_nitrogen', 'soil_potassium', 'soil_phosphorus']

# Load agricultural data
df_paddy = pd.read_csv(DATASET_DIR / 'table-8.1-paddy-production-seeds-and-pesticides.csv')
df_paddy_t = df_paddy.set_index('District').T.reset_index()
df_paddy_t.columns = ['district'] + list(df_paddy_t.columns[1:])

agri_cols = [c for c in df_paddy_t.columns if 'Total number of holdings' in c or 'Total area' in c]
for col in agri_cols:
    df_paddy_t[col] = pd.to_numeric(df_paddy_t[col], errors='coerce')

if len(agri_cols) >= 2:
    df_paddy_t['total_holdings'] = df_paddy_t[agri_cols[0]]
    df_paddy_t['total_area_ha'] = df_paddy_t[agri_cols[1]]

# Load population data
df_pop = pd.read_csv(DATASET_DIR / 'table-26.1-farm-population-by-age-and-sex.csv')
df_pop_t = df_pop.set_index('District').T.reset_index()
df_pop_t.columns = ['district'] + list(df_pop_t.columns[1:])

pop_cols = [c for c in df_pop_t.columns if 'Total' in c]
for col in pop_cols:
    df_pop_t[col] = pd.to_numeric(df_pop_t[col], errors='coerce')

if pop_cols:
    df_pop_t['farm_population'] = df_pop_t[pop_cols].sum(axis=1)

# Load soil degradation
df_deg = pd.read_csv(DATASET_DIR / 'table-20-soil-degradation.csv')
df_deg_t = df_deg.set_index('District').T.reset_index()
df_deg_t.columns = ['district'] + list(df_deg_t.columns[1:])

deg_cols = [c for c in df_deg_t.columns if c != 'district']
for col in deg_cols:
    df_deg_t[col] = pd.to_numeric(df_deg_t[col], errors='coerce')

if deg_cols:
    df_deg_t['degraded_area'] = df_deg_t[deg_cols].sum(axis=1)

print("   Data loaded successfully")

# ============================================================================
# MERGE ALL DATA
# ============================================================================

print("\n[2/4] Merging all data...")

def standardize_district(name):
    if pd.isna(name):
        return name
    name = str(name).strip().title()
    return {'Kavrepalanchok': 'Kabhrepalanchok', 'Chitwan': 'Chitawan'}.get(name, name)

# Start with classification
district_data = classification_df.copy()
district_data['district'] = district_data['district'].apply(standardize_district)

# Merge temperature
temp_by_dist['district'] = temp_by_dist['district'].apply(standardize_district)
district_data = district_data.merge(temp_by_dist, on='district', how='left')

# Merge soil
if 'soil_by_dist' in dir():
    soil_by_dist['district'] = soil_by_dist['district'].apply(standardize_district)
    district_data = district_data.merge(soil_by_dist, on='district', how='left')

# Merge agricultural
df_paddy_t['district'] = df_paddy_t['district'].apply(standardize_district)
if 'total_holdings' in df_paddy_t.columns:
    district_data = district_data.merge(df_paddy_t[['district', 'total_holdings', 'total_area_ha']], on='district', how='left')

# Merge population
df_pop_t['district'] = df_pop_t['district'].apply(standardize_district)
if 'farm_population' in df_pop_t.columns:
    district_data = district_data.merge(df_pop_t[['district', 'farm_population']], on='district', how='left')

# Merge degradation
df_deg_t['district'] = df_deg_t['district'].apply(standardize_district)
if 'degraded_area' in df_deg_t.columns:
    district_data = district_data.merge(df_deg_t[['district', 'degraded_area']], on='district', how='left')

# Fill missing values
for col in district_data.columns:
    if district_data[col].dtype in ['float64', 'int64']:
        district_data[col] = district_data[col].fillna(district_data[col].median())

print(f"   Merged data for {len(district_data)} districts")

# ============================================================================
# GENERATE DETAILED ANALYSIS
# ============================================================================

print("\n[3/4] Generating detailed analysis...")

def get_ecological_zone(elevation):
    if pd.isna(elevation) or elevation == 0:
        return "Unknown"
    if elevation < 300:
        return "Terai (Plains)"
    elif elevation < 1000:
        return "Siwalik (Foothills)"
    elif elevation < 2000:
        return "Mid-Hill"
    elif elevation < 3000:
        return "High-Hill"
    else:
        return "Mountain"

def get_ph_assessment(ph):
    if pd.isna(ph) or ph == 0:
        return {"status": "Unknown", "color": "#999", "icon": "?", "detail": "No data available"}
    if 5.5 <= ph <= 7.0:
        return {"status": "Optimal", "color": "#27ae60", "icon": "✓", "detail": "Ideal range for most crops (5.5-7.0)"}
    elif 4.5 <= ph < 5.5:
        return {"status": "Slightly Acidic", "color": "#f39c12", "icon": "!", "detail": "May need liming for some crops"}
    elif ph < 4.5:
        return {"status": "Very Acidic", "color": "#e74c3c", "icon": "✗", "detail": "Requires lime application"}
    elif 7.0 < ph <= 7.5:
        return {"status": "Slightly Alkaline", "color": "#f39c12", "icon": "!", "detail": "Acceptable for most crops"}
    else:
        return {"status": "Alkaline", "color": "#e74c3c", "icon": "✗", "detail": "May limit nutrient availability"}

def get_om_assessment(om):
    if pd.isna(om) or om == 0:
        return {"status": "Unknown", "color": "#999", "icon": "?", "detail": "No data available"}
    if om >= 3.0:
        return {"status": "Good", "color": "#27ae60", "icon": "✓", "detail": "Healthy organic matter content"}
    elif om >= 2.0:
        return {"status": "Moderate", "color": "#f39c12", "icon": "!", "detail": "Could benefit from organic inputs"}
    else:
        return {"status": "Low", "color": "#e74c3c", "icon": "✗", "detail": "Needs organic matter addition"}

def get_nitrogen_assessment(n):
    if pd.isna(n) or n == 0:
        return {"status": "Unknown", "color": "#999", "icon": "?", "detail": "No data available"}
    if n >= 0.15:
        return {"status": "Adequate", "color": "#27ae60", "icon": "✓", "detail": "Sufficient nitrogen levels"}
    elif n >= 0.08:
        return {"status": "Moderate", "color": "#f39c12", "icon": "!", "detail": "May need supplementation"}
    else:
        return {"status": "Low", "color": "#e74c3c", "icon": "✗", "detail": "Requires nitrogen fertilization"}

def get_vulnerability_factors(row):
    factors = []

    # Agricultural exposure
    if row.get('agri_exposure', 0) > 0.6:
        factors.append({"factor": "High Agricultural Activity", "impact": "HIGH", "detail": f"Score: {row['agri_exposure']:.2f} - Significant agricultural investment at risk"})
    elif row.get('agri_exposure', 0) < 0.3:
        factors.append({"factor": "Low Agricultural Activity", "impact": "LOW", "detail": f"Score: {row['agri_exposure']:.2f} - Less agricultural exposure"})

    # Population
    pop = row.get('farm_population', 0)
    if pop > 500000:
        factors.append({"factor": "Very High Farm Population", "impact": "HIGH", "detail": f"{pop:,.0f} people depend on agriculture"})
    elif pop > 200000:
        factors.append({"factor": "Significant Farm Population", "impact": "MEDIUM", "detail": f"{pop:,.0f} people in farming sector"})
    elif pop < 50000:
        factors.append({"factor": "Smaller Farm Population", "impact": "LOW", "detail": f"{pop:,.0f} people - less population at risk"})

    # Holdings
    holdings = row.get('total_holdings', 0)
    if holdings > 80000:
        factors.append({"factor": "Many Agricultural Holdings", "impact": "HIGH", "detail": f"{holdings:,.0f} farm holdings at risk"})
    elif holdings < 20000:
        factors.append({"factor": "Fewer Holdings", "impact": "LOW", "detail": f"{holdings:,.0f} farm holdings"})

    # Elevation
    elev = row.get('elevation_m', 0)
    if elev < 300:
        factors.append({"factor": "Terai Location", "impact": "HIGH", "detail": f"Elevation {elev:.0f}m - Flood-prone plains"})
    elif elev > 2000:
        factors.append({"factor": "High Altitude", "impact": "LOW", "detail": f"Elevation {elev:.0f}m - Less intensive farming"})

    # Degradation
    deg = row.get('degraded_area', 0)
    if deg > 50000:
        factors.append({"factor": "Severe Soil Degradation", "impact": "HIGH", "detail": f"{deg:,.0f} ha affected by degradation"})
    elif deg > 20000:
        factors.append({"factor": "Moderate Degradation", "impact": "MEDIUM", "detail": f"{deg:,.0f} ha of degraded land"})

    return factors

def get_suitability_factors(row):
    factors = []

    # pH
    ph = row.get('soil_ph', 0)
    if 5.5 <= ph <= 7.0:
        factors.append({"factor": "Optimal Soil pH", "impact": "POSITIVE", "detail": f"pH {ph:.2f} - Ideal for most crops"})
    elif ph < 5.0 or ph > 8.0:
        factors.append({"factor": "Problematic pH", "impact": "NEGATIVE", "detail": f"pH {ph:.2f} - Limits crop options"})

    # Organic matter
    om = row.get('soil_om', 0)
    if om > 3.0:
        factors.append({"factor": "Good Organic Matter", "impact": "POSITIVE", "detail": f"{om:.2f}% - Supports soil health"})
    elif om < 1.5:
        factors.append({"factor": "Low Organic Matter", "impact": "NEGATIVE", "detail": f"{om:.2f}% - Needs improvement"})

    # Temperature
    max_t = row.get('max_temp', 0)
    min_t = row.get('min_temp', 0)
    if 20 <= max_t <= 35 and min_t > 5:
        factors.append({"factor": "Favorable Climate", "impact": "POSITIVE", "detail": f"Temperature {min_t:.1f}-{max_t:.1f}°C suits major crops"})
    elif max_t > 40:
        factors.append({"factor": "Heat Stress Risk", "impact": "NEGATIVE", "detail": f"Max temp {max_t:.1f}°C may stress crops"})
    elif min_t < 0:
        factors.append({"factor": "Frost Risk", "impact": "NEGATIVE", "detail": f"Min temp {min_t:.1f}°C - frost damage possible"})

    # Elevation
    elev = row.get('elevation_m', 0)
    if elev < 500:
        factors.append({"factor": "Low Elevation", "impact": "POSITIVE", "detail": f"{elev:.0f}m - Suitable for diverse crops"})
    elif elev > 3000:
        factors.append({"factor": "Very High Elevation", "impact": "NEGATIVE", "detail": f"{elev:.0f}m - Limited growing season"})

    return factors

def get_recommendations(vuln_class, suit_class, row):
    recommendations = []

    if 'High' in str(vuln_class):
        recommendations.append({
            "priority": "URGENT",
            "action": "Disaster Preparedness",
            "detail": "Implement early warning systems, crop insurance, and emergency response plans"
        })
        recommendations.append({
            "priority": "HIGH",
            "action": "Risk Mitigation",
            "detail": "Diversify crops, improve drainage systems, establish seed banks"
        })

    if 'Low' in str(suit_class):
        recommendations.append({
            "priority": "HIGH",
            "action": "Soil Improvement",
            "detail": "Add organic matter, balance pH, implement conservation practices"
        })
        recommendations.append({
            "priority": "MEDIUM",
            "action": "Crop Selection",
            "detail": "Focus on climate-adapted and altitude-appropriate varieties"
        })

    if 'High' in str(suit_class):
        recommendations.append({
            "priority": "OPPORTUNITY",
            "action": "Maximize Productivity",
            "detail": "Invest in modern techniques, consider commercial farming expansion"
        })

    # Soil-specific
    ph = row.get('soil_ph', 6.5)
    if ph < 5.0:
        recommendations.append({
            "priority": "HIGH",
            "action": "Apply Agricultural Lime",
            "detail": f"Current pH {ph:.2f} is too acidic - liming will improve nutrient availability"
        })
    elif ph > 8.0:
        recommendations.append({
            "priority": "HIGH",
            "action": "Add Sulfur/Organic Matter",
            "detail": f"Current pH {ph:.2f} is alkaline - acidifying amendments needed"
        })

    om = row.get('soil_om', 2.5)
    if om < 2.0:
        recommendations.append({
            "priority": "MEDIUM",
            "action": "Increase Organic Matter",
            "detail": f"Current OM {om:.2f}% is low - add compost, manure, or cover crops"
        })

    return recommendations if recommendations else [{"priority": "MAINTAIN", "action": "Continue Current Practices", "detail": "Monitor conditions and maintain sustainable practices"}]

# Add analysis to each district
for idx, row in district_data.iterrows():
    district_data.loc[idx, 'ecological_zone'] = get_ecological_zone(row.get('elevation_m', 0))

    ph_assess = get_ph_assessment(row.get('soil_ph', 0))
    district_data.loc[idx, 'ph_status'] = ph_assess['status']
    district_data.loc[idx, 'ph_detail'] = ph_assess['detail']

    om_assess = get_om_assessment(row.get('soil_om', 0))
    district_data.loc[idx, 'om_status'] = om_assess['status']
    district_data.loc[idx, 'om_detail'] = om_assess['detail']

    n_assess = get_nitrogen_assessment(row.get('soil_nitrogen', 0))
    district_data.loc[idx, 'n_status'] = n_assess['status']
    district_data.loc[idx, 'n_detail'] = n_assess['detail']

print("   Analysis generated")

# ============================================================================
# CREATE INTERACTIVE MAP
# ============================================================================

print("\n[4/4] Creating detailed interactive map...")

# Load GeoJSON
geojson_path = BASE_DIR / 'nepal_vulnerability_map' / 'data' / 'nepal_districts_final.geojson'
nepal_gdf = gpd.read_file(geojson_path)

# Merge data
nepal_gdf['district_clean'] = nepal_gdf['DISTRICT'].str.strip().str.title().str.replace(' ', '')
district_data['district_clean'] = district_data['district'].str.strip().str.title().str.replace(' ', '')
nepal_gdf = nepal_gdf.merge(district_data, on='district_clean', how='left')

# Fill missing
for col in ['vulnerability_class', 'suitability_class']:
    if col in nepal_gdf.columns:
        nepal_gdf[col] = nepal_gdf[col].fillna('Medium')

# Create map
center_lat = nepal_gdf.geometry.centroid.y.mean()
center_lon = nepal_gdf.geometry.centroid.x.mean()

m = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles='CartoDB positron')

# Helper functions for safe value access
def safe_str(val, default='Unknown'):
    """Safely convert to string, handle NaN"""
    if pd.isna(val):
        return default
    return str(val)

def safe_float(val, default=0):
    """Safely convert to float, handle NaN"""
    if pd.isna(val):
        return default
    try:
        return float(val)
    except:
        return default

# Create comprehensive popup HTML
def create_detailed_popup(row):
    district = safe_str(row.get('DISTRICT', row.get('district', 'Unknown')), 'Unknown')

    # Get values
    vuln_class = safe_str(row.get('vulnerability_class', 'N/A'), 'N/A')
    vuln_score = safe_float(row.get('vulnerability_score', 0), 0)
    suit_class = safe_str(row.get('suitability_class', 'N/A'), 'N/A')
    suit_score = safe_float(row.get('suitability_score', 0), 0)

    # Soil
    soil_ph = safe_float(row.get('soil_ph', 0), 0)
    soil_om = safe_float(row.get('soil_om', 0), 0)
    soil_n = safe_float(row.get('soil_nitrogen', 0), 0)
    soil_k = safe_float(row.get('soil_potassium', 0), 0)
    soil_p = safe_float(row.get('soil_phosphorus', 0), 0)

    # Climate
    max_temp = safe_float(row.get('max_temp', 0), 0)
    min_temp = safe_float(row.get('min_temp', 0), 0)
    elevation = safe_float(row.get('elevation_m', 0), 0)
    eco_zone = safe_str(row.get('ecological_zone', 'Unknown'), 'Unknown')

    # Agricultural
    holdings = safe_float(row.get('total_holdings', 0), 0)
    farm_pop = safe_float(row.get('farm_population', 0), 0)
    area = safe_float(row.get('total_area_ha', 0), 0)
    degraded = safe_float(row.get('degraded_area', 0), 0)

    # Status
    ph_status = safe_str(row.get('ph_status', 'Unknown'), 'Unknown')
    ph_detail = safe_str(row.get('ph_detail', ''), '')
    om_status = safe_str(row.get('om_status', 'Unknown'), 'Unknown')
    om_detail = safe_str(row.get('om_detail', ''), '')
    n_status = safe_str(row.get('n_status', 'Unknown'), 'Unknown')
    n_detail = safe_str(row.get('n_detail', ''), '')

    # Colors
    vuln_color = '#e74c3c' if 'High' in vuln_class else ('#27ae60' if 'Low' in vuln_class else '#f39c12')
    suit_color = '#27ae60' if 'High' in suit_class else ('#e74c3c' if 'Low' in suit_class else '#f39c12')

    ph_color = '#27ae60' if ph_status == 'Optimal' else ('#e74c3c' if 'Acidic' in ph_status or 'Alkaline' in ph_status else '#f39c12')
    om_color = '#27ae60' if om_status == 'Good' else ('#e74c3c' if om_status == 'Low' else '#f39c12')
    n_color = '#27ae60' if n_status == 'Adequate' else ('#e74c3c' if n_status == 'Low' else '#f39c12')

    # Get factors
    vuln_factors = get_vulnerability_factors(row)
    suit_factors = get_suitability_factors(row)
    recommendations = get_recommendations(vuln_class, suit_class, row)

    # Build factors HTML
    vuln_factors_html = ""
    for f in vuln_factors[:4]:
        impact_color = '#e74c3c' if f['impact'] == 'HIGH' else ('#27ae60' if f['impact'] == 'LOW' else '#f39c12')
        vuln_factors_html += f'<div style="margin: 4px 0; padding: 4px; background: {impact_color}15; border-left: 3px solid {impact_color}; font-size: 11px;"><b>{f["factor"]}</b><br><span style="color: #666;">{f["detail"]}</span></div>'

    suit_factors_html = ""
    for f in suit_factors[:4]:
        impact_color = '#27ae60' if f['impact'] == 'POSITIVE' else '#e74c3c'
        suit_factors_html += f'<div style="margin: 4px 0; padding: 4px; background: {impact_color}15; border-left: 3px solid {impact_color}; font-size: 11px;"><b>{f["factor"]}</b><br><span style="color: #666;">{f["detail"]}</span></div>'

    rec_html = ""
    for r in recommendations[:3]:
        priority_color = '#e74c3c' if r['priority'] in ['URGENT', 'HIGH'] else ('#27ae60' if r['priority'] == 'OPPORTUNITY' else '#3498db')
        rec_html += f'<div style="margin: 4px 0; padding: 6px; background: {priority_color}10; border-radius: 4px; font-size: 11px;"><span style="background: {priority_color}; color: white; padding: 2px 6px; border-radius: 3px; font-size: 9px; font-weight: bold;">{r["priority"]}</span> <b>{r["action"]}</b><br><span style="color: #555;">{r["detail"]}</span></div>'

    html = f'''
    <div style="font-family: 'Segoe UI', Arial, sans-serif; width: 420px; max-height: 500px; overflow-y: auto;">
        <!-- Header -->
        <div style="background: linear-gradient(135deg, #1a5f7a 0%, #2c8b6f 100%); color: white; padding: 12px; margin: -13px -13px 10px -13px; border-radius: 4px 4px 0 0;">
            <h2 style="margin: 0; font-size: 20px;">{district}</h2>
            <div style="font-size: 12px; opacity: 0.9; margin-top: 3px;">{eco_zone} | Elevation: {elevation:.0f}m</div>
        </div>

        <!-- Classification Cards -->
        <div style="display: flex; gap: 8px; margin-bottom: 12px;">
            <div style="flex: 1; background: {vuln_color}15; border: 2px solid {vuln_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 10px; color: #666; text-transform: uppercase;">Vulnerability</div>
                <div style="font-size: 14px; font-weight: bold; color: {vuln_color}; margin: 4px 0;">{vuln_class.replace(' Vulnerability', '')}</div>
                <div style="font-size: 11px; color: #666;">Score: {vuln_score:.3f}</div>
            </div>
            <div style="flex: 1; background: {suit_color}15; border: 2px solid {suit_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 10px; color: #666; text-transform: uppercase;">Suitability</div>
                <div style="font-size: 14px; font-weight: bold; color: {suit_color}; margin: 4px 0;">{suit_class.replace(' Suitability', '')}</div>
                <div style="font-size: 11px; color: #666;">Score: {suit_score:.3f}</div>
            </div>
        </div>

        <!-- Tabs -->
        <div style="background: #f5f5f5; border-radius: 8px; padding: 10px; margin-bottom: 10px;">
            <div style="font-weight: bold; color: #1a5f7a; margin-bottom: 8px; font-size: 13px;">📊 SOIL PROPERTIES</div>
            <table style="width: 100%; font-size: 11px; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">pH Level</td>
                    <td style="text-align: right;"><b>{soil_ph:.2f}</b></td>
                    <td style="text-align: right; width: 80px;"><span style="color: {ph_color}; font-weight: bold;">{ph_status}</span></td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Organic Matter</td>
                    <td style="text-align: right;"><b>{soil_om:.2f}%</b></td>
                    <td style="text-align: right;"><span style="color: {om_color}; font-weight: bold;">{om_status}</span></td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Nitrogen (N)</td>
                    <td style="text-align: right;"><b>{soil_n:.3f}%</b></td>
                    <td style="text-align: right;"><span style="color: {n_color}; font-weight: bold;">{n_status}</span></td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Potassium (K)</td>
                    <td style="text-align: right;" colspan="2"><b>{soil_k:.1f} kg/ha</b></td>
                </tr>
                <tr>
                    <td style="padding: 5px 0;">Phosphorus (P)</td>
                    <td style="text-align: right;" colspan="2"><b>{soil_p:.1f} kg/ha</b></td>
                </tr>
            </table>
        </div>

        <div style="background: #f5f5f5; border-radius: 8px; padding: 10px; margin-bottom: 10px;">
            <div style="font-weight: bold; color: #1a5f7a; margin-bottom: 8px; font-size: 13px;">🌡️ CLIMATE & GEOGRAPHY</div>
            <table style="width: 100%; font-size: 11px; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Temperature Range</td>
                    <td style="text-align: right;"><b>{min_temp:.1f}°C - {max_temp:.1f}°C</b></td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Elevation</td>
                    <td style="text-align: right;"><b>{elevation:.0f} meters</b></td>
                </tr>
                <tr>
                    <td style="padding: 5px 0;">Ecological Zone</td>
                    <td style="text-align: right;"><b>{eco_zone}</b></td>
                </tr>
            </table>
        </div>

        <div style="background: #f5f5f5; border-radius: 8px; padding: 10px; margin-bottom: 10px;">
            <div style="font-weight: bold; color: #1a5f7a; margin-bottom: 8px; font-size: 13px;">👨‍🌾 AGRICULTURAL DATA</div>
            <table style="width: 100%; font-size: 11px; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Farm Population</td>
                    <td style="text-align: right;"><b>{farm_pop:,.0f}</b> people</td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Agricultural Holdings</td>
                    <td style="text-align: right;"><b>{holdings:,.0f}</b> farms</td>
                </tr>
                <tr style="border-bottom: 1px solid #ddd;">
                    <td style="padding: 5px 0;">Cultivated Area</td>
                    <td style="text-align: right;"><b>{area:,.0f}</b> hectares</td>
                </tr>
                <tr>
                    <td style="padding: 5px 0;">Degraded Land</td>
                    <td style="text-align: right;"><b>{degraded:,.0f}</b> hectares</td>
                </tr>
            </table>
        </div>

        <!-- Why Analysis -->
        <div style="background: #fff3e0; border-radius: 8px; padding: 10px; margin-bottom: 10px; border-left: 4px solid #ff9800;">
            <div style="font-weight: bold; color: #e65100; margin-bottom: 6px; font-size: 12px;">❓ WHY {vuln_class.upper()}?</div>
            {vuln_factors_html if vuln_factors_html else '<div style="font-size: 11px; color: #666;">Balanced risk factors</div>'}
        </div>

        <div style="background: #e8f5e9; border-radius: 8px; padding: 10px; margin-bottom: 10px; border-left: 4px solid #4caf50;">
            <div style="font-weight: bold; color: #2e7d32; margin-bottom: 6px; font-size: 12px;">🌱 WHY {suit_class.upper()}?</div>
            {suit_factors_html if suit_factors_html else '<div style="font-size: 11px; color: #666;">Mixed suitability factors</div>'}
        </div>

        <!-- Recommendations -->
        <div style="background: #e3f2fd; border-radius: 8px; padding: 10px; border-left: 4px solid #1976d2;">
            <div style="font-weight: bold; color: #1565c0; margin-bottom: 6px; font-size: 12px;">💡 RECOMMENDATIONS</div>
            {rec_html}
        </div>
    </div>
    '''
    return html

# Style functions
def style_vulnerability(feature):
    vuln_class = str(feature['properties'].get('vulnerability_class', 'Medium'))
    colors = {'High Vulnerability': '#e74c3c', 'Medium Vulnerability': '#f39c12', 'Low Vulnerability': '#27ae60'}
    return {'fillColor': colors.get(vuln_class, '#999'), 'color': '#333', 'weight': 1, 'fillOpacity': 0.7}

def style_suitability(feature):
    suit_class = str(feature['properties'].get('suitability_class', 'Medium'))
    colors = {'High Suitability': '#27ae60', 'Medium Suitability': '#f39c12', 'Low Suitability': '#e74c3c'}
    return {'fillColor': colors.get(suit_class, '#999'), 'color': '#333', 'weight': 1, 'fillOpacity': 0.7}

# Add layers
vuln_layer = folium.FeatureGroup(name='🔴 Vulnerability (What is at Risk)', show=True)
suit_layer = folium.FeatureGroup(name='🟢 Suitability (How Good for Farming)', show=False)

for idx, row in nepal_gdf.iterrows():
    popup_html = create_detailed_popup(row)

    # Vulnerability layer
    geojson_vuln = folium.GeoJson(
        row.geometry.__geo_interface__,
        style_function=lambda x, r=row: style_vulnerability({'properties': r}),
        highlight_function=lambda x: {'weight': 3, 'fillOpacity': 0.9}
    )
    geojson_vuln.add_child(folium.Popup(popup_html, max_width=450))
    geojson_vuln.add_to(vuln_layer)

    # Suitability layer
    geojson_suit = folium.GeoJson(
        row.geometry.__geo_interface__,
        style_function=lambda x, r=row: style_suitability({'properties': r}),
        highlight_function=lambda x: {'weight': 3, 'fillOpacity': 0.9}
    )
    geojson_suit.add_child(folium.Popup(popup_html, max_width=450))
    geojson_suit.add_to(suit_layer)

vuln_layer.add_to(m)
suit_layer.add_to(m)

# Layer control
folium.LayerControl(collapsed=False).add_to(m)

# Legend
legend_html = '''
<div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000; background: white;
            padding: 15px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            font-family: 'Segoe UI', Arial, sans-serif; font-size: 12px; max-width: 300px;">

    <div style="font-weight: bold; font-size: 14px; color: #1a5f7a; margin-bottom: 12px;
                border-bottom: 2px solid #1a5f7a; padding-bottom: 8px;">
        Agricultural Zone Classification
    </div>

    <div style="margin-bottom: 12px;">
        <div style="font-weight: bold; margin-bottom: 6px;">🔴 VULNERABILITY</div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #e74c3c; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            High - More at stake
        </div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #f39c12; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            Medium - Moderate risk
        </div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #27ae60; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            Low - Less at stake
        </div>
    </div>

    <div style="margin-bottom: 12px;">
        <div style="font-weight: bold; margin-bottom: 6px;">🟢 SUITABILITY</div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #27ae60; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            High - Best conditions
        </div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #f39c12; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            Medium - Moderate
        </div>
        <div style="display: flex; align-items: center; margin: 3px 0;">
            <span style="background: #e74c3c; width: 16px; height: 16px; display: inline-block; margin-right: 8px; border-radius: 3px;"></span>
            Low - Challenging
        </div>
    </div>

    <div style="background: #f0f0f0; padding: 8px; border-radius: 5px; font-size: 11px;">
        <b>💡 Click any district</b> for detailed analysis including soil, climate, population data and recommendations.
    </div>

    <div style="margin-top: 10px; font-size: 10px; color: #666; border-top: 1px solid #ddd; padding-top: 8px;">
        Author: Abishek Bimali (210326)<br>
        ML Models: RF, SVM, GB, LR
    </div>
</div>
'''
m.get_root().html.add_child(folium.Element(legend_html))

# Title
title_html = '''
<div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%); z-index: 1000;
            background: linear-gradient(135deg, #1a5f7a 0%, #2c8b6f 100%); color: white;
            padding: 12px 25px; border-radius: 25px; box-shadow: 0 4px 15px rgba(0,0,0,0.3);
            font-family: 'Segoe UI', Arial, sans-serif;">
    <span style="font-size: 16px; font-weight: bold;">Nepal Agricultural Zone Classification</span>
    <span style="font-size: 12px; opacity: 0.9;"> | Dual-Approach Analysis</span>
</div>
'''
m.get_root().html.add_child(folium.Element(title_html))

# Save
m.save(str(OUTPUT_DIR / 'detailed_interactive_map.html'))
print(f"\n   Saved: detailed_interactive_map.html")

print("\n" + "=" * 80)
print("DETAILED MAP CREATED SUCCESSFULLY!")
print("=" * 80)
print(f"\nOpen: {OUTPUT_DIR / 'detailed_interactive_map.html'}")
