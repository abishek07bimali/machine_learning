"""
Agricultural Vulnerability Classification - Web Server
=======================================================
Simple server to serve the interactive maps and dashboard.

Usage: python serve.py
Opens at: http://localhost:5000
"""

from flask import Flask, render_template_string, send_from_directory, jsonify
from pathlib import Path
import webbrowser
import threading
import json

# Configuration
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / 'output'
MODELS_DIR = BASE_DIR / 'trained_models'

app = Flask(__name__)

# HTML Template for the main dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Nepal Agricultural Vulnerability Classification</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a5f7a 0%, #2c8b6f 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        header {
            text-align: center;
            color: white;
            padding: 30px 0;
        }
        header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        .author-info {
            background: rgba(255,255,255,0.1);
            padding: 10px 20px;
            border-radius: 8px;
            display: inline-block;
            margin-top: 15px;
        }
        .cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            transition: transform 0.3s, box-shadow 0.3s;
        }
        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        }
        .card h2 {
            color: #1a5f7a;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .card p {
            color: #666;
            margin-bottom: 20px;
            line-height: 1.6;
        }
        .card a {
            display: inline-block;
            background: linear-gradient(135deg, #1a5f7a 0%, #2c8b6f 100%);
            color: white;
            padding: 12px 25px;
            border-radius: 8px;
            text-decoration: none;
            font-weight: bold;
            transition: opacity 0.3s;
        }
        .card a:hover {
            opacity: 0.9;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
            margin-top: 30px;
        }
        .stat-box {
            background: rgba(255,255,255,0.95);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        .stat-box h3 {
            font-size: 2em;
            color: #1a5f7a;
        }
        .stat-box p {
            color: #666;
            font-size: 0.9em;
        }
        .model-info {
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-top: 20px;
        }
        .model-info h2 {
            color: #1a5f7a;
            margin-bottom: 20px;
        }
        .model-table {
            width: 100%;
            border-collapse: collapse;
        }
        .model-table th, .model-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }
        .model-table th {
            background: #f5f5f5;
            color: #333;
        }
        .best-model {
            background: #e8f5e9 !important;
            font-weight: bold;
        }
        footer {
            text-align: center;
            color: white;
            padding: 30px 0;
            opacity: 0.8;
        }
        @media (max-width: 768px) {
            .stats { grid-template-columns: repeat(2, 1fr); }
            header h1 { font-size: 1.8em; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Nepal Agricultural Vulnerability Classification</h1>
            <p>Machine Learning Approach to Classify Agricultural Zones</p>
            <div class="author-info">
                <strong>Abishek Bimali</strong> | Student ID: 210326 | STW7072CEM - Machine Learning
            </div>
        </header>

        <div class="stats">
            <div class="stat-box">
                <h3>77</h3>
                <p>Districts Analyzed</p>
            </div>
            <div class="stat-box">
                <h3>4</h3>
                <p>ML Models Trained</p>
            </div>
            <div class="stat-box">
                <h3>86.2%</h3>
                <p>Best Vulnerability F1</p>
            </div>
            <div class="stat-box">
                <h3>65.4%</h3>
                <p>Best Suitability F1</p>
            </div>
        </div>

        <div class="cards">
            <div class="card">
                <h2>Interactive Map (Dual Approach)</h2>
                <p>Explore the dual-approach classification with toggle between Vulnerability and Suitability views. Click on districts for details.</p>
                <a href="/map/dual">Open Interactive Map</a>
            </div>
            <div class="card">
                <h2>Detailed Analysis Map</h2>
                <p>Comprehensive district analysis with soil properties, climate data, WHY explanations, and recommendations.</p>
                <a href="/map/detailed">Open Detailed Map</a>
            </div>
            <div class="card">
                <h2>Classification Results</h2>
                <p>View complete classification results for all 77 districts with vulnerability and suitability scores.</p>
                <a href="/data/results">View Results (CSV)</a>
            </div>
            <div class="card">
                <h2>Model Performance</h2>
                <p>Compare performance metrics of all 4 ML models: Random Forest, SVM, Gradient Boosting, Logistic Regression.</p>
                <a href="/data/comparison">View Comparison (CSV)</a>
            </div>
        </div>

        <div class="model-info">
            <h2>Model Performance Summary</h2>
            <table class="model-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Vulnerability CV F1</th>
                        <th>Vulnerability CV Accuracy</th>
                        <th>Suitability CV F1</th>
                        <th>Suitability CV Accuracy</th>
                    </tr>
                </thead>
                <tbody>
                    <tr class="best-model">
                        <td>Logistic Regression (Best)</td>
                        <td>0.862</td>
                        <td>0.871</td>
                        <td>0.654</td>
                        <td>0.659</td>
                    </tr>
                    <tr>
                        <td>Support Vector Machine</td>
                        <td>0.850</td>
                        <td>0.861</td>
                        <td>0.576</td>
                        <td>0.573</td>
                    </tr>
                    <tr>
                        <td>Random Forest</td>
                        <td>0.817</td>
                        <td>0.821</td>
                        <td>0.561</td>
                        <td>0.571</td>
                    </tr>
                    <tr>
                        <td>Gradient Boosting</td>
                        <td>0.805</td>
                        <td>0.820</td>
                        <td>0.502</td>
                        <td>0.505</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <footer>
            <p>Softwarica College of IT and E-Commerce | 2025</p>
        </footer>
    </div>
</body>
</html>
"""

@app.route('/')
def home():
    """Main dashboard"""
    return render_template_string(DASHBOARD_HTML)

@app.route('/map/dual')
def dual_map():
    """Serve dual approach interactive map"""
    return send_from_directory(OUTPUT_DIR, 'dual_approach_interactive_map.html')

@app.route('/map/detailed')
def detailed_map():
    """Serve detailed interactive map"""
    return send_from_directory(OUTPUT_DIR, 'detailed_interactive_map.html')

@app.route('/data/results')
def results_data():
    """Serve classification results CSV"""
    return send_from_directory(OUTPUT_DIR, 'dual_approach_classification_results.csv')

@app.route('/data/comparison')
def comparison_data():
    """Serve model comparison CSV"""
    return send_from_directory(OUTPUT_DIR, 'dual_approach_model_comparison.csv')

@app.route('/data/master')
def master_data():
    """Serve master dataset CSV"""
    return send_from_directory(OUTPUT_DIR, 'dual_approach_master_data.csv')

@app.route('/api/metadata')
def model_metadata():
    """Return model metadata as JSON"""
    metadata_path = MODELS_DIR / 'model_metadata.json'
    if metadata_path.exists():
        with open(metadata_path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Metadata not found"})

@app.route('/output/<path:filename>')
def serve_output(filename):
    """Serve any file from output directory"""
    return send_from_directory(OUTPUT_DIR, filename)

def open_browser():
    """Open browser after server starts"""
    webbrowser.open('http://localhost:8000')

if __name__ == '__main__':
    print("=" * 60)
    print("NEPAL AGRICULTURAL VULNERABILITY CLASSIFICATION")
    print("=" * 60)
    print("\nStarting web server...")
    print("\nOpen in browser: http://localhost:8000")
    print("\nAvailable routes:")
    print("  /              - Main Dashboard")
    print("  /map/dual      - Dual Approach Interactive Map")
    print("  /map/detailed  - Detailed Analysis Map")
    print("  /data/results  - Classification Results (CSV)")
    print("  /data/comparison - Model Comparison (CSV)")
    print("  /api/metadata  - Model Metadata (JSON)")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 60)

    # Open browser after a short delay
    threading.Timer(1.5, open_browser).start()

    # Run server
    app.run(host='0.0.0.0', port=8000, debug=False)
