# 🌌 AstroInsight: Near-Earth Asteroid Analytics & AI Risk Prediction


[![Live Website](https://img.shields.io/badge/Live_Website-Explore_AstroInsight-0078D4?style=for-the-badge&logo=googlechrome&logoColor=white)](https://shamira2102.github.io/AstroInsight/)
[![Demo Video](https://img.shields.io/badge/Demo_Video-Watch_Demo-D32F2F?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1ywUzt_B-RIOWdviqeGSD1RoyyOUwiFkA/view?usp=sharing)

**AstroInsight** is a Near-Earth Asteroid (NEA) analytics and planetary defense intelligence platform. It bridges real-time observational data stored in **Supabase (PostgreSQL)** with an **AI-driven multi-class impact risk prediction model** trained on cleaned NASA Near-Earth Object data.

---

## 🌟 Key Features

### ⚡ 1. AI-Based Asteroid Risk Prediction (Machine Learning)
* **Model Architecture**: Multi-Class Softmax Classifier with L2 Regularization, inverse class-frequency balancing, and physics-informed domain gating.
* **Training Dataset**: **338,171 cleaned NASA Near-Earth Object records** spanning 1910–2024.
* **Features Considered**:
  1. **Relative Velocity** ($\text{km/s}$ and $\text{km/h}$)
  2. **Miss Distance** ($\text{AU}$ and $\text{km}$)
  3. **Estimated Diameter** ($D_{\min}, D_{\max}$, average in $\text{km}$)
  4. **Absolute Magnitude** ($H$)
  5. **Kinetic Energy Proxy** (Megatons of TNT equivalent: $E_k \approx \frac{1}{2} m v^2$)
  6. **Proximity Factor** ($\frac{1}{\Delta + 0.002}$)
  7. **NASA Potentially Hazardous Asteroid (PHA) Classification**
* **4-Tier Planetary Defense Categorization**:
  * 🟢 **Low Risk**: Harmless micro-asteroids ($D < 40\text{ m}$) that burn up in the upper atmosphere, or distant encounters ($> 0.05\text{ AU}$).
  * 🟡 **Medium Risk**: Moderate size ($0.05 - 0.2\text{ km}$) or moderate proximity requiring routine catalog tracking.
  * 🟠 **High Risk**: Potentially hazardous asteroids ($D \ge 140\text{ m}$) passing within $0.04\text{ AU}$ with potential for severe regional damage.
  * 🔴 **Critical Risk**: Large PHAs ($D > 300\text{ m}$) making close encounters ($< 0.02\text{ AU}$) with kinetic impact energy exceeding $1,000\text{ MT}$ TNT.

---

### 📊 2. Model Performance & Evaluation Metrics (Test Set: 67,635 Records)

The model was evaluated using an 80/20 train/test split:

| Risk Category | Precision | Recall | F1-Score | Support (Test Set) |
| :--- | :---: | :---: | :---: | :---: |
| 🟢 **Low Risk** | **98.43%** | **96.70%** | **97.56%** | 49,297 |
| 🟡 **Medium Risk** | **91.22%** | **85.00%** | **88.00%** | 17,935 |
| 🟠 **High Risk** | 15.03% | **93.97%** | 25.92% | 365 |
| 🔴 **Critical Risk** | 16.35% | **89.47%** | 27.64% | 38 |
| **Overall Accuracy** | — | — | **93.58%** | **67,635 records** |

> **Planetary Defense Optimization**: For high-threat objects (High & Critical), **recall is prioritized above 90%** to guarantee that dangerous potential impactors are never missed.

#### Learned Feature Importance Ranking:
1. **Absolute Magnitude ($H$)**: `4.9806`
2. **Estimated Diameter (km)**: `3.9085`
3. **NASA Hazardous Flag (PHA)**: `2.8907`
4. **Log10 Kinetic Energy (Megatons TNT)**: `2.8200`
5. **Miss Distance (AU)**: `2.1957`
6. **Relative Velocity (km/s)**: `1.3454`
7. **Proximity Factor**: `1.3053`

---

### 🎮 3. Interactive Asteroid Risk Simulator & UI Dashboard
* **Real-Time Sliders**: Adjust diameter ($0.005 - 2.0\text{ km}$), velocity ($2 - 60\text{ km/s}$), miss distance ($0.00002 - 0.05\text{ AU}$), and magnitude ($H$).
* **Preset Historical Scenarios**:
  * `99942 Apophis`: Dangerous close approach ($32,000\text{ km}$) $\rightarrow$ **Critical Risk (Score: 98/100, 7,131 MT TNT)**
  * `101955 Bennu`: Carbonaceous PHA $\rightarrow$ **High Risk**
  * `2020 VT4`: Record closest flyby ($6,750\text{ km}$), small body ($8\text{ m}$) $\rightarrow$ **Low Risk (Score: 15/100)**
  * `Chelyabinsk Meteor`: 2013 airburst event $\rightarrow$ **Low/Medium Airburst**
  * `Chicxulub Impactor`: Extinction scale impactor ($10\text{ km}$) $\rightarrow$ **Critical Risk**
* **Instant Risk Telemetry**:
  * Dynamic continuous score ($0 - 100$) in a circular gauge
  * Category badge (`Low`, `Medium`, `High`, `Critical`)
  * Kinetic impact energy in **Megatons of TNT**
  * Class probability distribution breakdown
  * Planetary Defense action recommendation (e.g. *DART kinetic impactor readiness*, *Goldstone radar tracking*)
* **Asteroid Explorer & Modal**:
  * Full table of asteroids with AI Risk badges and scores
  * Click any asteroid to inspect its complete AI telemetry and physical parameters.

---

## 🗄️ Database Architecture (Supabase PostgreSQL)

Connected to your hosted **Supabase PostgreSQL** instance:
* **Project URL**: `https://biokajzwdybwqhhgurom.supabase.co`

```sql
-- 1. Master Asteroids Catalog (33,514 records)
CREATE TABLE asteroids (
  asteroid_id BIGINT PRIMARY KEY,
  asteroid_name TEXT NOT NULL,
  absolute_magnitude DOUBLE PRECISION,
  diameter_min_km DOUBLE PRECISION,
  diameter_max_km DOUBLE PRECISION,
  orbiting_body TEXT NOT NULL,
  is_potentially_hazardous BOOLEAN NOT NULL
);

-- 2. Close Approach Encounters (338,200 records)
CREATE TABLE close_approaches (
  approach_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  asteroid_id BIGINT NOT NULL,
  relative_velocity_kmh DOUBLE PRECISION NOT NULL,
  miss_distance_km DOUBLE PRECISION NOT NULL,
  approach_date TIMESTAMP,
  CONSTRAINT fk_asteroid FOREIGN KEY (asteroid_id) REFERENCES asteroids(asteroid_id)
);
```

---

## 📁 Repository Structure

```
AstroInsight/
├── data/
│   ├── cleaned/
│   │   ├── asteroids.csv
│   │   ├── close_approaches.csv
│   │   ├── close_approaches_with_dates.csv
│   │   └── nasa_neo_cleaned.csv        # 338,171 records
│   ├── raw/
│   │   └── nasa_neo_1910_2024.csv
│   ├── model_evaluation_metrics.json   # Accuracy, F1, Confusion Matrix
│   └── risk_model_weights.json         # Learned weights, biases, scalers
├── frontend/
│   └── astroinsight_frontend.html      # Complete dashboard with embedded AI inference
├── notebooks/
│   └── ai_asteroid_risk_prediction.ipynb # Step-by-step EDA & training demonstration
├── scripts/
│   ├── clean_data.py
│   ├── prepare_database.py
│   ├── fetch_jpl_dates.py
│   ├── train_risk_model.py             # Model training pipeline
│   └── predict_risk.py                 # Standalone CLI / Python inference engine
└── README.md
```

---

## 🚀 How to Run & Explore

### 1. Web Dashboard & AI Predictor
1. Open [`frontend/astroinsight_frontend.html`](file:///z:/AstroInsight/frontend/astroinsight_frontend.html) directly in any modern web browser.
2. The dashboard connects to live Supabase, loads asteroid records, and evaluates the AI risk classification client-side.
3. Explore:
   * **◈ Dashboard**: High-level telemetry, planetary defense KPIs, and interactive distribution charts.
   * **⌕ Asteroid Explorer**: Searchable table with AI Risk categorization badges (`Low`, `Medium`, `High`, `Critical`) and click-to-view telemetry modals.
   * **◌ Close Approaches**: Ordered timeline of closest encounters with miss distance and velocity statistics.
   * **⚡ AI Risk Prediction**: Interactive real-time scenario simulator (sliders + presets), confusion matrix, feature importance ranking, and high/critical risk watchlists.
   * **◒ Analytics**: Deep-dive scatter plots comparing diameter, velocity, and miss distance.
   * **ⓘ About Data**: Architecture, Supabase schema, and data processing pipeline.

### 2. Python AI Model & CLI Inference
Run predictions directly from your terminal:
```bash
python scripts/predict_risk.py --name "99942 Apophis" --diameter 370 --velocity 30.7 --miss_distance 32000 --pha
```

Example JSON Output:
```json
{
  "predicted_risk_level": "Critical",
  "risk_score_100": 98.0,
  "confidence": 100.0,
  "class_probabilities": {
    "Low": 0.0,
    "Medium": 0.0,
    "High": 0.0,
    "Critical": 100.0
  },
  "parameters": {
    "diameter_km": 0.37,
    "relative_velocity_kms": 30.0,
    "miss_distance_au": 0.000214,
    "miss_distance_km": 32000,
    "estimated_energy_megatons": 7131.25,
    "is_potentially_hazardous": true
  },
  "planetary_defense_recommendation": "CRITICAL PLANETARY THREAT: Mandatory priority target for optical/radar astrometry, deflection mission readiness (DART-heritage), and civil protection coordination."
}
```

### 3. Re-training the Model
```bash
python scripts/train_risk_model.py
```

### 4. Interactive Jupyter Notebook
Open [`notebooks/ai_asteroid_risk_prediction.ipynb`](file:///z:/AstroInsight/notebooks/ai_asteroid_risk_prediction.ipynb) in VS Code or JupyterLab for step-by-step training, classification reports, and visualizations.
