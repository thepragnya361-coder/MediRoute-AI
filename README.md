# MediRoute AI 🚑
### AI-Powered Emergency Medical Supply Intelligence & Disaster Response Platform

**Team:** DOOMVERSE

## 🌍 Overview

MediRoute AI is an AI-powered emergency response decision-support platform designed to improve medical supply distribution during disasters and emergency situations.

The platform combines machine learning, optimization algorithms, route planning, and cold-chain monitoring to support faster and more informed emergency supply decisions.

## 🎯 Problem Statement

During disasters, emergency response teams face challenges such as:
- Unpredictable medical supply demand.
- Unequal distribution of essential medical resources.
- Road disruptions and inaccessible locations.
- Temperature-sensitive medical supply storage risks.
- Delayed identification of critical supply shortages.

MediRoute AI addresses these challenges through an integrated AI-driven simulation platform.

## 💡 Key Features

### 1. AI-Based Medical Demand Prediction
- Uses machine learning to estimate emergency medical demand.
- Compares Random Forest and XGBoost models.
- Selects the better-performing model for predictions.

### 2. Emergency Priority Scoring
- Evaluates disaster severity.
- Considers affected population.
- Evaluates medical stock shortages.
- Accounts for road accessibility.

### 3. Intelligent Supply Allocation
- Uses Linear Programming with PuLP.
- Optimizes distribution of limited medical supplies.
- Considers regional priority and supply constraints.

### 4. Dynamic Route Optimization
- Uses NetworkX graph-based pathfinding.
- Simulates alternative routes.
- Demonstrates rerouting when roads become inaccessible.

### 5. Cold-Chain Monitoring
- Analyzes simulated temperature sensor readings.
- Detects temperature threshold excursions.
- Uses anomaly detection to flag unusual readings.

### 6. Emergency Alert System
- Generates alerts for critical conditions.
- Provides recommended actions.
- Supports CSV report downloads.

### 7. Interactive Dashboard
- Built using Streamlit.
- Displays predictions, allocation results, charts, routes, monitoring results, and alerts.
- Includes interactive emergency scenario controls.

## ☁️ AWS Integration

MediRoute AI integrates with Amazon Web Services through Amazon S3.

AWS integration includes:
- Secure storage of trained machine learning models and datasets.
- IAM-based access permissions.
- Python Boto3 integration.
- Downloading the trained model from S3 for local inference.

The dashboard can load the AWS-downloaded model, with a local model fallback.

**Note:** Model inference currently runs locally after downloading the model from S3. The application is not deployed as a live AWS-hosted inference service.

## 🏗️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Optimization | PuLP |
| Route Planning | NetworkX |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Folium |
| Dashboard | Streamlit |
| Cloud | AWS S3, IAM |
| AWS Integration | Boto3 |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
MEDIROUTE-AI/
│
├── data/
│   ├── cold_chain_readings.csv
│   ├── emergency_demand.csv
│   └── generate_data.py
│
├── models/
│   ├── best_demand_model.pkl
│   ├── aws_best_demand_model.pkl
│   └── model_metrics.json
│
├── src/
│   ├── optimisation/
│   ├── prediction/
│   ├── simulation/
│   ├── aws_s3.py
│   ├── dashboard.py
│   ├── integrated_demo.py
│   └── test_aws_model.py
│
├── docs/
├── notebooks/
├── tests/
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/thepragnya361-coder/MediRoute-AI.git
cd MediRoute-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy plotly scikit-learn xgboost joblib pulp networkx folium streamlit-folium boto3
```

### 4. Configure AWS (optional)

Configure AWS CLI credentials locally using:

```bash
aws configure
```

Use an IAM identity with access restricted to the required S3 bucket. Never commit AWS credentials to GitHub.

### 5. Download the AWS model (optional)

```bash
python src/aws_s3.py
```

### 6. Run the dashboard

```bash
python -m streamlit run src/dashboard.py --server.port 8502
```

Open:

http://localhost:8502

## 📊 Machine Learning Performance

The current models were evaluated using a synthetic emergency demand dataset.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 104.28 | 128.67 | 0.9880 |
| XGBoost | 92.30 | 112.37 | 0.9909 |

XGBoost achieved the better results on the current synthetic test split.

These metrics demonstrate prototype performance on generated data and should not be interpreted as validation on real disaster-response data.

## 🔬 Demonstration and Simulation

The platform demonstrates:
- Emergency demand estimation.
- Multi-region medical supply allocation.
- Road closure and route changes.
- Cold-chain temperature alerts.
- Anomaly detection.
- Supply safety assessment.

The datasets and scenarios are simulated for demonstration purposes.

## ⚠️ Disclaimer

MediRoute AI is an academic hackathon prototype and decision-support demonstration.

It uses synthetic datasets and simulated scenarios. It has not been clinically validated or tested for real-world emergency dispatch, medical triage, pharmaceutical safety, or operational disaster response.

It must not be used as a substitute for professional medical or emergency-response decisions.

## 🚀 Future Scope

- Real-time disaster and weather data integration.
- AWS-hosted inference using serverless services.
- Live IoT sensor integration.
- Real road-network and traffic data.
- Multi-agent emergency coordination.
- Integration with verified healthcare and emergency supply databases.

## 👥 Team

**DOOMVERSE**

Developed as an AI-powered emergency medical supply intelligence and disaster-response hackathon project.

---

**MediRoute AI — Smarter Decisions. Faster Emergency Response.**
## 📸 MediRoute AI – Project Screenshots

The following screenshots demonstrate the different modules and features of the MediRoute AI platform.

### Dashboard Overview
![Dashboard Overview](dashboard_screenschots/dashboard_overview.png)

### AI Cold Chain Monitoring System
![AI Cold Chain Monitoring](dashboard_screenschots/AI_Cold%20chain_monitoring_System.png)

### Cold Chain Alert Analysis
![Cold Chain Alert Analysis](dashboard_screenschots/Coldchain_Alert_Analysis.png)

### Dynamic Road Closure Simulator
![Dynamic Road Closure Simulator](dashboard_screenschots/Dynamic_Road_Closer_Simulator.png)

### Dynamic Road Closure Simulator – Additional View
![Dynamic Road Closure Simulator 1](dashboard_screenschots/Dynamic_Road_Closer_SImulator1.png)

### Emergency Response Overview
![Emergency Response Overview](dashboard_screenschots/Emergency_Response_Overview.png)

### Emergency Scenario Simulator
![Emergency Scenario Simulator](dashboard_screenschots/Emergency_Scenario_Simulator.png)

### Intelligence Supply Safety System
![Intelligence Supply Safety System](dashboard_screenschots/Intelligence_Supply_Safety_System.png)

### Judge-Controlled Medical Supply
![Judge Controlled Medical Supply](dashboard_screenschots/Judge_Controlled_Medical_Supply.png)

### Live Emergency Logistics App
![Live Emergency Logistics App](dashboard_screenschots/Live_Emergency_Logistics_App.png)

### Medical Storage Temperature Trends
![Medical Storage Temperature Trends](dashboard_screenschots/Medical_Storage_Temperature_trends.png)

### Readings Requiring Investigation
![Readings Requiring Investigation](dashboard_screenschots/Reading_Requiring_Investigation.png)

### Real-Time Emergency Center
![Real-Time Emergency Center](dashboard_screenschots/Realtime_emergency_center.png)

### Regional Analytics
![Regional Analytics](dashboard_screenschots/Regional_Analytics.png)

### Regional Analytics – Additional View
![Regional Analytics 1](dashboard_screenschots/Regional_Analytics_1.png)

### Supply Safety Action Report
![Supply Safety Action Report](dashboard_screenschots/Supply_Safety_Action_Report.png)

### System Information
![System Information](dashboard_screenschots/System_Information.png)