# GridSight MLOps Implementation Guide

## 📋 Overview

This document describes the **lightweight MLOps implementation** added to the GridSight phase-aware forecasting system. The implementation includes:

✅ **MLflow experiment tracking** for model versioning and metrics  
✅ **Automated retraining pipeline** based on user feedback  
✅ **Champion/Challenger model management** with performance-based promotion  

---

## 🏗️ Architecture

### Core Components

1. **`gridsight_xgboost.py`** - Training script with MLflow integration
2. **`retrain_pipeline.py`** - Automated retraining orchestration
3. **MLflow Server** - Experiment tracking (http://127.0.0.1:5000)
4. **Model Versioning** - Champion/challenger pattern

### Directory Structure

```
GridSight/
├── gridsight_xgboost.py          # Main training script with MLflow
├── retrain_pipeline.py            # Retraining automation
├── Data/
│   ├── gridsight_dataset.csv      # Original training data
│   ├── new_feedback_data.csv      # User-validated predictions
│   └── dataset_versions.json      # Version tracking
├── models/
│   ├── champion_model.pkl         # Current production model
│   ├── champion_metrics.json      # Champion performance
│   ├── challenger/                # Temporary challenger models
│   └── archived_challengers/      # Rejected models
└── retraining_report.md           # Latest retraining results
```

---

## 🚀 Getting Started

### Prerequisites

```bash
# MLflow is already installed in your environment
pip list | grep mlflow
```

### Start MLflow Server

```powershell
# Terminal 1: Start MLflow tracking server
mlflow server --host 127.0.0.1 --port 5000
```

Keep this terminal running. MLflow UI will be available at: **http://127.0.0.1:5000**

---

## 📊 1. Training with MLflow Tracking

### Run Initial Training

```powershell
# Terminal 2: Train models
python gridsight_xgboost.py
```

### What Gets Logged to MLflow

#### Parameters
- `model_type`: "xgboost"
- `learning_rate`: 0.05
- `max_depth`: 6
- `n_estimators`: 500
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- `masking_strategy`: "future_phases_nan"
- `memory_logic`: "forward_fill"
- `prediction_type`: "cumulative"
- `split_strategy`: "group_by_project_id"
- `dataset_version`: "v1" (or current version)

#### Metrics
- **Phase-wise MAE**: `mae_delay_phase_1` through `mae_delay_phase_7`
- **Phase-wise Cost MAE**: `mae_cost_phase_1` through `mae_cost_phase_7`
- **Overall Metrics**:
  - `overall_mae_delay`
  - `overall_mae_cost`
  - `overall_rmse_delay`
  - `overall_rmse_cost`
  - `overall_r2_delay`
  - `overall_r2_cost`

#### Artifacts
- Trained models (delay_model, cost_model)
- `feature_list.json` - Feature metadata
- `phase_mapping.json` - Phase number to name mapping
- `phasewise_error_table.csv` - Detailed phase performance
- Visualization PNGs (if generated)

#### Tags
- `project`: "GridSight"
- `domain`: "power_transmission"
- `training_type`: "snapshot_based_sequential"
- `model_purpose`: "phase_aware_cumulative_forecasting"

### View Results in MLflow

1. Open browser: http://127.0.0.1:5000
2. Click on **GridSight_PhaseAware_Cumulative_Forecasting** experiment
3. Explore runs, compare metrics, and download artifacts

---

## 🔄 2. Retraining Pipeline

### How Retraining Works

1. **Feedback Collection**: Users validate predictions and add correct data to `Data/new_feedback_data.csv`
2. **Trigger Check**: Retraining starts when feedback reaches **100 rows** (configurable)
3. **Data Merge**: Original data + feedback data → new dataset version
4. **Model Training**: XGBoost retrained with same phase-aware logic
5. **Performance Comparison**: Challenger vs Champion on both delay and cost MAE
6. **Decision**:
   - ✅ **Promote** if challenger improves BOTH metrics
   - ❌ **Reject** if champion performs better (or equal)
7. **Report Generation**: Markdown summary with decision rationale

### Run Retraining

```powershell
# Check if retraining should trigger
python retrain_pipeline.py
```

### Retraining Triggers

| Condition | Action |
|-----------|--------|
| `new_feedback_data.csv` < 100 rows | Skip retraining, wait for more data |
| `new_feedback_data.csv` ≥ 100 rows | Start retraining process |
| No champion exists | Promote first trained model automatically |
| Challenger better on BOTH metrics | Promote to champion |
| Challenger worse or mixed results | Retain champion, archive challenger |

### Example Output

```
============================================================
RETRAINING TRIGGER CHECK
============================================================

Feedback rows available: 120
Threshold required: 100
✓ Retraining triggered! (120 >= 100)

============================================================
MODEL COMPARISON
============================================================

DELAY PREDICTION (MAE)
------------------------------------------------------------
Champion: 15.34 days
Challenger: 13.87 days
Improvement: +1.47 days (+9.58%)

COST OVERRUN PREDICTION (MAE)
------------------------------------------------------------
Champion: 8.92 Cr
Challenger: 8.15 Cr
Improvement: +0.77 Cr (+8.63%)

============================================================
✓ DECISION: CHALLENGER IS BETTER
  New model will be promoted to champion
============================================================
```

---

## 📈 3. Model Versioning

### Champion Model

**Location**: `models/champion_model.pkl`

**Contents**:
```python
{
    'delay_model': XGBRegressor,
    'cost_model': XGBRegressor,
    'encoders_and_features': {...},
    'dataset_version': 'v2',
    'promoted_at': '2025-12-24 14:30:00',
    'mlflow_run_id': 'abc123...'
}
```

**Load Champion in Production**:
```python
import pickle

with open('models/champion_model.pkl', 'rb') as f:
    champion = pickle.load(f)

delay_model = champion['delay_model']
cost_model = champion['cost_model']
encoders = champion['encoders_and_features']
```

### Challenger Models

**Temporary**: `models/challenger/` (created during retraining)  
**Archived**: `models/archived_challengers/challenger_model_YYYYMMDD_HHMMSS.pkl`

### Dataset Versions

**Tracked in**: `Data/dataset_versions.json`

**Example**:
```json
{
  "current_version": "v2",
  "version_history": [
    {
      "version": "v1",
      "created_at": "2025-12-20 10:00:00",
      "num_rows": 1017,
      "description": "Original training dataset"
    },
    {
      "version": "v2",
      "created_at": "2025-12-24 14:30:00",
      "num_rows": 1137,
      "description": "Merged with 120 feedback rows",
      "feedback_rows_added": 120
    }
  ]
}
```

---

## 🎯 4. Retraining Report

After each retraining run, a Markdown report is generated: **`retraining_report.md`**

### Report Contents

1. **Timestamp** and MLflow Run ID
2. **Dataset Versions** used
3. **Performance Comparison**:
   - Old MAE vs New MAE (delay & cost)
   - Improvement percentages
4. **Decision**: Promoted or Retained
5. **MLflow Tracking Link**

**Example Report**:

```markdown
# GridSight Retraining Report

**Generated:** 2025-12-24 14:30:00  
**MLflow Run ID:** `abc123def456`

---

## Dataset Versions

### Current Version: v2

### Version History

- **v1** (2025-12-20 10:00:00): Original training dataset
  - Rows: 1017
- **v2** (2025-12-24 14:30:00): Merged with 120 feedback rows
  - Rows: 1137

---

## Performance Metrics

### Delay Prediction (MAE)

- **Champion:** 15.34 days
- **Challenger:** 13.87 days
- **Improvement:** +1.47 days (+9.58%)

### Cost Overrun Prediction (MAE)

- **Champion:** 8.92 Cr
- **Challenger:** 8.15 Cr
- **Improvement:** +0.77 Cr (+8.63%)

---

## Decision

**✓ CHALLENGER PROMOTED TO CHAMPION**

- New champion model saved to: `models/champion_model.pkl`
- Dataset version: v2
- MLflow run ID: `abc123def456`

---

## MLflow Tracking

View detailed metrics and artifacts:  
🔗 [http://127.0.0.1:5000](http://127.0.0.1:5000)

**Run ID:** `abc123def456`
```

---

## 🧪 5. Testing the Implementation

### Test Workflow

```powershell
# 1. Start MLflow server (Terminal 1)
mlflow server --host 127.0.0.1 --port 5000

# 2. Train initial model (Terminal 2)
python gridsight_xgboost.py

# 3. Verify in MLflow UI
# Open http://127.0.0.1:5000 and check the experiment

# 4. Simulate feedback data (for testing)
# Copy 120 rows from gridsight_dataset.csv to new_feedback_data.csv

# 5. Run retraining pipeline
python retrain_pipeline.py

# 6. Check retraining_report.md for results
```

### Expected Outcomes

✅ MLflow logs all parameters, metrics, and artifacts  
✅ Models are registered in MLflow Model Registry  
✅ Champion model is created/updated based on performance  
✅ Retraining report documents the process  
✅ Dataset versions are tracked automatically  

---

## 🎤 Interview Talking Points

### What You Implemented

> "I added core MLOps capabilities to GridSight, a phase-aware forecasting system for power transmission projects. The implementation includes MLflow for experiment tracking, an automated retraining pipeline triggered by user feedback, and a champion/challenger pattern for model promotion."

### Technical Decisions

1. **Why MLflow?**
   - Industry-standard experiment tracking
   - Model versioning with artifact storage
   - Easy integration with existing XGBoost models
   - Supports both local and production deployments

2. **Why Champion/Challenger Pattern?**
   - Prevents accuracy regression
   - Safe deployment of retrained models
   - Clear rollback mechanism (archived challengers)
   - Business-aligned decision logic (must improve BOTH metrics)

3. **Why 100 Feedback Rows?**
   - Balances retraining frequency vs data quality
   - Ensures statistical significance
   - Configurable threshold for different use cases

4. **Why Phase-wise Metrics?**
   - Aligns with domain requirements (infrastructure projects have distinct phases)
   - Enables granular performance analysis
   - Helps identify which project stages are hardest to predict

### What You Did NOT Implement (Intentionally)

❌ CI/CD pipelines → Fresher-level focus on core tracking  
❌ Kubernetes/Docker → Local development environment  
❌ Real-time monitoring → Batch retraining approach  
❌ A/B testing framework → Single champion model for simplicity  
❌ Data drift detection → Manual feedback-based trigger  

---

## 📚 Key Files Reference

| File | Purpose | When to Edit |
|------|---------|--------------|
| `gridsight_xgboost.py` | Training with MLflow | Add new hyperparameters or metrics |
| `retrain_pipeline.py` | Retraining automation | Change promotion logic or threshold |
| `Data/new_feedback_data.csv` | User feedback collection | Add validated predictions manually or via API |
| `Data/dataset_versions.json` | Version tracking | Auto-updated (don't edit manually) |
| `models/champion_model.pkl` | Production model | Auto-updated by pipeline |
| `retraining_report.md` | Latest retraining summary | Auto-generated after each run |

---

## 🔧 Configuration

### Change Retraining Threshold

Edit `retrain_pipeline.py`:
```python
# Default: 100 rows
pipeline.run(feedback_threshold=50)  # Lower threshold
```

### Change MLflow Tracking URI

Edit both `gridsight_xgboost.py` and `retrain_pipeline.py`:
```python
mlflow.set_tracking_uri("http://your-mlflow-server:5000")
```

### Modify Promotion Logic

Edit `retrain_pipeline.py` → `compare_models()` method:
```python
# Current: Must improve BOTH delay and cost
challenger_better = (delay_improvement > 0) and (cost_improvement > 0)

# Alternative: Weighted average
weighted_score = 0.6 * delay_improvement + 0.4 * cost_improvement
challenger_better = weighted_score > 0
```

---

## 🐛 Troubleshooting

### MLflow Connection Error

**Problem**: `MlflowException: Could not connect to tracking server`

**Solution**:
```powershell
# Check if MLflow server is running
netstat -an | findstr :5000

# Restart MLflow server
mlflow server --host 127.0.0.1 --port 5000
```

### No Champion Model Found

**Problem**: Retraining fails with "No champion model found"

**Solution**: Run initial training first:
```powershell
python gridsight_xgboost.py
```

### Feedback Data Format Error

**Problem**: Column mismatch when merging datasets

**Solution**: Ensure `new_feedback_data.csv` has the **exact same columns** as `gridsight_dataset.csv`

---

## 📈 Future Enhancements (Not Implemented)

For advanced MLOps, consider adding:

1. **Automated Feedback Collection**
   - API endpoint to receive validated predictions
   - Automatic triggering when threshold is reached

2. **Data Drift Detection**
   - Statistical tests on feature distributions
   - Alerts when input data changes significantly

3. **Multi-Model Comparison**
   - Include RandomForest, LightGBM in retraining
   - Ensemble methods for production

4. **CI/CD Integration**
   - GitHub Actions for automated testing
   - Model deployment pipelines

5. **Advanced Monitoring**
   - Real-time performance dashboards
   - Alerting on metric degradation

---

## 📞 Support

For questions or issues:
- Check MLflow logs: http://127.0.0.1:5000
- Review `retraining_report.md` for latest results
- Inspect dataset versions in `Data/dataset_versions.json`

---

**GridSight MLOps Documentation** | Version 1.0 | December 2025
