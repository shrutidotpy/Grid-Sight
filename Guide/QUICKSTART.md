# GridSight MLOps - Quick Start Guide

## 🚀 Quick Start (5 Minutes)

### Step 1: Start MLflow Server

```powershell
# Terminal 1
mlflow server --host 127.0.0.1 --port 5000
```

✅ Keep this running. MLflow UI: http://127.0.0.1:5000

---

### Step 2: Train Initial Model

```powershell
# Terminal 2
python gridsight_xgboost.py
```

✅ This will:
- Train XGBoost models for delay and cost prediction
- Log all metrics to MLflow
- Save champion model to `models/champion_model.pkl`

---

### Step 3: View Results in MLflow

1. Open: http://127.0.0.1:5000
2. Click on **GridSight_PhaseAware_Cumulative_Forecasting**
3. Explore metrics, parameters, and artifacts

---

### Step 4: Test Retraining (Optional)

```powershell
# Add feedback data (simulate with existing data for testing)
# Copy 120 rows from Data/gridsight_dataset.csv to Data/new_feedback_data.csv

# Run retraining
python retrain_pipeline.py
```

✅ Check `retraining_report.md` for results

---

## 📁 What Was Added

### New Files
- ✅ **`retrain_pipeline.py`** - Automated retraining with champion/challenger pattern
- ✅ **`MLOPS_GUIDE.md`** - Comprehensive MLOps documentation
- ✅ **`Data/dataset_versions.json`** - Dataset version tracking
- ✅ **`Data/new_feedback_data.csv`** - Template for user feedback

### Modified Files
- ✅ **`gridsight_xgboost.py`** - Added MLflow tracking integration

---

## 🎯 Key Features

### 1. MLflow Tracking
- ✅ Experiment: `GridSight_PhaseAware_Cumulative_Forecasting`
- ✅ Parameters: model_type, learning_rate, max_depth, etc.
- ✅ Metrics: Phase-wise MAE for delay/cost, overall MAE/RMSE/R²
- ✅ Artifacts: Models, feature lists, phase mappings
- ✅ Tags: project, domain, training_type

### 2. Retraining Pipeline
- ✅ Trigger: When `new_feedback_data.csv` reaches 100 rows
- ✅ Logic: Merge original + feedback → retrain → compare
- ✅ Decision: Promote only if BOTH delay and cost MAE improve
- ✅ Versioning: Auto-increment dataset versions (v1 → v2 → v3...)

### 3. Model Versioning
- ✅ Champion: `models/champion_model.pkl` (current production)
- ✅ Challenger: `models/challenger/` (temporary during retraining)
- ✅ Archive: `models/archived_challengers/` (rejected models)

---

## 📊 What Gets Logged to MLflow

### Parameters (14 total)
```
model_type: xgboost
learning_rate: 0.05
max_depth: 6
n_estimators: 500
subsample: 0.8
colsample_bytree: 0.8
masking_strategy: future_phases_nan
memory_logic: forward_fill
prediction_type: cumulative
split_strategy: group_by_project_id
dataset_version: v1
```

### Metrics (20 total)
```
Phase-wise:
- mae_delay_phase_1 to mae_delay_phase_7
- mae_cost_phase_1 to mae_cost_phase_7

Overall:
- overall_mae_delay, overall_mae_cost
- overall_rmse_delay, overall_rmse_cost
- overall_r2_delay, overall_r2_cost
```

### Artifacts
```
- delay_model (XGBoost model)
- cost_model (XGBoost model)
- feature_list.json
- phase_mapping.json
- phasewise_error_table.csv
- gridsight_predictions.png (if generated)
- gridsight_shap_summary.png (if generated)
```

---

## 🔄 Retraining Workflow

```
┌─────────────────────────────────────────────────┐
│  User Validates Predictions                     │
│  → Add to new_feedback_data.csv                 │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ Feedback >= 100?   │
         └────┬───────────┬───┘
              │ No        │ Yes
              ▼           ▼
         ┌────────┐  ┌──────────────────────┐
         │  Skip  │  │ Merge Datasets       │
         └────────┘  │ Version: v1 → v2     │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ Retrain XGBoost      │
                     │ Log to MLflow        │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ Compare:             │
                     │ Champion vs Challenger│
                     └──────────┬───────────┘
                                │
                ┌───────────────┴───────────────┐
                │                               │
                ▼                               ▼
    ┌─────────────────────┐       ┌─────────────────────┐
    │ Better on BOTH?     │       │ Mixed/Worse?        │
    │ → Promote Champion  │       │ → Retain Champion   │
    │ → Archive Old       │       │ → Archive Challenger│
    └─────────────────────┘       └─────────────────────┘
                │                               │
                └───────────────┬───────────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ Generate Report      │
                     │ retraining_report.md │
                     └──────────────────────┘
```

---

## 🎤 Interview Demo Script

### "Walk me through the MLOps implementation"

> **Answer:**
> 
> "I implemented lightweight MLOps for GridSight using MLflow and automated retraining. 
> 
> First, I integrated MLflow into the training script to track all experiments. Every training run logs 14 hyperparameters, 20 metrics including phase-wise MAE for all 7 project stages, and artifacts like models and feature metadata.
> 
> Second, I built a retraining pipeline triggered when we collect 100 validated predictions from users. It merges the new feedback with original data, increments the dataset version, and retrains using the same phase-aware logic.
> 
> Third, I implemented a champion/challenger pattern. The new model only gets promoted if it improves BOTH delay and cost predictions. Otherwise, the champion is retained and the challenger is archived. This prevents accuracy regression.
> 
> All decisions are documented in an auto-generated Markdown report with MLflow run IDs for full traceability."

---

## 📂 Directory Structure After Setup

```
GridSight/
├── gridsight_xgboost.py          # ✅ Modified (MLflow added)
├── retrain_pipeline.py            # ✅ New
├── MLOPS_GUIDE.md                 # ✅ New (detailed docs)
├── QUICKSTART.md                  # ✅ New (this file)
├── retraining_report.md           # ⏳ Generated after retraining
│
├── Data/
│   ├── gridsight_dataset.csv      # Original training data
│   ├── new_feedback_data.csv      # ✅ New (feedback template)
│   └── dataset_versions.json      # ✅ New (version tracking)
│
└── models/
    ├── champion_model.pkl         # ⏳ Created after training
    ├── champion_metrics.json      # ⏳ Created after training
    ├── delay_model.pkl            # ⏳ Created after training
    ├── cost_model.pkl             # ⏳ Created after training
    ├── encoders_and_features.pkl  # ⏳ Created after training
    ├── feature_list.json          # ⏳ Created after training
    ├── phase_mapping.json         # ⏳ Created after training
    ├── phasewise_error_table.csv  # ⏳ Created after training
    │
    ├── challenger/                # ⏳ Created during retraining
    │   ├── delay_model.pkl
    │   ├── cost_model.pkl
    │   └── encoders_and_features.pkl
    │
    └── archived_challengers/      # ⏳ Created when challengers rejected
        └── challenger_model_YYYYMMDD_HHMMSS.pkl
```

---

## ✅ Verification Checklist

After running the quick start:

- [ ] MLflow server running on http://127.0.0.1:5000
- [ ] Experiment `GridSight_PhaseAware_Cumulative_Forecasting` visible in MLflow UI
- [ ] At least 1 run with 14 parameters and 20 metrics logged
- [ ] `models/champion_model.pkl` exists
- [ ] `models/champion_metrics.json` exists
- [ ] `Data/dataset_versions.json` shows v1
- [ ] Can see artifacts (feature_list.json, phase_mapping.json) in MLflow UI

---

## 🐛 Common Issues

### Issue: "MlflowException: Could not connect"
**Fix:** Start MLflow server first:
```powershell
mlflow server --host 127.0.0.1 --port 5000
```

### Issue: "No module named 'mlflow'"
**Fix:** MLflow is already installed. Check with:
```powershell
pip show mlflow
```

### Issue: "FileNotFoundError: Data/gridsight_dataset.csv"
**Fix:** Run from GridSight root directory:
```powershell
cd C:\Users\Tejas\Desktop\GridSight
python gridsight_xgboost.py
```

---

## 📚 Next Steps

1. ✅ **Review Full Documentation**: Read `MLOPS_GUIDE.md` for comprehensive details
2. ✅ **Test Retraining**: Add 120 sample rows to `new_feedback_data.csv` and run `retrain_pipeline.py`
3. ✅ **Explore MLflow UI**: Compare multiple runs, download artifacts, view metrics
4. ✅ **Customize**: Adjust retraining threshold, promotion logic, or metrics

---

## 🎓 Resume Talking Points

### What You Built
- MLflow experiment tracking for phase-aware forecasting
- Automated retraining pipeline with feedback loop
- Champion/challenger model promotion with performance gates

### Technologies Used
- MLflow (experiment tracking, model registry)
- XGBoost (gradient boosting)
- Python (pandas, scikit-learn)
- JSON (version tracking, metadata)

### Business Impact
- Prevents model accuracy regression
- Enables continuous improvement via user feedback
- Provides full traceability of model versions
- Supports data-driven promotion decisions

---

**Ready to deploy!** 🚀

For detailed documentation, see: **MLOPS_GUIDE.md**
