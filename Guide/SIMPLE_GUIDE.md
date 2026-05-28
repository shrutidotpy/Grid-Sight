# GridSight - SIMPLE GUIDE (For Beginners)

## 🎯 What This System Does (In Plain English)

**GridSight** predicts:
1. How many days a power project will be delayed
2. How much extra cost (in Crores) a project will have

**MLOps** adds:
- Tracking every training experiment (like saving your progress in a game)
- Automatic retraining when you get new data
- Safety checks before deploying new models

---

## 📁 File Structure (What Each File Does)

```
GridSight/
├── gridsight_xgboost.py          # TRAINS the model (run this first)
├── retrain_pipeline.py            # RE-TRAINS when you have new data
├── models/
│   └── champion_model.pkl         # THE MODEL YOU USE IN PRODUCTION ⭐
└── Data/
    ├── gridsight_dataset.csv      # Original training data
    └── new_feedback_data.csv      # New data from users
```

### Important Files:

1. **`champion_model.pkl`** = Your PRODUCTION model
   - Contains BOTH delay and cost prediction models
   - This is what your frontend will use!
   - Created after running `gridsight_xgboost.py`

2. **`gridsight_xgboost.py`** = Training script
   - Run this ONCE to create your first model
   - Saves everything to `models/` folder

3. **`retrain_pipeline.py`** = Retraining script
   - Run this when you have 100+ new predictions
   - Updates champion model if new one is better

---

## 🚀 Step-by-Step Usage

### Step 1: Train Your First Model

```powershell
# Just run this:
python gridsight_xgboost.py
```

**What happens:**
- ✅ Trains delay and cost models
- ✅ Creates `models/champion_model.pkl` ⭐ (THIS IS YOUR PRODUCTION MODEL)
- ✅ Tracks everything in MLflow

---

### Step 2: Use Model in Your Frontend/API

Create a file called `predict_api.py`:

```python
import pickle
import pandas as pd

# Load the champion model (do this ONCE when your app starts)
with open('models/champion_model.pkl', 'rb') as f:
    champion = pickle.load(f)

delay_model = champion['delay_model']
cost_model = champion['cost_model']
encoders = champion['encoders_and_features']

def predict_for_project(project_data):
    """
    Make predictions for a single project.
    
    project_data = dictionary with project details
    Returns: predicted delay (days) and cost overrun (Cr)
    """
    
    # Convert to DataFrame
    df = pd.DataFrame([project_data])
    
    # Extract features (in the same order as training)
    X = df[encoders['all_features']]
    
    # Make predictions
    delay_pred = delay_model.predict(X)[0]
    cost_pred = cost_model.predict(X)[0]
    
    return {
        'predicted_delay_days': round(delay_pred, 2),
        'predicted_cost_overrun_cr': round(cost_pred, 2)
    }

# Example usage:
project = {
    'Project_Type': 'Line',
    'Voltage_Level': '400kV',
    'Phase_Num': 3,
    # ... all other features ...
}

result = predict_for_project(project)
print(result)
# Output: {'predicted_delay_days': 15.34, 'predicted_cost_overrun_cr': 8.92}
```

**Yes, champion_model.pkl contains BOTH models!**

---

### Step 3: Collect User Feedback

When users tell you "the actual delay was 20 days, not 15", save that corrected data:

```python
# Add corrected prediction to feedback file
import pandas as pd

corrected_data = {
    'Project_ID': 'Project123',
    'Phase_Num': 3,
    'Cumulative_Delay_Days': 20,  # Actual value (user corrected)
    'Cumulative_Cost_Overrun_Cr': 9.5,
    # ... all other columns same as original
}

# Append to feedback file
df = pd.DataFrame([corrected_data])
df.to_csv('Data/new_feedback_data.csv', mode='a', header=False, index=False)
```

---

### Step 4: Retrain When You Have 100+ Corrections

```powershell
# Run this when new_feedback_data.csv has 100+ rows:
python retrain_pipeline.py
```

**What happens:**
- ✅ Merges original data + new feedback
- ✅ Trains new models
- ✅ Compares: Is new model better?
  - **YES** → Updates `champion_model.pkl` ✅
  - **NO** → Keeps old model, saves new one as backup ❌

---

## 🔄 Complete Workflow (How It All Works Together)

```
1. TRAINING (Run Once)
   python gridsight_xgboost.py
   → Creates champion_model.pkl
   
2. PRODUCTION (Your App/API)
   Load champion_model.pkl
   → Make predictions for users
   
3. FEEDBACK (Users Correct Predictions)
   Save corrections to new_feedback_data.csv
   
4. RETRAINING (When 100+ corrections collected)
   python retrain_pipeline.py
   → Updates champion_model.pkl if better
   
5. PRODUCTION (Continues)
   Reload champion_model.pkl (now improved!)
   → Better predictions!
```

---

## 🎨 Frontend Integration Example (Flask API)

Create `api.py`:

```python
from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load champion model when server starts
print("Loading champion model...")
with open('models/champion_model.pkl', 'rb') as f:
    champion = pickle.load(f)

delay_model = champion['delay_model']
cost_model = champion['cost_model']
encoders = champion['encoders_and_features']
print("✓ Model loaded!")

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for predictions.
    
    Send POST request with project data:
    {
        "Project_Type": "Line",
        "Voltage_Level": "400kV",
        "Phase_Num": 3,
        ...
    }
    
    Returns:
    {
        "predicted_delay_days": 15.34,
        "predicted_cost_overrun_cr": 8.92
    }
    """
    try:
        # Get data from request
        project_data = request.get_json()
        
        # Convert to DataFrame
        df = pd.DataFrame([project_data])
        
        # Extract features
        X = df[encoders['all_features']]
        
        # Make predictions
        delay_pred = delay_model.predict(X)[0]
        cost_pred = cost_model.predict(X)[0]
        
        return jsonify({
            'success': True,
            'predicted_delay_days': round(delay_pred, 2),
            'predicted_cost_overrun_cr': round(cost_pred, 2),
            'model_version': champion['dataset_version']
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/feedback', methods=['POST'])
def feedback():
    """
    API endpoint to collect user corrections.
    
    Send POST request with actual values:
    {
        "Project_ID": "Project123",
        "Phase_Num": 3,
        "Cumulative_Delay_Days": 20,
        "Cumulative_Cost_Overrun_Cr": 9.5,
        ...
    }
    """
    try:
        corrected_data = request.get_json()
        
        # Append to feedback file
        df = pd.DataFrame([corrected_data])
        df.to_csv('Data/new_feedback_data.csv', mode='a', header=False, index=False)
        
        return jsonify({
            'success': True,
            'message': 'Feedback saved! Thank you for helping improve the model.'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5001)
```

**Run the API:**
```powershell
python api.py
```

**Test it:**
```powershell
# Send prediction request
curl -X POST http://localhost:5001/predict -H "Content-Type: application/json" -d "{\"Project_Type\":\"Line\", \"Voltage_Level\":\"400kV\", ...}"
```

---

## 📊 What is MLflow? (In Simple Terms)

**MLflow = Your Experiment Notebook**

Imagine you're a scientist doing experiments. MLflow is your notebook where you write down:
- What settings you used (parameters)
- How well it worked (metrics)
- The final result (model)

**Why use it?**
- Track every training run (so you can compare)
- Know which model is best
- Remember what settings produced the best results

**How to see MLflow:**

```powershell
# Terminal 1: Start MLflow (do this first)
mlflow server --host 127.0.0.1 --port 5000

# Terminal 2: Then run your training
python gridsight_xgboost.py
```

Open browser: **http://127.0.0.1:5000**

You'll see:
- All your training runs
- What parameters you used
- How accurate each model was

---

## ❓ Common Questions

### Q1: Where is my production model?
**A:** `models/champion_model.pkl` - This is THE model your API uses!

### Q2: Is champion_model.pkl one file or two models?
**A:** One file containing BOTH delay and cost models + everything needed to make predictions

### Q3: How do I use it in my frontend?
**A:** See the Flask API example above. Load champion_model.pkl and call `predict()`

### Q4: When does retraining happen automatically?
**A:** It doesn't run automatically! YOU run `retrain_pipeline.py` when you have 100+ corrections

### Q5: How do I make it automatic?
**A:** Set up a cron job or scheduled task:
```powershell
# Windows Task Scheduler (run daily):
python retrain_pipeline.py
```

### Q6: Does my API need MLflow running?
**A:** NO! MLflow is only for tracking training. Your API just loads champion_model.pkl

### Q7: What if retraining makes the model worse?
**A:** The pipeline automatically checks! It ONLY updates champion_model.pkl if the new model is better

---

## 🎯 Quick Reference

### To Train:
```powershell
python gridsight_xgboost.py
```

### To Predict (in your code):
```python
with open('models/champion_model.pkl', 'rb') as f:
    champion = pickle.load(f)
    
result = champion['delay_model'].predict(X)
```

### To Retrain:
```powershell
python retrain_pipeline.py
```

### To View MLflow:
```powershell
mlflow server --host 127.0.0.1 --port 5000
# Open: http://127.0.0.1:5000
```

---

## 🔥 Most Important Things to Remember

1. **`champion_model.pkl`** = Your production model (contains everything)
2. **MLflow** = Only for tracking training (not needed in production)
3. **Retraining** = Manual (run `retrain_pipeline.py` when you have feedback)
4. **Frontend** = Just loads `champion_model.pkl` and calls `.predict()`

---

## 📞 Still Confused?

### Architecture in One Picture:

```
USER                    YOUR API                    BACKEND
 |                         |                           |
 | → Sends project data    |                           |
 |                    Load champion_model.pkl          |
 |                    Make prediction                  |
 | ← Gets prediction       |                           |
 |                         |                           |
 | → Sends correction      |                           |
 |                    Save to new_feedback_data.csv    |
 |                         |                           |
 |                         |      (Later, manually)    |
 |                         |   Run retrain_pipeline.py |
 |                         |      Updates champion if better
 |                         |                           |
 | → Sends new request     |                           |
 |                    Load NEW champion_model.pkl      |
 | ← Gets BETTER prediction|                           |
```

---

**That's it! Start with Step 1 (train model) and everything else will make sense!** 🚀
