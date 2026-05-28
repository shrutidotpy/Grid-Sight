import pickle
import pandas as pd
import numpy as np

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
    
    # Create derived features (same as in training)
    # 1. Extract State from Project_Location
    if 'Project_Location' in df.columns and 'State_Encoded' not in df.columns:
        df['State'] = df['Project_Location'].apply(
            lambda x: str(x).split(',')[0] if pd.notna(x) else 'Unknown'
        )
        # Encode state
        if 'State' in encoders['label_encoders']:
            try:
                df['State_Encoded'] = encoders['label_encoders']['State'].transform(df['State'])
            except ValueError:
                df['State_Encoded'] = 0  # Default for unknown states
        else:
            df['State_Encoded'] = 0
        df = df.drop(['State'], axis=1, errors='ignore')
    
    # 2. Calculate Days_Since_Start from Start_Date
    if 'Start_Date' in df.columns and 'Days_Since_Start' not in df.columns:
        from datetime import datetime
        df['Start_Date'] = pd.to_datetime(df['Start_Date'], format='%d-%m-%Y', errors='coerce')
        df['Days_Since_Start'] = (datetime.now() - df['Start_Date']).dt.days
        df = df.drop(['Start_Date'], axis=1, errors='ignore')
    
    # Drop columns not used in training
    if 'Project_Location' in df.columns:
        df = df.drop(['Project_Location'], axis=1, errors='ignore')
    if 'DOCO_Date' in df.columns:
        df = df.drop(['DOCO_Date'], axis=1, errors='ignore')
    
    # Encode categorical features (same as during training)
    label_encoders = encoders['label_encoders']
    categorical_features = encoders['categorical_features']
    
    for col in categorical_features:
        if col in df.columns and col in label_encoders:
            mask = df[col].notna()
            if mask.sum() > 0:
                try:
                    # Transform using the saved encoder
                    df.loc[mask, col] = label_encoders[col].transform(df.loc[mask, col].astype(str))
                except ValueError:
                    # Handle unseen labels - use the most common class (0)
                    print(f"⚠ Warning: Unknown value in {col}, using default encoding")
                    df.loc[mask, col] = 0
            # Convert to float (to handle NaN)
            df[col] = df[col].astype(float)
    
    # Convert all columns to numeric (replace None with NaN)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Extract features (in the same order as training)
    X = df[encoders['all_features']]
    
    # Make predictions
    delay_pred = delay_model.predict(X)[0]
    cost_pred = cost_model.predict(X)[0]
    
    return {
        'predicted_delay_days': round(delay_pred, 2),
        'predicted_cost_overrun_cr': round(cost_pred, 2)
    }

# Example usage with COMPLETE sample project data:
sample_project = {
    'Project_Type': 'Line',
    'Voltage_Level': '400kV',
    'Project_Size': 288.84,
    'Contract_Type': 'TBCB',
    'Planned_Duration': 24,
    'Total_Budget_Cr': 285,
    'State_Encoded': 1,
    'Days_Since_Start': 3500,
    'Engg_%Complete': 100,
    'Engg_Planned_Days': 90,
    'Engg_Actual_Days': 88,
    'Engg_Planned_Cost_Cr': 28.5,
    'Engg_Actual_Cost_Cr': 29.2,
    'DPR_Status': 'Approved',
    'Design_Changes': 0,
    'ROW_%Complete': 100,
    'ROW_Planned_Days': 150,
    'ROW_Actual_Days': 162,
    'ROW_Planned_Cost_Cr': 42.75,
    'ROW_Actual_Cost_Cr': 48.95,
    'Forest_Clearance': 1,
    'Statutory_Approvals': 'Complete',
    'Supply_%Complete': 100,
    'Supply_Planned_Days': 75,
    'Supply_Actual_Days': 78,
    'Supply_Planned_Cost_Cr': 71.25,
    'Supply_Actual_Cost_Cr': 75.23,
    'Orders_Placed': 1,
    'Equip_Delivery_Status': 'OnTime',
    'Civil_%Complete': 50,
    'Civil_Planned_Days': 85,
    'Civil_Actual_Days': 90,
    'Civil_Planned_Cost_Cr': 42.75,
    'Civil_Actual_Cost_Cr': 45.5,
    'Foundations_Complete': 0,
    'Site_Access': 1,
    'Erection_%Complete': None,  # Future phase - not available yet
    'Erection_Planned_Days': None,
    'Erection_Actual_Days': None,
    'Erection_Planned_Cost_Cr': None,
    'Erection_Actual_Cost_Cr': None,
    'Towers_Erected_Pct': None,
    'Structures_Complete': None,
    'Stringing_%Complete': None,  # Future phase
    'Stringing_Planned_Days': None,
    'Stringing_Actual_Days': None,
    'Stringing_Planned_Cost_Cr': None,
    'Stringing_Actual_Cost_Cr': None,
    'Conductor_Strung_Pct': None,
    'Terrain_Type': 'Hilly',  # Use 'Hilly' instead of 'Plain' (seen during training)
    'Testing_%Complete': None,  # Future phase
    'Testing_Planned_Days': None,
    'Testing_Actual_Days': None,
    'Testing_Planned_Cost_Cr': None,
    'Testing_Actual_Cost_Cr': None,
    'Trial_Run_Status': None,
    'Unnamed: 62': None  # Empty column from CSV
}

print("="*70)
print("GRIDSIGHT - MODEL PREDICTION TEST")
print("="*70)
print("\nTest Project Details:")
print(f"  Type: {sample_project['Project_Type']}")
print(f"  Voltage: {sample_project['Voltage_Level']}")
print(f"  Budget: {sample_project['Total_Budget_Cr']} Cr")
print(f"  Current Phase Progress:")
print(f"    - Engineering: {sample_project['Engg_%Complete']}%")
print(f"    - ROW: {sample_project['ROW_%Complete']}%")
print(f"    - Supply: {sample_project['Supply_%Complete']}%")
print(f"    - Civil: {sample_project['Civil_%Complete']}%")

print("\n" + "-"*70)
print("Making Prediction...")
print("-"*70)

result = predict_for_project(sample_project)

print("\n✅ PREDICTION RESULTS:")
print(f"  📅 Predicted Delay: {result['predicted_delay_days']} days")
print(f"  💰 Predicted Cost Overrun: {result['predicted_cost_overrun_cr']} Cr")
print("\n" + "="*70)

# ============================================================================
# TEST WITH ACTUAL DATA FROM CSV (To calculate accuracy metrics)
# ============================================================================

print("\n\n" + "="*70)
print("TESTING WITH REAL DATA FROM DATASET")
print("="*70)

# Load actual dataset
df_actual = pd.read_csv('Data/gridsight_dataset.csv')

# Select a random sample (with actual values)
sample_row = df_actual.sample(n=1, random_state=42).iloc[0]

print("\n📊 Real Project from Dataset:")
print(f"  Project ID: {sample_row['Project_ID']}")
print(f"  Phase: {sample_row['Phase_Name']}")
print(f"  Type: {sample_row['Project_Type']}")
print(f"  Voltage: {sample_row['Voltage_Level']}")

# Store actual values
actual_delay = sample_row['Cumulative_Delay_Days']
actual_cost = sample_row['Cumulative_Cost_Overrun_Cr']

print(f"\n📋 ACTUAL VALUES (Ground Truth):")
print(f"  📅 Actual Delay: {actual_delay} days")
print(f"  💰 Actual Cost Overrun: {actual_cost} Cr")

# Convert row to dictionary for prediction
sample_dict = sample_row.to_dict()

# Make prediction
print("\n🔮 Making prediction...")
predicted = predict_for_project(sample_dict)

print(f"\n🎯 PREDICTED VALUES:")
print(f"  📅 Predicted Delay: {predicted['predicted_delay_days']} days")
print(f"  💰 Predicted Cost Overrun: {predicted['predicted_cost_overrun_cr']} Cr")

# Calculate errors
delay_error = abs(predicted['predicted_delay_days'] - actual_delay)
cost_error = abs(predicted['predicted_cost_overrun_cr'] - actual_cost)

delay_pct_error = (delay_error / actual_delay * 100) if actual_delay != 0 else 0
cost_pct_error = (cost_error / actual_cost * 100) if actual_cost != 0 else 0

print("\n" + "="*70)
print("📊 ACCURACY METRICS FOR THIS PREDICTION")
print("="*70)

print(f"\n📅 Delay Prediction:")
print(f"  Absolute Error (MAE): {delay_error:.2f} days")
print(f"  Percentage Error: {delay_pct_error:.2f}%")
print(f"  Accuracy: {100 - delay_pct_error:.2f}%")

print(f"\n💰 Cost Prediction:")
print(f"  Absolute Error (MAE): {cost_error:.2f} Cr")
print(f"  Percentage Error: {cost_pct_error:.2f}%")
print(f"  Accuracy: {100 - cost_pct_error:.2f}%")

# Overall assessment
print("\n" + "-"*70)
if delay_error < 10 and cost_error < 5:
    print("✅ EXCELLENT PREDICTION - Both metrics are very accurate!")
elif delay_error < 20 and cost_error < 10:
    print("✅ GOOD PREDICTION - Acceptable accuracy for planning purposes")
else:
    print("⚠ FAIR PREDICTION - May need more training data for this type of project")

print("="*70)

# ============================================================================
# BATCH EVALUATION (Test on multiple samples)
# ============================================================================

print("\n\n" + "="*70)
print("BATCH EVALUATION ON 10 RANDOM SAMPLES")
print("="*70)

# Test on 10 random samples
test_samples = df_actual.sample(n=10, random_state=123)

delay_errors = []
cost_errors = []

print("\nTesting on 10 projects...\n")

for idx, row in test_samples.iterrows():
    # Actual values
    actual_delay = row['Cumulative_Delay_Days']
    actual_cost = row['Cumulative_Cost_Overrun_Cr']
    
    # Predict
    sample_dict = row.to_dict()
    try:
        predicted = predict_for_project(sample_dict)
        
        # Calculate errors
        delay_err = abs(predicted['predicted_delay_days'] - actual_delay)
        cost_err = abs(predicted['predicted_cost_overrun_cr'] - actual_cost)
        
        delay_errors.append(delay_err)
        cost_errors.append(cost_err)
        
        print(f"  Project: {row['Project_ID'][:30]}")
        print(f"    Delay - Actual: {actual_delay:.1f}, Predicted: {predicted['predicted_delay_days']:.1f}, Error: {delay_err:.1f}")
        print(f"    Cost  - Actual: {actual_cost:.1f}, Predicted: {predicted['predicted_cost_overrun_cr']:.1f}, Error: {cost_err:.1f}")
        print()
    except Exception as e:
        print(f"  ⚠ Skipped project due to error: {str(e)[:50]}")

# Calculate average metrics
if delay_errors:
    avg_delay_mae = np.mean(delay_errors)
    avg_cost_mae = np.mean(cost_errors)
    
    print("="*70)
    print("📊 OVERALL MODEL PERFORMANCE ON 10 SAMPLES")
    print("="*70)
    print(f"\n📅 Delay Prediction:")
    print(f"  Average MAE: {avg_delay_mae:.2f} days")
    print(f"  Min Error: {min(delay_errors):.2f} days")
    print(f"  Max Error: {max(delay_errors):.2f} days")
    
    print(f"\n💰 Cost Overrun Prediction:")
    print(f"  Average MAE: {avg_cost_mae:.2f} Cr")
    print(f"  Min Error: {min(cost_errors):.2f} Cr")
    print(f"  Max Error: {max(cost_errors):.2f} Cr")
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    
    print("\n💡 NOTE: In production, you typically DON'T show MAE/accuracy to users")
    print("   during prediction because you don't have actual values yet!")
    print("   These metrics are only for testing/validation purposes.")
    print("\n   For users, just show: 'Predicted Delay: X days' with confidence.")
else:
    print("⚠ No valid predictions were made")