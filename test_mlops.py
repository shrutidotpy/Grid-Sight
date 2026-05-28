"""
End-to-end test script for GridSight MLOps implementation.

This script validates:
1. MLflow tracking integration
2. Model training and logging
3. Champion model creation
4. Retraining pipeline functionality
"""

import os
import sys
import json
import pickle
import requests
from datetime import datetime

def print_header(title):
    """Print formatted section header."""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def check_mlflow_server():
    """Check if MLflow server is running."""
    print_header("TEST 1: MLflow Server Connectivity")
    
    try:
        response = requests.get("http://127.0.0.1:5000", timeout=2)
        if response.status_code == 200:
            print("✅ MLflow server is running at http://127.0.0.1:5000")
            return True
        else:
            print(f"⚠ MLflow server responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to MLflow server")
        print("   Start it with: mlflow server --host 127.0.0.1 --port 5000")
        return False
    except Exception as e:
        print(f"❌ Error checking MLflow: {e}")
        return False

def check_required_files():
    """Check if all required files exist."""
    print_header("TEST 2: Required Files")
    
    required_files = [
        'gridsight_xgboost.py',
        'retrain_pipeline.py',
        'Data/gridsight_dataset.csv',
        'Data/new_feedback_data.csv',
        'Data/dataset_versions.json'
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - MISSING")
            all_exist = False
    
    return all_exist

def check_training_artifacts():
    """Check if training has been run and artifacts exist."""
    print_header("TEST 3: Training Artifacts")
    
    artifacts = [
        'models/delay_model.pkl',
        'models/cost_model.pkl',
        'models/encoders_and_features.pkl',
        'models/champion_model.pkl',
        'models/champion_metrics.json'
    ]
    
    found = []
    missing = []
    
    for artifact in artifacts:
        if os.path.exists(artifact):
            found.append(artifact)
            print(f"✅ {artifact}")
        else:
            missing.append(artifact)
            print(f"⚠ {artifact} - Not found (run gridsight_xgboost.py first)")
    
    return len(found), len(missing)

def validate_champion_model():
    """Validate champion model structure."""
    print_header("TEST 4: Champion Model Validation")
    
    champion_path = 'models/champion_model.pkl'
    
    if not os.path.exists(champion_path):
        print("❌ Champion model not found")
        print("   Run: python gridsight_xgboost.py")
        return False
    
    try:
        with open(champion_path, 'rb') as f:
            champion = pickle.load(f)
        
        required_keys = ['delay_model', 'cost_model', 'encoders_and_features']
        
        for key in required_keys:
            if key in champion:
                print(f"✅ {key} present in champion bundle")
            else:
                print(f"❌ {key} missing from champion bundle")
                return False
        
        if 'dataset_version' in champion:
            print(f"✅ Dataset version: {champion['dataset_version']}")
        
        if 'promoted_at' in champion:
            print(f"✅ Promoted at: {champion['promoted_at']}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error loading champion model: {e}")
        return False

def validate_dataset_versions():
    """Validate dataset version tracking."""
    print_header("TEST 5: Dataset Version Tracking")
    
    version_path = 'Data/dataset_versions.json'
    
    if not os.path.exists(version_path):
        print("❌ Dataset versions file not found")
        return False
    
    try:
        with open(version_path, 'r') as f:
            versions = json.load(f)
        
        if 'current_version' in versions:
            print(f"✅ Current version: {versions['current_version']}")
        else:
            print("❌ 'current_version' key missing")
            return False
        
        if 'version_history' in versions:
            print(f"✅ Version history: {len(versions['version_history'])} entries")
            for version_info in versions['version_history']:
                print(f"   - {version_info['version']}: {version_info['description']}")
        else:
            print("❌ 'version_history' key missing")
            return False
        
        return True
    
    except Exception as e:
        print(f"❌ Error reading dataset versions: {e}")
        return False

def check_feedback_data():
    """Check feedback data status."""
    print_header("TEST 6: Feedback Data Status")
    
    feedback_path = 'Data/new_feedback_data.csv'
    
    if not os.path.exists(feedback_path):
        print("❌ Feedback data file not found")
        return 0
    
    import pandas as pd
    df = pd.read_csv(feedback_path)
    num_rows = len(df)
    
    print(f"📊 Feedback rows: {num_rows}")
    
    if num_rows == 0:
        print("⚠ No feedback data yet")
        print("   Run: python generate_feedback_data.py")
    elif num_rows < 100:
        print(f"⚠ Feedback data insufficient for retraining ({num_rows} < 100)")
        print(f"   Need {100 - num_rows} more rows to trigger retraining")
    else:
        print(f"✅ Feedback data ready for retraining ({num_rows} >= 100)")
    
    return num_rows

def check_mlflow_experiment():
    """Check if MLflow experiment exists."""
    print_header("TEST 7: MLflow Experiment")
    
    try:
        import mlflow
        
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
        
        # Try to get the experiment
        experiment_name = "GridSight_PhaseAware_Cumulative_Forecasting"
        experiment = mlflow.get_experiment_by_name(experiment_name)
        
        if experiment:
            print(f"✅ Experiment found: {experiment_name}")
            print(f"   Experiment ID: {experiment.experiment_id}")
            
            # Get runs
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            print(f"   Total runs: {len(runs)}")
            
            if len(runs) > 0:
                print("\n   Recent runs:")
                for idx, run in runs.head(3).iterrows():
                    print(f"   - Run ID: {run['run_id'][:8]}... | "
                          f"Status: {run['status']} | "
                          f"Start: {run['start_time']}")
            
            return True
        else:
            print(f"⚠ Experiment '{experiment_name}' not found")
            print("   Run: python gridsight_xgboost.py to create it")
            return False
    
    except Exception as e:
        print(f"❌ Error checking MLflow experiment: {e}")
        return False

def check_retraining_report():
    """Check if retraining report exists."""
    print_header("TEST 8: Retraining Report")
    
    report_path = 'retraining_report.md'
    
    if os.path.exists(report_path):
        print(f"✅ Retraining report found: {report_path}")
        
        # Show file size and modification time
        file_size = os.path.getsize(report_path)
        mod_time = datetime.fromtimestamp(os.path.getmtime(report_path))
        
        print(f"   Size: {file_size} bytes")
        print(f"   Last modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Show first few lines
        print("\n   Preview (first 5 lines):")
        with open(report_path, 'r') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"   {line.rstrip()}")
                else:
                    break
        
        return True
    else:
        print("⚠ No retraining report found yet")
        print("   This will be created after running: python retrain_pipeline.py")
        return False

def print_summary(results):
    """Print test summary."""
    print_header("TEST SUMMARY")
    
    total_tests = len(results)
    passed_tests = sum(1 for r in results.values() if r)
    
    print(f"\nTests Run: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    
    print("\nDetailed Results:")
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status} - {test_name}")
    
    if passed_tests == total_tests:
        print("\n" + "="*70)
        print(" 🎉 ALL TESTS PASSED! GRIDSIGHT MLOPS IS READY!")
        print("="*70)
        print("\nNext Steps:")
        print("  1. Open MLflow UI: http://127.0.0.1:5000")
        print("  2. Test retraining: python generate_feedback_data.py")
        print("  3. Run retraining: python retrain_pipeline.py")
    else:
        print("\n" + "="*70)
        print(" ⚠ SOME TESTS FAILED")
        print("="*70)
        print("\nRecommended Actions:")
        print("  1. Ensure MLflow server is running")
        print("  2. Run: python gridsight_xgboost.py (for initial training)")
        print("  3. Re-run this test script")

def main():
    """Run all tests."""
    print("\n" + "="*70)
    print(" GRIDSIGHT MLOPS VALIDATION SUITE")
    print("="*70)
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = {}
    
    # Test 1: MLflow server
    results['MLflow Server'] = check_mlflow_server()
    
    # Test 2: Required files
    results['Required Files'] = check_required_files()
    
    # Test 3: Training artifacts
    found, missing = check_training_artifacts()
    results['Training Artifacts'] = (missing == 0)
    
    # Test 4: Champion model
    results['Champion Model'] = validate_champion_model()
    
    # Test 5: Dataset versions
    results['Dataset Versions'] = validate_dataset_versions()
    
    # Test 6: Feedback data
    feedback_rows = check_feedback_data()
    results['Feedback Data'] = (feedback_rows >= 0)
    
    # Test 7: MLflow experiment
    if results['MLflow Server']:
        results['MLflow Experiment'] = check_mlflow_experiment()
    else:
        results['MLflow Experiment'] = False
    
    # Test 8: Retraining report (optional)
    results['Retraining Report'] = check_retraining_report()
    
    # Print summary
    print_summary(results)
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
