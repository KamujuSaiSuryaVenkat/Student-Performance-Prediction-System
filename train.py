"""
Main training script - orchestrates the entire ML pipeline
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import load_and_preprocess_data
from src.model import train_and_evaluate_models, optimize_and_train_xgboost
import joblib
import pandas as pd

def main():
    """Main execution pipeline"""
    
    print("\n" + "="*80)
    print("🚀 STUDENT PERFORMANCE PREDICTION SYSTEM - TRAINING PIPELINE")
    print("="*80 + "\n")
    
    # ==================== STEP 1: Data Loading & Preprocessing ====================
    print("STEP 1️⃣ : Data Loading & Preprocessing")
    print("-" * 80)
    
    data_path = 'data/student_data.csv'
    X_train, X_test, y_train, y_test, preprocessor, X_train_orig, X_test_orig = \
        load_and_preprocess_data(data_path)
    
    # ==================== STEP 2: Train Baseline Models ====================
    print("\n\nSTEP 2️⃣ : Training Baseline Models")
    print("-" * 80)
    
    trainer, results_df = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    print("\n📋 Model Comparison:")
    print(results_df)
    
    # ==================== STEP 3: Hyperparameter Tuning ====================
    print("\n\nSTEP 3️⃣ : Hyperparameter Tuning with Optuna")
    print("-" * 80)
    
    optimized_model, opt_results = optimize_and_train_xgboost(
        X_train, X_test, y_train, y_test, n_trials=50
    )
    
    # ==================== STEP 4: Save Models ====================
    print("\n\nSTEP 4️⃣ : Saving Models")
    print("-" * 80)
    
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Save all models
    for model_name, model in trainer.models.items():
        model_path = os.path.join(models_dir, f'{model_name.replace(" ", "_")}.pkl')
        joblib.dump(model, model_path)
        print(f"✅ Saved: {model_path}")
    
    # Save optimized model
    joblib.dump(optimized_model, os.path.join(models_dir, 'XGBoost_Optimized.pkl'))
    print(f"✅ Saved: models/XGBoost_Optimized.pkl")
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(models_dir, 'preprocessor.pkl'))
    print(f"✅ Saved: models/preprocessor.pkl")
    
    # ==================== STEP 5: Feature Importance ====================
    print("\n\nSTEP 5️⃣ : Feature Importance Analysis")
    print("-" * 80)
    
    # Get feature names
    feature_names = preprocessor.get_feature_names()
    
    # Random Forest feature importance
    rf_model = trainer.models['Random Forest']
    rf_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False).head(15)
    
    print("\n🌲 Top 15 Features (Random Forest):")
    print(rf_importance.to_string(index=False))
    
    # XGBoost feature importance
    xgb_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': optimized_model.feature_importances_
    }).sort_values('importance', ascending=False).head(15)
    
    print("\n🚀 Top 15 Features (Optimized XGBoost):")
    print(xgb_importance.to_string(index=False))
    
    # ==================== STEP 6: Final Summary ====================
    print("\n\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS SUMMARY:")
    print(f"   • Best Baseline Model: {trainer.best_model_name}")
    print(f"   • Baseline F1-Score: {trainer.results[trainer.best_model_name]['f1_score']:.4f}")
    print(f"   • Optimized XGBoost F1-Score: {opt_results['f1_score']:.4f}")
    print(f"   • Improvement: {(opt_results['f1_score'] - trainer.results[trainer.best_model_name]['f1_score'])*100:.2f}%")
    
    print("\n📁 Saved Artifacts:")
    print(f"   • Models: models/")
    print(f"   • Preprocessor: models/preprocessor.pkl")
    print(f"   • Best Model: models/XGBoost_Optimized.pkl")
    
    print("\n🎯 Next Steps:")
    print("   1. Run: streamlit run app/app.py")
    print("   2. Upload to GitHub")
    print("   3. Deploy to Heroku/AWS")
    
    print("\n" + "="*80 + "\n")
    
    return trainer, optimized_model, preprocessor


if __name__ == "__main__":
    trainer, best_model, preprocessor = main()
