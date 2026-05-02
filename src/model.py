"""
Model training with multiple algorithms and Optuna hyperparameter tuning
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import optuna
from optuna.samplers import TPESampler
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Train and evaluate multiple ML models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression"""
        print("🤖 Training Logistic Regression...")
        model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['Logistic Regression'] = model
        print("✅ Logistic Regression trained")
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest"""
        print("🤖 Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=self.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        print("✅ Random Forest trained")
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost"""
        print("🤖 Training XGBoost...")
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0
        )
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        print("✅ XGBoost trained")
        return model
    
    def train_all_models(self, X_train, y_train):
        """Train all baseline models"""
        print("\n" + "="*60)
        print("🚀 TRAINING BASELINE MODELS")
        print("="*60 + "\n")
        
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        
        print("\n✅ All baseline models trained!")
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all models"""
        print("\n" + "="*60)
        print("📊 EVALUATING MODELS")
        print("="*60 + "\n")
        
        for model_name, model in self.models.items():
            print(f"\n🔍 {model_name}:")
            print("-" * 40)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            print(f"   Accuracy:  {accuracy:.4f}")
            print(f"   Precision: {precision:.4f}")
            print(f"   Recall:    {recall:.4f}")
            print(f"   F1-Score:  {f1:.4f}")
            print(f"   ROC-AUC:   {roc_auc:.4f}")
        
        # Find best model
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        self.best_model = self.models[best_model_name]
        self.best_model_name = best_model_name
        
        print("\n" + "="*60)
        print(f"🏆 BEST MODEL: {best_model_name}")
        print(f"   F1-Score: {self.results[best_model_name]['f1_score']:.4f}")
        print("="*60 + "\n")
        
        return pd.DataFrame(self.results).T
    
    def get_results_dataframe(self):
        """Get results as DataFrame"""
        results_df = pd.DataFrame(self.results).T
        return results_df[['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']]


class HyperparameterTuner:
    """Optimize XGBoost hyperparameters using Optuna"""
    
    def __init__(self, n_trials=50, random_state=42):
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_params = None
        self.best_model = None
        self.study = None
        
    def objective(self, trial, X_train, y_train, X_val, y_val):
        """Optuna objective function"""
        # Suggest hyperparameters
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'lambda': trial.suggest_float('lambda', 0, 5),
            'alpha': trial.suggest_float('alpha', 0, 5),
        }
        
        # Train model
        model = XGBClassifier(
            **params,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0
        )
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        return roc_auc
    
    def tune(self, X_train, y_train, X_val, y_val):
        """Run hyperparameter tuning"""
        print("\n" + "="*60)
        print("🎯 HYPERPARAMETER TUNING WITH OPTUNA")
        print("="*60 + "\n")
        
        sampler = TPESampler(seed=self.random_state)
        self.study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        # Optimize
        self.study.optimize(
            lambda trial: self.objective(trial, X_train, y_train, X_val, y_val),
            n_trials=self.n_trials,
            show_progress_bar=True
        )
        
        self.best_params = self.study.best_params
        
        print("\n✅ Optimization complete!")
        print(f"   Best ROC-AUC: {self.study.best_value:.4f}")
        print(f"   Best params: {self.best_params}")
        
        return self.best_params
    
    def get_best_model(self, X_train, y_train):
        """Train final model with best parameters"""
        if self.best_params is None:
            raise ValueError("Run tune() first!")
        
        print("\n🔧 Training final model with best parameters...")
        
        self.best_model = XGBClassifier(
            **self.best_params,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0
        )
        self.best_model.fit(X_train, y_train)
        
        print("✅ Final model trained!")
        return self.best_model


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Main training pipeline"""
    
    # Train baseline models
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train)
    results_df = trainer.evaluate_models(X_test, y_test)
    
    return trainer, results_df


def optimize_and_train_xgboost(X_train, X_test, y_train, y_test, n_trials=50):
    """Optimize XGBoost with Optuna"""
    
    # Split training data for validation during tuning
    from sklearn.model_selection import train_test_split
    X_train_tune, X_val, y_train_tune, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Tune hyperparameters
    tuner = HyperparameterTuner(n_trials=n_trials)
    tuner.tune(X_train_tune, y_train_tune, X_val, y_val)
    
    # Get best model trained on full training data
    best_model = tuner.get_best_model(X_train, y_train)
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("📊 EVALUATING OPTIMIZED XGBOOST")
    print("="*60 + "\n")
    
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    return best_model, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
