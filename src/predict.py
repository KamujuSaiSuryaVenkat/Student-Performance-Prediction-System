"""
Prediction module with SHAP explainability
"""
import numpy as np
import pandas as pd
import joblib
import os
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(__file__))


def _import_shap():
    """Import SHAP lazily so the app can still start if SHAP has environment issues."""
    try:
        import shap
        return shap
    except Exception as exc:
        raise RuntimeError(
            "SHAP could not be imported in the current environment. "
            "The dashboard can still run, but explainability views will be disabled."
        ) from exc


class StudentPerformancePredictor:
    """Make predictions and provide explanations"""
    
    def __init__(self, model_path: str, preprocessor_path: str):
        """
        Initialize predictor with trained model and preprocessor
        
        Args:
            model_path: Path to saved model (pkl)
            preprocessor_path: Path to saved preprocessor (pkl)
        """
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.explainer = None
        self.shap_values = None
        
    def predict(self, X: pd.DataFrame) -> Dict:
        """
        Make prediction for student(s)
        
        Args:
            X: DataFrame with student features
            
        Returns:
            Dictionary with predictions and probabilities
        """
        # Preprocess input
        X_processed = self.preprocessor.transform(X)
        
        # Get predictions
        predictions = self.model.predict(X_processed)
        probabilities = self.model.predict_proba(X_processed)[:, 1]
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'X_processed': X_processed,
            'X_original': X
        }
    
    def get_risk_level(self, probability: float) -> str:
        """
        Classify risk level based on probability
        
        Args:
            probability: Prediction probability of passing
            
        Returns:
            Risk level: 'Low', 'Medium', 'High'
        """
        if probability >= 0.75:
            return 'Low'
        elif probability >= 0.50:
            return 'Medium'
        else:
            return 'High'
    
    def get_risk_color(self, probability: float) -> str:
        """Get color for risk level (for visualization)"""
        if probability >= 0.75:
            return '🟢 Low Risk'
        elif probability >= 0.50:
            return '🟡 Medium Risk'
        else:
            return '🔴 High Risk'
    
    def create_explainer(self, X_background: pd.DataFrame):
        """
        Create SHAP explainer for model interpretability
        
        Args:
            X_background: Sample of background data for SHAP
        """
        print("🔧 Creating SHAP explainer...")
        shap = _import_shap()
        X_background_processed = self.preprocessor.transform(X_background)
        
        # Use TreeExplainer for tree-based models (XGBoost, Random Forest)
        try:
            self.explainer = shap.TreeExplainer(self.model)
        except:
            # Fallback to KernelExplainer
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba,
                shap.sample(X_background_processed, 50)
            )
        
        print("✅ SHAP explainer created!")
        return self.explainer
    
    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Get SHAP values for predictions"""
        if self.explainer is None:
            raise ValueError("Create explainer first using create_explainer()")
        
        X_processed = self.preprocessor.transform(X)
        shap_values = self.explainer.shap_values(X_processed)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Class 1 (passing)
        
        return shap_values
    
    def get_feature_importance(self, X: pd.DataFrame, n_features: int = 15) -> pd.DataFrame:
        """Get global feature importance using SHAP"""
        shap_values = self.get_shap_values(X)
        
        # Calculate mean absolute SHAP values
        feature_importance = np.abs(shap_values).mean(axis=0)
        
        feature_names = self.preprocessor.get_feature_names()
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False).head(n_features)
        
        return importance_df
    
    def explain_prediction(self, X: pd.DataFrame, sample_idx: int = 0) -> Dict:
        """
        Get detailed explanation for a single prediction
        
        Args:
            X: DataFrame with student features
            sample_idx: Index of sample to explain
            
        Returns:
            Dictionary with explanation details
        """
        # Get prediction
        pred_result = self.predict(X.iloc[[sample_idx]])
        probability = pred_result['probabilities'][0]
        
        # Get SHAP values
        shap_values = self.get_shap_values(X.iloc[[sample_idx]])
        
        # Get feature names and values
        feature_names = self.preprocessor.get_feature_names()
        feature_values = pred_result['X_processed'][0]
        
        # Create explanation
        explanation = pd.DataFrame({
            'Feature': feature_names,
            'Value': feature_values,
            'SHAP Value': shap_values[0]
        }).sort_values('SHAP Value', key=abs, ascending=False).head(10)
        
        return {
            'probability': probability,
            'prediction': pred_result['predictions'][0],
            'risk_level': self.get_risk_level(probability),
            'top_features': explanation,
            'shap_values': shap_values[0]
        }
    
    def get_predictions_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get predictions for multiple students"""
        pred_result = self.predict(X)
        
        result_df = X.copy()
        result_df['Pass_Probability'] = pred_result['probabilities']
        result_df['Prediction'] = pred_result['predictions']
        result_df['Risk_Level'] = result_df['Pass_Probability'].apply(self.get_risk_level)
        
        return result_df


def create_sample_prediction(data_dict: Dict) -> Dict:
    """
    Create prediction from raw input dictionary
    
    Args:
        data_dict: Dictionary with student features
        
    Returns:
        Dictionary with prediction results
    """
    df = pd.DataFrame([data_dict])
    return df


def load_predictor(model_name: str = 'XGBoost_Optimized'):
    """
    Load a trained predictor
    
    Args:
        model_name: Name of model to load
        
    Returns:
        StudentPerformancePredictor instance
    """
    model_path = os.path.join(BASE_DIR, 'models', f'{model_name}.pkl')
    preprocessor_path = os.path.join(BASE_DIR, 'models', 'preprocessor.pkl')
    
    try:
        predictor = StudentPerformancePredictor(model_path, preprocessor_path)
        print(f"✅ Loaded model: {model_name}")
        return predictor
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please train models first by running: python train.py")
        return None


# Example template for creating prediction input
PREDICTION_TEMPLATE = {
    'attendance_percentage': 85,
    'daily_study_hours': 4,
    'quiz_score': 75,
    'assignment_score': 80,
    'midterm_score': 78,
    'previous_gpa': 3.2,
    'sleep_hours': 7,
    'extra_curricular_hours': 2,
    'family_income_level': 'Medium',
    'mother_education': 'Bachelor',
    'father_education': 'Master',
    'internet_access': 1,
    'computer_access': 1,
}
