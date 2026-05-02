"""
Data preprocessing pipeline using ColumnTransformer
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Preprocessor for student performance data
    Handles missing values, encoding, and scaling
    """
    
    def __init__(self):
        self.preprocessor = None
        self.feature_names = None
        
    def create_pipeline(self):
        """
        Create preprocessing pipeline with ColumnTransformer
        Handles numerical and categorical features separately
        """
        
        # Numerical features
        numerical_features = [
            'attendance_percentage',
            'daily_study_hours',
            'quiz_score',
            'assignment_score',
            'midterm_score',
            'previous_gpa',
            'sleep_hours',
            'extra_curricular_hours',
        ]
        
        # Categorical features
        categorical_features = [
            'family_income_level',
            'mother_education',
            'father_education',
            'internet_access',
            'computer_access',
        ]
        
        # Numerical pipeline: Impute → Scale
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline: Impute → Encode
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False))
        ])
        
        # Combine pipelines
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='drop'
        )
        
        self.preprocessor = preprocessor
        return preprocessor
    
    def fit(self, X):
        """Fit the preprocessor on training data"""
        if self.preprocessor is None:
            self.create_pipeline()
        
        self.preprocessor.fit(X)
        
        # Store feature names after transformation
        self._store_feature_names(X)
        
        return self
    
    def transform(self, X):
        """Transform data using the fitted preprocessor"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted first!")
        
        X_transformed = self.preprocessor.transform(X)
        return X_transformed
    
    def fit_transform(self, X):
        """Fit and transform in one step"""
        self.fit(X)
        return self.transform(X)
    
    def _store_feature_names(self, X):
        """Store transformed feature names"""
        numerical_features = [
            'attendance_percentage',
            'daily_study_hours',
            'quiz_score',
            'assignment_score',
            'midterm_score',
            'previous_gpa',
            'sleep_hours',
            'extra_curricular_hours',
        ]
        
        categorical_features = [
            'family_income_level',
            'mother_education',
            'father_education',
            'internet_access',
            'computer_access',
        ]
        
        # Get transformed feature names
        feature_names = []
        
        # Add numerical feature names
        feature_names.extend(numerical_features)
        
        # Add categorical feature names (one-hot encoded, excluding first)
        for cat_feature in categorical_features:
            categories = self.preprocessor.named_transformers_['cat'].named_steps['onehot'].categories_
            # Find index of this feature
            idx = categorical_features.index(cat_feature)
            for cat in categories[idx][1:]:  # Skip first (dropped)
                feature_names.append(f"{cat_feature}_{cat}")
        
        self.feature_names = feature_names
    
    def get_feature_names(self):
        """Get transformed feature names"""
        return self.feature_names


def load_and_preprocess_data(data_path: str, test_size: float = 0.2, random_state: int = 42):
    """
    Load and preprocess student data
    
    Args:
        data_path: Path to CSV file
        test_size: Test set fraction
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    from sklearn.model_selection import train_test_split
    
    # Load data
    df = pd.read_csv(data_path)
    
    print(f"📊 Data loaded: {df.shape}")
    print(f"✅ Missing values:\n{df.isnull().sum()}")
    
    # Separate features and target
    X = df.drop(['student_id', 'target', 'grade_band'], axis=1, errors='ignore')
    y = df['target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    print(f"\n✅ Train-Test Split:")
    print(f"   Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"   Class distribution (train): {y_train.value_counts().to_dict()}")
    
    # Create and fit preprocessor
    preprocessor = DataPreprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Transformed shape: {X_train_transformed.shape}")
    
    return X_train_transformed, X_test_transformed, y_train, y_test, preprocessor, X_train, X_test
