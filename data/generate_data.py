"""
Generate synthetic student performance dataset
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# Number of students
n_samples = 500

# Generate synthetic data
data = {
    'student_id': np.arange(1001, 1001 + n_samples),
    'attendance_percentage': np.random.uniform(40, 100, n_samples),
    'daily_study_hours': np.random.uniform(0.5, 6, n_samples),
    'quiz_score': np.random.uniform(20, 100, n_samples),
    'assignment_score': np.random.uniform(30, 100, n_samples),
    'midterm_score': np.random.uniform(20, 100, n_samples),
    'previous_gpa': np.random.uniform(1.5, 4.0, n_samples),
    'sleep_hours': np.random.uniform(4, 10, n_samples),
    'extra_curricular_hours': np.random.uniform(0, 10, n_samples),
    'family_income_level': np.random.choice(['Low', 'Medium', 'High'], n_samples),
    'mother_education': np.random.choice(['High School', 'Bachelor', 'Master'], n_samples),
    'father_education': np.random.choice(['High School', 'Bachelor', 'Master'], n_samples),
    'internet_access': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),  # 80% have internet
    'computer_access': np.random.choice([0, 1], n_samples, p=[0.15, 0.85]),  # 85% have computer
}

df = pd.DataFrame(data)

# Create target variable based on realistic logic
# Performance depends on: attendance, study hours, scores, GPA, sleep, resources
performance_score = (
    0.15 * (df['attendance_percentage'] / 100) +
    0.15 * (df['daily_study_hours'] / 6) +
    0.20 * (df['quiz_score'] / 100) +
    0.15 * (df['assignment_score'] / 100) +
    0.15 * (df['midterm_score'] / 100) +
    0.10 * (df['previous_gpa'] / 4.0) +
    0.05 * (df['sleep_hours'] / 10) +
    0.03 * df['internet_access'] +
    0.02 * df['computer_access']
)

# Add some noise and randomness
noise = np.random.normal(0, 0.05, n_samples)
performance_score = np.clip(performance_score + noise, 0, 1)

# Create binary target: Pass/Fail (threshold at 0.5)
df['target'] = (performance_score > 0.5).astype(int)

# Create grade bands (optional - for future use)
df['grade_band'] = pd.cut(
    performance_score, 
    bins=[0, 0.3, 0.6, 0.75, 1.0],
    labels=['Fail', 'Pass', 'Good', 'Excellent']
)

# Add some missing values (realistic scenarios)
missing_indices = np.random.choice(n_samples, size=20, replace=False)
df.loc[missing_indices[:5], 'sleep_hours'] = np.nan
df.loc[missing_indices[5:10], 'daily_study_hours'] = np.nan
df.loc[missing_indices[10:], 'extra_curricular_hours'] = np.nan

# Save to CSV
df.to_csv('student_data.csv', index=False)
print(f"✅ Dataset generated with {n_samples} samples")
print(f"📊 Shape: {df.shape}")
print(f"\n📈 Target Distribution:")
print(df['target'].value_counts())
print(f"\n🎓 Grade Distribution:")
print(df['grade_band'].value_counts())
print(f"\n✅ Saved to: student_data.csv")
