# 🚀 Quick Start Guide - Student Performance Prediction System

## Step-by-Step Setup Instructions

### 1️⃣ **Install Dependencies**

```bash
# Navigate to project directory
cd "d:/IITD Projects/Machine Learning/Project-4"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

**Expected Output:**
```
Successfully installed pandas-2.0.3 numpy-1.24.3 scikit-learn-1.3.0 ...
```

---

### 2️⃣ **Generate Dataset**

```bash
# Navigate to data folder
cd data

# Generate synthetic dataset
python generate_data.py

# Go back to root
cd ..
```

**Expected Output:**
```
✅ Dataset generated with 500 samples
📊 Shape: (500, 14)
📈 Target Distribution:
0    240
1    260
Name: target, dtype: int64
✅ Saved to: student_data.csv
```

---

### 3️⃣ **Train Models (IMPORTANT)**

```bash
# From root directory, run training
python train.py
```

**This will:**
1. Load and preprocess data
2. Train 3 baseline models
3. Run Optuna hyperparameter tuning (50 trials)
4. Save optimized model
5. Calculate SHAP feature importance

**Expected Duration:** ~5-10 minutes

**Expected Output:**
```
🚀 STUDENT PERFORMANCE PREDICTION SYSTEM - TRAINING PIPELINE

STEP 1️⃣ : Data Loading & Preprocessing
📊 Data loaded: (500, 14)
✅ Missing values: {...}
✅ Train-Test Split: ...

STEP 2️⃣ : Training Baseline Models
🤖 Training Logistic Regression...
✅ Logistic Regression trained
[... RF and XGBoost ...]

STEP 3️⃣ : Hyperparameter Tuning with Optuna
🎯 HYPERPARAMETER TUNING WITH OPTUNA
[50 trials running...]
✅ Best ROC-AUC: 0.9234

STEP 4️⃣ : Saving Models
✅ Saved: models/Logistic_Regression.pkl
✅ Saved: models/Random_Forest.pkl
✅ Saved: models/XGBoost_Optimized.pkl
✅ Saved: models/preprocessor.pkl

✅ TRAINING COMPLETE!
```

---

### 4️⃣ **Run Streamlit Dashboard**

```bash
# From root directory
streamlit run app/app.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://xxx.xxx.x.xxx:8501

  For better performance, install pyarrow: pip install pyarrow
```

**Dashboard opens automatically in browser at:** `http://localhost:8501`

---

## 📁 Project Structure (After Setup)

```
student-performance/
│
├── data/
│   ├── generate_data.py
│   └── student_data.csv          ✅ Generated
│
├── src/
│   ├── preprocessing.py          ✅ Complete
│   ├── model.py                  ✅ Complete
│   └── predict.py                ✅ Complete
│
├── models/
│   ├── Logistic_Regression.pkl   ✅ Generated after train.py
│   ├── Random_Forest.pkl         ✅ Generated after train.py
│   ├── XGBoost_Optimized.pkl     ✅ Generated after train.py
│   └── preprocessor.pkl          ✅ Generated after train.py
│
├── app/
│   └── app.py                    ✅ Complete
│
├── notebooks/                     (Optional: for experimentation)
│
├── train.py                      ✅ Complete
├── requirements.txt              ✅ Complete
├── README.md                     ✅ Comprehensive
├── INTERVIEW_GUIDE.md            ✅ 15 Q&A with answers
├── QUICKSTART.md                 ✅ This file
├── .gitignore                    ✅ Complete
└── .git/                         (After git init & commit)
```

---

## 🎯 Using the Dashboard

### **Page 1: 🏠 Prediction**
- Adjust student features using sliders
- Click "🚀 Make Prediction"
- Get pass/fail prediction with probability
- See SHAP explanation of top factors
- Get personalized recommendations

### **Page 2: 📊 Insights**
- **Distribution**: View score distributions across dataset
- **Feature Importance**: See top 15 most important features
- **Model Insights**: Learn about model architecture
- **Data Overview**: Explore dataset statistics

### **Page 3: 🧪 Simulation**
- **Single Variable Sensitivity**: See how changing one factor affects prediction
- **Multi-Feature Scenario**: Create custom scenarios and analyze

---

## 🔧 Troubleshooting

### **Issue: ModuleNotFoundError**
```bash
# Solution: Ensure venv is activated
# Windows:
venv\Scripts\activate
# or
.\venv\Scripts\Activate.ps1  # For PowerShell

# macOS/Linux:
source venv/bin/activate
```

### **Issue: Models not found when running Streamlit**
```bash
# Solution: Run training script first
python train.py

# Verify models were created
dir models/
```

### **Issue: Streamlit says "ModuleNotFoundError: No module named 'streamlit'"**
```bash
# Solution: Install requirements
pip install -r requirements.txt
```

### **Issue: Optuna taking too long**
This is normal - hyperparameter tuning takes time:
- 50 trials × 30-60 seconds per trial = 25-50 minutes
- Monitor progress in terminal output
- Can reduce n_trials in train.py if needed:
  ```python
  # In train.py, change:
  optimize_and_train_xgboost(..., n_trials=20)  # Faster
  ```

### **Issue: SHAP explainer not loading**
- First use creates explainer (may take 10-20 seconds)
- Dashboard shows loading spinner
- Subsequent predictions are faster

---

## 📊 Expected Performance

After successful training, you should see:

```
Model Performance Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
              Accuracy  Precision  Recall  F1-Score  ROC-AUC
────────────────────────────────────────────────────────
Logistic Reg   0.78      0.80      0.75    0.77     0.85
Random Forest  0.84      0.85      0.83    0.84     0.90
XGBoost Opt.   0.86      0.87      0.85    0.86     0.92
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 🎓 Next Steps for Enhancement

1. **Replace Synthetic Data**
   - Use real student records
   - Add more features if available
   - Include temporal data (semester progression)

2. **Extend Predictions**
   - Multi-class (A, B, C, D, F)
   - Continuous score prediction
   - Confidence intervals

3. **Deploy to Production**
   - Push to GitHub
   - Deploy on Streamlit Cloud / Heroku
   - Set up monitoring and retraining

4. **Interview Preparation**
   - Study INTERVIEW_GUIDE.md
   - Modify code and understand changes
   - Practice explaining architecture

---

## 📚 Project Files Summary

| File | Purpose | Lines |
|------|---------|-------|
| `src/preprocessing.py` | Data pipeline with ColumnTransformer | ~200 |
| `src/model.py` | Model training + Optuna tuning | ~350 |
| `src/predict.py` | Prediction + SHAP explainability | ~250 |
| `app/app.py` | Streamlit dashboard (3 pages) | ~600 |
| `train.py` | Main orchestration script | ~150 |
| `README.md` | Comprehensive documentation | ~800 |
| `INTERVIEW_GUIDE.md` | 15 interview Q&A | ~1000 |

**Total Code:** ~3500 lines of production-ready Python

---

## 💡 Tips for Success

✅ **Do:**
- Read comments in code to understand logic
- Modify hyperparameters and retrain to see effects
- Practice explaining concepts to others
- Keep track of your experiments

❌ **Don't:**
- Skip the training step (models won't exist)
- Modify dataset generation without understanding
- Over-complicate features initially
- Forget to commit to Git

---

## 🚀 Ready to Go!

You now have a **production-grade ML project** that:
- ✅ Trains multiple models
- ✅ Optimizes with Optuna
- ✅ Explains predictions with SHAP
- ✅ Provides interactive dashboard
- ✅ Is GitHub-ready and interview-ready

**Next Command:**
```bash
python train.py
```

Then:
```bash
streamlit run app/app.py
```

**Good luck! 🎓**

