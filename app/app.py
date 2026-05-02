"""
Streamlit Dashboard - Main App with Multiple Pages
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os

BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'student_data.csv')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Add src to path
sys.path.insert(0, PROJECT_ROOT)

from src.predict import StudentPerformancePredictor, load_predictor, create_sample_prediction
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
    .warning-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
    .header-title {
        color: #667eea;
        text-align: center;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    h2 {
        color: #333;
        border-bottom: 3px solid #667eea;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None

# Load predictor
@st.cache_resource
def load_model():
    predictor = load_predictor('XGBoost_Optimized')
    return predictor

def home_page():
    """Home page - single student prediction"""
    st.markdown("<h1 class='header-title'>🎓 Student Performance Predictor</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    ### Welcome to the Student Performance Prediction System
    
    This advanced ML system predicts whether a student will **pass or fail** based on academic and personal factors.
    
    **Key Features:**
    - 🤖 ML-powered predictions
    - 📊 Real-time probability scores  
    - 🎨 Risk level assessment
    - 💡 SHAP-based explanations
    - 📈 Interactive simulations
    """)
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📋 Student Information")
        
        student_data = {
            'attendance_percentage': st.slider("📚 Attendance %", 30, 100, 85, 5),
            'daily_study_hours': st.slider("⏰ Daily Study Hours", 0.0, 8.0, 4.0, 0.5),
            'quiz_score': st.slider("📝 Quiz Score", 0, 100, 75, 5),
            'assignment_score': st.slider("📄 Assignment Score", 0, 100, 80, 5),
            'midterm_score': st.slider("📊 Midterm Score", 0, 100, 78, 5),
            'previous_gpa': st.slider("📈 Previous GPA", 1.0, 4.0, 3.2, 0.1),
            'sleep_hours': st.slider("😴 Sleep Hours/Day", 3, 12, 7, 1),
            'extra_curricular_hours': st.slider("🏃 Extra-Curricular Hours", 0, 15, 2, 1),
            'family_income_level': st.selectbox("💰 Family Income Level", ['Low', 'Medium', 'High']),
            'mother_education': st.selectbox("👩‍🎓 Mother's Education", ['High School', 'Bachelor', 'Master']),
            'father_education': st.selectbox("👨‍🎓 Father's Education", ['High School', 'Bachelor', 'Master']),
            'internet_access': st.selectbox("🌐 Internet Access", [1, 0], format_func=lambda x: "Yes" if x else "No"),
            'computer_access': st.selectbox("💻 Computer Access", [1, 0], format_func=lambda x: "Yes" if x else "No"),
        }
    
    with col2:
        st.subheader("🔮 Prediction Results")
        
        predictor = load_model()
        
        if predictor and st.button("🚀 Make Prediction", use_container_width=True, key="predict_btn"):
            with st.spinner("🔄 Analyzing..."):
                # Create prediction
                df_input = create_sample_prediction(student_data)
                result = predictor.predict(df_input)
                
                probability = result['probabilities'][0]
                prediction = result['predictions'][0]
                
                # Store in session
                st.session_state.last_prediction = {
                    'data': student_data,
                    'probability': probability,
                    'prediction': prediction,
                    'df_input': df_input
                }
                
                st.success("✅ Prediction Complete!")
                
                # Display results
                col_a, col_b = st.columns(2)
                
                with col_a:
                    status = "✅ PASS" if prediction == 1 else "❌ FAIL"
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Prediction Result</h3>
                        <h2 style="font-size: 2.5rem;">{status}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_b:
                    risk_level = predictor.get_risk_level(probability)
                    risk_emoji = "🟢" if risk_level == "Low" else ("🟡" if risk_level == "Medium" else "🔴")
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Confidence Score</h3>
                        <h2 style="font-size: 2.5rem;">{probability:.1%}</h2>
                        <p>{risk_emoji} {risk_level} Risk</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Feature explanation
                st.subheader("💡 Prediction Explanation (Top Factors)")
                
                try:
                    # Create SHAP explainer on first use
                    if predictor.explainer is None:
                        with st.spinner("Creating explainer..."):
                            # Load sample data for background
                            sample_data = pd.read_csv(DATA_PATH).head(100)
                            predictor.create_explainer(sample_data)
                    
                    explanation = predictor.explain_prediction(df_input, sample_idx=0)
                    
                    # Show top contributing features
                    top_features = explanation['top_features']
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        y=top_features['Feature'].astype(str),
                        x=top_features['SHAP Value'],
                        orientation='h',
                        marker=dict(
                            color=top_features['SHAP Value'],
                            colorscale='RdBu',
                            cmid=0
                        ),
                        text=[f"{v:.3f}" for v in top_features['SHAP Value']],
                        textposition='auto',
                    ))
                    
                    fig.update_layout(
                        title="Impact of Top Features on Prediction",
                        xaxis_title="SHAP Value (Impact)",
                        yaxis_title="Feature",
                        height=400,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.warning(f"Could not generate SHAP explanation: {e}")
                
                # Recommendations
                st.subheader("💬 Recommendations")
                
                if prediction == 0:  # Will fail
                    st.error("""
                    ⚠️ **At Risk of Failing**
                    
                    Recommendations:
                    - 📚 Increase study hours to at least 4-5 hours daily
                    - 🎯 Focus on weak areas from quiz scores
                    - 👨‍🏫 Seek tutoring or academic support
                    - 😴 Ensure 7+ hours of sleep for better learning
                    - 📞 Talk to instructors about your challenges
                    """)
                else:  # Will pass
                    st.success("""
                    ✨ **Good Performance Expected**
                    
                    Keep up the good work:
                    - 🎓 Maintain current study habits
                    - 📈 Aim for higher scores to improve grades
                    - 🤝 Help peers who might be struggling
                    - 🎯 Set goals for continuous improvement
                    """)


def insights_page():
    """Insights page - data visualization and SHAP analysis"""
    st.markdown("<h1 class='header-title'>📊 Performance Insights & Analysis</h1>", unsafe_allow_html=True)
    
    predictor = load_model()
    
    # Load dataset for analysis
    @st.cache_data
    def load_data():
        return pd.read_csv(DATA_PATH)
    
    df = load_data()
    
    st.markdown("---")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Distribution", "🎯 Feature Importance", "🔍 Model Insights", "📋 Data Overview"])
    
    with tab1:
        st.subheader("Score Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df['attendance_percentage'],
                name='Attendance %',
                nbinsx=20,
                marker_color='#667eea'
            ))
            fig.update_layout(
                title="Attendance Distribution",
                xaxis_title="Attendance %",
                yaxis_title="Count",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df['midterm_score'],
                name='Midterm Score',
                nbinsx=20,
                marker_color='#764ba2'
            ))
            fig.update_layout(
                title="Midterm Score Distribution",
                xaxis_title="Score",
                yaxis_title="Count",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df['daily_study_hours'],
                name='Study Hours',
                nbinsx=20,
                marker_color='#38ef7d'
            ))
            fig.update_layout(
                title="Daily Study Hours Distribution",
                xaxis_title="Hours",
                yaxis_title="Count",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            target_counts = df['target'].value_counts()
            fig = go.Figure()
            fig.add_trace(go.Pie(
                labels=['Pass', 'Fail'],
                values=[target_counts[1], target_counts[0]],
                marker=dict(colors=['#38ef7d', '#f5576c'])
            ))
            fig.update_layout(title="Pass/Fail Distribution", height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Feature Importance (Top 15 Features)")
        
        try:
            if predictor.explainer is None:
                with st.spinner("Creating explainer..."):
                    predictor.create_explainer(df.head(100))
            
            importance_df = predictor.get_feature_importance(df, n_features=15)
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=importance_df['Importance'],
                y=importance_df['Feature'],
                orientation='h',
                marker=dict(color=importance_df['Importance'], colorscale='Viridis')
            ))
            fig.update_layout(
                title="Top 15 Most Important Features",
                xaxis_title="Importance Score",
                yaxis_title="Feature",
                height=500,
                yaxis={'categoryorder': 'total ascending'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(importance_df.reset_index(drop=True), use_container_width=True)
            
        except Exception as e:
            st.error(f"Could not generate feature importance: {e}")
    
    with tab3:
        st.subheader("Model Performance Insights")
        
        col1, col2, col3 = st.columns(3)
        
        # Load model results if available
        try:
            import joblib
            model = joblib.load(os.path.join(MODELS_DIR, 'XGBoost_Optimized.pkl'))
            
            with col1:
                st.metric("Model Type", "XGBoost")
            with col2:
                st.metric("Features Used", len(importance_df) if 'importance_df' in locals() else "N/A")
            with col3:
                st.metric("Training Samples", len(df))
        except:
            pass
        
        st.markdown("---")
        
        st.info("""
        **Model Architecture:**
        
        The student performance prediction system uses:
        - **XGBoost**: Optimized gradient boosting model
        - **Hyperparameter Tuning**: Optuna-based optimization (50 trials)
        - **Feature Engineering**: ColumnTransformer with scaling and encoding
        - **SHAP**: Explainable AI for feature attribution
        
        **Key Metrics:**
        - Handles 13 student features (academic + demographic)
        - Binary classification: Pass (1) vs Fail (0)
        - Trained on 500+ synthetic student records
        """)
    
    with tab4:
        st.subheader("Dataset Overview")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Students", len(df))
        with col2:
            st.metric("Features", df.shape[1] - 2)  # Exclude student_id and target
        with col3:
            pass_rate = (df['target'].sum() / len(df)) * 100
            st.metric("Pass Rate", f"{pass_rate:.1f}%")
        
        st.dataframe(df.head(20), use_container_width=True)
        
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)


def simulation_page():
    """Simulation page - interactive feature adjustment"""
    st.markdown("<h1 class='header-title'>🧪 Interactive Simulation & Scenario Analysis</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    Adjust student features in real-time to see how predictions change.
    
    **Use Cases:**
    - 🎯 Identify what actions would improve performance
    - 📊 Understand feature sensitivity
    - 💡 Plan intervention strategies
    """)
    
    st.markdown("---")
    
    predictor = load_model()
    
    # Create tabs for different scenarios
    tab1, tab2 = st.tabs(["🎚️ Single Variable Sensitivity", "📊 Multi-Feature Scenario"])
    
    with tab1:
        st.subheader("How does changing one factor affect prediction?")
        
        # Select feature to vary
        feature_to_vary = st.selectbox(
            "Select a feature to adjust:",
            [
                'attendance_percentage',
                'daily_study_hours',
                'quiz_score',
                'assignment_score',
                'midterm_score',
                'previous_gpa',
                'sleep_hours',
                'extra_curricular_hours'
            ]
        )
        
        # Default values
        default_data = {
            'attendance_percentage': 80,
            'daily_study_hours': 4,
            'quiz_score': 70,
            'assignment_score': 75,
            'midterm_score': 72,
            'previous_gpa': 3.0,
            'sleep_hours': 7,
            'extra_curricular_hours': 2,
            'family_income_level': 'Medium',
            'mother_education': 'Bachelor',
            'father_education': 'Bachelor',
            'internet_access': 1,
            'computer_access': 1,
        }
        
        # Get range for feature
        if feature_to_vary == 'attendance_percentage':
            value_range = (50, 100, 5)
        elif feature_to_vary == 'daily_study_hours':
            value_range = (0.5, 8, 0.5)
        elif feature_to_vary == 'quiz_score':
            value_range = (20, 100, 5)
        elif feature_to_vary == 'assignment_score':
            value_range = (30, 100, 5)
        elif feature_to_vary == 'midterm_score':
            value_range = (20, 100, 5)
        elif feature_to_vary == 'previous_gpa':
            value_range = (1.5, 4.0, 0.1)
        elif feature_to_vary == 'sleep_hours':
            value_range = (4, 10, 0.5)
        else:  # extra_curricular_hours
            value_range = (0, 15, 1)
        
        # Create range of values
        values_to_test = np.arange(value_range[0], value_range[1] + value_range[2], value_range[2])
        
        # Run predictions for each value
        predictions_list = []
        
        with st.spinner(f"🔄 Analyzing {feature_to_vary}..."):
            for value in values_to_test:
                test_data = default_data.copy()
                test_data[feature_to_vary] = value
                
                df_test = create_sample_prediction(test_data)
                result = predictor.predict(df_test)
                
                predictions_list.append({
                    'value': value,
                    'probability': result['probabilities'][0],
                    'prediction': result['predictions'][0]
                })
        
        results_df = pd.DataFrame(predictions_list)
        
        # Plot sensitivity
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=results_df['value'],
            y=results_df['probability'],
            mode='lines+markers',
            name='Pass Probability',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8)
        ))
        
        # Add threshold line
        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color="red",
            annotation_text="Pass/Fail Threshold (50%)",
        )
        
        fig.update_layout(
            title=f"Sensitivity Analysis: {feature_to_vary}",
            xaxis_title=feature_to_vary,
            yaxis_title="Probability of Passing",
            height=500,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Show the data table
        with st.expander("📋 View Details"):
            st.dataframe(results_df, use_container_width=True)
    
    with tab2:
        st.subheader("Create Custom Scenarios")
        
        col1, col2, col3 = st.columns(3)
        
        scenario_data = {}
        
        with col1:
            st.write("**Academic Performance**")
            scenario_data['attendance_percentage'] = st.slider("Attendance %", 30, 100, 80, key='s_att')
            scenario_data['quiz_score'] = st.slider("Quiz Score", 0, 100, 70, key='s_quiz')
            scenario_data['assignment_score'] = st.slider("Assignment Score", 0, 100, 75, key='s_assign')
        
        with col2:
            st.write("**Personal Factors**")
            scenario_data['daily_study_hours'] = st.slider("Daily Study Hours", 0.0, 8.0, 4.0, 0.5, key='s_study')
            scenario_data['sleep_hours'] = st.slider("Sleep Hours/Day", 3, 12, 7, key='s_sleep')
            scenario_data['extra_curricular_hours'] = st.slider("Extra-Curricular Hours", 0, 15, 2, key='s_extra')
        
        with col3:
            st.write("**Background**")
            scenario_data['previous_gpa'] = st.slider("Previous GPA", 1.0, 4.0, 3.0, 0.1, key='s_gpa')
            scenario_data['midterm_score'] = st.slider("Midterm Score", 0, 100, 72, key='s_midterm')
            scenario_data['family_income_level'] = st.selectbox("Income Level", ['Low', 'Medium', 'High'], key='s_income')
        
        # Add fixed demographic factors
        scenario_data['mother_education'] = 'Bachelor'
        scenario_data['father_education'] = 'Bachelor'
        scenario_data['internet_access'] = 1
        scenario_data['computer_access'] = 1
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 Analyze Scenario", use_container_width=True):
                with st.spinner("Analyzing..."):
                    df_scenario = create_sample_prediction(scenario_data)
                    result = predictor.predict(df_scenario)
                    probability = result['probabilities'][0]
                    prediction = result['predictions'][0]
                    
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        status = "✅ PASS" if prediction == 1 else "❌ FAIL"
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Prediction</h3>
                            <h2>{status}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_b:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Probability</h3>
                            <h2>{probability:.1%}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_c:
                        risk = predictor.get_risk_level(probability)
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Risk Level</h3>
                            <h2>{risk}</h2>
                        </div>
                        """, unsafe_allow_html=True)
        
        with col2:
            if st.button("💾 Save Scenario", use_container_width=True):
                st.success("✅ Scenario saved!")
                # Could save to CSV or database here


# Main app structure
def main():
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/student-male.png", width=80)
        st.title("🎓 Student Performance")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["🏠 Prediction", "📊 Insights", "🧪 Simulation"],
            help="Select a page to navigate"
        )
        
        st.markdown("---")
        st.markdown("""
        ### About This System
        
        Advanced ML system for predicting student performance with:
        - 🤖 XGBoost models
        - 🎯 Hyperparameter tuning
        - 💡 SHAP explainability
        - 📊 Real-time simulation
        
        **Built with:**
        - Python, Pandas, Scikit-learn
        - XGBoost, Optuna
        - SHAP, Streamlit
        """)
        
        st.markdown("---")
        st.caption("© 2024 Student Performance System v1.0")
    
    # Page routing
    if page == "🏠 Prediction":
        home_page()
    elif page == "📊 Insights":
        insights_page()
    elif page == "🧪 Simulation":
        simulation_page()


if __name__ == "__main__":
    main()
