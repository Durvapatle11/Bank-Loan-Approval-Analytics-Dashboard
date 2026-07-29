import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

st.set_page_config(page_title="Pro Bank Dashboard", layout="wide")

st.title("🏦 Pro Bank Analytics Platform")
st.header("Enterprise Grade | ML Powered")

# Initialize Session State
# 🔥 AUTO REFRESH SYSTEM
if 'last_update' not in st.session_state:
    st.session_state.last
if 'df' not in st.session_state:
    st.session_state.df = pd.DataFrame()
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_acc' not in st.session_state:
    st.session_state.model_acc = 0
# 🔥 AUTO REFRESH FEATURE
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = False
if 'last_update' not in st.session_state:
    st.session_state.last_update
    
    
    st.session_state.auto
# Generate & Train
if st.button("🚀 Generate Data & Train Model", use_container_width=True):
    # Data
    np.random.seed(int(time.time()))
    st.session_state.df = pd.DataFrame({
        'age': np.random.normal(35, 10, 5000).astype(int).clip(21, 65),
        'income_lakhs': np.random.lognormal(4.5, 0.8, 5000).clip(2, 50).round(2),
        'loan_amount': np.random.lognormal(3.5, 0.7, 5000).clip(1, 20).round(2),
        'credit_score': np.random.normal(700, 50, 5000).astype(int).clip(300, 900),
        'employment_years': np.random.randint(1, 35, 5000),
        'status': np.random.choice(['Approved', 'Rejected'], 5000, p=[0.72, 0.28])
    })
    
    # Train Model
    features = ['age', 'income_lakhs', 'loan_amount', 'credit_score', 'employment_years']
    X = st.session_state.df[features]
    y = st.session_state.df['status'].map({'Approved': 1, 'Rejected': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    st.session_state.model = RandomForestClassifier(n_estimators=100, random_state=42)
    st.session_state.model.fit(X_train, y_train)
    st.session_state.model_acc = accuracy_score(y_test, st.session_state.model.predict(X_test))
    
    st.success(f"✅ Data Generated! Model Accuracy: {st.session_state.model_acc:.2%}")

# Check if data exists
if len(st.session_state.df) == 0:
    st.info("👆 Click 'Generate Data & Train Model' to start!")
else:
    # Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔍 Data", "🤖 Predictor"])
    
    with tab1:
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Applications", len(st.session_state.df))
        col2.metric("Approval Rate", f"{len(st.session_state.df[st.session_state.df.status=='Approved'])/len(st.session_state.df):.1%}")
        col3.metric("Avg Credit", f"{st.session_state.df.credit_score.mean():.0f}")
        col4.metric("Avg Loan", f"₹{st.session_state.df.loan_amount.mean():.1f}L")
        col5.metric("ML Accuracy", f"{st.session_state.model_acc:.1%}")
        
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.pie(st.session_state.df, names='status')
            st.plotly_chart(fig1)
        with col2:
            fig2 = px.box(st.session_state.df, x='status', y='credit_score')
            st.plotly_chart(fig2)
    
    with tab2:
        st.dataframe(st.session_state.df.head(100))
        csv = st.session_state.df.to_csv(index=False)
        st.download_button("📥 Download CSV", csv, "bank_data.csv")
    
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            age = st.slider("Age", 21, 65, 35)
            income = st.slider("Income ₹L", 2.0, 50.0, 10.0)
            loan = st.slider("Loan ₹L", 1.0, 20.0, 8.0)
        with col2:
            credit = st.slider("Credit Score", 300, 900, 700)
            exp = st.slider("Experience", 1, 35, 5)
        
        if st.button("🎯 Predict", type="primary"):
            test_data = pd.DataFrame({
                'age': [age], 'income_lakhs': [income], 'loan_amount': [loan],
                'credit_score': [credit], 'employment_years': [exp]
            })
            pred = st.session_state.model.predict(test_data)[0]
            prob = st.session_state.model.predict_proba(test_data)[0]
            
            if pred == 1:
                st.success(f"✅ **APPROVED** | Confidence: {prob[1]*100:.0f}%")
            else:
                st.error(f"❌ **REJECTED** | Confidence: {prob[0]*100:.0f}%")

st.markdown("---")
st.caption("🏦 Enterprise Bank Analytics | ML Powered")