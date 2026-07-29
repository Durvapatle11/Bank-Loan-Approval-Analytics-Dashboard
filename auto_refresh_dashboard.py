import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import streamlit.components.v1 as components

st.set_page_config(page_title="Auto Refresh Bank Dashboard", layout="wide")

st.title("🏦 Auto Refresh Bank Analytics")
st.markdown("**Real-time Data | Auto ML Retraining | Live Updates**")

# Auto Refresh Setup
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = False
if 'last_update' not in st.session_state:
    st.session_state.last_update = 0
if 'df' not in st.session_state:
    st.session_state.df = pd.DataFrame()
if 'model' not in st.session_state:
    st.session_state.model = None
if 'accuracy' not in st.session_state:
    st.session_state.accuracy = 0

# Sidebar Controls
st.sidebar.header("⚙️ Auto Refresh")
st.session_state.auto_refresh = st.sidebar.checkbox("🔄 Auto Refresh Every 30s", value=False)
refresh_now = st.sidebar.button("🔄 Manual Refresh")
refresh_interval = st.sidebar.slider("Refresh Interval (seconds)", 10, 60, 30)

# Generate Fresh Data
def generate_fresh_data(n=2000):
    np.random.seed(int(time.time()))
    df = pd.DataFrame({
        'timestamp': pd.date_range(start=time.time(), periods=n, freq='5T'),
        'age': np.random.normal(35, 10, n).astype(int).clip(21, 65),
        'income_lakhs': np.random.lognormal(4.5, 0.8, n).clip(2, 50).round(2),
        'loan_amount': np.random.lognormal(3.5, 0.7, n).clip(1, 20).round(2),
        'credit_score': np.random.normal(700, 50, n).astype(int).clip(300, 900),
        'employment_years': np.random.randint(1, 35, n),
        'status': np.random.choice(['Approved', 'Rejected'], n, p=[0.72, 0.28])
    })
    return df

# Train Model
def train_model(df):
    features = ['age', 'income_lakhs', 'loan_amount', 'credit_score', 'employment_years']
    X = df[features]
    y = df['status'].map({'Approved': 1, 'Rejected': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc

# Auto Refresh Logic
current_time = time.time()
if (st.session_state.auto_refresh and current_time - st.session_state.last_update > refresh_interval) or refresh_now:
    with st.spinner("🔄 Refreshing Data & Retraining Model..."):
        st.session_state.df = generate_fresh_data()
        st.session_state.model, st.session_state.accuracy = train_model(st.session_state.df)
        st.session_state.last_update = current_time
        st.success(f"✅ Refreshed! New Data: {len(st.session_state.df):,} records | Accuracy: {st.session_state.accuracy:.2%}")

# Status Indicator
if len(st.session_state.df) > 0:
    st.sidebar.success(f"✅ Live | {len(st.session_state.df):,} Records | Last Update: {time.strftime('%H:%M:%S', time.localtime(st.session_state.last_update))}")
else:
    st.sidebar.warning("👆 Click Refresh to start!")

# Main Dashboard
if len(st.session_state.df) > 0:
    # Live Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Live Applications", len(st.session_state.df))
    col2.metric("Approval Rate", f"{len(st.session_state.df[st.session_state.df.status=='Approved'])/len(st.session_state.df):.1%}")
    col3.metric("Avg Credit Score", f"{st.session_state.df.credit_score.mean():.0f}")
    col4.metric("ML Accuracy", f"{st.session_state.accuracy:.2%}")
    
    # Charts Row 1
    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(st.session_state.df.tail(500), names='status', 
                        title=f'Latest 500 Approvals ({time.strftime("%H:%M:%S")})')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_credit = px.box(st.session_state.df.tail(500), x='status', y='credit_score',
                          title='Credit Score Trends')
        st.plotly_chart(fig_credit, use_container_width=True)
    
    # Live Data Table
    st.subheader("📊 Latest Applications")
    st.dataframe(st.session_state.df[['timestamp', 'age', 'income_lakhs', 'loan_amount', 
                                     'credit_score', 'status']].tail(20))
    
    # ML Predictor
    st.subheader("🤖 Live ML Predictor")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 21, 65, 35)
        income = st.slider("Income ₹Lakhs", 2.0, 50.0, 10.0)
    with col2:
        loan = st.slider("Loan Amount", 1.0, 20.0, 8.0)
        credit = st.slider("Credit Score", 300, 900, 700)
    
    if st.button("🎯 Predict Now", type="primary"):
        test_data = pd.DataFrame({
            'age': [age], 'income_lakhs': [income], 'loan_amount': [loan],
            'credit_score': [credit], 'employment_years': [5]
        })
        pred = st.session_state.model.predict(test_data)[0]
        prob = st.session_state.model.predict_proba(test_data)[0]
        
        col1, col2 = st.columns(2)
        if pred == 1:
            col1.success(f"✅ **APPROVED**")
            col2.metric("Confidence", f"{prob[1]*100:.0f}%")
        else:
            col1.error(f"❌ **REJECTED**")
            col2.metric("Confidence", f"{prob[0]*100:.0f}%")
    
    # Auto Refresh Timer
    if st.session_state.auto_refresh:
        st.info(f"⏰ Next Auto Refresh: {refresh_interval}s")

else:
    st.info("🔄 Click **Manual Refresh** or enable **Auto Refresh** to start live analytics!")

# Footer
st.markdown("---")
st.markdown("*🏦 Live Bank Analytics | Auto Refresh | ML Powered | Enterprise Ready*")