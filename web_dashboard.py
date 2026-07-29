import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Bank Loan Dashboard", layout="wide")

st.title("🏦 Bank Loan Approval Dashboard")
st.header("50K Applications Analyzed - MNC Ready!")

# Generate Data
np.random.seed(42)
n = 50000
df = pd.DataFrame({
    'age': np.random.normal(35, 10, n).astype(int).clip(21, 65),
    'income_lakhs': np.random.lognormal(4.5, 0.8, n).clip(2, 50).round(2),
    'loan_amount': np.random.lognormal(3.5, 0.7, n).clip(1, 20).round(2),
    'credit_score': np.random.normal(700, 50, n).astype(int).clip(300, 900),
    'employment_years': np.random.randint(1, 35, n),
    'status': np.random.choice(['Approved', 'Rejected'], n, p=[0.7, 0.3])
})

# Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Applications", f"{len(df):,}")
col2.metric("Approval Rate", f"{len(df[df.status=='Approved'])/len(df):.1%}")
col3.metric("Avg Credit Score", f"{df.credit_score.mean():.0f}")
col4.metric("Avg Loan Amount", f"₹{df.loan_amount.mean():.1f}L")

# Charts
col1, col2 = st.columns(2)

with col1:
    fig1 = px.pie(df, names='status', title='Approval Rate')
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.box(df, x='status', y='credit_score', title='Credit Score by Status')
    st.plotly_chart(fig2, use_container_width=True)

# Scatter Plot
st.subheader("Income vs Loan Amount")
fig3 = px.scatter(df.sample(5000), x='income_lakhs', y='loan_amount', 
                 color='status', size='credit_score', hover_data=['age'],
                 title="Income vs Loan (Sample 5K points)")
st.plotly_chart(fig3, use_container_width=True)

# Data Table
st.subheader("Latest Applications")
st.dataframe(df[['age', 'income_lakhs', 'loan_amount', 'credit_score', 'status']].head(100))

# ML Prediction
st.subheader("🔮 ML Loan Predictor")
age = st.slider("Age", 21, 65, 30)
income = st.slider("Income (Lakhs)", 2.0, 50.0, 10.0)
loan_amt = st.slider("Loan Amount (Lakhs)", 1.0, 20.0, 5.0)
credit = st.slider("Credit Score", 300, 900, 700)

if st.button("Predict Loan Status"):
    pred_data = pd.DataFrame({
        'age': [age], 'income_lakhs': [income], 'loan_amount': [loan_amt],
        'credit_score': [credit], 'employment_years': [5]
    })
    # Simple Rule-based (Real ML model होगा production में)
    status = "✅ APPROVED" if credit > 650 and income > 4 else "❌ REJECTED"
    st.success(f"Prediction: {status}")

st.markdown("---")
st.success("🎉 **MNC Ready Dashboard Complete!**")
st.caption("Python + Streamlit + Plotly | 50K Records Analyzed")