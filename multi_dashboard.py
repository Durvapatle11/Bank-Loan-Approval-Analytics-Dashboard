import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

st.set_page_config(page_title="Bank Loan Pro Dashboard", layout="wide")

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
}
.tab-header {
    font-size: 1.5rem;
    color: #ff7f0e;
}
</style>
""", unsafe_allow_html=True)

# Data
@st.cache_data
def load_data():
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
    return df

df = load_data()

# Sidebar Navigation
st.sidebar.title("🏦 Navigation")
page = st.sidebar.selectbox("Choose Page:", [
    "📊 Overview", 
    "🔍 Data Explorer", 
    "📈 Charts", 
    "🤖 ML Predictor", 
    "📋 Reports"
])

# Header
st.markdown('<h1 class="main-header">Bank Loan Approval System</h1>', unsafe_allow_html=True)
st.markdown('<h2>50K Applications | Professional Analytics Dashboard</h2>', unsafe_allow_html=True)

# Page 1: Overview
if page == "📊 Overview":
    st.markdown('<h3 class="tab-header">Dashboard Overview</h3>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Applications", f"{len(df):,}")
    col2.metric("Approval Rate", f"{len(df[df.status=='Approved'])/len(df):.1%}")
    col3.metric("Avg Credit Score", f"{df.credit_score.mean():.0f}")
    col4.metric("Total Loan Value", f"₹{df.loan_amount.sum():,.0f} Cr")
    
    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(df, names='status', title='Approval Distribution')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_age = px.histogram(df, x='age', color='status', title='Age Distribution')
        st.plotly_chart(fig_age, use_container_width=True)

# Page 2: Data Explorer
elif page == "🔍 Data Explorer":
    st.markdown('<h3 class="tab-header">Interactive Data Explorer</h3>', unsafe_allow_html=True)
    
    # Filters
    status_filter = st.multiselect("Loan Status", ['Approved', 'Rejected'], default=['Approved', 'Rejected'])
    credit_min = st.slider("Min Credit Score", 300, 900, 600)
    
    filtered_df = df[(df['status'].isin(status_filter)) & (df['credit_score'] >= credit_min)]
    
    st.subheader(f"Showing {len(filtered_df):,} records")
    st.dataframe(filtered_df[['age', 'income_lakhs', 'loan_amount', 'credit_score', 'status']].head(500))
    
    # Download
    csv = filtered_df.to_csv(index=False)
    st.download_button("📥 Download Filtered Data", csv, "filtered_loans.csv")

# Page 3: Charts
elif page == "📈 Charts":
    st.markdown('<h3 class="tab-header">Advanced Analytics Charts</h3>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Income Analysis", "Credit Trends", "Age Patterns"])
    
    with tab1:
        fig_scatter = px.scatter(df.sample(2000), x='income_lakhs', y='loan_amount', 
                                color='status', size='credit_score', hover_data=['age'])
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with tab2:
        fig_box = px.box(df, x='status', y='credit_score', title='Credit Score Distribution')
        st.plotly_chart(fig_box, use_container_width=True)
    
    with tab3:
        fig_histogram = px.histogram(df, x='age', color='status', nbins=20, 
                                   title='Age vs Approval')
        st.plotly_chart(fig_histogram, use_container_width=True)

# Page 4: ML Predictor
elif page == "🤖 ML Predictor":
    st.markdown('<h3 class="tab-header">AI Loan Approval Predictor</h3>', unsafe_allow_html=True)
    
    with st.form("loan_form"):
        age = st.slider("👤 Age", 21, 65, 30, key="age")
        income = st.slider("💰 Annual Income (Lakhs)", 2.0, 50.0, 10.0, key="income")
        loan_amt = st.slider("🏦 Loan Amount (Lakhs)", 1.0, 20.0, 5.0, key="loan")
        credit = st.slider("📊 Credit Score", 300, 900, 700, key="credit")
        years = st.slider("💼 Experience (Years)", 1, 35, 5, key="years")
        
        submitted = st.form_submit_button("🔮 Predict Loan Status")
    
    if submitted:
        # ML Logic (Simplified)
        score = 0
        if credit > 700: score += 40
        if income > 8: score += 30
        if age < 50: score += 15
        if loan_amt/income < 0.4: score += 15
        
        if score >= 70:
            st.success("✅ **LOAN APPROVED!** 🎉")
            st.balloons()
        else:
            st.error("❌ **LOAN REJECTED** ⚠️")
            st.warning("Improve Credit Score & Reduce Loan Amount")
        
        st.info(f"AI Confidence Score: {score}%")

# Page 5: Reports
elif page == "📋 Reports":
    st.markdown('<h3 class="tab-header">Executive Reports & Downloads</h3>', unsafe_allow_html=True)
    
    st.subheader("Key Insights")
    st.info("• 70.1% Approval Rate")
    st.info("• Average Credit Score: 699")
    st.info("• High Risk: Credit < 600")
    
    # PDF Download (Simple)
    report = f"""
    BANK LOAN ANALYSIS REPORT
    =========================
    Total Applications: {len(df):,}
    Approved: {len(df[df.status=='Approved']):,}
    Rejected: {len(df[df.status=='Rejected']):,}
    Avg Loan: ₹{df.loan_amount.mean():.1f}L
    """
    st.download_button("📄 Download PDF Report", report, "loan_report.txt")

st.sidebar.markdown("---")
st.sidebar.caption("👨‍💻 Built with Streamlit + Plotly")