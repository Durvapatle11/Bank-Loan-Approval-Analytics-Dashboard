import pandas as pd
import mysql.connector
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class BankLoanAnalyzer:
    def __init__(self):
        self.conn = mysql.connector.connect(
            host='localhost', user='root', password='', database='bank_loans'
        )
        self.df = None
        self.model = None
    
    def generate_sample_data(self, n=100000):
        """Generate 1 Lakh Realistic Bank Data"""
        np.random.seed(42)
        cities = ['Mumbai', 'Delhi', 'Bangalore', 'Pune', 'Chennai', 'Hyderabad']
        
        data = {
            'application_id': [f'APP{i:08d}' for i in range(1, n+1)],
            'customer_id': [f'CUST{i:06d}' for i in range(1, 20001)] * 5,
            'application_date': pd.date_range('2022-01-01', periods=n, freq='D'),
            'age': np.random.normal(35, 10, n).astype(int).clip(21, 65),
            'income_lakhs': np.random.lognormal(4.5, 0.8, n).clip(2, 50).round(2),
            'loan_amount_lakhs': np.random.lognormal(3.5, 0.7, n).clip(1, 20).round(2),
            'credit_score': np.random.normal(700, 50, n).astype(int).clip(300, 900),
            'employment_years': np.random.randint(1, 35, n),
            'branch_city': np.random.choice(cities, n),
            'emi_amount': np.random.uniform(15000, 150000, n).round(0)
        }
        
        # Realistic loan approval logic
        df = pd.DataFrame(data)
        df['loan_status'] = np.where(
            (df['credit_score'] > 650) & (df['income_lakhs'] > 4) & 
            (df['age'] < 60) & (df['loan_amount_lakhs']/df['income_lakhs'] < 0.5),
            'Approved', 'Rejected'
        )
        df['fraud_risk'] = np.random.choice([0,1], n, p=[0.95, 0.05])
        
        df.to_csv('loan_data.csv', index=False)
        print(f"✅ Generated {n:,} loan applications!")
        print(df['loan_status'].value_counts())
        return df
    
    def load_data(self):
        self.df = pd.read_sql("SELECT * FROM loan_applications", self.conn)
        print(f"✅ Loaded {len(self.df):,} loan records")
        return self.df
    
    def dashboard(self):
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Approval Rate
        approval_rate = self.df['loan_status'].value_counts(normalize=True)
        axes[0,0].pie(approval_rate.values, labels=approval_rate.index, autopct='%1.1f%%')
        axes[0,0].set_title('Loan Approval Rate')
        
        # 2. Credit Score vs Approval
        sns.boxplot(data=self.df, x='loan_status', y='credit_score', ax=axes[0,1])
        axes[0,1].set_title('Credit Score by Loan Status')
        
        # 3. Income vs Loan Amount
        axes[0,2].scatter(self.df['income_lakhs'], self.df['loan_amount_lakhs'], 
                         c=self.df['loan_status'].map({'Approved':'green','Rejected':'red'}), alpha=0.6)
        axes[0,2].set_xlabel('Annual Income (Lakhs)')
        axes[0,2].set_ylabel('Loan Amount (Lakhs)')
        axes[0,2].set_title('Income vs Loan Amount')
        
        # 4. Age Distribution
        axes[1,0].hist(self.df['age'], bins=20, alpha=0.7, color='skyblue')
        axes[1,0].set_title('Applicant Age Distribution')
        
        # 5. Top Branches
        branch_approval = self.df.groupby('branch_city')['loan_status'].value_counts(normalize=True).unstack().fillna(0)
        branch_approval['Approved'].plot(kind='bar', ax=axes[1,1])
        axes[1,1].set_title('Branch Approval Rates')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        # 6. Fraud Risk
        fraud_rate = self.df['fraud_risk'].value_counts(normalize=True)
        axes[1,2].pie(fraud_rate.values, labels=['Low Risk', 'High Risk'], autopct='%1.1f%%')
        axes[1,2].set_title('Fraud Risk Distribution')
        
        plt.tight_layout()
        plt.savefig('bank_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def train_risk_model(self):
        """ML Model for Loan Approval Prediction"""
        features = ['age', 'income_lakhs', 'loan_amount_lakhs', 'credit_score', 'employment_years']
        X = self.df[features]
        y = self.df['loan_status'].map({'Approved':1, 'Rejected':0})
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ ML Model Accuracy: {accuracy:.2%}")
        print("\nFeature Importance:")
        for name, score in zip(features, self.model.feature_importances_):
            print(f"{name}: {score:.3f}")
    
    def predict_new_application(self):
        """Test New Customer"""
        new_customer = pd.DataFrame({
            'age': [28], 'income_lakhs': [6.5], 'loan_amount_lakhs': [8.0],
            'credit_score': [720], 'employment_years': [3]
        })
        
        prediction = self.model.predict(new_customer)[0]
        probability = self.model.predict_proba(new_customer)[0]
        
        status = '✅ APPROVED' if prediction == 1 else '❌ REJECTED'
        print(f"\n🆕 New Application: {status}")
        print(f"Approval Probability: {probability[1]:.2%}")

# 🚀 RUN EVERYTHING!
if __name__ == "__main__":
    analyzer = BankLoanAnalyzer()
    
    # Generate & Save Data
    df = analyzer.generate_sample_data(100000)
    
    # Save to MySQL (Run once)
    # df.to_sql('loan_applications', analyzer.conn, if_exists='replace', index=False)
    
    # Load & Analyze
    analyzer.load_data()
    analyzer.dashboard()
    analyzer.train_risk_model()
    analyzer.predict_new_application()
    
    print("\n🎉 BANK LOAN ANALYZER COMPLETE!")
    print("📊 Check: bank_dashboard.png")