import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("🔥 BANK LOAN APPROVAL ANALYZER")
print("Generating 50K loan data...")

np.random.seed(42)
n = 50000
data = {
    'age': np.random.normal(35, 10, n).astype(int).clip(21, 65),
    'income_lakhs': np.random.lognormal(4.5, 0.8, n).clip(2, 50).round(2),
    'loan_amount_lakhs': np.random.lognormal(3.5, 0.7, n).clip(1, 20).round(2),
    'credit_score': np.random.normal(700, 50, n).astype(int).clip(300, 900),
    'employment_years': np.random.randint(1, 35, n)
}

df = pd.DataFrame(data)
df['loan_status'] = np.where(
    (df['credit_score'] > 650) & (df['income_lakhs'] > 4) & 
    (df['age'] < 60) & (df['loan_amount_lakhs']/df['income_lakhs'] < 0.5),
    'Approved', 'Rejected'
)

print(f"✅ Generated {len(df):,} applications")
print(df['loan_status'].value_counts())

# Charts
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
approval_rate = df['loan_status'].value_counts(normalize=True)
axes[0,0].pie(approval_rate.values, labels=approval_rate.index, autopct='%1.1f%%')
axes[0,0].set_title('Approval Rate')

sns.boxplot(data=df, x='loan_status', y='credit_score', ax=axes[0,1])
axes[0,1].set_title('Credit Score')

axes[1,0].scatter(df['income_lakhs'], df['loan_amount_lakhs'], 
                 c=df['loan_status'].map({'Approved':'green','Rejected':'red'}), alpha=0.6)
axes[1,0].set_title('Income vs Loan')

axes[1,1].hist(df['age'], bins=20, color='skyblue', alpha=0.7)
axes[1,1].set_title('Age Distribution')

plt.tight_layout()
plt.savefig('bank_dashboard.png', dpi=300)
plt.show()

# ML Model
print("🤖 ML Model Training...")
features = ['age', 'income_lakhs', 'loan_amount_lakhs', 'credit_score', 'employment_years']
X = df[features]
y = df['loan_status'].map({'Approved':1, 'Rejected':0})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier(n_estimators=50)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"✅ Accuracy: {accuracy:.2%}")

print("🎉 BANK ANALYZER COMPLETE!")
print("\n📋 FIRST 10 ROWS:")
print(df.head(10))
print("\n📈 DATA SUMMARY:")
print(df.describe())