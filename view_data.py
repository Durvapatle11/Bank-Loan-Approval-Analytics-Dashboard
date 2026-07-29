import pandas as pd
import numpy as np

# Generate Data
np.random.seed(42)
n = 50000
data = {
    'age': np.random.normal(35, 10, n).astype(int).clip(21, 65),
    'income_lakhs': np.random.lognormal(4.5, 0.8, n).clip(2, 50).round(2),
    'loan_amount_lakhs': np.random.lognormal(3.5, 0.7, n).clip(1, 20).round(2),
    'credit_score': np.random.normal(700, 50, n).astype(int).clip(300, 900),
    'employment_years': np.random.randint(1, 35, n),
    'loan_status': np.random.choice(['Approved', 'Rejected'], n, p=[0.7, 0.3])
}
df = pd.DataFrame(data)

print("🔥 FULL 50K LOAN DATA")
print("="*80)
print(df.head(20))  # First 20 rows
print("\n📊 SUMMARY STATISTICS:")
print(df.describe())
print("\n✅ STATUS COUNT:")
print(df['loan_status'].value_counts())

# Save Files
df.to_csv('full_loan_data.csv', index=False)
df.to_excel('full_loan_data.xlsx', index=False)
print("\n💾 SAVED FILES:")
print("✅ full_loan_data.csv (Excel में खोलो)")
print("✅ full_loan_data.xlsx")