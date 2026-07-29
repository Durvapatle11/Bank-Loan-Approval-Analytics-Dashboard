import pandas as pd
df = pd.read_csv('full_loan_data.csv')
print("🎯 TOP 10 HIGH INCOME APPROVED LOANS:")
print(df[df['loan_status']=='Approved'].nlargest(10, 'income_lakhs')[['income_lakhs', 'loan_amount_lakhs', 'credit_score']])

print("\n🎯 LOW CREDIT REJECTED:")
print(df[(df['loan_status']=='Rejected') & (df['credit_score']<600)].head(10))