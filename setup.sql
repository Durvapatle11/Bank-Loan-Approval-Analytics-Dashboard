CREATE DATABASE bank_loans;
USE bank_loans;

CREATE TABLE loan_applications (
    application_id VARCHAR(12),
    customer_id VARCHAR(10),
    application_date DATE,
    age INT,
    income_lakhs DECIMAL(8,2),
    loan_amount_lakhs DECIMAL(8,2),
    credit_score INT,
    employment_years INT,
    loan_status VARCHAR(10),  -- Approved/Rejected
    emi_amount DECIMAL(8,2),
    branch_city VARCHAR(30),
    fraud_risk INT  -- 0=Low, 1=High
);