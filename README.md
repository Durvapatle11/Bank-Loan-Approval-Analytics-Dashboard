# Bank Loan Approval Analytics Dashboard

## Project Overview

This project is a Bank Loan Approval Analytics Dashboard developed using Python, Streamlit, Pandas, Plotly, Matplotlib and Scikit-learn. It analyzes loan application data, provides interactive visualizations and predicts loan approval based on customer information.

---

## Features

- Loan Approval Analytics
- Interactive Dashboard
- Data Explorer
- Charts & Graphs
- Loan Prediction
- Report Generation
- CSV Dataset Analysis

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Plotly
- Streamlit
- Scikit-learn

---

## Dataset

**File Name:** `full_loan_data.csv`

The dataset contains **50,000 loan application records** with customer information such as:

- Age
- Income
- Credit Score
- Employment Status
- Loan Amount
- Loan Status (Approved/Rejected)

To open the dataset in Excel:

```bash
start full_loan_data.csv
```

---

## Project Structure

```text
BankLoanPredictor/
│── multi_dashboard.py
│── simple_bank_analyzer.py
│── full_loan_data.csv
│── README.md
│── requirements.txt
```

---

## How to Run the Project

### 1. Run Data Analysis

```bash
python simple_bank_analyzer.py
```

This script:
- Loads the dataset
- Performs data analysis
- Displays Approval vs Rejected statistics
- Generates charts like:
  - Approval Rate
  - Income vs Loan Amount
  - Age Distribution

---

### 2. Run Dashboard

```bash
streamlit run multi_dashboard.py
```

This opens the interactive Streamlit dashboard containing:

- Overview
- Data Explorer
- Charts
- Loan Prediction
- Reports

---

### 3. Open Dataset

```bash
start full_loan_data.csv
```

This opens the dataset directly in Microsoft Excel (or your default spreadsheet application).

---

### 4. View Project Structure

```bash
tree
```

or

```bash
tree /F
```

Displays all folders and files in the project.

---

### 5. View Installed Python Libraries

```bash
pip list
```

Displays all installed Python packages used for the project.

---

## Author

**Durva Patle**

B.Tech (Information Technology)