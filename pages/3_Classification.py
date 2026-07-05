import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="Loan Eligibility Prediction",
    layout="wide"
)

st.title("Loan Eligibility Prediction")
st.markdown("---")

# -------------------------------------------------------
# Load Saved Files
# -------------------------------------------------------

model = joblib.load("classification_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")
label_encoder = joblib.load("classification_label_encoder.pkl")


# -------------------------------------------------------
# Helper Function
# -------------------------------------------------------

def preprocess_input(df):

    # -------------------------------
    # Feature Engineering
    # -------------------------------

    df["debit_to_income_ratio"] = (
        df["current_emi_amount"] /
        df["monthly_salary"]
    )

    df["total_monthly_expenses"] = (
        df["monthly_rent"]
        + df["school_fees"]
        + df["college_fees"]
        + df["travel_expenses"]
        + df["groceries_utilities"]
        + df["other_monthly_expenses"]
    )

    df["expense_to_income_ratio"] = (
        df["total_monthly_expenses"]
        / df["monthly_salary"]
    )

    df["affordability_ratio"] = (
        (df["monthly_salary"] - df["total_monthly_expenses"])
        / df["monthly_salary"]
    )

    df["employment_stability_score"] = (
        df["years_of_employment"]
        / 40
    )

    df["credit_risk_score"] = (
        df["credit_score"]
        / 850
    )

    df["emergency_fund_coverage"] = (
        df["emergency_fund"]
        /
        (df["total_monthly_expenses"] + 1)
    )

    # -------------------------------
    # One Hot Encoding
    # -------------------------------

    categorical = df.select_dtypes(include="object")
    numerical = df.select_dtypes(exclude="object")

    categorical = pd.get_dummies(
        categorical,
        drop_first=True
    )

    # -------------------------------
    # Scale Numerical Features
    # -------------------------------

    numerical_scaled = scaler.transform(numerical)

    numerical_scaled = pd.DataFrame(
        numerical_scaled,
        columns=numerical.columns
    )

    # -------------------------------
    # Merge
    # -------------------------------

    final = pd.concat(
        [
            categorical.reset_index(drop=True),
            numerical_scaled.reset_index(drop=True)
        ],
        axis=1
    )

    # -------------------------------
    # Match Training Columns
    # -------------------------------

    final = final.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return final


st.subheader("Enter Applicant Details")

# -------------------------------------------------------
# USER INPUT FORM
# -------------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    gender = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Single"]
    )

    education = st.selectbox(
        "Education",
        [
            "High School",
            "Graduate",
            "Post Graduate",
            "Professional"
        ]
    )

    employment_type = st.selectbox(
        "Employment Type",
        [
            "Government",
            "Private",
            "Self-employed"
        ]
    )

    company_type = st.selectbox(
        "Company Type",
        [
            "Large Indian",
            "MNC",
            "Mid-size",
            "Small",
            "Startup"
        ]
    )

    house_type = st.selectbox(
        "House Type",
        [
            "Family",
            "Own",
            "Rented"
        ]
    )

    monthly_salary = st.number_input(
        "Monthly Salary",
        min_value=10000,
        value=50000
    )

    years_of_employment = st.number_input(
        "Years of Employment",
        min_value=0,
        value=5
    )

    monthly_rent = st.number_input(
        "Monthly Rent",
        min_value=0,
        value=10000
    )

    family_size = st.number_input(
        "Family Size",
        min_value=1,
        value=4
    )

    dependents = st.number_input(
        "Dependents",
        min_value=0,
        value=2
    )


with col2:

    school_fees = st.number_input(
        "School Fees",
        min_value=0,
        value=0
    )

    college_fees = st.number_input(
        "College Fees",
        min_value=0,
        value=0
    )

    travel_expenses = st.number_input(
        "Travel Expenses",
        min_value=0,
        value=3000
    )

    groceries_utilities = st.number_input(
        "Groceries & Utilities",
        min_value=0,
        value=8000
    )

    other_monthly_expenses = st.number_input(
        "Other Monthly Expenses",
        min_value=0,
        value=5000
    )

    current_emi_amount = st.number_input(
        "Current EMI Amount",
        min_value=0,
        value=0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=750
    )

    bank_balance = st.number_input(
        "Bank Balance",
        min_value=0,
        value=100000
    )

    emergency_fund = st.number_input(
        "Emergency Fund",
        min_value=0,
        value=50000
    )

    existing_loans = st.selectbox(
        "Existing Loans",
        [
            "No",
            "Yes"
        ]
    )

    emi_scenario = st.selectbox(
        "EMI Scenario",
        [
            "Education EMI",
            "E-commerce Shopping EMI",
            "Home Appliances EMI",
            "Personal Loan EMI",
            "Vehicle EMI"
        ]
    )

    requested_amount = st.number_input(
        "Requested Loan Amount",
        min_value=10000,
        value=500000
    )

    requested_tenure = st.number_input(
        "Requested Tenure (Months)",
        min_value=6,
        value=60
    )

st.markdown("---")

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------

if st.button("Predict Loan Eligibility", use_container_width=True):

    # Create Input DataFrame
    input_df = pd.DataFrame({

        "age": [age],
        "gender": [gender],
        "marital_status": [marital_status],
        "education": [education],
        "monthly_salary": [monthly_salary],
        "employment_type": [employment_type],
        "years_of_employment": [years_of_employment],
        "company_type": [company_type],
        "house_type": [house_type],
        "monthly_rent": [monthly_rent],
        "family_size": [family_size],
        "dependents": [dependents],
        "school_fees": [school_fees],
        "college_fees": [college_fees],
        "travel_expenses": [travel_expenses],
        "groceries_utilities": [groceries_utilities],
        "other_monthly_expenses": [other_monthly_expenses],
        "existing_loans": [existing_loans],
        "current_emi_amount": [current_emi_amount],
        "credit_score": [credit_score],
        "bank_balance": [bank_balance],
        "emergency_fund": [emergency_fund],
        "emi_scenario": [emi_scenario],
        "requested_amount": [requested_amount],
        "requested_tenure": [requested_tenure]

    })

    # Apply Same Preprocessing Used During Training
    processed_input = preprocess_input(input_df)

    # Prediction
    prediction = model.predict(processed_input)

    # Probability (if supported)
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(processed_input)
        confidence = np.max(probability) * 100
    else:
        confidence = None

    # Convert Label
    prediction_label = label_encoder.inverse_transform(prediction)[0]

    st.markdown("---")
    st.subheader("Prediction Result")
    
    # -------------------------------------------------------
    # DISPLAY PREDICTION RESULT
    # -------------------------------------------------------

    st.subheader("Prediction Result")

    if prediction_label == "Eligible":

        st.success("Loan Status : ELIGIBLE")
        st.balloons()

    elif prediction_label == "High_Risk":

        st.warning("Loan Status : HIGH RISK")

    elif prediction_label == "Not_Eligible":

        st.error("Loan Status : NOT ELIGIBLE")

    # -------------------------------------------------------
    # Download Applicant Details
    # -------------------------------------------------------

    csv = input_df.to_csv(index=False)

    st.download_button(
        label="Download Applicant Details",
        data=csv,
        file_name="loan_prediction_input.csv",
        mime="text/csv"
    )