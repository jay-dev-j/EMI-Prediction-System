import streamlit as st
import pandas as pd
import joblib
import os

# Page Config

st.set_page_config(
    page_title="Admin Panel",
    layout="wide"
)

st.title("Admin Panel")
st.markdown("---")

# Project Info

st.header("Project Information")

st.info("""
Project Name : EMI Prediction System

Developer : Jayadev J

Algorithms :
• XGBoost Classifier
• XGBoost Regressor

Framework :
• Streamlit

Experiment Tracking :
• MLflow

Programming Language :
• Python
""")

st.markdown("---")

# Model Files

st.header("Model Files")

files = [
    "classification_model.pkl",
    "regression_model.pkl",
    "scaler.pkl",
    "feature_columns.pkl",
    "classification_label_encoder.pkl"
]

status = []

for file in files:

    if os.path.exists(file):
        status.append("Available")
    else:
        status.append("Missing")

df = pd.DataFrame({
    "File": files,
    "Status": status
})

st.dataframe(df, use_container_width=True)

st.markdown("---")

# -------------------------------------------------------
# Dataset Information
# -------------------------------------------------------

st.header("Dataset")

if os.path.exists("emi_prediction_dataset.csv"):

    dataset = pd.read_csv("emi_prediction_dataset.csv")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", dataset.shape[0])
    col2.metric("Columns", dataset.shape[1])
else:

    st.warning("Dataset not found.")

st.markdown("---")

# Feature Information

st.header("Model Features")

if os.path.exists("feature_columns.pkl"):

    feature_columns = joblib.load("feature_columns.pkl")

    st.metric("Total Features", len(feature_columns))

    st.dataframe(
        pd.DataFrame(feature_columns, columns=["Feature Names"]),
        use_container_width=True
    )

st.markdown("---")

# MLflow Status

st.header("MLflow")

if os.path.exists("mlflow.db"):

    st.success("MLflow Database Found")

else:

    st.error("MLflow Database Not Found")

st.markdown("---")

# System Info

st.header("System Information")

col1, col2 = st.columns(2)

with col1:

    st.metric("Python Version", "3.x")

    st.metric("Streamlit", "Installed")

with col2:

    st.metric("Machine Learning", "Scikit-Learn")

    st.metric("Experiment Tracking", "MLflow")

st.markdown("---")

# About

st.header("ℹ About")

st.write("""
This Admin Panel is used to monitor:

- Dataset availability
- Saved model files
- Feature information
- MLflow status
- System configuration

It is intended for project monitoring and demonstration purposes.
""")