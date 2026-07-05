import streamlit as st
import webbrowser

# Page Config

st.set_page_config(
    page_title="MLflow Dashboard",
    layout="wide"
)

st.title("MLflow Experiment Dashboard")
st.markdown("---")

# About Classification logging

st.header("Classification Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Best Model", "XGBoost Classifier")
    st.metric("Experiment", "EMI Classification")

with col2:
    st.metric("Registered Model", "EMI_XGBoost_Classifier")
    st.metric("Status", "Production Ready")

st.markdown("---")


# About Regression logging

st.markdown("---")

st.header("Regression Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Best Model", "XGBoost Regressor")
    st.metric("Experiment", "EMI Regression")

with col2:
    st.metric("Registered Model", "EMI_XGBoost_Regressor")
    st.metric("Status", "Production Ready")

st.markdown("---")


# Open MLflow Link also

st.markdown("---")

st.subheader("Open MLflow Dashboard")

st.info(
    "Start the MLflow server first:\n\n"
    "mlflow ui --backend-store-uri sqlite:///mlflow.db"
)

if st.button("Open MLflow UI"):

    webbrowser.open("http://127.0.0.1:5000")

    st.success("Opening MLflow Dashboard...")