import streamlit as st

st.set_page_config(
    page_title="EMI Prediction System",
    layout="wide"
)

st.title("EMI Prediction System")
st.markdown("---")

st.markdown("""
## Welcome!

This application predicts:

- Loan Approval (Classification)
- EMI Amount (Regression)

It also provides:

- Dataset Exploration
-  MLflow Experiment Dashboard
""")

st.markdown("---")

st.subheader("Navigate")

col1, col2 = st.columns(2)

with col1:

    if st.button("Data Explorer", use_container_width=True):
        st.switch_page("pages/2_Data_Explorer.py")

    if st.button("Loan Classification", use_container_width=True):
        st.switch_page("pages/3_Classification.py")

with col2:

    if st.button("EMI Regression", use_container_width=True):
        st.switch_page("pages/4_Regression.py")

    if st.button("MLflow Dashboard", use_container_width=True):
        st.switch_page("pages/5_MLflow_Dashboard.py")

st.markdown("---")

st.info("You can also navigate using the sidebar.")