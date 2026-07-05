import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Page Config
st.set_page_config(
    page_title="Data Explorer",
    layout="wide"
)

st.title(" EMI Dataset Explorer")
st.markdown("---")

# Load Dataset
@st.cache_data
def load_data():
    base_path = Path(__file__).resolve().parent.parent
    return pd.read_csv(base_path / "emi_prediction_dataset.csv")

df = load_data()

# Dataset Overview
st.header("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

with col4:
    st.metric("Duplicate Rows", int(df.duplicated().sum()))

st.markdown("---")

# Dataset Preview
st.header("Dataset Preview")

rows = st.slider(
    "Number of rows to display",
    5,
    50,
    10
)

st.dataframe(df.head(rows), use_container_width=True)

st.markdown("---")

# Dataset Information

st.header("Dataset Information")

info_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum().values,
    "Unique Values": df.nunique().values
})

st.dataframe(info_df, use_container_width=True)

st.markdown("---")

# Statistical Summary
st.header("Statistical Summary")

st.dataframe(df.describe(), use_container_width=True)

st.markdown("---")

# Column Visualization
st.header("Column Visualization")

selected_column = st.selectbox(
    "Select a Column",
    df.columns
)

if pd.api.types.is_numeric_dtype(df[selected_column]):

    chart_type = st.radio(
        "Chart Type",
        ["Histogram", "Box Plot"],
        horizontal=True
    )

    if chart_type == "Histogram":

        fig = px.histogram(
            df,
            x=selected_column,
            nbins=30,
            title=f"Distribution of {selected_column}"
        )

    else:

        fig = px.box(
            df,
            y=selected_column,
            title=f"Box Plot of {selected_column}"
        )

else:

    value_counts = df[selected_column].value_counts().reset_index()
    value_counts.columns = [selected_column, "Count"]

    fig = px.bar(
        value_counts,
        x=selected_column,
        y="Count",
        title=f"{selected_column} Distribution"
    )

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Correlation Heatmap
st.header("Correlation Heatmap")

numeric_df = df.select_dtypes(include="number")

corr = numeric_df.corr()

fig = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    color_continuous_scale="Viridis",
    title="Correlation Matrix"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# EMI Eligibility Distribution
if "emi_eligibility" in df.columns:

    st.header("EMI Eligibility Distribution")

    fig = px.pie(
        df,
        names="emi_eligibility",
        title="EMI Eligibility"
    )

    st.plotly_chart(fig, use_container_width=True)

# Maximum EMI Distribution
if "max_monthly_emi" in df.columns:

    st.header("Maximum Monthly EMI Distribution")

    fig = px.histogram(
        df,
        x="max_monthly_emi",
        nbins=30,
        title="Maximum Monthly EMI"
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.success("Dataset exploration completed successfully.")   