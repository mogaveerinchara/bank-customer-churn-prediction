import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Customer Churn Prediction")
st.write("Customer Churn Analysis and Risk Scoring Dashboard")

@st.cache_resource
def load_model():
    model = joblib.load("best_churn_model.pkl")
    scaler = joblib.load("churn_scaler.pkl")
    features = joblib.load("churn_feature_columns.pkl")
    return model, scaler, features

model, scaler, features = load_model()

st.success("Machine learning model loaded successfully!")

uploaded_file = st.file_uploader(
    "Upload customer CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Customer Data")
    st.dataframe(data.head())

    st.write("Total Customers:", len(data))

    if st.button("Predict Churn Risk"):
        input_data = data.reindex(columns=features, fill_value=0)

        if type(model).__name__ == "LogisticRegression":
            input_data = scaler.transform(input_data)

        probabilities = model.predict_proba(input_data)[:, 1]

        data["Churn_Risk_Score"] = probabilities
        data["Risk_Level"] = pd.cut(
            probabilities,
            bins=[-0.01, 0.30, 0.70, 1.01],
            labels=["Low Risk", "Medium Risk", "High Risk"]
        )

        st.subheader("Churn Risk Results")
        st.dataframe(data)

        st.subheader("Risk Distribution")
        st.bar_chart(data["Risk_Level"].value_counts())

        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Results",
            csv,
            "churn_predictions.csv",
            "text/csv"
        )
