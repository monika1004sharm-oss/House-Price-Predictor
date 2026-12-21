
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
import gdown

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

st.title("🏠 California House Price Predictor")
st.write("Predict California house prices using Machine Learning.")

MODEL_PATH = "price_model.joblib"
FILE_ID = "18El6yczUlnXw6RlPa-MkTNVkcEVI6-mJ"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)

    if not os.path.exists(MODEL_PATH):
        st.error("Model download failed. Please check Google Drive sharing.")
        st.stop()

    return joblib.load(MODEL_PATH)

model = load_model()

DATA_PATH = "california_housing_train.csv"

if not os.path.exists(DATA_PATH):
    st.error("Dataset file is missing. Please add california_housing_train.csv.")
    st.stop()

data = pd.read_csv(DATA_PATH)

features = list(model.feature_names_in_)
user_input = {}

st.header("Enter House Details")

for feature in features:
    user_input[feature] = st.slider(
        feature.replace("_", " ").title(),
        float(data[feature].min()),
        float(data[feature].max()),
        float(data[feature].median())
    )

input_df = pd.DataFrame([user_input], columns=features)

invalid = (
    user_input["total_bedrooms"] > user_input["total_rooms"]
    or user_input["households"] > user_input["population"]
)

if invalid:
    st.warning("Please correct your house details.")
else:
    prediction = float(model.predict(input_df)[0])

    st.metric("Estimated House Price", f"${prediction:,.2f}")

    st.header("House Price Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(data["median_house_value"], bins=30, edgecolor="black")
    ax.axvline(prediction, color="red", linestyle="--",
               label="Predicted Price")
    ax.set_xlabel("House Price ($)")
    ax.set_ylabel("Number of Houses")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)
