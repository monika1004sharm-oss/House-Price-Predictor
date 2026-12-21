
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Predictor")
st.write("Predict your California house price using Machine Learning.")

@st.cache_resource
def load_model():
    if not os.path.exists("/content/price_model.joblib"):
        st.error("Model file is missing!")
        st.stop()
    return joblib.load("/content/price_model.joblib")

model = load_model()

data = pd.read_csv(
    "/content/sample_data/california_housing_train.csv"
)

st.header("🏡 Enter House Details")

features = list(model.feature_names_in_)
user_input = {}

for feature in features:
    minimum = float(data[feature].min())
    maximum = float(data[feature].max())
    default = float(data[feature].median())

    user_input[feature] = st.slider(
        feature.replace("_", " ").title(),
        min_value=minimum,
        max_value=maximum,
        value=default
    )

input_df = pd.DataFrame([user_input], columns=features)

st.subheader("Selected House Features")
st.dataframe(input_df)

invalid = (
    user_input["total_bedrooms"] > user_input["total_rooms"]
    or user_input["households"] > user_input["population"]
)

if invalid:
    st.warning("Please correct your house details.")
else:
    st.success("Input validation successful!")

    if st.button("Predict House Price", type="primary"):
        prediction = float(model.predict(input_df)[0])
        st.session_state["prediction"] = prediction

    if "prediction" in st.session_state:
        price = st.session_state["prediction"]

        st.metric(
            "Estimated House Price",
            f"${price:,.2f}"
        )

        st.info("This is an estimated price.")

        st.header("📊 House Price Distribution")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(
            data["median_house_value"],
            bins=30,
            edgecolor="black"
        )

        ax.axvline(
            price,
            color="red",
            linestyle="--",
            label="Predicted Price"
        )

        ax.set_xlabel("House Price ($)")
        ax.set_ylabel("Number of Houses")
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)
