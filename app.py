
from pathlib import Path

import joblib
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="Amazon Review Sentiment",
    page_icon="🛒",
    layout="centered"
)


# Model and vectorizer paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "knn_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vector.pkl"


# Load model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


model, vectorizer = load_model()


# Title
st.title("🛒 Amazon Fine Food Review Sentiment Analysis")

st.write(
    "Enter an Amazon food review below and the model will predict "
    "whether the review is Positive or Negative."
)


# Review input
review = st.text_area(
    "Enter your review:",
    placeholder="Example: The food was amazing and tasted great!",
    height=150
)


# Prediction button
if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:
        # Convert text into TF-IDF
        review_vector = vectorizer.transform([review])

        # Prediction
        prediction = model.predict(review_vector)[0]

        # Display result
        if prediction == 1:
            st.success("😊 Positive Review")

        else:
            st.error("😞 Negative Review")
