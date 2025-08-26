import json
import numpy as np
import pandas as pd
import streamlit as st
from joblib import load
from pathlib import Path

# Locate artifacts relative to this file
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

# Load fitted preprocess + models + weights
preprocess = load(ARTIFACTS / "preprocess.pkl")
lr_model   = load(ARTIFACTS / "linear_regression.pkl")
rf_model   = load(ARTIFACTS / "random_forest.pkl")
with open(ARTIFACTS / "blend_weights.json") as f:
    W = json.load(f)

# Feature columns must match those used in training
NUMERIC_COLS = ["budget_log","popularity","runtime","cast_count","crew_count"]
CATEG_COLS   = ["original_language","top_genre"]
ALL_COLS     = NUMERIC_COLS + CATEG_COLS

st.set_page_config(page_title="Box Office Predictor", page_icon="🎬")
st.title("🎬 Box Office Revenue Predictor")
st.caption("Linear Regression + Random Forest (weighted blend)")

with st.form("movie_form"):
    budget = st.number_input("Budget (USD)", min_value=0, value=50000000, step=1000000)
    popularity = st.number_input("TMDB Popularity", min_value=0.0, value=20.0, step=0.1)
    runtime = st.number_input("Runtime (minutes)", min_value=1, value=110, step=1)
    cast_count = st.number_input("Cast count", min_value=0, value=20, step=1)
    crew_count = st.number_input("Crew count", min_value=0, value=40, step=1)
    original_language = st.text_input("Original language (e.g., en, fr, zh)", value="en")
    top_genre = st.selectbox(
        "Top genre",
        ["Action","Adventure","Animation","Comedy","Crime","Documentary","Drama",
         "Family","Fantasy","History","Horror","Music","Mystery","Romance",
         "Science Fiction","Thriller","TV Movie","War","Western","Unknown"],
        index=0
    )
    submitted = st.form_submit_button("Predict revenue")

def predict_revenue(df: pd.DataFrame) -> float:
    # Transform with the SAME fitted preprocess
    X = preprocess.transform(df[ALL_COLS])
    # Predict in log space from each base model
    p_lr = lr_model.predict(X)
    p_rf = rf_model.predict(X)
    # Blend using learned weights
    p_blend = W["w_lr"] * p_lr + W["w_rf"] * p_rf
    # Convert back to dollars
    return float(np.expm1(p_blend)[0])

if submitted:
    # Create a single-row DataFrame with engineered features
    row = {
        "budget_log": np.log1p(budget),
        "popularity": popularity,
        "runtime": runtime,
        "cast_count": cast_count,
        "crew_count": crew_count,
        "original_language": original_language,
        "top_genre": top_genre,
    }
    df = pd.DataFrame([row], columns=ALL_COLS)
    pred_usd = predict_revenue(df)

    st.subheader("Prediction")
    st.metric("Estimated Box Office (USD)", f"${pred_usd:,.0f}")
    st.caption(f"Blend weights → LR: {W['w_lr']:.2f}, RF: {W['w_rf']:.2f}")
