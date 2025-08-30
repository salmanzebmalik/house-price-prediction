import streamlit as st
import pandas as pd
from joblib import load
from pathlib import Path
import json
import numpy as np

st.title("House Price Predictor")

model_path = Path("models/house_ridge.joblib")
feat_path = Path("models/house_features.json")

if not (model_path.exists() and feat_path.exists()):
    st.info("Run `python src/models/train.py` first to train and save model + feature list.")
else:
    model = load(model_path)
    with open(feat_path, "r") as f:
        feature_list = json.load(f)
    st.success("Model & feature list loaded.")

# --- Your minimal UI (example subset) ---
lot_area   = st.number_input("Lot Area (sq ft)", min_value=0, max_value=200000, value=8000)
year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)
full_bath  = st.number_input("Full Bathrooms", min_value=0, max_value=5, value=2)
bedroom    = st.number_input("Bedrooms Above Ground", min_value=0, max_value=10, value=3)
tot_rooms  = st.number_input("Total Rooms Above Ground", min_value=0, max_value=20, value=6)

if st.button("Predict"):
    # build a one-row dataframe with only provided fields
    user_row = {
        "LotArea": lot_area,
        "YearBuilt": year_built,
        "FullBath": full_bath,
        "BedroomAbvGr": bedroom,
        "TotRmsAbvGrd": tot_rooms
    }
    X_input = pd.DataFrame([user_row])

    # reindex to the full training feature list, fill missing with NaN
    # (imputers in your pipeline will handle NaN)
    if feat_path.exists():
        X_input = X_input.reindex(columns=feature_list)
        # optional: ensure numeric cols that weren't provided are NaN
        X_input = X_input.astype({c: "float64" for c in X_input.select_dtypes("number").columns}, errors="ignore")

        pred = model.predict(X_input)[0]
        st.metric("Predicted Sale Price", f"${pred:,.0f}")
    else:
        st.warning("Feature list missing; re-train model first.")
