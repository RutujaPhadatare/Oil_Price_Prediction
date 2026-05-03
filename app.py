import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ------------------ LOAD MODEL ------------------
model = pickle.load(open("oil_price_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ------------------ FEATURE LIST (LOCKED) ------------------
FEATURES = [
    'lag_1','lag_2','lag_3','lag_4','lag_5','lag_6','lag_7',
    'rolling_mean_7','rolling_mean_30'
]

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Oil Price Prediction",
    page_icon="🛢️",
    layout="centered"
)

# ------------------ UI ------------------
st.title("🛢️ Oil Price Prediction App")
st.markdown("### Enter last 7 days oil prices")

col1, col2 = st.columns(2)

with col1:
    lag_1 = st.number_input("1 day ago", value=70.0)
    lag_2 = st.number_input("2 days ago", value=70.0)
    lag_3 = st.number_input("3 days ago", value=70.0)
    lag_4 = st.number_input("4 days ago", value=70.0)

with col2:
    lag_5 = st.number_input("5 days ago", value=70.0)
    lag_6 = st.number_input("6 days ago", value=70.0)
    lag_7 = st.number_input("7 days ago", value=70.0)

# ------------------ FEATURE ENGINEERING ------------------
lags = [lag_1, lag_2, lag_3, lag_4, lag_5, lag_6, lag_7]

rolling_mean_7 = np.mean(lags)

# NOTE:
# You only have 7 inputs → so we approximate rolling_mean_30
rolling_mean_30 = np.mean(lags)

# Create input dataframe
input_df = pd.DataFrame([{
    'lag_1': lag_1,
    'lag_2': lag_2,
    'lag_3': lag_3,
    'lag_4': lag_4,
    'lag_5': lag_5,
    'lag_6': lag_6,
    'lag_7': lag_7,
    'rolling_mean_7': rolling_mean_7,
    'rolling_mean_30': rolling_mean_30
}])

# Ensure correct order
input_df = input_df[FEATURES]

# ------------------ PREDICTION ------------------
if st.button("🔮 Predict Price"):
    
    try:
        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]

        # Display
        st.success(f"📊 Predicted Oil Price: ${prediction:.2f}")

        # Show breakdown
        st.markdown("### 📌 Input Summary")
        st.write(input_df)

    except Exception as e:
        st.error(f"❌ Error: {e}")

# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("Built using Machine Learning + Streamlit")