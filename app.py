import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Wine Quality Prediction", page_icon="🍷", layout="centered")

# Load Model
model = joblib.load("wine_dt_model.pkl")

st.title("🍷 Wine Quality Prediction App")
st.write("Enter the wine chemical properties to predict its quality.")

# ----------- Input UI ------------
fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.70)
citric_acid = st.number_input("Citric Acid", 0.0, 2.0, 0.00)
residual_sugar = st.number_input("Residual Sugar", 0.0, 20.0, 1.9)
chlorides = st.number_input("Chlorides", 0.00, 1.00, 0.076)
free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0, 100, 11)
total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0, 300, 34)
density = st.number_input("Density", 0.99000, 1.05000, 0.9978)
pH = st.number_input("pH", 2.00, 5.00, 3.51)
sulphates = st.number_input("Sulphates", 0.0, 3.0, 0.56)
alcohol = st.number_input("Alcohol %", 0.0, 20.0, 9.4)

# Prepare input for model
user_input = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                        chlorides, free_sulfur_dioxide, total_sulfur_dioxide,
                        density, pH, sulphates, alcohol]])

# -------- Predict Button ----------
if st.button("Predict Quality"):
    prediction = model.predict(user_input)[0]
    st.success(f"Predicted Wine Quality: **{prediction} / 10**")

    if prediction <= 4:
        st.error("This wine is likely **low quality**.")
    elif 5 <= prediction <= 6:
        st.warning("This wine is **average quality**.")
    else:
        st.success("This wine is **high quality!** 🍷✨")

