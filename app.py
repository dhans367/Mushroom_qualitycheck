import streamlit as st
import pickle
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Mushroom Safety Checker",
    page_icon="🍄",
    layout="centered"
)

# ---------------- LOAD MODEL + FEATURES ----------------
model = pickle.load(open("model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# ---------------- UI ----------------
st.title("🍄 Mushroom Safety Prediction App")
st.markdown("Check whether the mushroom is **Edible or Poisonous**")

st.divider()

# ---------------- INPUTS ----------------
st.subheader("Enter Mushroom Details")

odor = st.number_input("Odor")
spore_print_color = st.number_input("Spore Print Color")
gill_size = st.number_input("Gill Size")
ring_type = st.number_input("Ring Type")
stalk_surface_above_ring = st.number_input("Stalk Surface Above Ring")

# ---------------- PREDICTION ----------------
if st.button("Predict 🍄"):

    input_data = pd.DataFrame([[
        odor,
        spore_print_color,
        gill_size,
        ring_type,
        stalk_surface_above_ring
    ]], columns=features)

    prediction = model.predict(input_data)

    st.divider()
    st.subheader("Result")

    if prediction[0] == 1:
        st.success("🍄 Edible Mushroom (Safe to Eat)")
    else:
        st.error("☠️ Poisonous Mushroom (Do NOT Eat)")

    st.caption("ML Model: Logistic Regression (L1 Feature Selection)")