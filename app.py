import streamlit as st
import numpy as np
import pandas as pd
import pickle

model   = pickle.load(open("model.pkl",         "rb"))
le      = pickle.load(open("label_encoder.pkl", "rb"))
columns = pickle.load(open("columns.pkl",       "rb"))

st.title("🚗 Road Accident Severity Prediction System")

# ── Inputs ────────────────────────────────────────────────────────────────
hour         = st.slider("Hour of Day", 0, 23)

# FIX: must match training data exactly — only these 5 days exist in columns.pkl
day_of_week  = st.selectbox("Day of Week", ["Monday", "Friday", "Saturday", "Sunday", "Wednesday"])

is_weekend   = st.selectbox("Is Weekend", [0, 1])

# FIX: lowercase to match training encoding
road_type    = st.selectbox("Road Type", ["highway", "rural", "urban"])

lanes        = st.slider("Number of Lanes", 1, 6)

# FIX: training has traffic_signal as a numeric column, not one-hot
# so pass 1/0 directly instead of "Yes"/"No"
traffic_signal = st.selectbox("Traffic Signal Present", [0, 1])

# FIX: training encoded weather as weather_clear / weather_fog / weather_rain
# so use these exact lowercase values
weather      = st.selectbox("Weather", ["clear", "fog", "rain"])

# FIX: training encoded visibility as visibility_high/low/medium (categorical)
# not as a numeric slider
visibility   = st.selectbox("Visibility", ["high", "medium", "low"])

temperature  = st.slider("Temperature (°C)", -5, 50)

# FIX: lowercase to match training encoding
traffic_density = st.selectbox("Traffic Density", ["low", "medium", "high"])

# FIX: lowercase + exact values from training
cause        = st.selectbox("Cause", ["overspeeding", "drunk driving", "distraction", "poor road", "weather"])

vehicles     = st.slider("Vehicles Involved", 1, 10)
is_peak_hour = st.selectbox("Peak Hour", [0, 1])

# FIX: festival is one-hot encoded with specific values in training
# so treat it as a categorical selectbox
festival     = st.selectbox("Festival", ["None", "Diwali", "Eid", "Holi", "New Year"])

risk_score   = st.slider("Risk Score", 0.0, 1.0, step=0.01)

# ── Build input dict ──────────────────────────────────────────────────────
input_dict = {
    'hour':              hour,
    'day_of_week':       day_of_week,
    'is_weekend':        is_weekend,
    'road_type':         road_type,
    'lanes':             lanes,
    'traffic_signal':    traffic_signal,   # numeric, not one-hot
    'weather':           weather,
    'visibility':        visibility,
    'temperature':       temperature,
    'traffic_density':   traffic_density,
    'cause':             cause,
    'vehicles_involved': vehicles,
    'is_peak_hour':      is_peak_hour,
    'festival':          festival,
    'risk_score':        risk_score,
    'risk_score_sq':     risk_score ** 2,
    'is_high_speed':     int(risk_score > 0.7),
}

input_df = pd.DataFrame([input_dict])

# ── Encode & align columns ────────────────────────────────────────────────
input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=columns, fill_value=0)

# ── Predict ───────────────────────────────────────────────────────────────
if st.button("Predict Severity"):
    prediction = model.predict(input_df)[0]
    result     = le.inverse_transform([prediction])[0]

    if result.lower() == "fatal":
        st.error("🚨 Fatal Accident")
    elif result.lower() == "major":
        st.warning("⚠️ Major Severity Accident")
    else:
        st.success("✅ Minor Severity Accident")
