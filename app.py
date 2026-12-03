import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

h1 {
    text-align:center;
    color:#2E8B57;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
}

div[data-testid="stNumberInput"] {
    margin-bottom: 5px;
}

.stButton > button {
    width:100%;
    background-color:#2E8B57;
    color:white;
    height:55px;
    font-size:20px;
    font-weight:bold;
    border-radius:10px;
    border:none;
}

.stButton > button:hover {
    background-color:#1f6f46;
}

.prediction-card {
    padding:20px;
    border-radius:15px;
    background:#F0FFF0;
    border-left:8px solid #2E8B57;
    box-shadow:0px 2px 10px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# SIDEBAR
# -------------------------------
with st.sidebar:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/2909/2909768.png",
        width=100
    )

    st.title("🌱 Smart Crop Recommendation")

    st.markdown("""
    ### Smart Crop Recommendation System

    Predict the most suitable crop based on:

    ✅ Soil Nutrients

    ✅ Weather Conditions

    ✅ Soil pH

    ✅ Rainfall

    ---
    Developed using:
    - Machine Learning
    - Random Forest
    - Streamlit
    """)

# -------------------------------
# TITLE
# -------------------------------
st.title("🌱 Smart Crop Recommendation System for Farmers")

st.markdown(
    "<center>Enter soil and weather parameters to get the best crop recommendation.</center>",
    unsafe_allow_html=True
)

st.write("")

# -------------------------------
# INPUT SECTION
# -------------------------------

st.subheader("📋 Soil & Weather Parameters")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input(
        "Nitrogen (N)",
        min_value=0,
        max_value=140,
        value=90
    )

    K = st.number_input(
        "Potassium (K)",
        min_value=0,
        max_value=210,
        value=40
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

with col2:
    P = st.number_input(
        "Phosphorus (P)",
        min_value=0,
        max_value=145,
        value=42
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=26.0
    )

    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5
    )

rainfall = st.number_input(
    "Rainfall (mm)",
    min_value=0.0,
    max_value=500.0,
    value=202.0
)

st.write("")

# -------------------------------
# PREDICTION BUTTON
# -------------------------------

predict = st.button("🌾 Recommend Crop")

# -------------------------------
# LOAD MODEL
# -------------------------------

if predict:

    model = joblib.load("crop_model.pkl")

    input_data = pd.DataFrame(
        [[
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=[
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    class_labels = model.classes_

    result_df = pd.DataFrame({
        "Crop": class_labels,
        "Confidence": probabilities
    })

    result_df = result_df.sort_values(
        by="Confidence",
        ascending=False
    )

    top5 = result_df.head(5)

    st.markdown("---")

    st.markdown(
        f"""
        <div class="prediction-card">
            <h2>🌾 Recommended Crop: {prediction.upper()}</h2>
            <h4>Prediction Confidence:
            {top5.iloc[0]['Confidence']*100:.2f}%</h4>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.write("")
    st.subheader("📊 Top 5 Recommendations")

    top5["Confidence"] = (top5["Confidence"] * 100).round(2)

    st.dataframe(top5,use_container_width=True)
    st.subheader("📈 Confidence Comparison")
    st.bar_chart(top5.set_index("Crop"))