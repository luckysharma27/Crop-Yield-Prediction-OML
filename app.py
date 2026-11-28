import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "best_model.joblib"
INFO_FILE = ROOT / "models" / "model_info.json"
METRICS_FILE = ROOT / "models" / "model_metrics.csv"

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")
st.title("🌾 Crop Yield Prediction")
st.caption("Machine-learning estimates based on historical agricultural data. This is an educational decision-support demo, not agronomic advice.")

if not MODEL_FILE.exists():
    st.warning("Model is not trained yet. First run the setup and training commands shown below.")
    st.code("pip install -r requirements.txt\npython src/download_data.py\npython src/train_model.py\nstreamlit run app.py", language="bash")
    st.stop()

model = joblib.load(MODEL_FILE)
info = json.loads(INFO_FILE.read_text(encoding="utf-8")) if INFO_FILE.exists() else {}

st.subheader("Enter agricultural conditions")
with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    crop = c1.text_input("Crop", "Rice")
    season = c2.selectbox("Season", ["Kharif", "Rabi", "Whole Year", "Summer", "Autumn", "Winter"])
    state = c3.text_input("State", "Uttar Pradesh")
    c4, c5, c6 = st.columns(3)
    year = c4.number_input("Crop year", min_value=1990, max_value=2050, value=2026, step=1)
    area = c5.number_input("Cultivated area (hectares)", min_value=0.1, value=1.0, step=0.5)
    rainfall = c6.number_input("Annual rainfall (mm)", min_value=0.0, value=800.0, step=50.0)
    c7, c8 = st.columns(2)
    fertilizer = c7.number_input("Fertilizer usage (dataset unit)", min_value=0.0, value=100.0, step=10.0)
    pesticide = c8.number_input("Pesticide usage (dataset unit)", min_value=0.0, value=5.0, step=1.0)
    submitted = st.form_submit_button("Predict Crop Yield", type="primary")

if submitted:
    row = pd.DataFrame([{
        "Crop": crop.strip(), "Crop_Year": year, "Season": season, "State": state.strip(),
        "Area": area, "Annual_Rainfall": rainfall, "Fertilizer": fertilizer, "Pesticide": pesticide
    }])
    prediction = float(model.predict(row)[0])
    st.success("Prediction completed")
    st.metric("Estimated yield", f"{max(0, prediction):,.4f}")
    st.info("Yield unit follows the source dataset. Confirm the source's unit definitions before using this value in real decisions.")

st.divider()
st.subheader("Model performance")
if METRICS_FILE.exists():
    metrics = pd.read_csv(METRICS_FILE)
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    chart = metrics.set_index("Model")["R2"]
    st.bar_chart(chart)
    st.write(f"Best model selected during training: **{info.get('best_model', 'Unknown')}**")
else:
    st.caption("Train the models to see performance metrics.")

st.caption("Dataset features available in the public source include crop, year, season, state, area, rainfall, fertilizer, pesticide and yield. Soil properties and temperature are not present in this dataset version and therefore are not included in this model.")
