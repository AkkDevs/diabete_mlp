"""Interface web Streamlit consommant l'API de prédiction via HTTP."""

from pathlib import Path
import sys

import httpx
import streamlit as st

# Rend `diabete_mlp` importable sans PYTHONPATH (Streamlit Community Cloud).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabete_mlp.config import load_client_config
from diabete_mlp.schema import CLINICAL_BOUNDS, GENDER_CATEGORIES, SMOKING_CATEGORIES

_cfg = load_client_config()
API_URL = _cfg.api_url
API_TIMEOUT = _cfg.api_timeout

st.set_page_config(page_title="Prédiction du Diabète — MLP", page_icon="🩺", layout="centered")
st.title("🩺 Prédiction du risque de diabète (MLP PyTorch)")
st.caption(f"Client connecté à l'API : `{API_URL}`")

with st.form("patient_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Genre", GENDER_CATEGORIES)
        age = st.number_input("Âge (ans)", min_value=CLINICAL_BOUNDS.age_min, max_value=CLINICAL_BOUNDS.age_max, value=45.0, step=1.0)
        bmi = st.number_input("IMC (BMI)", min_value=CLINICAL_BOUNDS.bmi_min, max_value=CLINICAL_BOUNDS.bmi_max, value=27.3, step=0.1)
        hypertension = st.selectbox("Hypertension", (0, 1), format_func=lambda v: "Oui (1)" if v else "Non (0)")
    with col2:
        smoking_history = st.selectbox("Historique tabagique", SMOKING_CATEGORIES)
        hba1c = st.number_input("HbA1c (%)", min_value=CLINICAL_BOUNDS.hba1c_min, max_value=CLINICAL_BOUNDS.hba1c_max, value=5.7, step=0.1)
        glucose = st.number_input("Glycémie (mg/dL)", min_value=CLINICAL_BOUNDS.glucose_min, max_value=CLINICAL_BOUNDS.glucose_max, value=140.0, step=1.0)
        heart_disease = st.selectbox("Maladie cardiaque", (0, 1), format_func=lambda v: "Oui (1)" if v else "Non (0)")

    submitted = st.form_submit_button("Évaluer le risque", use_container_width=True)

if submitted:
    payload = {
        "gender": gender,
        "age": float(age),
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "smoking_history": smoking_history,
        "bmi": float(bmi),
        "HbA1c_level": float(hba1c),
        "blood_glucose_level": float(glucose),
    }

    try:
        with httpx.Client(timeout=API_TIMEOUT) as client:
            response = client.post(f"{API_URL}/predict", json=payload)
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPError as exc:
        st.error(f"Erreur de communication avec l'API ({API_URL}) : {exc}")
    else:
        prob = float(result["probability"])
        prob_pct = 100.0 * prob
        thr_pct = 100.0 * float(result["threshold"])
        pred_text = "Positif (1)" if result["prediction"] == 1 else "Négatif (0)"

        st.subheader(f"Probabilité estimée de diabète : {prob_pct:.2f} %")
        st.progress(min(max(prob, 0.0), 1.0))

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilité (MLP)", f"{prob_pct:.2f} %")
        m2.metric("Classification binaire", pred_text)
        m3.metric("Seuil de décision (τ)", f"{thr_pct:.1f} %")

        st.info("Outil d'aide à l'évaluation statistique : cette estimation ne constitue pas un diagnostic médical.")
        st.markdown("#### Interprétation des variables numériques (écart Z-score vs population d'entraînement)")
        st.dataframe(result["zscores"], use_container_width=True, hide_index=True)
