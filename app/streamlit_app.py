"""Interface web Streamlit consommant l'API de prédiction via HTTP."""

from pathlib import Path
import sys

import httpx
import streamlit as st

# Rend `diabete_mlp` importable sans PYTHONPATH (Streamlit Community Cloud).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabete_mlp.config import load_client_config
from diabete_mlp.schema import SMOKING_CATEGORIES, Gender, SmokingHistory

_GENDER_OPTIONS: tuple[Gender, ...] = ("Female", "Male")
_GENDER_LABELS: dict[Gender, str] = {
    "Female": "Femme",
    "Male": "Homme",
}
_SMOKING_LABELS: dict[SmokingHistory, str] = {
    "No Info": "Sans information",
    "never": "Jamais fumé",
    "former": "Ancien fumeur",
    "current": "Fumeur actuel",
    "not current": "Ne fume plus actuellement",
    "ever": "A déjà fumé",
}

_cfg = load_client_config()
API_URL = _cfg.api_url
API_TIMEOUT = _cfg.api_timeout

st.set_page_config(page_title="Modèle de prédiction du Diabète", page_icon="🩺", layout="centered")
st.title("🩺 Prédiction du risque de diabète")
st.caption(f"Client connecté à l'API : `{API_URL}`")

with st.form("patient_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.radio(
            "Sexe",
            _GENDER_OPTIONS,
            horizontal=True,
            format_func=lambda g: _GENDER_LABELS[g],
        )
        age = st.number_input("Âge (ans)", min_value=1, max_value=100, value=45, step=1, format="%d")
        bmi = st.number_input(
            "Indice de masse corporelle (IMC)",
            min_value=10.0,
            max_value=70.0,
            value=27.3,
            step=0.1,
            format="%.1f",
        )
        hypertension = st.radio(
            "Hypertension",
            (0, 1),
            horizontal=True,
            format_func=lambda v: "Oui" if v else "Non",
        )
    with col2:
        hba1c = st.number_input(
            "HbA1c (%)",
            min_value=3.5,
            max_value=15.0,
            value=5.7,
            step=0.1,
            format="%.1f",
        )
        glucose = st.number_input(
            "Glycémie (mg/dL)",
            min_value=50.0,
            max_value=400.0,
            value=140.0,
            step=1.0,
            format="%.0f",
        )
        heart_disease = st.radio(
            "Maladie cardiaque",
            (0, 1),
            horizontal=True,
            format_func=lambda v: "Oui" if v else "Non",
        )
        smoking_history = st.radio(
            "Historique tabagique",
            SMOKING_CATEGORIES,
            format_func=lambda s: _SMOKING_LABELS[s],
        )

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
        m1.metric("Probabilité estimée", f"{prob_pct:.2f} %")
        m2.metric("Classification binaire", pred_text)
        m3.metric("Seuil de décision (τ)", f"{thr_pct:.1f} %")

        st.info("Outil d'aide à l'évaluation statistique : cette estimation ne constitue pas un diagnostic médical.")
