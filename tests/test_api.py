"""Tests d'intégration de l'API Starlette/Pydantic et cohérence avec le modèle."""

import asyncio
import httpx

from api.main import app
from diabete_mlp.config import load_api_config
from diabete_mlp.model import load_model_artifacts, predict_probabilities
from diabete_mlp.preprocessing import PreprocessorState, transform_inputs
from diabete_mlp.schema import PatientInput


async def _request(method: str, path: str, **kwargs: object) -> httpx.Response:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)  # type: ignore[arg-type]


def test_health_and_predict_coherence() -> None:
    health = asyncio.run(_request("GET", "/health"))
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    payload = {
        "gender": "Male",
        "age": 66.0,
        "hypertension": 1,
        "heart_disease": 1,
        "smoking_history": "former",
        "bmi": 33.4,
        "HbA1c_level": 7.6,
        "blood_glucose_level": 220.0,
    }
    resp = asyncio.run(_request("POST", "/predict", json=payload))
    assert resp.status_code == 200
    body = resp.json()

    cfg = load_api_config()
    model, _ = load_model_artifacts(cfg.weights_path, cfg.meta_path)
    prep = PreprocessorState.from_json(cfg.preprocessor_path)
    expected = float(
        predict_probabilities(
            model,
            transform_inputs((PatientInput("Male", 66.0, 1, 1, "former", 33.4, 7.6, 220.0),), prep),
        )[0]
    )
    assert abs(body["probability"] - expected) < 1e-6


def test_predict_rejects_invalid_inputs() -> None:
    invalid_age = {
        "gender": "Male",
        "age": -5.0,
        "hypertension": 1,
        "heart_disease": 1,
        "smoking_history": "former",
        "bmi": 33.4,
        "HbA1c_level": 7.6,
        "blood_glucose_level": 220.0,
    }
    resp = asyncio.run(_request("POST", "/predict", json=invalid_age))
    assert resp.status_code == 422

    bad_json = asyncio.run(
        _request("POST", "/predict", content=b"{not-json", headers={"Content-Type": "application/json"})
    )
    assert bad_json.status_code == 400
