"""API HTTP de prédiction du diabète (Starlette + Pydantic + PyTorch CPU)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from diabete_mlp.interpretation import (
    InterpretationMetadata,
    compute_numeric_zscores,
)
from diabete_mlp.model import DiabetesMLP, load_model_artifacts, predict_probabilities
from diabete_mlp.preprocessing import PreprocessorState, transform_inputs
from diabete_mlp.schema import BinaryFlag, Gender, PatientInput, SmokingHistory


class PredictRequest(BaseModel):
    """Contrat d'entrée validé par Pydantic (null-safe et bornes cliniques)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gender: Gender
    age: float = Field(gt=0.0, le=120.0)
    hypertension: BinaryFlag
    heart_disease: BinaryFlag
    smoking_history: SmokingHistory
    bmi: float = Field(gt=5.0, le=120.0)
    HbA1c_level: float = Field(gt=2.0, le=20.0)
    blood_glucose_level: float = Field(gt=30.0, le=600.0)

    def to_patient_input(self) -> PatientInput:
        """Convertit la requête validée en objet métier immuable."""
        return PatientInput(
            gender=self.gender,
            age=self.age,
            hypertension=self.hypertension,
            heart_disease=self.heart_disease,
            smoking_history=self.smoking_history,
            bmi=self.bmi,
            HbA1c_level=self.HbA1c_level,
            blood_glucose_level=self.blood_glucose_level,
        )


class ZScoreItem(BaseModel):
    """Écart d'une variable numérique du patient par rapport au Train."""

    model_config = ConfigDict(frozen=True)

    feature: str
    value: float
    zscore: float


class PredictResponse(BaseModel):
    """Réponse structurée et interprétable de l'API."""

    model_config = ConfigDict(frozen=True)

    prediction: BinaryFlag
    label: str
    probability: float
    threshold: float
    zscores: tuple[ZScoreItem, ...]


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Artefacts chargés une seule fois au démarrage du serveur."""

    model: DiabetesMLP
    preprocessor: PreprocessorState
    interpretation: InterpretationMetadata
    threshold: float


def _load_bundle() -> ModelBundle:
    models_dir = Path(os.environ.get("DIABETE_MODELS_DIR", "models"))
    model, threshold = load_model_artifacts(
        models_dir / "diabetes_mlp.pt",
        models_dir / "model_meta.json",
    )
    preprocessor = PreprocessorState.from_json(models_dir / "preprocessor.json")
    interpretation = InterpretationMetadata.from_json(models_dir / "interpretation.json")
    return ModelBundle(
        model=model,
        preprocessor=preprocessor,
        interpretation=interpretation,
        threshold=threshold,
    )


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    """Charge le modèle et les artefacts de prétraitement au démarrage."""
    app.state.bundle = _load_bundle()
    yield


async def health(request: Request) -> JSONResponse:
    """Endpoint de santé et de métadonnées du modèle."""
    bundle: ModelBundle = request.app.state.bundle
    return JSONResponse(
        {
            "status": "ok",
            "threshold": bundle.threshold,
            "test_metrics": bundle.interpretation.test_metrics,
        }
    )


async def predict(request: Request) -> JSONResponse:
    """Valide le JSON patient, exécute le prétraitement et retourne la prédiction."""
    try:
        payload = await request.json()
        req = PredictRequest.model_validate(payload)
    except ValidationError as exc:
        return JSONResponse({"detail": exc.errors()}, status_code=422)
    except ValueError:
        return JSONResponse({"detail": "Corps JSON invalide."}, status_code=400)

    bundle: ModelBundle = request.app.state.bundle
    patient = req.to_patient_input()
    features = transform_inputs((patient,), bundle.preprocessor)
    prob = float(predict_probabilities(bundle.model, features)[0])

    pred: BinaryFlag = 1 if prob >= bundle.threshold else 0
    label = bundle.interpretation.target_labels[str(pred)]
    zscores = tuple(
        ZScoreItem(feature=name, value=val, zscore=z)
        for name, val, z in compute_numeric_zscores(patient, bundle.preprocessor)
    )

    resp = PredictResponse(
        prediction=pred,
        label=label,
        probability=prob,
        threshold=bundle.threshold,
        zscores=zscores,
    )
    return JSONResponse(resp.model_dump())


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/predict", predict, methods=["POST"]),
    ],
    lifespan=lifespan,
)
