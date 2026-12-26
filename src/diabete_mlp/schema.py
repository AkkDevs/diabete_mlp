"""Contrat de données immuable, bornes cliniques et validation runtime via Pydantic."""

from dataclasses import dataclass
from typing import Annotated, Final, Literal

from pydantic import ConfigDict, Field, TypeAdapter, with_config

type Gender = Literal["Female", "Male", "Other"]
type SmokingHistory = Literal[
    "No Info",
    "never",
    "former",
    "current",
    "not current",
    "ever",
]
type BinaryFlag = Literal[0, 1]

NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
)
BINARY_FEATURES: Final[tuple[str, ...]] = (
    "hypertension",
    "heart_disease",
)
TARGET_COLUMN: Final[str] = "diabetes"

GENDER_CATEGORIES: Final[tuple[Gender, ...]] = ("Female", "Male", "Other")
SMOKING_CATEGORIES: Final[tuple[SmokingHistory, ...]] = (
    "No Info",
    "never",
    "former",
    "current",
    "not current",
    "ever",
)

ENGINEERED_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *NUMERIC_FEATURES,
    *BINARY_FEATURES,
    *(f"gender_{cat}" for cat in GENDER_CATEGORIES),
    *(f"smoking_{cat}" for cat in SMOKING_CATEGORIES),
)


@dataclass(frozen=True, slots=True)
class ClinicalBounds:
    """Bornes cliniques partagées entre le parsing CSV, l'API et Streamlit."""

    age_min: float = 0.08
    age_max: float = 120.0
    bmi_min: float = 5.0
    bmi_max: float = 120.0
    hba1c_min: float = 2.0
    hba1c_max: float = 20.0
    glucose_min: float = 30.0
    glucose_max: float = 600.0


CLINICAL_BOUNDS: Final[ClinicalBounds] = ClinicalBounds()


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True, slots=True)
class PatientInput:
    """Observation patient brute, validée et immuable (partagée entre CSV, notebook et API)."""

    gender: Gender
    age: Annotated[float, Field(ge=CLINICAL_BOUNDS.age_min, le=CLINICAL_BOUNDS.age_max)]
    hypertension: BinaryFlag
    heart_disease: BinaryFlag
    smoking_history: SmokingHistory
    bmi: Annotated[float, Field(ge=CLINICAL_BOUNDS.bmi_min, le=CLINICAL_BOUNDS.bmi_max)]
    HbA1c_level: Annotated[float, Field(ge=CLINICAL_BOUNDS.hba1c_min, le=CLINICAL_BOUNDS.hba1c_max)]
    blood_glucose_level: Annotated[
        float,
        Field(ge=CLINICAL_BOUNDS.glucose_min, le=CLINICAL_BOUNDS.glucose_max),
    ]


PATIENT_INPUT_ADAPTER: Final[TypeAdapter[PatientInput]] = TypeAdapter(PatientInput)


def parse_binary_flag(value: int) -> BinaryFlag:
    """Valide strictement un indicateur binaire (0 ou 1)."""
    if value == 0:
        return 0
    if value == 1:
        return 1
    raise ValueError(f"Indicateur binaire attendu (0 ou 1), reçu {value}.")
