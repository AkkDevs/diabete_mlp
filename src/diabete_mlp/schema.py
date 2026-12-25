"""Contrat de données immuable, bornes cliniques et typage fort des variables."""

from dataclasses import dataclass
from typing import Final, Literal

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


@dataclass(frozen=True, slots=True)
class ClinicalBounds:
    """Bornes cliniques partagées entre la validation API et l'interface Streamlit."""

    age_min: float = 0.08
    age_max: float = 120.0
    bmi_min: float = 5.0
    bmi_max: float = 120.0
    hba1c_min: float = 2.0
    hba1c_max: float = 20.0
    glucose_min: float = 30.0
    glucose_max: float = 600.0


CLINICAL_BOUNDS: Final[ClinicalBounds] = ClinicalBounds()


@dataclass(frozen=True, slots=True)
class PatientInput:
    """Observation patient brute et immuable, partagée entre notebook et API."""

    gender: Gender
    age: float
    hypertension: BinaryFlag
    heart_disease: BinaryFlag
    smoking_history: SmokingHistory
    bmi: float
    HbA1c_level: float
    blood_glucose_level: float
