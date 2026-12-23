"""Contrat de données immuable et typage fort des variables du dataset diabète."""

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
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = (
    "gender",
    "smoking_history",
)
TARGET_COLUMN: Final[str] = "diabetes"

RAW_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
)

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
