"""Chargement validé, déduplication déterministe, split stratifié et prétraitement pur."""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from diabete_mlp.config import ProjectConfig
from diabete_mlp.schema import (
    ENGINEERED_FEATURE_NAMES,
    GENDER_CATEGORIES,
    PATIENT_INPUT_ADAPTER,
    SMOKING_CATEGORIES,
    TARGET_COLUMN,
    BinaryFlag,
    PatientInput,
    parse_binary_flag,
)

type LabeledRecord = tuple[PatientInput, BinaryFlag]
type Float32Matrix = NDArray[np.float32]
type Int64Vector = NDArray[np.int64]


class PreprocessorStateDict(TypedDict):
    """Schéma JSON typé des paramètres appris sur le Train et de l'ordre des variables."""

    numeric_means: list[float]
    numeric_stds: list[float]
    feature_names: list[str]


@dataclass(frozen=True, slots=True)
class PreprocessorState:
    """Paramètres immuables du prétraitement ajustés uniquement sur le Train."""

    numeric_means: tuple[float, ...]
    numeric_stds: tuple[float, ...]
    feature_names: tuple[str, ...] = ENGINEERED_FEATURE_NAMES

    def to_json(self, path: Path) -> None:
        """Sauvegarde les paramètres en JSON lisible et indépendant des versions."""
        payload: PreprocessorStateDict = {
            "numeric_means": list(self.numeric_means),
            "numeric_stds": list(self.numeric_stds),
            "feature_names": list(self.feature_names),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "PreprocessorState":
        """Recharge un état de prétraitement depuis JSON."""
        raw: PreprocessorStateDict = json.loads(path.read_text(encoding="utf-8"))
        feature_names = tuple(str(v) for v in raw["feature_names"])
        if feature_names != ENGINEERED_FEATURE_NAMES:
            raise ValueError("L'ordre des variables du JSON ne correspond pas au schéma attendu.")
        return cls(
            numeric_means=tuple(float(v) for v in raw["numeric_means"]),
            numeric_stds=tuple(float(v) for v in raw["numeric_stds"]),
            feature_names=feature_names,
        )


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Jeux Train / Validation / Test déjà prétraités (matrices immuables)."""

    x_train: Float32Matrix
    y_train: Int64Vector
    x_val: Float32Matrix
    y_val: Int64Vector
    x_test: Float32Matrix
    y_test: Int64Vector
    preprocessor: PreprocessorState


def _parse_row(row: dict[str, str]) -> LabeledRecord:
    patient = PATIENT_INPUT_ADAPTER.validate_python(
        {
            "gender": row["gender"],
            "age": float(row["age"]),
            "hypertension": int(row["hypertension"]),
            "heart_disease": int(row["heart_disease"]),
            "smoking_history": row["smoking_history"],
            "bmi": float(row["bmi"]),
            "HbA1c_level": float(row["HbA1c_level"]),
            "blood_glucose_level": float(row["blood_glucose_level"]),
        }
    )
    target = parse_binary_flag(int(row[TARGET_COLUMN]))
    return patient, target


def load_unique_records(csv_path: Path) -> tuple[LabeledRecord, ...]:
    """Charge le CSV en streaming avec validation stricte et déduplication déterministe."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return tuple(dict.fromkeys(_parse_row(row) for row in reader))


def split_records(
    records: Sequence[LabeledRecord],
    config: ProjectConfig,
) -> tuple[
    tuple[LabeledRecord, ...],
    tuple[LabeledRecord, ...],
    tuple[LabeledRecord, ...],
]:
    """Découpe stratifié en Train / Validation / Test sans fuite de données."""
    from sklearn.model_selection import train_test_split

    targets = tuple(label for _, label in records)
    temp_ratio = config.val_ratio + config.test_ratio

    train_rec, temp_rec = train_test_split(
        records,
        test_size=temp_ratio,
        stratify=targets,
        random_state=config.random_state,
    )

    temp_targets = tuple(label for _, label in temp_rec)
    second_test_size = config.test_ratio / temp_ratio

    val_rec, test_rec = train_test_split(
        temp_rec,
        test_size=second_test_size,
        stratify=temp_targets,
        random_state=config.random_state,
    )
    return tuple(train_rec), tuple(val_rec), tuple(test_rec)


def _extract_numeric_matrix(inputs: Sequence[PatientInput]) -> Float32Matrix:
    return np.asarray(
        [[p.age, p.bmi, p.HbA1c_level, p.blood_glucose_level] for p in inputs],
        dtype=np.float32,
    )


def _one_hot_encode(values: Sequence[str], categories: tuple[str, ...]) -> Float32Matrix:
    """Encodage One-Hot vectorisé sans boucle ni mutation en place."""
    return np.asarray(np.asarray(values)[:, None] == np.asarray(categories), dtype=np.float32)


def _unpack_records(
    records: Sequence[LabeledRecord],
) -> tuple[tuple[PatientInput, ...], Int64Vector]:
    inputs = tuple(p for p, _ in records)
    targets = np.asarray([y for _, y in records], dtype=np.int64)
    targets.setflags(write=False)
    return inputs, targets


def _fit_from_numeric(numeric: Float32Matrix) -> PreprocessorState:
    means = np.asarray(np.mean(numeric, axis=0, dtype=np.float64), dtype=np.float64)
    stds = np.asarray(np.std(numeric, axis=0, dtype=np.float64), dtype=np.float64)
    if np.any(stds == 0.0):
        raise ValueError("Écart-type nul détecté dans les variables numériques d'entraînement.")
    return PreprocessorState(
        numeric_means=tuple(float(m) for m in means),
        numeric_stds=tuple(float(s) for s in stds),
    )


def _transform_with_numeric(
    inputs: Sequence[PatientInput],
    numeric: Float32Matrix,
    state: PreprocessorState,
) -> Float32Matrix:
    means = np.asarray(state.numeric_means, dtype=np.float32)
    stds = np.asarray(state.numeric_stds, dtype=np.float32)
    scaled_numeric = (numeric - means) / stds

    binary = np.asarray(
        [[p.hypertension, p.heart_disease] for p in inputs],
        dtype=np.float32,
    )
    gender_ohe = _one_hot_encode([p.gender for p in inputs], GENDER_CATEGORIES)
    smoking_ohe = _one_hot_encode([p.smoking_history for p in inputs], SMOKING_CATEGORIES)

    matrix = np.hstack((scaled_numeric, binary, gender_ohe, smoking_ohe)).astype(
        np.float32, copy=False
    )
    matrix.setflags(write=False)
    return matrix


def fit_preprocessor(train_inputs: Sequence[PatientInput]) -> PreprocessorState:
    """Calcule moyennes et écarts-types uniquement sur le jeu d'entraînement."""
    if not train_inputs:
        raise ValueError("Le jeu d'entraînement ne peut pas être vide.")
    return _fit_from_numeric(_extract_numeric_matrix(train_inputs))


def transform_inputs(
    inputs: Sequence[PatientInput],
    state: PreprocessorState,
) -> Float32Matrix:
    """Transforme des observations brutes en matrice float32 prête pour PyTorch."""
    if not inputs:
        raise ValueError("Aucune observation patient fournie à transform_inputs.")
    return _transform_with_numeric(inputs, _extract_numeric_matrix(inputs), state)


def prepare_datasets(config: ProjectConfig) -> DatasetSplits:
    """Chaîne complète : chargement, déduplication, split stratifié et fit/transform."""
    records = load_unique_records(config.data_path)
    train_rec, val_rec, test_rec = split_records(records, config)

    train_inputs, y_train = _unpack_records(train_rec)
    val_inputs, y_val = _unpack_records(val_rec)
    test_inputs, y_test = _unpack_records(test_rec)

    if not train_inputs:
        raise ValueError("Le jeu d'entraînement ne peut pas être vide.")
    train_numeric = _extract_numeric_matrix(train_inputs)
    state = _fit_from_numeric(train_numeric)

    return DatasetSplits(
        x_train=_transform_with_numeric(train_inputs, train_numeric, state),
        y_train=y_train,
        x_val=transform_inputs(val_inputs, state),
        y_val=y_val,
        x_test=transform_inputs(test_inputs, state),
        y_test=y_test,
        preprocessor=state,
    )
