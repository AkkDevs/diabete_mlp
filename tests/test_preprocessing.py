"""Tests du chargement, de la déduplication et du prétraitement pur."""

from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest

from diabete_mlp.preprocessing import (
    PreprocessorState,
    fit_preprocessor,
    load_unique_records,
    transform_inputs,
)
from diabete_mlp.schema import PatientInput


def test_load_unique_records_deduplicates_deterministically(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "\n".join(
            (
                "gender,age,hypertension,heart_disease,smoking_history,bmi,HbA1c_level,blood_glucose_level,diabetes",
                "Female,50.0,0,0,never,25.0,5.5,120,0",
                "Female,50.0,0,0,never,25.0,5.5,120,0",
                "Male,60.0,1,0,former,30.0,7.0,200,1",
            )
        ),
        encoding="utf-8",
    )
    records = load_unique_records(csv_file)
    assert len(records) == 2
    assert records[0][0].gender == "Female"
    assert records[1][1] == 1


def test_load_unique_records_rejects_corrupted_csv_row(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text(
        "\n".join(
            (
                "gender,age,hypertension,heart_disease,smoking_history,bmi,HbA1c_level,blood_glucose_level,diabetes",
                "Unknown,50.0,0,0,never,25.0,5.5,120,0",
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_unique_records(csv_file)


def test_fit_preprocessor_fails_on_zero_std() -> None:
    p = PatientInput("Female", 50.0, 0, 0, "never", 25.0, 5.5, 120.0)
    with pytest.raises(ValueError, match="Écart-type nul"):
        fit_preprocessor((p, p))


def test_transform_inputs_is_immutable_and_roundtrips_json(tmp_path: Path) -> None:
    p1 = PatientInput("Female", 40.0, 0, 0, "never", 22.0, 5.0, 90.0)
    p2 = PatientInput("Male", 60.0, 1, 1, "No Info", 32.0, 7.0, 190.0)
    state = fit_preprocessor((p1, p2))

    json_path = tmp_path / "prep.json"
    state.to_json(json_path)
    reloaded = PreprocessorState.from_json(json_path)
    assert reloaded == state

    mat = transform_inputs((p1, p2), reloaded)
    assert mat.shape == (2, 15)
    assert mat.dtype == np.float32
    assert not mat.flags.writeable

    with pytest.raises(ValueError):
        transform_inputs((), reloaded)
