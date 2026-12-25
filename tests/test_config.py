"""Tests de la configuration stricte (fail-fast) et des invariants."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from diabete_mlp.config import load_api_config, load_client_config, load_config


def test_load_config_fails_fast_when_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(k for k in __import__("os").environ if k.startswith("DIABETE_")):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError):
        load_config(env_file=None)


def test_load_config_checks_split_ratios_sum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in list(k for k in __import__("os").environ if k.startswith("DIABETE_")):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        Path(".env.example").read_text(encoding="utf-8").replace("DIABETE_TEST_RATIO=0.15", "DIABETE_TEST_RATIO=0.20"),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="1.0"):
        load_config(env_file=env_file)


def test_api_and_client_configs_load_independently(tmp_path: Path) -> None:
    api_env = tmp_path / ".env.api"
    api_env.write_text(
        "\n".join(
            (
                "DIABETE_MODELS_DIR=models",
                "DIABETE_WEIGHTS_FILENAME=diabetes_mlp.pt",
                "DIABETE_META_FILENAME=model_meta.json",
                "DIABETE_PREPROCESSOR_FILENAME=preprocessor.json",
                "DIABETE_INTERPRETATION_FILENAME=interpretation.json",
            )
        ),
        encoding="utf-8",
    )
    api_cfg = load_api_config(api_env)
    assert api_cfg.weights_path == Path("models/diabetes_mlp.pt")

    client_env = tmp_path / ".env.client"
    client_env.write_text(
        "DIABETE_API_URL=http://localhost:8000\nDIABETE_API_TIMEOUT=5.0\n",
        encoding="utf-8",
    )
    client_cfg = load_client_config(client_env)
    assert client_cfg.api_timeout == 5.0
