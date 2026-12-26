"""Configuration centralisée, stricte (fail-fast) et immuable via Pydantic."""

import math
import os
from pathlib import Path
from typing import Final, Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_PREFIX: Final[str] = "DIABETE_"


def _read_env_dict(env_file: Path | None) -> dict[str, str]:
    file_raw = dotenv_values(env_file) if env_file is not None and env_file.is_file() else {}
    from_file: dict[str, str] = {
        k.removeprefix(_ENV_PREFIX).lower(): str(v)
        for k, v in file_raw.items()
        if k.startswith(_ENV_PREFIX) and v is not None
    }
    from_env: dict[str, str] = {
        k.removeprefix(_ENV_PREFIX).lower(): v
        for k, v in os.environ.items()
        if k.startswith(_ENV_PREFIX)
    }
    return from_file | from_env


class APIConfig(BaseModel):
    """Configuration minimale requise par le service d'inférence (API Docker)."""

    model_config = ConfigDict(frozen=True)

    models_dir: Path
    weights_filename: str = Field(min_length=1)
    meta_filename: str = Field(min_length=1)
    preprocessor_filename: str = Field(min_length=1)
    interpretation_filename: str = Field(min_length=1)

    @property
    def weights_path(self) -> Path:
        return self.models_dir / self.weights_filename

    @property
    def meta_path(self) -> Path:
        return self.models_dir / self.meta_filename

    @property
    def preprocessor_path(self) -> Path:
        return self.models_dir / self.preprocessor_filename

    @property
    def interpretation_path(self) -> Path:
        return self.models_dir / self.interpretation_filename


class ClientConfig(BaseModel):
    """Configuration minimale requise par l'interface web Streamlit."""

    model_config = ConfigDict(frozen=True)

    api_url: str = Field(min_length=1)
    api_timeout: float = Field(gt=0.0)


class ProjectConfig(APIConfig, ClientConfig):
    """Configuration complète requise pour l'entraînement et le notebook."""

    random_state: int
    data_path: Path

    train_ratio: float = Field(gt=0.0, lt=1.0)
    val_ratio: float = Field(gt=0.0, lt=1.0)
    test_ratio: float = Field(gt=0.0, lt=1.0)

    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    patience: int = Field(gt=0)
    min_recall: float = Field(ge=0.0, le=1.0)

    def resolved_for_root(self, root: Path) -> Self:
        """Résout les chemins relatifs par rapport à `root` (utile depuis `notebooks/`)."""
        return self.model_copy(
            update={
                "data_path": self.data_path if self.data_path.is_absolute() else root / self.data_path,
                "models_dir": self.models_dir if self.models_dir.is_absolute() else root / self.models_dir,
            }
        )

    @model_validator(mode="after")
    def _check_split_ratios_sum(self) -> Self:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            msg = f"La somme des ratios train/val/test doit valoir 1.0 (reçu {total})."
            raise ValueError(msg)
        return self


def load_api_config(env_file: Path | None = Path(".env")) -> APIConfig:
    """Charge uniquement la configuration de l'API (fail-fast)."""
    return APIConfig.model_validate(_read_env_dict(env_file))


def load_client_config(env_file: Path | None = Path(".env")) -> ClientConfig:
    """Charge uniquement la configuration du client Streamlit (fail-fast)."""
    return ClientConfig.model_validate(_read_env_dict(env_file))


def load_config(env_file: Path | None = Path(".env")) -> ProjectConfig:
    """Charge et valide la configuration complète du projet (fail-fast)."""
    return ProjectConfig.model_validate(_read_env_dict(env_file))
