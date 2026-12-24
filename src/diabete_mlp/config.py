"""Configuration centralisée, stricte (fail-fast) et immuable via Pydantic."""

import math
import os
from pathlib import Path
from typing import Final, Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_PREFIX: Final[str] = "DIABETE_"


class ProjectConfig(BaseModel):
    """Paramètres globaux obligatoires chargés depuis `.env` ou l'environnement."""

    model_config = ConfigDict(frozen=True)

    random_state: int
    data_path: Path
    models_dir: Path
    weights_filename: str = Field(min_length=1)
    meta_filename: str = Field(min_length=1)
    preprocessor_filename: str = Field(min_length=1)
    interpretation_filename: str = Field(min_length=1)

    train_ratio: float = Field(gt=0.0, lt=1.0)
    val_ratio: float = Field(gt=0.0, lt=1.0)
    test_ratio: float = Field(gt=0.0, lt=1.0)

    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    patience: int = Field(gt=0)
    min_recall: float = Field(ge=0.0, le=1.0)

    api_url: str = Field(min_length=1)
    api_timeout: float = Field(gt=0.0)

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


def load_config(env_file: Path | None = Path(".env")) -> ProjectConfig:
    """Charge et valide la configuration (lève ValidationError si une variable manque)."""
    file_raw = dotenv_values(env_file) if env_file is not None and env_file.is_file() else {}
    merged = {
        **{k.removeprefix(_ENV_PREFIX).lower(): v for k, v in file_raw.items() if k.startswith(_ENV_PREFIX) and v is not None},
        **{k.removeprefix(_ENV_PREFIX).lower(): v for k, v in os.environ.items() if k.startswith(_ENV_PREFIX)},
    }
    return ProjectConfig.model_validate(merged)
