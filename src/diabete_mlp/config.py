"""Configuration centralisée, stricte (fail-fast) et immuable via pydantic-settings."""

import math
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProjectConfig(BaseSettings):
    """Paramètres globaux obligatoires chargés depuis `.env` ou l'environnement."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="DIABETE_",
        frozen=True,
        extra="ignore",
    )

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


def load_config(env_file: Path = Path(".env")) -> ProjectConfig:
    """Instancie la configuration validée (lève ValidationError si une variable manque)."""
    return ProjectConfig(_env_file=env_file)
