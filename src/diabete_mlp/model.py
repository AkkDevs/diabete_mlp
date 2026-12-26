"""Architecture MLP PyTorch, initialisation explicite, sauvegarde sûre et inférence."""

from dataclasses import dataclass
from itertools import chain
import json
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn

from diabete_mlp.schema import ENGINEERED_FEATURE_NAMES

type ActivationName = Literal["relu", "leaky_relu"]


class MLPConfigDict(TypedDict):
    """Schéma JSON typé pour la configuration du MLP."""

    input_dim: int
    hidden_dims: list[int]
    activation: ActivationName
    dropout: float
    use_batch_norm: bool


class ModelMetadataDict(TypedDict):
    """Schéma JSON typé des métadonnées du modèle sauvegardé (source unique du seuil)."""

    mlp_config: MLPConfigDict
    threshold: float


@dataclass(frozen=True, slots=True)
class MLPConfig:
    """Configuration immuable et explicite de l'architecture du MLP."""

    hidden_dims: tuple[int, ...]
    activation: ActivationName
    dropout: float
    input_dim: int = len(ENGINEERED_FEATURE_NAMES)
    use_batch_norm: bool = False

    def __post_init__(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim doit être > 0.")
        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims doit contenir au moins une couche cachée > 0.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout doit être dans [0.0, 1.0[ (reçu {self.dropout}).")

    def to_dict(self) -> MLPConfigDict:
        """Sérialise la configuration en dictionnaire typé compatible JSON."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
        }

    @classmethod
    def from_dict(cls, raw: MLPConfigDict) -> "MLPConfig":
        """Reconstruit une configuration depuis un dictionnaire JSON typé."""
        return cls(
            input_dim=int(raw["input_dim"]),
            hidden_dims=tuple(int(v) for v in raw["hidden_dims"]),
            activation=raw["activation"],
            dropout=float(raw["dropout"]),
            use_batch_norm=bool(raw["use_batch_norm"]),
        )


def _make_activation(name: ActivationName) -> nn.Module:
    return nn.ReLU() if name == "relu" else nn.LeakyReLU(negative_slope=0.01)


def _build_hidden_block(
    in_dim: int,
    out_dim: int,
    config: MLPConfig,
) -> tuple[nn.Module, ...]:
    """Construit de manière déclarative un bloc caché Linear -> [BN] -> Act -> [Dropout]."""
    return (
        nn.Linear(in_dim, out_dim),
        *((nn.BatchNorm1d(out_dim),) if config.use_batch_norm else ()),
        _make_activation(config.activation),
        *((nn.Dropout(p=config.dropout),) if config.dropout > 0.0 else ()),
    )


class DiabetesMLP(nn.Module):
    """Perceptron multicouche pour la prédiction du diabète (retourne des logits bruts)."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config

        dims = (config.input_dim, *config.hidden_dims)
        blocks = tuple(
            chain.from_iterable(
                _build_hidden_block(in_d, out_d, config)
                for in_d, out_d in zip(dims, dims[1:], strict=False)
            )
        )
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(config.hidden_dims[-1], 1)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialisation gaussienne adaptée : Kaiming/He sur couches cachées, Xavier en sortie."""
        nonlinearity: ActivationName = self.config.activation
        slope = 0.01 if nonlinearity == "leaky_relu" else 0.0

        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, a=slope, nonlinearity=nonlinearity)
                nn.init.zeros_(module.bias)

        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Passe avant retournant un vecteur de logits de forme (batch_size,)."""
        logits: Tensor = self.head(self.backbone(x)).squeeze(-1)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Retourne le nombre total de paramètres entraînables du modèle."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _as_cpu_tensor(features: NDArray[np.float32]) -> Tensor:
    """Convertit en Tensor float32 sans copie superflue si le tableau est déjà modifiable."""
    if features.flags.writeable and features.dtype == np.float32 and features.flags.c_contiguous:
        return torch.from_numpy(features)
    return torch.from_numpy(np.array(features, dtype=np.float32, copy=True))


def predict_probabilities(
    model: DiabetesMLP,
    features: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Inférence pure (sans gradient ni Dropout) via torch.sigmoid natif."""
    model.eval()
    tensor_x = _as_cpu_tensor(features)
    with torch.inference_mode():
        probs: NDArray[np.float32] = torch.sigmoid(model(tensor_x)).numpy()
    return probs


def save_model_artifacts(
    model: DiabetesMLP,
    weights_path: Path,
    metadata_path: Path,
    threshold: float,
) -> None:
    """Sauvegarde séparément les poids (state_dict) et les métadonnées (JSON)."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)

    payload: ModelMetadataDict = {
        "mlp_config": model.config.to_dict(),
        "threshold": float(threshold),
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_model_artifacts(
    weights_path: Path,
    metadata_path: Path,
) -> tuple[DiabetesMLP, float]:
    """Recharge le modèle en mode eval avec weights_only=True (sécurité)."""
    raw: ModelMetadataDict = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = MLPConfig.from_dict(raw["mlp_config"])
    threshold = float(raw["threshold"])

    model = DiabetesMLP(config)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, threshold
