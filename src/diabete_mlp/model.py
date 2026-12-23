"""Architecture MLP PyTorch, initialisation explicite, sauvegarde sûre et inférence."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn

from diabete_mlp.metrics import logits_to_probs

type ActivationName = Literal["relu", "leaky_relu"]


@dataclass(frozen=True, slots=True)
class MLPConfig:
    """Configuration immuable de l'architecture du MLP."""

    input_dim: int = 15
    hidden_dims: tuple[int, ...] = (64, 32)
    activation: ActivationName = "relu"
    dropout: float = 0.2
    use_batch_norm: bool = False

    def to_dict(self) -> dict[str, object]:
        """Sérialise la configuration en dictionnaire compatible JSON."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "MLPConfig":
        """Reconstruit une configuration depuis un dictionnaire JSON."""
        hidden = raw["hidden_dims"]
        if not isinstance(hidden, list):
            raise TypeError("hidden_dims doit être une liste d'entiers.")
        return cls(
            input_dim=int(cast(int, raw["input_dim"])),
            hidden_dims=tuple(int(v) for v in hidden),
            activation=cast(ActivationName, raw["activation"]),
            dropout=float(cast(float, raw["dropout"])),
            use_batch_norm=bool(raw["use_batch_norm"]),
        )


def _make_activation(name: ActivationName) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    return nn.LeakyReLU(negative_slope=0.01)


class DiabetesMLP(nn.Module):
    """Perceptron multicouche pour la prédiction du diabète (retourne des logits bruts)."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        in_dim = config.input_dim
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if config.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(_make_activation(config.activation))
            if config.dropout > 0.0:
                layers.append(nn.Dropout(p=config.dropout))
            in_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialisation gaussienne adaptée : Kaiming/He sur couches cachées, Xavier en sortie."""
        nonlinearity: Literal["relu", "leaky_relu"] = self.config.activation
        slope = 0.01 if nonlinearity == "leaky_relu" else 0.0

        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, a=slope, nonlinearity=nonlinearity)
                nn.init.zeros_(module.bias)

        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Passe avant retournant un vecteur de logits de forme (batch_size,)."""
        features = self.backbone(x)
        return self.head(features).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Retourne le nombre total de paramètres entraînables du modèle."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def predict_probabilities(
    model: DiabetesMLP,
    features: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Inférence pure (sans gradient ni Dropout) retournant des probabilités dans ]0, 1[."""
    model.eval()
    # copy=True évite l'avertissement PyTorch sur les tableaux NumPy en lecture seule.
    tensor_x = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
    with torch.inference_mode():
        logits = model(tensor_x).cpu().numpy().astype(np.float32, copy=False)
    return logits_to_probs(logits)


def save_model_artifacts(
    model: DiabetesMLP,
    weights_path: Path,
    metadata_path: Path,
    threshold: float,
) -> None:
    """Sauvegarde séparément les poids (state_dict) et les métadonnées (JSON)."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)

    payload = {
        "mlp_config": model.config.to_dict(),
        "threshold": float(threshold),
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_model_artifacts(
    weights_path: Path,
    metadata_path: Path,
) -> tuple[DiabetesMLP, float]:
    """Recharge le modèle en mode eval avec weights_only=True (sécurité)."""
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = MLPConfig.from_dict(raw["mlp_config"])
    threshold = float(raw["threshold"])

    model = DiabetesMLP(config)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, threshold
