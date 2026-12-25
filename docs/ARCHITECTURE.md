# Architecture du PMC (`DiabetesMLP`) et flux de données

Ce schéma illustre le fonctionnement complet du Perceptron Multicouche (PMC) relié aux modules Python du package `diabete_mlp`.

```mermaid
flowchart TD
    CSV["CSV brut (100 000 lignes)"] --> LOAD["load_unique_records — preprocessing.py (96 146 lignes uniques)"]
    CFG["ProjectConfig — config.py (pydantic-settings .env)"] --> SPLIT
    LOAD --> SPLIT["split_records — preprocessing.py (Train 67 302 | Val 14 422 | Test 14 422)"]

    SPLIT -->|"Train uniquement"| FIT["fit_preprocessor (mu_train, sigma_train)"]
    FIT --> STATE["PreprocessorState immuable (JSON)"]
    STATE --> TRANS["transform_inputs — PatientInput vers matrice X (N, 15) float32"]

    TRANS -->|"Entraînement / Évaluation"| DL["Batching vectorisé (torch.randperm, batch_size=256)"]
    TRANS -->|"Inférence unitaire (API)"| INF_IN["X (1, 15) float32"]

    subgraph PMC["Architecture DiabetesMLP — model.py (1 057 paramètres)"]
        IN["Entrée (15 neurones : 4 Z-score + 2 binaires + 9 One-Hot)"]
        L1["Linear(15, 32) — Kaiming/He normal"]
        A1["LeakyReLU + Dropout(0.05)"]
        L2["Linear(32, 16) — Kaiming/He normal"]
        A2["LeakyReLU + Dropout(0.05)"]
        HEAD["head : Linear(16, 1) — Xavier normal + squeeze(-1)"]
        IN --> L1 --> A1 --> L2 --> A2 --> HEAD
    end

    DL -->|"model.train()"| PMC
    INF_IN -->|"model.eval() + inference_mode()"| PMC

    HEAD -->|"Logits z (256,) en Train"| LOSS["BCEWithLogitsLoss(z, y) -> loss.backward() -> AdamW.step()"]
    LOSS -->|"Chaque epoch"| ES["Early Stopping sur val_loss (restaure meilleurs poids)"]
    ES --> THR["find_optimal_threshold sur Val — metrics.py"]
    THR --> SAVE["save_model_artifacts (state_dict .pt + JSON)"]

    HEAD -->|"Logit z (1,) en Inférence"| PROB["torch.sigmoid(z) : probabilité p dans ]0, 1["]
    PROB --> DEC{"p >= seuil tau ?"}
    DEC -->|"Oui"| POS["Positif (1) + p + Z-scores"]
    DEC -->|"Non"| NEG["Négatif (0) + p + Z-scores"]
```

## Points clés de l'architecture
- **Contrat & Prétraitement partagés** (`src/diabete_mlp/schema.py`, `src/diabete_mlp/preprocessing.py`) : garantissent que le notebook et l'API produisent exactement le même vecteur `(1, 15)` en `float32`.
- **Séparation Train / Inférence** (`src/diabete_mlp/train.py`, `src/diabete_mlp/model.py`) : `train_mlp` active `Dropout` et la rétropropagation (`loss.backward()`), tandis que `predict_probabilities` passe en `model.eval()` + `torch.inference_mode()`.
- **Évaluation & Inférence** (`src/diabete_mlp/metrics.py`, `src/diabete_mlp/interpretation.py`) : `predict_probabilities` applique `torch.sigmoid` sur le logit final ; `metrics.py` calibre le seuil optimal $\tau$ sur Validation, et `interpretation.py` fournit les écarts Z-score et la permutation groupée.
