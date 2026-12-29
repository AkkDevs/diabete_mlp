# Architecture du PMC (`DiabetesMLP`) et flux de données

Ce schéma illustre le fonctionnement complet du Perceptron Multicouche (PMC) relié aux modules Python du package `diabete_mlp`.

```mermaid
flowchart TD
    CSV["CSV brut (100 000 lignes)"] --> LOAD["load_unique_records — preprocessing.py (96 146 lignes uniques)"]
    CFG["ProjectConfig — config.py (.env fail-fast)"] --> SPLIT
    LOAD --> SPLIT["split_records — preprocessing.py (Train 67 302 | Val 14 422 | Test 14 422)"]

    SPLIT -->|"Train uniquement"| FIT["fit_preprocessor (μ_train, σ_train)"]
    FIT --> STATE["PreprocessorState immuable (JSON)"]
    STATE --> TRANS["transform_inputs — PatientInput vers matrice X (N, 15) float32"]

    TRANS -->|"Entraînement / Validation"| DL["Batching vectorisé (torch.randperm, batch_size=256)"]
    UI["Streamlit (ClientConfig) -> HTTP POST /predict -> API (APIConfig + PATIENT_INPUT_ADAPTER)"] -->|"PatientInput"| TRANS
    TRANS -->|"Inférence unitaire (API)"| INF_IN["X (1, 15) float32"]

    subgraph PMC["Architecture DiabetesMLP — model.py (1 057 paramètres)"]
        IN["Entrée (15 neurones : 4 Z-score + 2 binaires + 9 One-Hot)"]
        L1["Linear(15, 32) — Kaiming/He normal"]
        A1["Leaky ReLU + Dropout(0.05)"]
        L2["Linear(32, 16) — Kaiming/He normal"]
        A2["Leaky ReLU + Dropout(0.05)"]
        HEAD["head : Linear(16, 1) — Xavier normal + squeeze(-1)"]
        IN --> L1 --> A1 --> L2 --> A2 --> HEAD
    end

    DL -->|"model.train()"| PMC
    INF_IN -->|"model.eval() + inference_mode()"| PMC

    HEAD -->|"Logits z (256,) en Train"| LOSS["BCEWithLogitsLoss(z, y) -> loss.backward() -> AdamW.step()"]
    LOSS -->|"Chaque epoch"| ES["Early Stopping sur val_loss (restaure meilleurs poids)"]
    ES --> THR["find_optimal_threshold sur Val — metrics.py"]
    THR --> TEST["evaluate_mlp_on_test (1 seule fois) -> save_model_artifacts"]

    HEAD -->|"Logit z (1,) en Inférence"| PROB["torch.sigmoid(z) : probabilité p dans ]0, 1["]
    PROB --> DEC{"p ≥ seuil τ ?"}
    DEC -->|"Oui"| POS["Positif (1) + p + Z-scores"]
    DEC -->|"Non"| NEG["Négatif (0) + p + Z-scores"]
```

## Points clés de l'architecture
- **Contrat & Bornes partagés** ([`schema.py`](../src/diabete_mlp/schema.py), [`preprocessing.py`](../src/diabete_mlp/preprocessing.py)) : `PatientInput` (`PATIENT_INPUT_ADAPTER`) et `CLINICAL_BOUNDS` valident le CSV et l'API (Streamlit appliquant en plus des bornes resserrées et des sélections `st.radio` en français) ; `transform_inputs` garantit le même vecteur `(1, 15)` `float32` entre le notebook et l'API.
- **Configurations découplées (fail-fast)** ([`config.py`](../src/diabete_mlp/config.py)) : `APIConfig` (conteneur Docker), `ClientConfig` (Streamlit) et `ProjectConfig` (entraînement) chargent uniquement leurs variables `.env` obligatoires.
- **Séparation Train / Validation / Test** ([`train.py`](../src/diabete_mlp/train.py), [`model.py`](../src/diabete_mlp/model.py)) : `train_mlp` n'évalue que sur la Validation (`Early Stopping`), puis `evaluate_mlp_on_test` évalue le jeu de Test **une seule fois** sur le modèle final ; `predict_probabilities` passe en `model.eval()` + `torch.inference_mode()`.
- **Évaluation, Visualisation & Interprétabilité** ([`metrics.py`](../src/diabete_mlp/metrics.py), [`plots.py`](../src/diabete_mlp/plots.py), [`interpretation.py`](../src/diabete_mlp/interpretation.py)) : `ConfusionMatrixDisplay` / `PrecisionRecallDisplay` natifs, permutation groupée par variable métier, écarts Z-score et métadonnées `MappingProxyType` immuables.
- **Déploiement & Qualité** ([`api/main.py`](../api/main.py), [`app/streamlit_app.py`](../app/streamlit_app.py), [`tests/`](../tests/), [`pyproject.toml`](../pyproject.toml), [`.dockerignore`](../.dockerignore)) : client Streamlit HTTP découplé de l'API HTTP, vérifié par `pytest` (`12/12`) et `mypy --strict` (`0` erreur sur `15` fichiers). Voir aussi [CODE_REFERENCE.md](CODE_REFERENCE.md) et [DEPLOYMENT.md](DEPLOYMENT.md).
