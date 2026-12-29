# Documentation technique exhaustive du code source — `Diabete_MLP`

Ce document décrit en détail l'architecture logicielle, les contrats de types, les invariants, les fonctions, les classes et les points d'entrée de l'ensemble du dépôt.

---

## 1. Vue d'ensemble et graphe des dépendances

```mermaid
flowchart LR
    SCHEMA["schema.py (Contrat & Bornes)"] --> PREP["preprocessing.py"]
    SCHEMA --> MODEL["model.py"]
    SCHEMA --> INTERP["interpretation.py"]
    SCHEMA --> API["api/main.py"]
    SCHEMA --> APP["app/streamlit_app.py"]

    CFG["config.py (.env fail-fast)"] --> PREP
    CFG --> TRAIN["train.py"]
    CFG --> API
    CFG --> APP

    PREP --> TRAIN
    PREP --> INTERP
    PREP --> API

    METRICS["metrics.py"] --> TRAIN
    METRICS --> PLOTS["plots.py"]
    METRICS -.->|"import paresseux (hors API)"| INTERP

    MODEL --> TRAIN
    MODEL --> INTERP
    MODEL --> API

    TRAIN --> PLOTS
```

### Principes transverses respectés
- **Python 3.13 & `mypy --strict`** : zéro `Any` dans les interfaces publiques, `TypedDict` pour toute désérialisation JSON, `Literal`, `Final`, `Self` et alias `type`.
- **Immuabilité** : `@dataclass(frozen=True, slots=True)`, `BaseModel(frozen=True)`, `MappingProxyType`, `tuple`, et tableaux NumPy verrouillés (`setflags(write=False)`).
- **Sobriété des dépendances** : les imports `scikit-learn` sont isolés hors du chemin d'inférence (`split_records`, `metrics.py`, `train.py`, `plots.py`) afin que le conteneur Docker de l'API tourne sans `scikit-learn` ni `matplotlib`.

---

## 2. Package métier `src/diabete_mlp/`

### 2.1. `src/diabete_mlp/__init__.py`
Marqueur de package volontairement minimal (aucun ré-export de sous-module) afin d'éviter qu'un import léger (ex. `diabete_mlp.schema` dans Streamlit) ne charge inutilement `torch` ou `matplotlib`.

---

### 2.2. `src/diabete_mlp/schema.py` — Contrat unique et bornes cliniques
Centralise la définition des variables et la validation runtime partagée entre le parsing CSV, l'API et Streamlit.

- **Alias de types** :
  - `type Gender = Literal["Female", "Male", "Other"]`
  - `type SmokingHistory = Literal["No Info", "never", "former", "current", "not current", "ever"]`
  - `type BinaryFlag = Literal[0, 1]`
- **Constantes (`Final`)** :
  - `NUMERIC_FEATURES` : `("age", "bmi", "HbA1c_level", "blood_glucose_level")`
  - `BINARY_FEATURES` : `("hypertension", "heart_disease")`
  - `TARGET_COLUMN` : `"diabetes"`
  - `GENDER_CATEGORIES`, `SMOKING_CATEGORIES` : tuples ordonnés des modalités valides.
  - `ENGINEERED_FEATURE_NAMES` : tuple exact des **15 colonnes** après prétraitement (`4` numériques + `2` binaires + `3` One-Hot genre + `6` One-Hot tabac).
- **`ClinicalBounds` (`@dataclass(frozen=True, slots=True)`) & `CLINICAL_BOUNDS`** :
  - `age`: `[0.08, 120.0]`, `bmi`: `[5.0, 120.0]`, `HbA1c_level`: `[2.0, 20.0]`, `blood_glucose_level`: `[30.0, 600.0]`.
- **`PatientInput`** (`@with_config(ConfigDict(extra="forbid"))`, `@dataclass(frozen=True, slots=True)`) :
  - Représente une observation patient brute, immuable et validée par Pydantic (`Annotated[float, Field(ge=..., le=...)]`), interdisant tout champ inconnu ou `null`.
- **Validateurs** :
  - `PATIENT_INPUT_ADAPTER: Final[TypeAdapter[PatientInput]]` : valide à la fois les lignes du CSV et les requêtes JSON de `POST /predict`.
  - `parse_binary_flag(value: int) -> BinaryFlag` : valide strictement `0` ou `1` (lève `ValueError` sinon).

---

### 2.3. `src/diabete_mlp/config.py` — Configuration stricte *fail-fast*
Charge les variables `DIABETE_*` depuis `.env` et `os.environ` (priorité à `os.environ`), sans aucune valeur par défaut cachée.

- **`_ENV_PREFIX: Final[str] = "DIABETE_"`**
- **`_read_env_dict(env_file: Path | None) -> dict[str, str]`** : lit `.env` via `dotenv.dotenv_values`, filtre par préfixe, puis fusionne de manière déclarative (`from_file | from_env`).
- **Hiérarchie de modèles Pydantic (`frozen=True`)** :
  1. **`APIConfig`** (utilisée par `api/main.py` et Docker) :
     - Champs : `models_dir`, `weights_filename`, `meta_filename`, `preprocessor_filename`, `interpretation_filename`.
     - Propriétés : `weights_path`, `meta_path`, `preprocessor_path`, `interpretation_path`.
  2. **`ClientConfig`** (utilisée par `app/streamlit_app.py`) :
     - Champs : `api_url`, `api_timeout (> 0)`.
  3. **`ProjectConfig(APIConfig, ClientConfig)`** (utilisée pour l'entraînement et le notebook) :
     - Ajoute : `random_state`, `data_path`, `train_ratio`, `val_ratio`, `test_ratio` (validateur `_check_split_ratios_sum` imposant somme `= 1.0` à `1e-6` près), `batch_size`, `max_epochs`, `learning_rate`, `weight_decay`, `patience`, `min_recall`.
     - Méthode `resolved_for_root(self, root: Path) -> Self` : résout `data_path` et `models_dir` s'ils sont relatifs (pratique depuis `notebooks/`).
- **Fonctions de chargement** : `load_api_config(...)`, `load_client_config(...)`, `load_config(...)` (lèvent `ValidationError` si la moindre variable requise manque).

---

### 2.4. `src/diabete_mlp/preprocessing.py` — Chargement, split et prétraitement pur
- **Alias** : `LabeledRecord = tuple[PatientInput, BinaryFlag]`, `Float32Matrix = NDArray[np.float32]`, `Int64Vector = NDArray[np.int64]`.
- **`PreprocessorStateDict` (`TypedDict`)** & **`PreprocessorState` (`@dataclass(frozen=True, slots=True)`)** :
  - Stocke `numeric_means`, `numeric_stds` et `feature_names` (défaut `ENGINEERED_FEATURE_NAMES`).
  - `to_json(path)` / `from_json(path)` : sérialisation JSON sans `pickle`, avec vérification que `feature_names == ENGINEERED_FEATURE_NAMES`.
- **`DatasetSplits` (`@dataclass(frozen=True, slots=True)`)** : regroupe `x_train, y_train, x_val, y_val, x_test, y_test` (tous en lecture seule `writeable=False`) et `preprocessor`.
- **Fonctions** :
  - `_parse_row(row)` : valide chaque ligne CSV via `PATIENT_INPUT_ADAPTER` et `parse_binary_flag`.
  - `load_unique_records(csv_path: Path) -> tuple[LabeledRecord, ...]` : lecture streaming via `csv.DictReader` et déduplication déterministe via `dict.fromkeys`.
  - `split_records(records, config)` : import local de `sklearn.model_selection.train_test_split`, double découpage stratifié (`70 / 15 / 15`) avec `config.random_state`.
  - `_extract_numeric_matrix`, `_one_hot_encode` (vectorisé NumPy sans boucle), `_unpack_records`, `_fit_from_numeric` (fail-fast `ValueError` si `std == 0.0`), `_transform_with_numeric`.
  - `fit_preprocessor(train_inputs)` : calcule $\mu$ et $\sigma$ en `float64` sur le Train uniquement (lève `ValueError` si vide ou écart-type nul).
  - `transform_inputs(inputs, state)` : applique $(x - \mu)/\sigma$, conserve les binaires et génère le One-Hot en matrice `float32` non modifiable (`ValueError` si `inputs` vide).
  - `prepare_datasets(config)` : chaîne complète sans double extraction de la matrice numérique du Train.

---

### 2.5. `src/diabete_mlp/metrics.py` — Métriques binaires et seuillage
- **Alias** : `Float32Array = NDArray[np.float32]`, `Int64Array = NDArray[np.int64]`.
- **`BinaryMetrics` (`@dataclass(frozen=True, slots=True)`)** : `threshold`, `recall`, `precision`, `f1`, `roc_auc`, `pr_auc`, `accuracy`, `tp`, `fp`, `fn`, `tn`.
- **`compute_pr_auc(y_true, y_probs) -> float`** : `average_precision_score` (suivi léger par *epoch*).
- **`compute_binary_metrics(y_true, y_probs, threshold) -> BinaryMetrics`** : calcule toutes les métriques et la matrice de confusion pour un seuil explicite.
- **`find_optimal_threshold(y_true, y_probs, min_recall=0.0) -> float`** : valide `0.0 <= min_recall <= 1.0`, puis choisit sur `precision_recall_curve` le seuil maximisant le F1 sous contrainte `recall >= min_recall`.

---

### 2.6. `src/diabete_mlp/model.py` — Architecture PMC PyTorch et sérialisation
- **Types** : `ActivationName = Literal["relu", "leaky_relu"]`, `MLPConfigDict`, `ModelMetadataDict`.
- **`MLPConfig` (`@dataclass(frozen=True, slots=True)`)** :
  - Champs obligatoires : `hidden_dims`, `activation`, `dropout` (+ `input_dim=15`, `use_batch_norm=False`).
  - `__post_init__` : valide `input_dim > 0`, `hidden_dims` non vide avec dimensions `> 0`, et `0.0 <= dropout < 1.0`.
  - `to_dict()` / `from_dict()`.
- **Construction** : `_make_activation(name)` (`nn.ReLU()` ou `nn.LeakyReLU(0.01)`), `_build_hidden_block(in_dim, out_dim, config)` (retourne un tuple `Linear -> [BatchNorm1d] -> Activation -> [Dropout]`).
- **`DiabetesMLP(nn.Module)`** :
  - Assemble `self.backbone = nn.Sequential(*blocks)` de façon déclarative via `itertools.chain.from_iterable`, suivi de `self.head = nn.Linear(config.hidden_dims[-1], 1)`.
  - `_init_weights()` : `kaiming_normal_` sur les couches cachées, `xavier_normal_` sur `head`, `zeros_` sur tous les biais.
  - `forward(x)` : retourne un vecteur de logits `(batch_size,)` via `.squeeze(-1)`.
- **Utilitaires** :
  - `count_parameters(model)` : somme des `param.numel()` entraînables.
  - `_as_cpu_tensor(features)` : évite une copie si le tableau NumPy est déjà `float32` contigu et modifiable.
  - `predict_probabilities(model, features)` : `model.eval()` + `torch.inference_mode()` + `torch.sigmoid`.
  - `save_model_artifacts(...)` : écrit `state_dict` (`.pt`) et `ModelMetadataDict` (`model_meta.json`, source unique du seuil).
  - `load_model_artifacts(...)` : recharge en `eval()` avec `map_location="cpu"` et `weights_only=True`.

---

### 2.7. `src/diabete_mlp/train.py` — Entraînement, Early Stopping, Test et Baseline
- **`TrainingConfig` (`@dataclass(frozen=True, slots=True)`)** :
  - Champs : `batch_size`, `max_epochs`, `learning_rate`, `weight_decay`, `patience`, `min_recall_for_threshold`.
  - `__post_init__` valide strictement les bornes ; `from_project_config(config, *, max_epochs=None, patience=None)` instancie depuis `.env`.
- **`TrainingResult`** : `model`, `best_epoch`, `optimal_threshold`, `train_losses`, `val_losses`, `val_pr_aucs`, `val_metrics` (strictement sur Validation).
- **`BaselineResult`** : `optimal_threshold`, `val_metrics`, `test_probs` (`writeable=False`), `test_metrics`.
- **Fonctions** :
  - `_to_writable_float_tensor(array)` : copie propre pour tenseurs PyTorch depuis matrices immuables.
  - `_evaluate_epoch_val(...)` : passe avant unique sous `torch.inference_mode()` calculant `val_loss` et `val_pr_auc`.
  - `train_mlp(splits, mlp_config, train_config, random_state) -> TrainingResult` : batching vectorisé par `torch.randperm`, boucle par mini-batch (`optimizer.zero_grad()` → passe avant `model(x_batch)` → `BCEWithLogitsLoss` → `loss.backward()` pour la rétropropagation du gradient → `optimizer.step()` sous `AdamW`), *Early Stopping* sur `val_loss` (seuil `1e-5`), restauration des meilleurs poids, calibration du seuil sur Validation. **Ne touche jamais au jeu de Test.**
  - `evaluate_mlp_on_test(model, splits, threshold)` : évaluation finale unique sur le jeu de Test.
  - `train_logistic_baseline(splits, random_state, min_recall_for_threshold=0.0)` : `LogisticRegression(max_iter=1000)` de référence.

---

### 2.8. `src/diabete_mlp/interpretation.py` — Interprétabilité globale et locale
- **`InterpretationDict` (`TypedDict`)** & **`InterpretationMetadata` (`@dataclass(frozen=True, slots=True)`)** :
  - Champs immuables : `target_labels: Mapping[str, str]` (`MappingProxyType`), `test_metrics: Mapping[str, float]` (`MappingProxyType`), `permutation_importances: tuple[tuple[str, float], ...]`.
  - `to_json(path)` / `from_json(path)`.
- **Permutation groupée pure** :
  - `_with_permuted_columns(x_val, col_indices, perm)` : retourne une copie avec uniquement le groupe permuté (aucune mutation d'état partagé).
  - `_logical_feature_name(col_name)` : regroupe `gender_*` → `"gender"` et `smoking_*` → `"smoking_history"`.
  - `_compute_group_importances(...)` & `compute_grouped_permutation_importance(...)` : utilise `itertools.groupby` et un import local de `compute_pr_auc` (l'API reste ainsi sans `scikit-learn`). Pour chaque variable métier, une même permutation aléatoire des lignes est appliquée simultanément à tout son groupe de colonnes (préservant la cohérence de l'encodage One-Hot), et l'importance correspond à la baisse moyenne `baseline_pr_auc - permuted_pr_auc` sur `n_repeats = 3` tirages.
- **`build_interpretation_metadata(test_metrics, permutation_importances)`** : extrait les champs via `dataclasses.fields` (zéro `Any`).
- **`compute_numeric_zscores(patient, state)`** : retourne `(nom, valeur_brute, ecart_z)` pour les 4 variables numériques.

---

### 2.9. `src/diabete_mlp/plots.py` — Visualisations pures Matplotlib / scikit-learn
Toutes les fonctions utilisent l'interface orientée objet (`fig, ax = plt.subplots(...)`) sans état global caché :
- `plot_target_distribution(y)`
- `plot_numeric_distributions(features, y)`
- `plot_smoking_mnar_analysis(categories, mean_ages, diabetes_rates_pct)`
- `plot_learning_curves(result, title=...)` (courbes perte BCE + PR-AUC Validation avec repère `best_epoch`)
- `plot_pr_curves(y_true, baseline_probs, mlp_probs, baseline_metrics, mlp_metrics)` (via `PrecisionRecallDisplay.from_predictions(..., curve_kwargs=...)`)
- `plot_confusion_matrix(metrics, title=...)` (via `ConfusionMatrixDisplay`)
- `plot_permutation_importance(importances)`

---

## 3. Services et points d'entrée (`api/`, `app/`, `notebooks/`)

### 3.1. `api/main.py` — API HTTP asynchrone (`Starlette` + `Uvicorn` + `Pydantic`)
- **`ZScoreItem` & `PredictResponse`** (`BaseModel`, `frozen=True`).
- **`ModelBundle` (`@dataclass(frozen=True, slots=True)`)** : chargé **une seule fois** au démarrage dans `lifespan` via `load_api_config()` (`diabetes_mlp.pt`, `model_meta.json`, `preprocessor.json`, `interpretation.json`).
- **Routes** :
  - `GET /health` → `{"status": "ok", "threshold": ..., "test_metrics": ...}`.
  - `POST /predict` → valide le corps JSON via `PATIENT_INPUT_ADAPTER.validate_python(payload)` (`422` si invalide, `400` si JSON malformé), exécute `transform_inputs` → `predict_probabilities` → `compute_numeric_zscores`, et retourne `PredictResponse`.

### 3.2. `app/streamlit_app.py` — Interface web Streamlit
- Charge `API_URL` et `API_TIMEOUT` via `load_client_config()`.
- Formulaire `st.form("patient_form")` localisé en français : sélections pures `st.radio` sans saisie clavier pour `Sexe` (`Femme` / `Homme`), `Hypertension`, `Maladie cardiaque` et `Historique tabagique` (`SMOKING_CATEGORIES`), et `st.number_input` avec bornes resserrées (`Âge` 1–100, `IMC` 10–70, `HbA1c` 3,5–15, `Glycémie` 50–400).
- Envoie une requête HTTP `POST /predict` via `httpx.Client(timeout=API_TIMEOUT)`, puis affiche la probabilité estimée (%), une barre de progression, la classification binaire au seuil $\tau$ et un avertissement non diagnostique.

### 3.3. `notebooks/diabete_mlp.ipynb`
Notebook expérimental autonome structuré en **6 étapes** :
1. **Étape 1** : Exploration des données, audit des 8 variables (numériques, binaires, catégorielles) et analyse MNAR de `smoking_history = "No Info"`.
2. **Étape 2** : Prétraitement anti-fuite (split stratifié `70/15/15`, Z-score sur Train, One-Hot `15` colonnes) et protocole d'évaluation (`PR-AUC` principale).
3. **Étape 3** : Expérimentation PMC (Phases 1–3), robustesse multi-graines (`42, 123, 2025`), courbes d'apprentissage et calibration du seuil $\tau$ sur validation.
4. **Étape 4** : Évaluation unique sur Test (régression logistique vs PMC retenu), ablation `"No Info"` sur validation et importance par permutation groupée.
5. **Étape 5** : Sauvegarde des artefacts dans `models/` et test de rechargement à $10^{-7}$ près.
6. **Étape 6** : Inférence de référence locale sur profils patients types (négatif, intermédiaire, positif).

---

## 4. Tests, Typage strict, Docker et Configuration

- **`pyproject.toml`** : configure `pytest` (`pythonpath = ["src", "."]`, `testpaths = ["tests"]`) et `mypy` (`python_version = "3.13"`, `strict = true`, `explicit_package_bases = true`).
- **`tests/` (`12` tests)** :
  - `tests/test_config.py` (`3` tests) : *fail-fast* sur `.env` absent, somme des ratios $\ne 1$, chargement indépendant `APIConfig` / `ClientConfig`.
  - `tests/test_preprocessing.py` (`4` tests) : déduplication déterministe, rejet d'une ligne CSV invalide (`ValidationError`), erreur sur écart-type nul, immuabilité `writeable=False` et round-trip JSON.
  - `tests/test_model_and_metrics.py` (`3` tests) : validation `MLPConfig`, sauvegarde/rechargement exact (`1 057` params, tolérance `1e-7`), exactitude métriques et validation `min_recall`.
  - `tests/test_api.py` (`2` tests) : intégration `GET /health` + `POST /predict` + cohérence avec `predict_probabilities` via `httpx.ASGITransport`, rejet `422` et `400`.
- **`Dockerfile` & `.dockerignore`** : base `python:3.13-slim`, installation sobre (`requirements-api.txt` : `numpy`, `torch==2.16.0+cpu`, `starlette`, `uvicorn`, `pydantic`, `python-dotenv`), exclusion des caches/données via `.dockerignore`, utilisateur non-root `appuser`, écoute `0.0.0.0:8000`.
- **`.env.example`** : modèle des 18 variables `DIABETE_*` obligatoires.
