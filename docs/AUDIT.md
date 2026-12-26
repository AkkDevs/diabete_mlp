# Audit technique du code — Projet Diabete_MLP

Audit réalisé sur `src/diabete_mlp/` avant l'étape de visualisation et de rédaction du notebook, selon 4 axes : duplications, style fonctionnel/déclaratif/immuabilité, réinventions d'API natives (PyTorch / Anaconda / Python 3.13) et goulots d'étranglement algorithmiques.

---

## 1. Duplications de code identifiées

| Localisation | Nature de la duplication | Correction prévue |
| :--- | :--- | :--- |
| `src/diabete_mlp/train.py` (L139–149 et L169–179) | Calcul répété de `find_optimal_threshold` + `compute_binary_metrics` (Validation puis Test) dans `train_mlp` et `train_logistic_baseline`. | Extraire un helper pur `_evaluate_val_and_test(...)`. |
| `src/diabete_mlp/preprocessing.py` (L148–157) | Encodage One-Hot répété à l'identique pour `gender` et `smoking_history`. | Factoriser dans `_one_hot_encode(values, categories)`. |
| `src/diabete_mlp/train.py` (L75–78) | Conversion `torch.from_numpy(np.array(..., dtype=np.float32, copy=True))` répétée 4 fois. | Factoriser dans `_to_writable_float_tensor(...)`. |
| `src/diabete_mlp/preprocessing.py` (L169–178) | Extraction séparée des `inputs` et `targets` répétée 3 fois pour `train_rec`, `val_rec`, `test_rec`. | Factoriser dans `_unpack_records(...)`. |

---

## 2. Violations du style fonctionnel, déclaratif et de l'immuabilité

- **`src/diabete_mlp/preprocessing.py` (L148–157)** : allocation de matrices `np.zeros(...)` mutées en place par des boucles `for` impératives (`gender_ohe[row_idx, ...] = 1.0`). Remplaçable par une comparaison vectorisée déclarative : `(values[:, None] == cats).astype(np.float32)`.
- **`src/diabete_mlp/model.py` (L54–63)** : construction des couches dans `DiabetesMLP.__init__` via liste mutable + `.append(...)`. Remplaçable par un helper pur `_build_hidden_block(...)` combiné avec `itertools.chain.from_iterable`.
- **`src/diabete_mlp/model.py` (L22–40)** : `MLPConfig.to_dict()` retourne `dict[str, object]` et `from_dict()` utilise des `cast(...)` manuels. Remplaçable par un `TypedDict` dédié `MLPConfigDict`.

---

## 3. Réinventions par rapport à PyTorch / Anaconda / Python 3.13

- **`logits_to_probs` (`src/diabete_mlp/metrics.py`, L31–34)** : réimplémentation manuelle de la sigmoïde (`np.clip` + `1 / (1 + np.exp(-clipped))`), alors que :
  - **`torch.sigmoid`** existe nativement dans PyTorch (utilisable directement dans `predict_probabilities` avant `.numpy()`).
  - **`scipy.special.expit`** existe nativement en C dans SciPy (installé dans Anaconda).
- **One-Hot & Z-score (`src/diabete_mlp/preprocessing.py`)** : `scikit-learn` propose `StandardScaler` + `OneHotEncoder` + `ColumnTransformer`. Ici, le `PreprocessorState` léger est conservé **volontairement** pour éviter `pickle` (sérialisation JSON pure) et ne pas embarquer `scikit-learn` dans l'image Docker de l'API (sobriété).

---

## 4. Analyse algorithmique et goulots d'étranglement

1. **Goulot majeur — `DataLoader(TensorDataset)` sur CPU (`src/diabete_mlp/train.py`, L81–86)** :
   - Sur 67 302 lignes déjà entièrement en RAM, `DataLoader` appelle `TensorDataset.__getitem__(i)` 67 302 fois en Python pur à chaque *epoch* puis ré-empile les 256 tenseurs via `default_collate`.
   - **Optimisation** : générer une permutation `perm = torch.randperm(n, generator=generator)` par *epoch* et découper directement le tenseur contigu par tranches (`x_train_t[perm[i:i+batch_size]]`), 100 % déterministe et sans surcharge Python.
2. **Double passe avant en validation par *epoch* (`src/diabete_mlp/train.py`, L118–121)** :
   - `_evaluate_loss` puis `predict_probabilities` exécutent deux fois `model(x_val)` par *epoch* (avec copie NumPy inutile et calcul complet de `roc_auc_score` / `confusion_matrix` non utilisés dans la boucle).
   - **Optimisation** : une seule passe `val_logits = model(x_val_t)` sous `torch.inference_mode()` fournissant à la fois `val_loss` et `average_precision_score`.
3. **Boucles Python dans `transform_inputs` (`src/diabete_mlp/preprocessing.py`, L148–157)** :
   - 2 boucles de 67 302 itérations pour le One-Hot, remplaçables par vectorisation NumPy en C.
4. **Points déjà optimaux** :
   - `load_unique_records` : streaming $O(N)$ via `csv.DictReader` + `dict.fromkeys` (~0,3 s).
   - `find_optimal_threshold` : $O(N \log N)$ sur 14 422 valeurs (< 5 ms).
   - Inférence unitaire (`N = 1`) : < 0,1 ms sur 3 137 paramètres.

---

## 5. Statut après refactoring (`b1e740a`)

- **Toutes les corrections ci-dessus ont été appliquées** : factorisation (`_evaluate_val_and_test`, `_one_hot_encode`, `_to_writable_float_tensor`, `_unpack_records`), typage strict (`MLPConfigDict`), construction déclarative (`itertools.chain.from_iterable`), `scipy.special.expit` / `torch.sigmoid` natifs, batching vectorisé `torch.randperm` et passe unique en validation.
- **Mesure observée** (`MLP-M (64, 32)`, `44` epochs, `best_epoch=36`) : Prétraitement `3,31 s` | Baseline `0,35 s` | Entraînement MLP `41,27 s` (~`0,94 s/epoch` sur CPU), `Val PR-AUC = 0.8706`, `F1 = 0.7970`.

---

## 6. Statut après audit qualité final (`DEC-020`)

- **Isolation & Contrats** : `train_mlp` n'évalue plus le jeu de Test (`evaluate_mlp_on_test` dédié en fin de notebook) ; `PATIENT_INPUT_ADAPTER` (`schema.py`) unifie la validation du CSV et de l'API sans duplication (`PredictRequest` et `cast` supprimés).
- **Nettoyage & Sobriété** : suppression de `pos_weight`, `scipy` (`requirements.txt`), des catégories redondantes de `preprocessor.json` et du doublon de seuil dans `interpretation.json` ; ajout de `.dockerignore` (contexte Docker ramené de `134 Ko` à `1,89 Ko`).
- **Vérification automatisée** : `mypy --strict` (`0` erreur sur `15` fichiers) et `pytest` (`12/12` tests passés en `3,22 s`).
