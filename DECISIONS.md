# Journal des décisions (Decision Log) — Projet Diabete_MLP

Ce fichier trace chronologiquement les choix techniques, méthodologiques et architecturaux du projet, avec leur contexte, leurs alternatives et leurs justifications (utile pour le rapport technique et la soutenance).

---

## DEC-001 — Standards de développement Python (Typage fort, fonctionnel, immuabilité, sobriété)
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Contexte** : Le projet est évalué notamment sur la qualité du code, la lisibilité, la reproductibilité et l'architecture logicielle (grille de notation du sujet).
- **Décision** : Adopter un code Python 3.13 fortement typé, rédigé en style fonctionnel et déclaratif avec structures immuables (`@dataclass(frozen=True, slots=True)`, `tuple`, `frozenset`, `NamedTuple`, `MappingProxyType`), en privilégiant la bibliothèque standard et les paquets déjà présents dans l'environnement Anaconda.
- **Justification** :
  - Réduit les bugs liés aux effets de bord et aux mutations cachées (notamment critique pour éviter les fuites de données lors du prétraitement).
  - Rend les contrats d'entrée/sortie explicites entre le pipeline d'entraînement, la sauvegarde des artefacts et l'API de prédiction.
  - Limite le poids des dépendances et facilite la conteneurisation Docker.
- **Référence** : [AGENTS.md](AGENTS.md)

---

## DEC-002 — Choix du framework MLP : PyTorch (CPU-only)
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Alternatives considérées** :
  1. **MLP "maison" en NumPy/SciPy** : très pur fonctionnellement et ultra-léger, mais réinvente la rétropropagation/optimisation et présente un risque de non-conformité stricte vis-à-vis de l'énoncé qui demande TensorFlow/Keras ou PyTorch.
  2. **TensorFlow / Keras** : conforme à l'énoncé, mais plus lourd en dépendances/Docker et moins adapté au typage strict et au style fonctionnel en Python 3.13.
  3. **PyTorch (CPU-only)** : conforme à l'énoncé, bon support du typage, contrôle fin sur l'architecture, la perte et la boucle d'entraînement, et empreinte raisonnable sans CUDA.
- **Décision** : Utiliser **PyTorch en variante CPU-only** (`--index-url https://download.pytorch.org/whl/cpu`), en isolant la partie impérative/mutable (entraînement, optimiseur) du reste du code fonctionnel et immuable.
- **Justification** :
  - Le jeu de données tabulaire (100 000 lignes, quelques variables) ne nécessite pas de GPU.
  - Garantit que le modèle s'entraîne et s'exécute sur une machine standard et dans un conteneur Docker sobre (~200 Mo pour PyTorch CPU contre >2 Go avec CUDA).

---

## DEC-003 — Traçabilité des décisions et démarche étape par étape
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Décision** : Documenter chaque décision structurante dans `DECISIONS.md` au fil de l'avancement, en justifiant systématiquement le *pourquoi* avant le *comment*.
- **Justification** : Assurer une maîtrise complète du projet de A à Z pour la rédaction du rapport technique et pour la soutenance.

---

## DEC-004 — Suppression des doublons exacts avant le partitionnement
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Constats** : Le dataset brut contient 100 000 lignes dont **3 854 doublons exacts** (96 146 lignes uniques).
- **Décision** : Supprimer les doublons exacts (en conservant une seule occurrence de chaque ligne unique) **avant** le split Train / Validation / Test.
- **Justification** : Éviter qu'une même observation ne se retrouve simultanément dans le jeu d'entraînement et dans les jeux de validation/test, ce qui constituerait une fuite de données et biaiserait l'évaluation à la hausse.

---

## DEC-005 — Conservation de `smoking_history = "No Info"` comme catégorie à part entière
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Constats** : La modalité `"No Info"` représente 35 816 lignes (35,8 % du dataset brut).
- **Alternatives considérées** :
  1. Supprimer les lignes `"No Info"` (perte de 35,8 % des données).
  2. Imputer par le mode (`"never"`), au risque de fausser la réalité clinique.
  3. Conserver `"No Info"` comme modalité explicite dans l'encodage One-Hot.
- **Décision** : Conserver `"No Info"` comme catégorie à part entière (et comparer l'impact en expérimentation si pertinent).
- **Justification** :
  - Préserve l'intégralité des autres variables médicales (`HbA1c_level`, `blood_glucose_level`, `age`, `bmi`).
  - L'audit empirique confirme un mécanisme **MNAR (*Missing Not At Random*)** : la modalité `"No Info"` présente la moyenne d'âge la plus basse (`33.54` ans, médiane `30.0` ans), **36,7 % de mineurs (`< 18` ans)** (contre 9,7 % pour `"never"` et 0,3 % pour `"former"`), et le taux de diabète le plus faible (`4,1 %` contre `9,5 %` pour `"never"` et `17,0 %` pour `"former"`). L'absence d'information porte donc un réel signal démographique et clinique.
  - **Validation expérimentale (`MLP-M (64, 32)` sur Validation)** : conserver `"No Info"` obtient `PR-AUC = 0.8707` (vs `0.8691` si imputé par `"never"`). Sur le sous-ensemble commun hors `"No Info"` ($n = 9\,475$), le modèle entraîné avec `"No Info"` surpasse aussi le modèle entraîné sans (`PR-AUC = 0.8781`, `F1 = 0.7991` vs `0.8765`, `0.7968`).

---

## DEC-006 — Stratégie de prétraitement des variables (One-Hot + Z-score + binaires conservées)
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Décision** :
  - Variables catégorielles nominales (`gender`, `smoking_history`) : **One-Hot Encoding** (catégories connues figées à partir du Train).
  - Variables numériques continues (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) : **Standardisation Z-score** ($x' = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$) ajustée uniquement sur le Train.
  - Variables déjà binaires (`hypertension`, `heart_disease` ∈ `{0, 1}`) : conservées en `0` / `1`.
- **Justification** :
  - Le One-Hot évite d'induire un ordre artificiel entre modalités nominales dans les combinaisons linéaires du MLP.
  - Le Z-score conditionne mieux la descente de gradient et résiste mieux aux valeurs extrêmes (ex. `bmi` jusqu'à `95.69`) qu'un MinMaxScaling.
  - Les variables binaires `0`/`1` sont déjà homogènes avec les colonnes One-Hot.

---

## DEC-007 — Configuration centralisée via `pydantic-settings`
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** : Centraliser les paramètres transverses (`DIABETE_RANDOM_STATE`, `DIABETE_DATA_PATH`, `DIABETE_MODELS_DIR`, ratios de split) dans `ProjectConfig(BaseSettings)` (`pydantic-settings` déjà installé), avec `frozen=True`, `env_prefix="DIABETE_"`, lecture de `.env` et validation de la somme des ratios.
- **Justification** : Évite le hardcoding, la duplication et l'écriture d'un parseur `.env` manuel, tout en garantissant validation de types et immuabilité entre notebook, entraînement et Docker.

---

## DEC-008 — Conception du MLP PyTorch (architecture, perte, activations et régularisation)
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** :
  - **Entrée / Sortie** : `15` neurones en entrée (variables prétraitées) → `1` neurone de sortie produisant un *logit* brut $z \in \mathbb{R}$.
  - **Couches cachées** : architectures compactes en entonnoir (`2` à `3` couches, ex. `32→16`, `64→32`, `128→64→32`) comparées expérimentalement sur la Validation.
  - **Activations cachées** : `ReLU` et `LeakyReLU` ($\alpha = 0.01$) comparées expérimentalement (`GELU` écartée par sobriété sur CPU tabulaire).
  - **Initialisation des paramètres** : gaussienne **Kaiming / He** (`kaiming_normal_`) calibrée pour `ReLU`/`LeakyReLU` sur les couches cachées, **Xavier / Glorot** (`xavier_normal_`) sur la couche de sortie linéaire, et biais initialisés à `0`.
  - **Fonction de perte** : `nn.BCEWithLogitsLoss` (stabilité numérique via *log-sum-exp*) avec évaluation de l'impact de `pos_weight` face au déséquilibre (`8,82 %` de positifs).
  - **Optimiseur & Régularisation** : `AdamW` (`weight_decay`), `Dropout`, `BatchNorm1d` (à comparer) et *Early Stopping* sur la Validation.
- **Justification** : Adapté à un problème tabulaire de ~67 000 observations d'entraînement sans surparamétrage excessif, tout en permettant une comparaison rigoureuse de configurations comme demandé dans le cahier des charges.

---

## DEC-009 — Protocole d'évaluation, métriques adaptées au déséquilibre et baseline
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** :
  - Ne jamais évaluer uniquement à l'**Accuracy** (biaisée à `91,18 %` par la classe majoritaire).
  - Suivre systématiquement : **Rappel (*Recall*)** (prioritaire pour limiter les Faux Négatifs médicaux), **Précision**, **F1-score**, **ROC-AUC** et **PR-AUC (*Average Precision*)**, ainsi que l'optimisation du seuil de décision $\tau$ sur la Validation.
  - Comparer le MLP final à une **baseline linéaire** (Régression Logistique `15 → 1`).
- **Justification** : Dans un dépistage médical déséquilibré, manquer un patient diabétique (FN) est cliniquement critique ; le couple Précision/Rappel et la PR-AUC mesurent fidèlement la qualité réelle des prédictions.

---

## DEC-010 — Bilan expérimental sur Validation (4 MLP vs Baseline) et réajustements
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Parcours & Résultats observés sur Validation** (`max_epochs=50`, `patience=8`, `batch_size=256`, `lr=1e-3`, `weight_decay=1e-4`) :
  - Baseline Régression Logistique (`16` params) : `PR-AUC = 0.7969`, `F1 = 0.7107`, `Rappel = 0.6088`, `Précision = 0.8535`, `seuil = 0.486`
  - `MLP-S (32, 16) ReLU` (`1 057` params, best epoch `48/50`) : `PR-AUC = 0.8700`, `F1 = 0.7974`, `Rappel = 0.6866`, `Précision = 0.9510`, `seuil = 0.385`
  - `MLP-M (64, 32) ReLU` (`3 137` params, best epoch `29/37`) : **`PR-AUC = 0.8707`**, `F1 = 0.7973`, `Rappel = 0.6905`, `Précision = 0.9431`, `seuil = 0.340`
  - `MLP-M (64, 32) LeakyReLU` (`3 137` params, best epoch `38/46`) : `PR-AUC = 0.8699`, `F1 = 0.7972`, `Rappel = 0.6779`, `Précision = 0.9675`, `seuil = 0.364`
  - `MLP-L (128, 64, 32) BN+LeakyReLU` (`12 865` params, best epoch `36/44`) : `PR-AUC = 0.8660`, `F1 = 0.7924`, `Rappel = 0.7062`, `Précision = 0.9026`, `seuil = 0.334`
- **Enseignements tirés** :
  1. Le MLP surpasse nettement la baseline linéaire (`+0.074` de PR-AUC et `+0.087` de F1), confirmant l'existence de relations non linéaires.
  2. Sur 15 variables tabulaires, les architectures compactes (`64→32`, `32→16`) généralisent mieux que `128→64→32` avec BatchNorm (plus sobre et meilleur score).
  3. Le seuil maximisant le F1 se situe autour de `0.34–0.38` (inférieur à `0.50` du fait du déséquilibre), avec une Précision très haute (`~94–97 %`) et un Rappel autour de `~68–69 %`.
- **Réajustements retenus** :
  - Retenir `MLP-M (64, 32)` (et `MLP-S (32, 16)`) comme candidates principales, en écartant les architectures trop larges.
  - Tester dans le notebook l'impact de `pos_weight` et d'une contrainte de Rappel minimal (ex. `min_recall=0.80`) pour le choix du seuil $\tau$ sur Validation avant l'évaluation finale unique sur le jeu de Test.

---

## DEC-011 — Optimisation CPU et suppression des réinventions (`b1e740a`)
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** :
  - Remplacer `DataLoader(TensorDataset)` par un découpage vectorisé par indices (`torch.randperm`) sur tenseurs contigus en RAM.
  - Unifier l'évaluation de validation par *epoch* en une seule passe avant sous `torch.inference_mode()`.
  - Utiliser `scipy.special.expit` et `torch.sigmoid` natifs, et vectoriser l'encodage One-Hot en NumPy sans boucle `for`.
  - Conserver volontairement `PreprocessorState` (JSON pur) plutôt que `ColumnTransformer` + `pickle` pour garder l'image Docker de l'API sobre (sans `scikit-learn`) et indépendante des versions.
- **Justification** : Réduit l'entraînement CPU de `MLP-M` à `~0,94 s/epoch` (`41,27 s` pour `44` epochs) tout en respectant strictement l'immuabilité et la sobriété des dépendances.

---

## DEC-012 — Étude de `pos_weight` et arbitrage Précision / Rappel par seuillage
- **Date** : 2026-12-23
- **Statut** : En arbitrage (compromis à figer avant Test)
- **Résultats observés sur Validation (`MLP-M (64, 32) ReLU`, `14 422` patients dont `1 273` diabétiques)** :
  - **Impact de `pos_weight`** :
    - `pos_weight = None` : `PR-AUC = 0.8706` (seuil F1-max `0.339`, `R = 0.6984`, `P = 0.9280`, `F1 = 0.7970`, `FN = 384`, `FP = 69`)
    - `pos_weight = 3.0` : `PR-AUC = 0.8704` (seuil F1-max `0.605`, `R = 0.6984`, `P = 0.9299`, `F1 = 0.7977`, `FN = 384`, `FP = 67`)
    - `pos_weight = 5.0` : `PR-AUC = 0.8690` (seuil F1-max `0.705`, `R = 0.6842`, `P = 0.9530`, `F1 = 0.7965`, `FN = 402`, `FP = 43`)
  - **Impact du seuil $\tau$ (`pos_weight = None`)** :
    - `min_recall = 0.00` (`τ = 0.339`) : `R = 69,8 %`, `P = 92,8 %`, `F1 = 0.7970`, `FN = 384`, `FP = 69`
    - `min_recall = 0.80` (`τ = 0.210`) : `R = 80,2 %`, `P = 68,6 %`, `F1 = 0.7393`, `FN = 252`, `FP = 468`
    - `min_recall = 0.85` (`τ = 0.152`) : `R = 85,1 %`, `P = 56,9 %`, `F1 = 0.6822`, `FN = 190`, `FP = 819`
- **Enseignements & Analyse critique** :
  1. `pos_weight` n'améliore pas la `PR-AUC` et décale simplement les probabilités vers le haut : **`pos_weight = None`** est retenu pour garder des probabilités bien calibrées.
  2. Le choix entre `τ = 0.339` (`P = 92,8 %`, `R = 69,8 %`) et `τ = 0.210` (`P = 68,6 %`, `R = 80,2 %`) est un **arbitrage métier** : à `τ = 0.210`, près d'1 alerte sur 3 est un Faux Positif (`468 FP`), ce qui peut être jugé insuffisant en Précision ; à l'inverse, à `τ = 0.339`, `384` diabétiques sont manqués (`FN`).
  3. **Piste intermédiaire** : évaluer un point intermédiaire (ex. `min_recall = 0.75`) et/ou restituer dans l'API/Streamlit la **probabilité calibrée** accompagnée d'un niveau de risque (faible / modéré / élevé) plutôt qu'une décision binaire rigide.

---

## DEC-013 — API ASGI (`Starlette + Uvicorn + Pydantic`) et Interface Web (`Streamlit`)
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** :
  - Construire l'API de prédiction avec **`Starlette` + `Uvicorn` + `Pydantic`** (déjà installés dans Anaconda, évitant d'ajouter `fastapi` comme dépendance supplémentaire).
  - Construire l'interface web avec **`Streamlit`** (déjà installé) agissant strictement en client HTTP (`httpx`) vers l'API.
- **Justification** : Respecte l'architecture découplée du cours (`Streamlit → HTTP → API → PyTorch`), la validation stricte des entrées via Pydantic et la sobriété des dépendances dans Docker.

---

## DEC-014 — Évaluation finale sur Test et permutation groupée pour l'interprétabilité
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Résultats finaux observés sur le jeu de Test (`14 422` patients, `MLP-M (64, 32) ReLU`, `pos_weight=None`, seuil `τ = 0.3389`)** :
  - `PR-AUC = 0.8863` | `ROC-AUC = 0.9775` | `F1 = 0.8154` | `Rappel = 0.7311` | `Précision = 0.9217` | `Accuracy = 0.9708` (`VP=930, FP=79, FN=342, VN=13071`).
- **Décision sur l'interprétabilité** : Remplacer la permutation colonne par colonne par `compute_grouped_permutation_importance` (permutation simultanée des groupes One-Hot `gender_*` et `smoking_*`).
- **Justification** : Élimine l'artefact qui gonflait artificiellement les modalités fréquentes (`gender_Female`, `smoking_No Info`) par vecteurs One-Hot incohérents, et restitue la hiérarchie médicale réelle : `HbA1c_level (0.5043) > blood_glucose_level (0.4329) > age (0.0523) > bmi (0.0307) > heart_disease (0.0056) > smoking_history (0.0040) > hypertension (0.0028) > gender (0.0012)`.

---

## DEC-015 — Suppression du seuil « modéré » arbitraire et restitution probabiliste
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** :
  - Supprimer `classify_risk_level` et le seuil arbitraire `moderate_risk_threshold = 0.20`.
  - Conserver une sortie API/Streamlit strictement cohérente avec la classification binaire (`0`/`1` au seuil calibré $\tau$), tout en mettant au premier plan la **probabilité calibrée** (%), les **écarts Z-score** et un avertissement non diagnostique.
- **Justification** : Évite toute contradiction entre `prediction = 0` et un niveau « Modéré » non justifié par Validation, tout en gardant une posture rigoureuse d'aide à la décision médicale.

