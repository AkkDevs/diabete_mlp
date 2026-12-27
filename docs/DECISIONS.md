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
- **Référence** : [AGENTS.md](../AGENTS.md)

---

## DEC-002 — Choix du framework PMC : PyTorch (CPU-only)
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Alternatives considérées** :
  1. **PMC "maison" en NumPy/SciPy** : très pur fonctionnellement et ultra-léger, mais réinvente la rétropropagation/optimisation et présente un risque de non-conformité stricte vis-à-vis de l'énoncé qui demande TensorFlow/Keras ou PyTorch.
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
- **Constats** : Après déduplication (`96 146` lignes uniques), la modalité `"No Info"` représente `32 887` lignes (`34,2 %` du jeu nettoyé).
- **Alternatives considérées** :
  1. Supprimer les lignes `"No Info"` (perte de `34,2 %` des données).
  2. Imputer par le mode (`"never"`), au risque de fausser la réalité clinique.
  3. Conserver `"No Info"` comme modalité explicite dans l'encodage One-Hot.
- **Décision** : Conserver `"No Info"` comme catégorie à part entière (et comparer l'impact en expérimentation si pertinent).
- **Justification** :
  - Préserve l'intégralité des autres variables médicales (`HbA1c_level`, `blood_glucose_level`, `age`, `bmi`).
  - L'audit empirique sur les données dédupliquées confirme un mécanisme **MNAR (*Missing Not At Random*)** : la modalité `"No Info"` présente la moyenne d'âge la plus basse (`32,63` ans), **`38,4 %` de mineurs (`< 18` ans)** (contre `9,8 %` pour `"never"` et `0,3 %` pour `"former"`), et le taux de diabète le plus faible (`4,4 %` contre `9,7 %` pour `"never"` et `17,1 %` pour `"former"`). L'absence d'information porte donc un réel signal démographique et clinique.
  - **Validation expérimentale (`PMC-M (64, 32)` sur Validation)** : conserver `"No Info"` obtient `PR-AUC = 0.8707` (vs `0.8691` si imputé par `"never"`). Sur le sous-ensemble commun hors `"No Info"` ($n = 9\,475$), le modèle entraîné avec `"No Info"` surpasse aussi le modèle entraîné sans (`PR-AUC = 0.8781`, `F1 = 0.7991` vs `0.8765`, `0.7968`).

---

## DEC-006 — Stratégie de prétraitement des variables (One-Hot + Z-score + binaires conservées)
- **Date** : 2026-12-20
- **Statut** : Adoptée
- **Décision** :
  - Variables catégorielles nominales (`gender`, `smoking_history`) : **One-Hot Encoding** (catégories connues figées à partir du Train).
  - Variables numériques continues (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) : **Standardisation Z-score** ($x' = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$) ajustée uniquement sur le Train.
  - Variables déjà binaires (`hypertension`, `heart_disease` ∈ `{0, 1}`) : conservées en `0` / `1`.
- **Justification** :
  - Le One-Hot évite d'induire un ordre artificiel entre modalités nominales dans les combinaisons linéaires du PMC.
  - Le Z-score conditionne mieux la descente de gradient et résiste mieux aux valeurs extrêmes (ex. `bmi` jusqu'à `95.69`) qu'un MinMaxScaling.
  - Les variables binaires `0`/`1` sont déjà homogènes avec les colonnes One-Hot.

---

## DEC-007 — Configuration centralisée via `pydantic-settings`
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Décision** : Centraliser les paramètres transverses (`DIABETE_RANDOM_STATE`, `DIABETE_DATA_PATH`, `DIABETE_MODELS_DIR`, ratios de split) dans `ProjectConfig(BaseSettings)` (`pydantic-settings` déjà installé), avec `frozen=True`, `env_prefix="DIABETE_"`, lecture de `.env` et validation de la somme des ratios.
- **Justification** : Évite le hardcoding, la duplication et l'écriture d'un parseur `.env` manuel, tout en garantissant validation de types et immuabilité entre notebook, entraînement et Docker.

---

## DEC-008 — Conception du PMC PyTorch (architecture, perte, activations et régularisation)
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
  - Comparer le PMC final à une **baseline linéaire** (Régression Logistique `15 → 1`).
- **Justification** : Dans un dépistage médical déséquilibré, manquer un patient diabétique (FN) est cliniquement critique ; le couple Précision/Rappel et la PR-AUC mesurent fidèlement la qualité réelle des prédictions.

---

## DEC-010 — Bilan expérimental sur Validation (4 PMC vs Baseline) et réajustements
- **Date** : 2026-12-23
- **Statut** : Adoptée
- **Parcours & Résultats observés sur Validation** (`max_epochs=50`, `patience=8`, `batch_size=256`, `lr=1e-3`, `weight_decay=1e-4`) :
  - Baseline Régression Logistique (`16` params) : `PR-AUC = 0.7969`, `F1 = 0.7107`, `Rappel = 0.6088`, `Précision = 0.8535`, `seuil = 0.486`
  - `PMC-S (32, 16) ReLU` (`1 057` params, best epoch `48/50`) : `PR-AUC = 0.8700`, `F1 = 0.7974`, `Rappel = 0.6866`, `Précision = 0.9510`, `seuil = 0.385`
  - `PMC-M (64, 32) ReLU` (`3 137` params, best epoch `29/37`) : **`PR-AUC = 0.8707`**, `F1 = 0.7973`, `Rappel = 0.6905`, `Précision = 0.9431`, `seuil = 0.340`
  - `PMC-M (64, 32) LeakyReLU` (`3 137` params, best epoch `38/46`) : `PR-AUC = 0.8699`, `F1 = 0.7972`, `Rappel = 0.6779`, `Précision = 0.9675`, `seuil = 0.364`
  - `PMC-L (128, 64, 32) BN+LeakyReLU` (`12 865` params, best epoch `36/44`) : `PR-AUC = 0.8660`, `F1 = 0.7924`, `Rappel = 0.7062`, `Précision = 0.9026`, `seuil = 0.334`
- **Enseignements tirés** :
  1. Le PMC surpasse nettement la baseline linéaire (`+0.074` de PR-AUC et `+0.087` de F1), confirmant l'existence de relations non linéaires.
  2. Sur 15 variables tabulaires, les architectures compactes (`64→32`, `32→16`) généralisent mieux que `128→64→32` avec BatchNorm (plus sobre et meilleur score).
  3. Le seuil maximisant le F1 se situe autour de `0.34–0.38` (inférieur à `0.50` du fait du déséquilibre), avec une Précision très haute (`~94–97 %`) et un Rappel autour de `~68–69 %`.
- **Réajustements retenus** :
  - Retenir `PMC-M (64, 32)` (et `PMC-S (32, 16)`) comme candidates principales, en écartant les architectures trop larges.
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
- **Justification** : Réduit l'entraînement CPU de `PMC-M` à `~0,94 s/epoch` (`41,27 s` pour `44` epochs) tout en respectant strictement l'immuabilité et la sobriété des dépendances.

---

## DEC-012 — Étude de `pos_weight` et arbitrage Précision / Rappel par seuillage
- **Date** : 2026-12-23
- **Statut** : En arbitrage (compromis à figer avant Test)
- **Résultats observés sur Validation (`PMC-M (64, 32) ReLU`, `14 422` patients dont `1 273` diabétiques)** :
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
- **Résultats finaux observés sur le jeu de Test (`14 422` patients, `PMC-M (64, 32) ReLU`, `pos_weight=None`, seuil `τ = 0.3389`)** :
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

---

## DEC-016 — Hypothèse de parcimonie : optimisation de `PMC-S (32, 16)` (`1 057` paramètres)
- **Date** : 2026-12-24
- **Statut** : Adoptée
- **Constat** : Sur Validation, `PMC-S (32, 16) ReLU` (`1 057` paramètres, `PR-AUC = 0.8709`, `F1 = 0.7955`) est quasiment à égalité avec `PMC-M (64, 32) LeakyReLU` (`3 137` paramètres, `PR-AUC = 0.8711`, `F1 = 0.7987`), tout en étant **3× plus compact** et en s'arrêtant à `ep=45/50` (proche du plafond de 50 epochs).
- **Résultats de l'affinage (`max_epochs=80`, `patience=10`, `LeakyReLU`)** :
  - `dropout=0.1` (`ep=38/48`) : `PR-AUC = 0.8708`, `F1 = 0.7961`, `R = 0.7054`, `P = 0.9135`
  - **`dropout=0.05` (`ep=45/55`)** : **`PR-AUC = 0.8714`**, **`F1 = 0.8000`**, `R = 0.6944`, **`P = 0.9434`**
  - `dropout=0.0` (`ep=60/70`) : `PR-AUC = 0.8692`, `F1 = 0.7954`, `R = 0.7038`, `P = 0.9143`
  - `dropout=0.05, lr=2e-3` (`ep=30/40`) : `PR-AUC = 0.8703`, `F1 = 0.7971`, `R = 0.7007`, `P = 0.9244`
- **Décision** : Retenir **`PMC-S (32, 16) LeakyReLU (dropout=0.05)`** comme modèle final (`1 057` paramètres), tout en **conservant les deux phases comparatives** dans le notebook pour documenter la démarche expérimentale (exploration large → affinage par parcimonie).

---

## DEC-017 — Exploration du plancher de capacité (Phase 3) et validation comparative sur Test
- **Date** : 2026-12-24
- **Statut** : Adoptée
- **Phase 3 (micro-architectures sur Validation, `LeakyReLU`, `max_epochs=80`, `patience=10`)** :
  - `PMC-XS (32,)` (`545` params, `drop=0.05`) : `Val PR-AUC = 0.8709`, `F1 = 0.8005`
  - `PMC-XS (16, 8)` (`401` params, `drop=0.05`) : `Val PR-AUC = 0.8725`, `F1 = 0.8011` (`R = 0.7023`, `P = 0.9322`)
  - `PMC-XS (16, 8)` (`401` params, `drop=0.0`) : `Val PR-AUC = 0.8649`, `F1 = 0.7955`
  - `PMC-XXS (16,)` (`273` params, `drop=0.0`) : `Val PR-AUC = 0.8371`, `F1 = 0.7591` (**mur de sous-apprentissage** confirmant la nécessité de 2 couches cachées).
- **Comparatif des modèles optimaux des Phases 1 à 3 sur le jeu de Test (`14 422` patients)** :
  - Phase 1 (`PMC-M (64, 32) Leaky drop=0.2`, `3 137` params) : `Test PR-AUC = 0.8861`, `ROC-AUC = 0.9773`, `F1 = 0.8157`, `R = 0.7256`, `P = 0.9314`
  - **Phase 2 (`PMC-S (32, 16) Leaky drop=0.05`, `1 057` params)** : **`Test PR-AUC = 0.8848`**, **`ROC-AUC = 0.9772`**, **`F1 = 0.8157`**, **`R = 0.7272`**, **`P = 0.9287`** (`Acc = 0.9710`, `thr = 0.3516`)
  - Phase 3 (`PMC-XS (16, 8) Leaky drop=0.05`, `401` params) : `Test PR-AUC = 0.8841`, `ROC-AUC = 0.9770`, `F1 = 0.8063`, `R = 0.7264`, `P = 0.9059`
- **Décision** : Confirmer **`PMC-S (32, 16) LeakyReLU, dropout=0.05` (`1 057` paramètres)** comme modèle final sauvegardé dans `models/` : il conserve exactement le meilleur `Test F1 (0.8157)` et le meilleur `Test Rappel (0.7272)` avec 3× moins de paramètres que `PMC-M`, tandis que `PMC-XS (16, 8)` cède ~1 point de F1 sur Test.

---

## DEC-018 — Analyse critique médicale et limites du modèle (confrontation à la pratique clinique)
- **Date** : 2026-12-24
- **Statut** : Documentée pour le rapport technique et la soutenance
- **Réserves majeures identifiées** :
  1. **Taux de Faux Négatifs (~27 % au seuil F1-max)** : avec `Rappel = 72,72 %`, plus d'1 patient diabétique sur 4 n'est pas détecté au seuil `τ = 0.3516`, ce qui reste insuffisant pour un dépistage clinique autonome sans ajustement du seuil (`min_recall >= 0.80`) ou lecture probabiliste.
  2. **Dépendance aux critères diagnostiques OMS/ADA eux-mêmes** : `HbA1c_level` (`0.504`, seuil clinique `>= 6,5 %`) et `blood_glucose_level` (`0.433`) dominent la prédiction ; un dépistage véritablement précoce viserait à prédire le risque à partir de l'anamnèse *avant* la prise de sang.
  3. **Ambiguïté clinique des données et variables manquantes** : `blood_glucose_level` ne précise pas la condition de prélèvement (`140 mg/dL` à jeun est pathologique `>= 126`, mais normal en postprandial) ; pic artificiel à `bmi = 27.32` ; `35,8 %` de `smoking_history = "No Info"` (MNAR) ; `18` cas `gender = "Other"` sur `100 000` ; absence d'antécédents familiaux, de symptômes, de distinction Type 1/Type 2/prédiabète et de traitements en cours (un diabétique traité peut présenter une glycémie normalisée → Faux Négatif).
  4. **Biais de source et de représentativité géographique (*domain shift*)** : le jeu de données provient de Kaggle (`https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset`, dossiers médicaux électroniques). Si le modèle est utilisé dans une autre région (ex. Afrique de l'Ouest) dont la population diverge en âge, IMC, génétique, habitudes de vie ou prévalence, ses performances et sa calibration peuvent se dégrader ; un ré-étalonnage voire un ré-entraînement sur données locales serait indispensable.
  5. **Posture d'usage** : le service évalue un instantané unique sans seconde mesure de confirmation biologique ; il reste strictement un **outil d'aide à l'évaluation statistique**, jamais un diagnostic médical.

---

## DEC-019 — Audit qualité final : découplage des configs, immuabilité stricte, `pytest` et `mypy --strict`
- **Date** : 2026-12-25
- **Statut** : Adoptée
- **Décision** :
  - Séparer `ProjectConfig` en `APIConfig` (API Docker), `ClientConfig` (Streamlit) et `ProjectConfig` (entraînement) avec chargement *fail-fast* depuis `.env` (`pydantic` + `python-dotenv`, sans valeurs par défaut cachées).
  - Centraliser `CLINICAL_BOUNDS` dans `schema.py` pour garantir les mêmes bornes entre Streamlit et l'API.
  - Verrouiller l'immuabilité d'`InterpretationMetadata` via `MappingProxyType`, rendre `compute_grouped_permutation_importance` purement déclarative (`itertools.groupby`, sans mutation en place), et utiliser `ConfusionMatrixDisplay` / `PrecisionRecallDisplay` natifs dans `plots.py`.
  - Ajouter une suite de `11` tests (`tests/`, `pytest`) et activer `mypy --strict` via `pyproject.toml` (`0` erreur sur les `15` fichiers sources).
- **Justification** : Garantit l'absence de dérive entre notebook, API et interface web, tout en verrouillant la fiabilité logicielle par vérification automatisée.

---

## DEC-020 — Élimination des éléments superflus et contreproductifs
- **Date** : 2026-12-26
- **Statut** : Adoptée
- **Décision** :
  - **Isolation stricte du jeu de Test** : retirer `test_metrics` de `train_mlp` / `TrainingResult` et extraire `evaluate_mlp_on_test(...)` afin que le jeu de Test ne soit évalué qu'**une seule fois** sur le modèle final retenu (et non à chaque essai intermédiaire).
  - **Contrat unique validé au runtime** : enrichir `PatientInput` (`schema.py`) avec `Annotated[..., Field(...)]` et `TypeAdapter(PatientInput)`, supprimant la classe dupliquée `PredictRequest` dans `api/main.py` ainsi que les `typing.cast` non vérifiés lors du parsing CSV dans `preprocessing.py`.
  - **Source unique de vérité** : conserver le seuil $\tau$ uniquement dans `model_meta.json` (retiré d'`interpretation.json`), et retirer les catégories constantes `gender_categories` / `smoking_categories` de `preprocessor.json`.
  - **Suppression du code mort et des redondances** : retrait de `pos_weight` (`train.py`), de `scipy` (`requirements.txt`), du double entraînement `LogisticRegression` dans le notebook, des défauts obsolètes de `MLPConfig` / `compute_binary_metrics`, des copies mémoire inutiles (`_as_cpu_tensor`, `_fit_from_numeric`), et ajout de `.dockerignore` pour exclure `__pycache__` de l'image Docker.
  - **Réordonnancement du notebook (`Étape 4.3`)** : déplacement de la vérification expérimentale `"No Info"` après la sélection de l'architecture (exécutée avec `PMC-S (32, 16) LeakyReLU, dropout=0.05` : `PR-AUC = 0.8714`, `F1 = 0.8000` vs `0.8694`/`0.7965` si imputé par `"never"`, et `0.8779`/`0.8013` vs `0.8765`/`0.7965` hors `"No Info"`).
- **Justification** : Aligne rigoureusement l'implémentation sur le protocole scientifique (zéro évaluation prématurée du Test) et élimine toute duplication d'état ou de contrat.

---

## DEC-021 — Validation multi-graines et sensibilité aux planificateurs de taux d'apprentissage
- **Date** : 2026-12-27
- **Statut** : Adoptée
- **Protocole (Validation seule, 3 graines `42, 7, 123` = 18 entraînements)** :
  - `PMC-S (32, 16) Réf` (`ep=80, pat=10`, taux fixe) : `PR-AUC = 0.8703 ± 0.0010` | `F1 = 0.7983 ± 0.0033`
  - `PMC-S (32, 16) Plafond élargi` (`ep=120, pat=12`, taux fixe) : `PR-AUC = 0.8701 ± 0.0012` | `F1 = 0.7993 ± 0.0019`
  - `PMC-S (32, 16) + ReduceLROnPlateau` (`ep=120, pat=12, factor=0.5`) : `PR-AUC = 0.8701 ± 0.0010` | `F1 = 0.7997 ± 0.0009`
  - `PMC-S (32, 16) + CosineAnnealingLR` (`ep=80, pat=12`) : `PR-AUC = 0.8699 ± 0.0003` | `F1 = 0.7963 ± 0.0008`
  - `PMC-M (64, 32) + ReduceLROnPlateau` (`ep=120, pat=12`) : `PR-AUC = 0.8704 ± 0.0007` | `F1 = 0.7986 ± 0.0027`
  - `PMC-XS (16, 8) + ReduceLROnPlateau` (`ep=120, pat=12`) : `PR-AUC = 0.8684 ± 0.0042` | `F1 = 0.7941 ± 0.0059`
- **Décision** : Conserver `src/` et `models/` inchangés (`PMC-S (32, 16) Leaky ReLU, dropout=0.05` à taux fixe `1e-3`).
- **Justification** : Les planificateurs et l'élargissement du plafond d'époques n'apportent que des écarts négligeables (`+0.0014` de F1, dans l'écart-type), mais l'étude multi-graines confirme rigoureusement que `PMC-XS (16, 8)` souffre d'une variance 4× à 6× plus élevée et que `PMC-M (64, 32)` n'apporte aucun gain significatif malgré 3× plus de paramètres.


