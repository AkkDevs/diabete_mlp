# Plan détaillé du rapport technique (LaTeX → PDF)

- **Projet** : Projet 5 — *Prédiction du diabète par Perceptron Multicouche (PMC) et déploiement d'un service de prédiction*
- **Cadre académique** : Université Iba Der Thiam de Thiès (UIDT) — UFR SET — Département Informatique — Master Informatique option Génie Logiciel — *Analyse des données massives* (2026–2027)
- **Encadrant** : Pr. Cheikh SARR
- **Auteur(s)** : `[Prénom NOM 1]`, `[Prénom NOM 2 (si binôme)]` *(placeholders)*
- **Date limite de dépôt** : 30 décembre 2026 à 18 h précises
- **Format cible** : LaTeX (`report/main.tex` → `report/main.pdf`, PDF et fichiers auxiliaires non suivis par Git)

---

## Structure du rapport

### 0. Page de garde, Résumé et Table des matières
- En-tête institutionnel (UIDT / UFR SET / Département Informatique / MaRT2).
- Titre du projet, année universitaire, encadrant, placeholders auteurs.
- Résumé exécutif (problème, approche PMC-S, résultat clé sur Test vs baseline, déploiement API + Streamlit + Docker).
- Table des matières, liste des figures, liste des tableaux.

---

### 1. Introduction et Contexte du projet
- **1.1 Contexte médical et enjeux** : dépistage du diabète à partir de données tabulaires cliniques et démographiques ; intérêt et précautions d'un outil d'aide à la décision.
- **1.2 Objectifs du projet** : concevoir une chaîne complète reproductible, de l'exploration des données à la mise en service d'une API conteneurisée consommée par une interface web.
- **1.3 Organisation du rapport** : présentation synthétique de la progression logique des chapitres.

---

### 2. Analyse des données et prétraitement *(Rubrique 1 — 4 pts | Étapes B.1, B.2, B.5)*
- **2.1 Description du jeu de données** : *Diabetes Prediction Dataset* (source Kaggle, 100 000 observations brutes, 8 variables explicatives numériques/catégorielles, cible binaire `diabetes`).
- **2.2 Exploration statistique et distributions** :
  - Description et distribution de chaque variable (numériques : `age`, `bmi`, `HbA1c_level`, `blood_glucose_level` ; binaires : `hypertension`, `heart_disease` ; catégorielles : `gender`, `smoking_history`).
  - Analyse de la variable cible et du déséquilibre de classe (~8,82 % de cas positifs après nettoyage).
  - *Figure* : distributions des variables clés et répartition de la cible.
- **2.3 Qualité des données : doublons et valeurs manquantes** :
  - Détection et suppression de 3 854 doublons exacts (`100 000 → 96 146` lignes uniques) et justification (éviter la mémorisation et la fuite entre splits).
  - Absence de `NaN` techniques, mais présence d'une valeur manquante sémantique `No Info` dans `smoking_history`.
- **2.4 Vérification statistique de l'hypothèse sur `smoking_history` (`No Info`)** :
  - Formulation de l'hypothèse avant modélisation : `No Info` ne porte pas d'information discriminante fiable sur le statut diabétique.
  - Tests statistiques et comparaison des taux de diabète selon les modalités de `smoking_history` sur le périmètre dédupliqué.
  - Décision méthodologique : conserver `No Info` comme modalité explicite (sans imputation artificielle risquée).
- **2.5 Découpage stratifié et prévention des fuites de données (*Data Leakage*)** :
  - Split stratifié Train / Validation / Test (`70 % / 15 % / 15 %` ou ratios configurés dans `.env`), rôle strict de chaque partition.
  - Encodage catégoriel (`OneHotEncoder`) et normalisation (`StandardScaler`) ajustés **uniquement sur Train**, puis appliqués à Validation et Test.
  - **Sauvegarde de l'ordre exact des variables** et des paramètres de transformation dans `preprocessor.json` pour garantir l'isomorphisme entre entraînement et inférence.

---

### 3. Conception du PMC et démarche expérimentale *(Rubrique 2 — 6 pts | Étapes B.3, B.4)*
- **3.1 Formalisation mathématique du Perceptron Multicouche** :
  - Transformations affines ($z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$), nombre de paramètres entraînables.
  - Fonctions d'activation : comparaison `ReLU` vs `LeakyReLU` (prévention des neurones morts).
  - Fonction de perte `BCEWithLogitsLoss` : formulation mathématique et stabilité numérique (log-sum-exp sur les logits bruts sans sigmoïde intermédiaire).
  - Optimiseur `AdamW` : découplage du *weight decay* et adaptation du pas d'apprentissage.
- **3.2 Stratégie de régularisation et maîtrise du surapprentissage** :
  - *Dropout* (désactivation stochastique de neurones), *weight decay* ($L_2$ découplé), *Early Stopping* sur `val_loss` avec restauration du meilleur état (`best_state`).
- **3.3 Rôle et réglage des hyperparamètres** :
  - Synthèse du rôle et de l'impact de chaque hyperparamètre (`learning_rate`, `batch_size`, `max_epochs`, `patience`, `dropout`, `weight_decay`, `min_recall`).
- **3.4 Comparaison expérimentale des architectures (Phases 1 → 2 → 3)** :
  - Tableau comparatif des configurations testées (profondeur, largeur, activations, régularisation, nombre de paramètres, métriques sur Validation).
  - Justification du modèle final retenu : **PMC-S `(32, 16)` `LeakyReLU`, `dropout = 0,05`** (1 057 paramètres) — compromis parcimonie / performance / généralisation.
  - *Figure* : courbes d'apprentissage (`train_loss` vs `val_loss` et `val_pr_auc` par époque).

---

### 4. Évaluation, interprétabilité et analyse critique *(Rubrique 3 — 4 pts | Étapes B.4, B.5, C.1)*
- **4.1 Protocole d'évaluation et choix des métriques** :
  - Pourquoi l'*Accuracy* est trompeuse en contexte déséquilibré (~91 % triviaux).
  - Rôle du **PR-AUC** (aire sous la courbe Précision-Rappel, indépendante du seuil).
  - **Détermination du seuil de décision optimal** sur Validation (`find_optimal_threshold` : test de tous les seuils uniques, maximisation du $F_1$ sous contrainte `Recall >= min_recall`).
  - *Figures* : courbe Précision-Rappel avec point du seuil optimal ; matrice de confusion sur Test.
- **4.2 Résultats sur le jeu de Test et comparaison à la Baseline** :
  - Confrontation **PMC-S** vs **Baseline linéaire (Régression Logistique)** sur des métriques strictement comparables (PR-AUC, Rappel, Précision, $F_1$, ROC-AUC).
  - Analyse de l'apport de la non-linéarité du PMC par rapport au modèle linéaire.
- **4.3 Interprétabilité par importance de permutation** :
  - Principe mathématique de l'importance de permutation (chute de PR-AUC après permutation d'une variable sur Validation/Test).
  - Hiérarchie observée des variables (`HbA1c_level`, `blood_glucose_level`, `age`, `bmi`, etc.).
  - **Confirmation empirique de l'hypothèse sur `smoking_history`** : l'importance quasi nulle de `smoking_history` vient appuyer la vérification statistique initiale.
  - *Figure* : graphique en barres de l'importance de permutation.
- **4.4 Analyse critique, limites médicales et perspectives** :
  - **Limites cliniques** : comparaison avec le déroulement réel d'une consultation et d'un diagnostic médical (critères cliniques, glycémie à jeun / OGTT / HbA1c confirmée, symptômes, historique familial absent).
  - **Biais de source et de population** : limites liées à l'origine du jeu de données (Kaggle) et aux écarts démographiques/épidémiologiques en cas de déploiement dans une autre région.
  - **Perspectives d'amélioration** : collecte de données locales représentatives, calibration probabiliste, suivi de dérive (*data/concept drift*), enrichissement clinique.

---

### 5. Architecture logicielle, qualité du code et API *(Rubriques 4 & 5 — 6 pts | Étapes B.5, B.6)*
- **5.1 Architecture modulaire et séparation des responsabilités** :
  - Organisation de `src/diabete_mlp/` et séparation stricte entre le cœur fonctionnel pur (configuration, prétraitement, métriques) et les frontières impératives/mutables (boucle PyTorch, I/O, HTTP).
  - *Figure* : schéma d'architecture globale (Notebook/Pipeline → Artefacts → API → Streamlit).
- **5.2 Justification comparative des choix de dépendances (pourquoi celle-ci plutôt qu'une autre)** :
  - Tableau comparatif et argumentation de sobriété technique :
    - **PyTorch (CPU-only)** *vs TensorFlow/Keras / `sklearn.MLPClassifier` / PyTorch CUDA* : boucle d'entraînement explicite (`zero_grad` → `backward` → `step`) sans boîte noire `model.fit()`, contrôle fin (`BCEWithLogitsLoss`, `AdamW`, `LeakyReLU`, *Dropout*, *Early Stopping* personnalisé) ; choix du **CPU-only** car un PMC de 1 057 paramètres s'entraîne en quelques secondes sur CPU et évite plusieurs Go de bibliothèques CUDA (portabilité + image Docker sobre).
    - **Streamlit** *vs React/Vue/HTML+JS / Gradio / Dash* : évite d'introduire une seconde pile technologique (Node.js/JS) pour l'interface de démonstration ; 100 % Python, ergonomie adaptée aux formulaires tabulaires et découplage natif par appels HTTP vers l'API.
    - **Starlette + Uvicorn** *vs FastAPI / Flask / Django* : FastAPI repose déjà sur Starlette et Pydantic ; utiliser Starlette directement garde le serveur ASGI minimaliste sans surcouche superflue, là où Django est surdimensionné et Flask est WSGI sans validation intégrée.
    - **Pydantic** *vs validation manuelle / Marshmallow* : validation déclarative typée alignée sur Python 3.13 et génération automatique d'erreurs structurées HTTP 422.
    - **Bibliothèque standard Python 3.13 + NumPy/scikit-learn** *vs Pandas en API/inférence* : zéro Pandas côté serveur d'inférence pour alléger le conteneur et le temps de démarrage ; recours prioritaire à la stdlib (`pathlib`, `dataclasses`, `json`, `csv`, `typing`).
    - **python-dotenv, pytest & mypy** : chargement strict du `.env`, tests automatisés et vérification statique `--strict`.
- **5.3 Principes d'ingénierie logicielle appliqués** :
  - **Immuabilité** : `@dataclass(frozen=True, slots=True)`, `tuple`, `MappingProxyType`, copie défensive, zéro mutation des entrées.
  - **Style fonctionnel et déclaratif** : fonctions pures déterministes, compréhensions, expressions génératrices.
  - **Typage fort Python 3.13** : annotations systématiques, `mypy --strict` (zéro erreur, suppression des `Any` non isolés).
  - **Gestion de configuration *fail-fast*** : fichier `.env` obligatoire sans valeurs par défaut silencieuses.
  - **Tests et documentation** : suite `pytest`, documentation (`README.md`, `docs/CODE_REFERENCE.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`).
- **5.4 Contrat d'artefacts, API de prédiction et interface Streamlit** :
  - Rôle des 4 artefacts sauvegardés (`diabetes_mlp.pt`, `preprocessor.json`, `meta.json`, `interpretation.json`).
  - Description des endpoints de l'API, de la **validation stricte des champs reçus** (types, bornes, valeurs autorisées, codes d'erreur HTTP) et de la consommation HTTP par `streamlit_app.py`.

---

### 6. Déploiement et reproductibilité en production *(Rubrique 4 — Étape B.7 & Livrable C.3)*
- **6.1 Conteneurisation Docker** :
  - Construction d'une image sobre CPU-only (`Dockerfile`, `.dockerignore`, `requirements-api.txt`), isolation des dépendances d'inférence vs d'entraînement.
  - Configuration par variables d'environnement au démarrage du conteneur.
- **6.2 Exposition du service et architecture de mise en ligne** :
  - Stratégie d'exposition de l'API et de l'interface web (tunnel `ngrok` / déploiement cloud, ex. Google Cloud Run).
  - Placeholder dédié à l'URL publique finale et **consignes de test** pas à pas (requête `curl` / JSON exemple + test via l'interface Streamlit).
- **6.3 Vérification de cohérence Notebook ↔ API** :
  - Protocole de vérification sur un même patient type : comparaison de la probabilité brute, de la classe prédite et du respect du seuil entre le notebook et la réponse JSON de l'API conteneurisée.
- **6.4 Procédure complète de reproductibilité** :
  - Instructions exactes pour reproduire l'environnement, l'entraînement, les tests (`pytest`, `mypy --strict`) et le lancement Docker.

---

### 7. Conclusion générale
- Synthèse des résultats techniques et scientifiques obtenus.
- Bilan critique (points forts de l'ingénierie vs prudence clinique indispensable).
- Ouverture finale.

---

## Matrice de couverture du cahier des charges (`Projet_ADM_MLP_2026_2027.pdf`)

| Exigence officielle | Section(s) du rapport |
| :--- | :--- |
| **B.1** Exploration (variables, cible, distributions, `NaN`/`No Info`, doublons) | Section 2 (2.1–2.4) |
| **B.2** Split Train/Val/Test, traitement manquants, encodage, normalisation, anti-fuite | Section 2 (2.4–2.5) |
| **B.3** Conception PMC (couches, neurones, activations, perte, optimiseur, comparaison, régularisation) | Section 3 (3.1–3.4) |
| **B.4** Entraînement, hyperparamètres, courbes d'apprentissage, évaluation Test, comparaison Baseline | Sections 3 (3.3–3.4) & 4 (4.1–4.2) |
| **B.5** Sauvegarde modèle, prétraitement, **ordre des variables**, interprétation | Sections 2.5, 4.3 & 5.4 |
| **B.6** API validant les champs + interface web Streamlit | Section 5 (5.1, 5.4) |
| **B.7** Docker, exposition cloud/ngrok, cohérence Notebook ↔ API | Section 6 (6.1–6.3) |
| **C.1** Contexte, dataset, méthodologie, choix, résultats, analyse critique, perspectives | Sections 1 à 4 & 7 |
| **D.5** Qualité du code, documentation, dépendances, reproductibilité | Sections 5 (5.2–5.3) & 6.4 |
