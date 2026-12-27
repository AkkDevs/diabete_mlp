# Fiches de révision Q&A — Projet Diabete_MLP

Ce document rassemble les questions des checkpoints de validation, leurs réponses validées et des explications approfondies pour préparer **l'évaluation écrite** et la **soutenance**.

---

## Checkpoint 1 — Qualité des données, fuite de données et choix des librairies

### Q1. Pourquoi vérifier dès le début la distribution de la cible (`diabetes`) et la présence de doublons ?
- **Réponse clé** :
  - **Déséquilibre de classes** (`91,5 %` de `0` vs `8,5 %` de `1` dans notre dataset) : évite d'obtenir un modèle fortement biaisé vers la classe majoritaire et oriente le choix du split (**stratifié**), de la **fonction de perte** (pondération `pos_weight`) et des **métriques** (ne pas se fier à l'accuracy seule : utiliser Recall, Precision, F1, ROC-AUC, PR-AUC).
  - **Doublons** (`3 854` lignes exactes) : évite qu'une même observation se retrouve à la fois dans le jeu d'entraînement et dans les jeux de validation/test, ce qui fausserait l'évaluation sur données inconnues.
- **Approfondissement (écrit / soutenance)** :
  - Avec `91,5 %` de négatifs, un classifieur constant prédisant toujours `0` obtient **91,5 % d'accuracy** mais **0 % de Recall** sur les diabétiques (inutile cliniquement).
  - Le split stratifié (`stratify=y`) garantit que Train, Val et Test conservent tous exactement ~8,5 % de cas positifs.

### Q2. Pourquoi séparer Train / Validation / Test avant de calculer la normalisation ou les encodages ?
- **Réponse clé** : Pour garantir que le modèle (et le pipeline de prétraitement) reste totalement ignorant des données de validation et de test (**prévention du *Data Leakage***).
- **Approfondissement (écrit / soutenance)** :
  - Le piège classique est de normaliser tout le dataset avant le split : la moyenne $\mu$ et l'écart-type $\sigma$ contiendraient alors de l'information issue du Test.
  - **Règle d'or** : `fit` uniquement sur le **Train**, puis `transform` sur Train, Val et Test avec les paramètres ($\mu_{\text{train}}, \sigma_{\text{train}}$) figés. En production (API), un patient unique arrive à la fois : on ne dispose de toute façon que des statistiques du Train sauvegardées.

### Q3. Différence entre `csv` (Python 3.13), `numpy` et `pandas` pour un CSV de 100 000 lignes ?
- **Réponse clé** : `csv` est un parseur léger en streaming (ligne par ligne), tandis que `numpy` et `pandas` chargent et structurent les données en mémoire pour le calcul.
- **Approfondissement (écrit / soutenance)** :
  - **`csv` (stdlib Python 3.13)** : lecture paresseuse via itérateur (`O(1)` mémoire), retourne des `str`. Idéal pour l'audit initial, le comptage, la validation ou la sobriété en production.
  - **`numpy`** : tableaux homogènes (`ndarray`) stockés en mémoire contiguë en C, opérations vectorisées rapides, passerelle directe et sans copie vers PyTorch (`torch.from_numpy()` sur CPU).
  - **`pandas`** : construit au-dessus de `numpy` pour gérer des tables hétérogènes (`DataFrame` : texte + nombres, index, `groupby`, doublons). Utile en exploration (EDA), mais superflu dans l'API d'inférence.

---

## Checkpoint 2 — Nettoyage des doublons et traitement de `smoking_history = "No Info"`

### Q1. Que faire des 3 854 doublons exacts avant le split Train / Val / Test ?
- **Réponse clé** : Les supprimer (en conservant une seule occurrence par ligne unique, passant de `100 000` à `96 146` lignes) **avant** le split, afin d'éviter que des exemples identiques soient présents à la fois en entraînement et en test.
- **Approfondissement** : En apprentissage supervisé, l'évaluation mesure la capacité de **généralisation** sur des observations inédites. Garder des doublons entre Train et Test revient à tester partiellement sur du « par cœur ».

### Q2. Comment traiter `smoking_history = "No Info"` (`34,2 %` des données dédupliquées) ?
- **Réponse clé** : Le conserver comme une **catégorie à part entière** (plutôt que supprimer `34,2 %` des données ou imputer par `"never"`), et éventuellement comparer expérimentalement l'impact avec/sans cette modalité.
- **Approfondissement (audit empirique après déduplication)** :
  - L'audit montre un mécanisme **MNAR (*Missing Not At Random*)** : `"No Info"` (`n = 32 887`) regroupe une population nettement plus jeune (âge moyen `32,63` ans, **`38,4 %` de `< 18` ans**, taux de diabète `4,4 %` contre `9,7 %` pour `"never"` et `17,1 %` pour `"former"`).
  - L'absence d'information est donc porteuse d'un signal clinique/démographique réel que le PMC peut exploiter via le One-Hot Encoding.

---

## Checkpoint 3 — Encodage et normalisation pour le PMC

### Q1. Pourquoi privilégier le One-Hot Encoding plutôt qu'un encodage entier (`0, 1, 2...`) pour `gender` et `smoking_history` ?
- **Réponse clé** : Pour éviter d'induire un biais où le modèle accorderait plus d'importance aux valeurs numériques élevées.
- **Approfondissement (écrit / soutenance)** :
  - Un neurone calcule $z = \sum_i w_i x_i + b$. Avec un encodage entier (`0, 1, 2...`), le PMC suppose une **relation d'ordre et de proportionnalité artificielle** (ex. modalité `4` = $2 \times$ modalité `2`, ou `2` est « entre » `1` et `3`), ce qui est faux pour des variables **nominales**.
  - Le **One-Hot Encoding** projette chaque modalité sur un axe orthogonal binaire (`[1,0,0]`, `[0,1,0]`, `[0,0,1]`), donnant à chaque catégorie son propre poids $w_k$ indépendant.

### Q2. Pourquoi normaliser les variables numériques, et quelle différence entre Z-score et MinMaxScaling ?
- **Réponse clé** :
  - Sans normalisation, les variables de grande amplitude (ex. `blood_glucose_level` jusqu'à `300`) dominent les sommes pondérées et les gradients face aux variables plus petites (ex. `HbA1c_level` entre `3,5` et `9`).
  - **Z-score (Standardisation)** utilise $\mu$ et $\sigma$ ; **MinMaxScaling** utilise $\min$ et $\max$.
- **Approfondissement (écrit / soutenance)** :
  - **Impact sur la descente de gradient** : des échelles disparates créent une surface de perte très **elliptique / mal conditionnée** ; le gradient oscille dans les directions raides et progresse lentement dans les directions plates (convergence lente ou instable). Des valeurs trop grandes peuvent aussi saturer certaines activations.
  - **Formules & sensibilité aux valeurs aberrantes (*outliers*)** :
    - **Z-score** : $x' = \frac{x - \mu}{\sigma}$ (moyenne `0`, écart-type `1`, non borné). **Plus robuste aux outliers** (un `bmi` extrême à `95,69` n'écrase pas le reste de la distribution).
    - **MinMaxScaling** : $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0, 1]$. **Très sensible aux outliers** : un seul maximum extrême tasse la majorité des observations près de `0`.

### Q3. Faut-il standardiser `hypertension` et `heart_disease` (déjà en `0`/`1`) ?
- **Réponse clé** : Non, on les laisse en `0` / `1` car elles sont déjà normalisées sur `[0, 1]`.
- **Approfondissement** : Les laisser en `0`/`1` les maintient sur la même échelle que les variables binaires produites par le One-Hot Encoding et préserve leur interprétabilité directe (`0` = absent, `1` = présent).

---

## Checkpoint 4 — Reproductibilité, Split en 3 jeux et Immuabilité

### Q0 (Bonus). Qu'est-ce que `random_state` et pourquoi est-il critique ?
- **Réponse clé** : `random_state` fixe la **graine (*seed*)** du générateur pseudo-aléatoire afin de rendre déterministes les opérations aléatoires (découpage Train/Val/Test, initialisation des poids, mélange des *mini-batches*).
- **Approfondissement** : Sans graine fixe, chaque exécution produit des ensembles différents, rendant impossible la comparaison équitable entre deux modèles/configurations ainsi que la reproduction exacte des résultats lors de l'évaluation.

### Q1. Quelle est la différence entre Validation et Test ? Pourquoi ne pas régler les hyperparamètres sur le Test ?
- **Réponse clé** : La **Validation** sert à surveiller le surapprentissage (ex. *Early Stopping*) et à comparer/ajuster les hyperparamètres ; le **Test** sert uniquement à évaluer la capacité de **généralisation finale** sur des données totalement inédites.
- **Approfondissement (écrit / soutenance)** : Régler les hyperparamètres en regardant les scores sur le Test introduit une **fuite d'information indirecte** (*hyperparameter leakage*) : on finit par sélectionner la configuration qui « colle » le mieux au Test par hasard, ce qui rend l'estimation de généralisation optimiste et biaisée.

### Q2. En quoi `@dataclass(frozen=True, slots=True)` protège-t-elle la reproductibilité ?
- **Réponse clé** : `frozen=True` empêche toute modification accidentelle des données, des statistiques ($\mu_{\text{train}}$, $\sigma_{\text{train}}$) ou de l'ordre des colonnes au runtime ; `slots=True` bloque l'ajout dynamique d'attributs et réduit l'empreinte mémoire.

---

## Checkpoint 5 — Split en 3 jeux et sérialisation du préprocesseur

### Q1. Comment obtenir un split stratifié `70 % / 15 % / 15 %` (ou `80 % / 10 % / 10 %`) en deux appels de `train_test_split` ?
- **Réponse clé** :
  - Pour `70 / 15 / 15` : `test_size = 0.30` au 1er appel (sépare `70 %` Train et `30 %` Temp), puis `test_size = 0.50` au 2e appel (coupe Temp en deux moitiés de `15 %`).
  - Formule générale du 2e appel : $\text{test\_size}_2 = \frac{\text{test\_ratio}}{\text{val\_ratio} + \text{test\_ratio}}$.
- **Approfondissement** : Le 2e `train_test_split` s'applique au sous-ensemble restant, jamais au dataset initial ; passer `0.15` au 2e appel ne donnerait que `0.15 × 0.30 = 4,5 %` pour le Test.

### Q2. Pourquoi sauvegarder le préprocesseur en JSON plutôt qu'avec `pickle` (`.pkl`) ?
- **Réponse clé** : JSON est lisible, universel, indépendant des versions de Python/`scikit-learn`, et sûr (contrairement à `pickle.load()`, qui peut exécuter du code arbitraire lors de la désérialisation).
- **Approfondissement** : Pour les poids PyTorch, on utilisera `torch.load(..., weights_only=True)` pour bloquer ce même risque lié à `pickle`.

---

## Checkpoint 6 — Architecture PMC, perte PyTorch, régularisation et métriques

### Q1. Pourquoi `nn.BCEWithLogitsLoss` sur la sortie brute plutôt que `Sigmoid` + `nn.BCELoss`, et quel est le rôle de `pos_weight` ?
- **Réponse clé** :
  - La couche de sortie reste linéaire (elle renvoie un *logit* $z \in \mathbb{R}$), et `BCEWithLogitsLoss` fusionne `Sigmoid + BCE` en interne pour garantir la **stabilité numérique** (astuce *log-sum-exp*, évite `log(0) -> -inf` / `NaN`).
  - `pos_weight` multiplie la perte (et donc les gradients) des exemples positifs (`y = 1`) :
    $$\ell = -\big[\mathbf{pos\_weight} \cdot y \log \sigma(z) + (1 - y)\log(1 - \sigma(z))\big]$$
    Ainsi, un Faux Négatif coûte `pos_weight` fois plus cher qu'un Faux Positif pendant l'apprentissage.

### Q2. Pourquoi `ReLU` dans les couches cachées, et comment agissent `Dropout` et `Weight Decay` (L2) ?
- **Réponse clé** :
  - **`ReLU`** ($\max(0, x)$) introduit la non-linéarité tout en évitant la disparition du gradient (*vanishing gradient*) grâce à sa dérivée constante égale à `1` pour $x > 0$ (contrairement à `Sigmoid` dont la dérivée est $\le 0.25$).
  - **`Dropout`** désactive aléatoirement une fraction $p$ des neurones en mode `train()` pour éviter la co-adaptation et la dépendance à quelques neurones.
  - **`Weight Decay` (L2)** pénalise les poids de forte amplitude, lissant la frontière de décision contre le surapprentissage.

### Q3. Entre Faux Positif (FP) et Faux Négatif (FN), lequel est le plus critique, et comment interagissent Rappel et Précision ?
- **Réponse clé** :
  - Le **Faux Négatif (FN)** est le plus coûteux (patient diabétique non diagnostiqué, risque d'aggravation médicale et financière).
  - **Rappel** = $\frac{VP}{VP + FN}$ (part des vrais malades détectés) ; **Précision** = $\frac{VP}{VP + FP}$ (fiabilité des alertes positives) ; **F1** = $2 \cdot \frac{P \cdot R}{P + R}$.
  - Un modèle prédisant toujours `1` obtient `100 %` de Rappel (`FN = 0`), mais sa **Précision** chute à la prévalence (`8,8 %`), révélant immédiatement qu'il est inutilisable. C'est pourquoi on suit le couple Précision/Rappel, F1, ROC-AUC et PR-AUC.

---

## Checkpoint 7 — Boucle d'entraînement PyTorch, Early Stopping et Step vs Epoch

### Q1. Comment fonctionne l'Early Stopping et quels poids conserve-t-on ?
- **Réponse clé** : On surveille la **perte de validation** (`val_loss`) à chaque *epoch*. Si elle stagne ou augmente pendant `patience` *epochs* consécutives, on arrête l'entraînement et on **restaure les meilleurs poids** (ceux obtenus à l'*epoch* de `val_loss` minimale, juste avant le début du surapprentissage).

### Q2. Quelle est la différence entre 1 *step* et 1 *epoch*, et pourquoi appeler `optimizer.zero_grad()` ?
- **Réponse clé** :
  - **1 *step* (itération)** = traitement d'un *mini-batch* (`batch_size` observations → 1 *forward* + 1 *backward* + 1 mise à jour).
  - **1 *epoch*** = 1 passage complet sur l'ensemble du jeu d'entraînement : $\lceil N_{\text{train}} / \text{batch\_size} \rceil$ *steps* (ex. avec `67 302` patients et `batch_size = 512`, $\lceil 67\,302 / 512 \rceil = 132$ *steps*, dont un dernier mini-batch de `230` patients).
  - **`optimizer.zero_grad()`** remet les gradients à zéro avant chaque *step*, car PyTorch accumule (`+=`) les gradients dans `param.grad` par défaut.

---

## Checkpoint 8 — Courbes d'apprentissage et protocole de sélection Validation vs Test

### Q1. Comment reconnaître visuellement surapprentissage et sous-apprentissage sur les courbes `train_loss` vs `val_loss` ?
- **Réponse clé** :
  - **Surapprentissage (*overfitting*)** : `train_loss` continue de diminuer vers une perte faible, tandis que `val_loss` stagne puis **diverge à la hausse** (l'écart entre les deux courbes se creuse : le modèle mémorise le Train au détriment de la généralisation).
  - **Sous-apprentissage (*underfitting*)** : `train_loss` et `val_loss` restent **toutes les deux élevées** (modèle trop simple, pas assez d'epochs ou régularisation trop forte).

### Q2. Pourquoi comparer les modèles uniquement sur la Validation et n'évaluer le Test qu'à la fin ?
- **Réponse clé** : La Validation permet d'ajuster et de sélectionner l'architecture, les hyperparamètres et le seuil $\tau$ sans fuite d'information. Le jeu de **Test** n'est consulté **qu'une seule fois**, tout à la fin, sur le modèle final retenu, pour mesurer objectivement sa capacité de généralisation réelle.

---

## Checkpoint 9 — Matplotlib orienté objet vs `pyplot`

### Q1. Quelle est la différence entre `Figure`, `Axes` et `Axis` dans Matplotlib ?
- **Réponse clé** :
  - **`Figure`** : la toile globale contenant un ou plusieurs graphiques et gérant le rendu/export.
  - **`Axes`** : un graphique complet (zone de tracé avec titre, légende, courbes).
  - **`Axis`** : un axe gradué individuel (abscisse X ou ordonnée Y) à l'intérieur d'un `Axes`.

### Q2. Pourquoi préférer `fig, ax = plt.subplots()` + `ax.plot(...)` à `plt.plot(...)` ?
- **Réponse clé** : L'interface orientée objet explicite évite l'**état global caché** de `pyplot` (*current figure / current axes*) et les effets de bord associés, ce qui permet d'écrire des fonctions de visualisation pures et réutilisables.

---

## Checkpoint 10 — Validation API (Pydantic) et découplage HTTP

### Q1. Pourquoi valider les entrées JSON avec Pydantic avant d'appeler le PMC ?
- **Réponse clé** : Un PMC ne traite que des nombres `float32` et est incapable de vérifier la cohérence sémantique ou clinique des entrées (*garbage in, garbage out*). Pydantic bloque dès la frontière HTTP les valeurs nulles (`null`), les types invalides, les catégories inconnues (`gender`, `smoking_history`) et les valeurs cliniques aberrantes (ex. `age <= 0`), en renvoyant une erreur `422` explicite.

### Q2. Pourquoi Streamlit doit-il appeler l'API en HTTP plutôt que de charger le modèle directement ?
- **Réponse clé** : Pour respecter le **découplage** et l'architecture orientée services : le modèle PyTorch reste isolé dans un service indépendant (conteneurisé dans Docker), réutilisable par n'importe quel client (Streamlit, notebook de vérification, autre application) et déployable séparément.








