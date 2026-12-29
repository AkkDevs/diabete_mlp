# Déploiement, conteneurisation Docker et vérification

Ce document décrit la configuration d'environnement, la conteneurisation de l'API d'inférence, sa mise en ligne avec l'interface web Streamlit, ainsi que les points de contrôle de cohérence.

---

## 1. Configuration par environnement (*fail-fast*)

Le projet charge sa configuration depuis `.env` (ou depuis les variables d'environnement du conteneur) sans valeurs par défaut silencieuses. Avant tout lancement local, copier le modèle fourni :

```bash
cp .env.example .env
```

Les variables sont regroupées par composant ([`src/diabete_mlp/config.py`](../src/diabete_mlp/config.py)) :
- **API (`APIConfig`)** : `DIABETE_MODELS_DIR`, `DIABETE_WEIGHTS_FILENAME`, `DIABETE_META_FILENAME`, `DIABETE_PREPROCESSOR_FILENAME`, `DIABETE_INTERPRETATION_FILENAME`.
- **Client Streamlit (`ClientConfig`)** : `DIABETE_API_URL`, `DIABETE_API_TIMEOUT`.
- **Entraînement (`ProjectConfig`)** : `DIABETE_RANDOM_STATE`, `DIABETE_DATA_PATH`, ratios de partitionnement (`DIABETE_TRAIN_RATIO`, `DIABETE_VAL_RATIO`, `DIABETE_TEST_RATIO`) et hyperparamètres (`DIABETE_BATCH_SIZE`, `DIABETE_MAX_EPOCHS`, `DIABETE_LEARNING_RATE`, `DIABETE_WEIGHT_DECAY`, `DIABETE_PATIENCE`, `DIABETE_MIN_RECALL`).

---

## 2. Conteneurisation Docker de l'API (CPU-only)

L'image définie dans [`Dockerfile`](../Dockerfile) repose sur `python:3.13-slim`, installe uniquement [`requirements-api.txt`](../requirements-api.txt) (PyTorch CPU-only, NumPy, Starlette, Uvicorn, Pydantic, python-dotenv), exclut données brutes, caches et tests via [`.dockerignore`](../.dockerignore), et s'exécute sous l'utilisateur non privilégié `appuser` sur le port `8000`.

### Construction et lancement local
```bash
docker build -t diabete-mlp-api .
docker run --rm -p 8000:8000 diabete-mlp-api
```

---

## 3. Exposition publique et interface Streamlit

1. **Exposer l'API conteneurisée** :
   - En test ponctuel via un tunnel `ngrok` (`ngrok http 8000`),
   - Ou en hébergement continu sur un VPS ou une plateforme *cloud* (par exemple Google Cloud Run).
2. **Connecter l'interface Streamlit** ([`app/streamlit_app.py`](../app/streamlit_app.py)) à l'URL publique de l'API :
   ```bash
   DIABETE_API_URL=https://diabete-vere.onrender.com PYTHONPATH=src streamlit run app/streamlit_app.py
   ```
3. **Déploiements en ligne** :
   - **API REST** : [https://diabete-vere.onrender.com](https://diabete-vere.onrender.com) *(sur instance gratuite Render, prévoir `DIABETE_API_TIMEOUT=60.0` ou un appel préalable à `/health` lors du démarrage à froid)*.
   - **Interface web** : [Streamlit Community Cloud](https://appapppy-jpawkkvhuo9ejcnmurcko8.streamlit.app/) *(installe uniquement [`app/requirements.txt`](../app/requirements.txt), sans PyTorch ni Uvicorn)*.

---

## 4. Points d'accès de l'API et vérification de cohérence

### Disponibilité et métadonnées (`GET /health`)
Retourne `"status": "ok"`, le seuil de décision calibré (`0.3516...`) ainsi que les métriques de référence mesurées sur l'ensemble de test.

### Inférence validée (`POST /predict`)
Attend un corps JSON décrivant un profil patient, par exemple :

```json
{
  "gender": "Female",
  "age": 58,
  "hypertension": 1,
  "heart_disease": 0,
  "smoking_history": "never",
  "bmi": 31.5,
  "HbA1c_level": 7.2,
  "blood_glucose_level": 185
}
```

- **Entrée valide** : retourne `prediction` (`0` ou `1`), `label`, `probability`, `threshold` et `zscores`.
- **Entrée hors bornes** (ex. `age` négatif ou modalité inconnue) : retourne une erreur de validation structurée **HTTP 422**.

### Cohérence Notebook ↔ API
En soumettant un même profil patient dans [`notebooks/diabete_mlp.ipynb`](../notebooks/diabete_mlp.ipynb) et depuis l'interface Streamlit (ou via `POST /predict`), les deux chemins exécutent exactement [`transform_inputs`](../src/diabete_mlp/preprocessing.py) et [`predict_probabilities`](../src/diabete_mlp/model.py) sur les mêmes artefacts [`models/`](../models/), garantissant des probabilités identiques à la précision flottante près (`|p_notebook - p_API| < 10⁻⁶`).
