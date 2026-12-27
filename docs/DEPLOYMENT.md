# Déploiement, conteneurisation Docker et consignes de test

Ce document détaille la mise en production de l'API d'inférence et de l'interface web Streamlit, ainsi que les consignes de test et de vérification de cohérence.

---

## 1. Configuration par environnement (*fail-fast*)

Le projet lit sa configuration depuis `.env` (ou les variables d'environnement du conteneur) sans valeurs par défaut silencieuses. Copier d'abord le modèle fourni :

```bash
cp .env.example .env
```

Les variables sont scindées selon le composant ([`src/diabete_mlp/config.py`](../src/diabete_mlp/config.py)) :
- **API (`APIConfig`)** : `DIABETE_MODELS_DIR`, `DIABETE_WEIGHTS_FILENAME`, `DIABETE_META_FILENAME`, `DIABETE_PREPROCESSOR_FILENAME`, `DIABETE_INTERPRETATION_FILENAME`.
- **Client Streamlit (`ClientConfig`)** : `DIABETE_API_URL`, `DIABETE_API_TIMEOUT`.
- **Entraînement (`ProjectConfig`)** : `DIABETE_RANDOM_STATE`, `DIABETE_DATA_PATH`, ratios de split, hyperparamètres (`BATCH_SIZE`, `MAX_EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY`, `PATIENCE`, `MIN_RECALL`).

---

## 2. Conteneurisation Docker de l'API (CPU-only)

L'image décrite dans [`Dockerfile`](../Dockerfile) repose sur `python:3.13-slim`, installe uniquement [`requirements-api.txt`](../requirements-api.txt) (PyTorch CPU-only, NumPy, Starlette, Uvicorn, Pydantic, python-dotenv), exclut données brutes/caches/tests via [`.dockerignore`](../.dockerignore), et s'exécute sous un utilisateur non privilégié (`appuser`) sur le port `8000`.

### Construction et lancement local
```bash
docker build -t diabete-mlp-api .
docker run --rm -p 8000:8000 diabete-mlp-api
```

---

## 3. Exposition publique (`ngrok` ou Cloud) et connexion Streamlit

1. **Exposer l'API** (exemple avec `ngrok`) :
   ```bash
   ngrok http 8000
   ```
2. **Connecter l'interface Streamlit** ([`app/streamlit_app.py`](../app/streamlit_app.py)) à l'URL publique de l'API :
   ```bash
   DIABETE_API_URL=https://<votre-url-api>.ngrok-free.app PYTHONPATH=src streamlit run app/streamlit_app.py
   ```
   *(L'interface Streamlit peut également être exposée publiquement sur le port `8501` ou hébergée sur une plateforme dédiée pointant vers une API déployée sur Google Cloud Run.)*

---

## 4. Consignes de test de l'API et vérification de cohérence

### Test 1 — Disponibilité et métadonnées (`GET /health`)
```bash
curl -s http://127.0.0.1:8000/health
```
Retourne `"status": "ok"`, le seuil calibré (`0.3516...`) et les métriques de référence sur Test.

### Test 2 — Inférence validée (`POST /predict`)
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "age": 58,
    "hypertension": 1,
    "heart_disease": 0,
    "smoking_history": "never",
    "bmi": 31.5,
    "HbA1c_level": 7.2,
    "blood_glucose_level": 185
  }'
```
- **Entrée valide** : retourne `prediction` (`0` ou `1`), `label`, `probability`, `threshold` et `zscores`.
- **Entrée hors bornes** (ex. `age: -5` ou modalité inconnue) : retourne une erreur structurée **HTTP 422**.

### Test 3 — Cohérence Notebook $\leftrightarrow$ API
Saisir le même profil patient dans [`notebooks/diabete_mlp.ipynb`](../notebooks/diabete_mlp.ipynb) et dans l'interface Streamlit (ou via `POST /predict`) : les deux partagent exactement [`transform_inputs`](../src/diabete_mlp/preprocessing.py) et [`predict_probabilities`](../src/diabete_mlp/model.py) ainsi que les mêmes artefacts [`models/`](../models/), garantissant une probabilité identique ($|\hat{p}_{\text{notebook}} - \hat{p}_{\text{API}}| < 10^{-6}$).
