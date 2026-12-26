# Diabete_MLP — Prédiction du diabète par MLP (PyTorch CPU)

Projet 5 (Analyse des données massives) : chaîne complète de prédiction sur données tabulaires (`diabetes_prediction_dataset.csv`), du prétraitement sans fuite de données jusqu'au déploiement d'une API conteneurisée et d'une interface web Streamlit.

## Structure du projet
- `data/` : jeu de données brut (`diabetes_prediction_dataset.csv`).
- `src/diabete_mlp/` : package métier fortement typé (Python 3.13, style fonctionnel et immuable) — schéma, configuration (`pydantic-settings`), prétraitement, métriques, modèle PyTorch CPU, entraînement, interprétation et graphiques.
- `notebooks/diabete_mlp.ipynb` : notebook complet suivant les 7 étapes méthodologiques.
- `models/` : artefacts sauvegardés (`diabetes_mlp.pt`, `model_meta.json`, `preprocessor.json`, `interpretation.json`).
- `api/main.py` : API ASGI (`Starlette` + `Uvicorn` + `Pydantic`).
- `app/streamlit_app.py` : interface web Streamlit consommant l'API en HTTP.
- `tests/` & `pyproject.toml` : suite de tests (`pytest`) et vérification de typage strict (`mypy --strict`).
- `Dockerfile`, `.dockerignore` & `requirements-api.txt` : conteneurisation sobre de l'API (CPU-only).
- Documentation : [AGENTS.md](AGENTS.md), [docs/CODE_REFERENCE.md](docs/CODE_REFERENCE.md), [docs/DECISIONS.md](docs/DECISIONS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/AUDIT.md](docs/AUDIT.md), [docs/REVISION_QA.md](docs/REVISION_QA.md).

## Reproduire l'entraînement et l'évaluation
1. Copier le fichier d'environnement (obligatoire, mode *fail-fast*) :
   ```bash
   cp .env.example .env
   ```
2. Installer les dépendances (dont PyTorch CPU-only) :
   ```bash
   pip install -r requirements.txt
   ```
3. Exécuter toutes les cellules de `notebooks/diabete_mlp.ipynb` (génère les graphiques et sauvegarde les artefacts dans `models/`).

## Lancer l'API et l'interface Streamlit en local
Terminal 1 (API sur le port `8000`) :
```bash
PYTHONPATH=src:. uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Terminal 2 (Streamlit sur le port `8501`) :
```bash
PYTHONPATH=src streamlit run app/streamlit_app.py
```

## Vérifier les tests et le typage strict
```bash
pytest -q
mypy src api app tests
```

## Conteneuriser l'API avec Docker et exposer via ngrok
```bash
docker build -t diabete-mlp-api .
docker run --rm -p 8000:8000 diabete-mlp-api
```
Exposition publique de l'API (ou de Streamlit sur `8501`) :
```bash
ngrok http 8000
```
Puis connecter Streamlit à l'URL publique :
```bash
DIABETE_API_URL=https://<votre-url>.ngrok-free.app PYTHONPATH=src streamlit run app/streamlit_app.py
```
