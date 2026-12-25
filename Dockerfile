FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    DIABETE_MODELS_DIR=/app/models \
    DIABETE_WEIGHTS_FILENAME=diabetes_mlp.pt \
    DIABETE_META_FILENAME=model_meta.json \
    DIABETE_PREPROCESSOR_FILENAME=preprocessor.json \
    DIABETE_INTERPRETATION_FILENAME=interpretation.json

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
