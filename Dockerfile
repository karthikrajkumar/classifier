FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Bake model into image at build time (no runtime train in prod)
RUN python scripts/train.py -o artifacts/intent_model.joblib

ENV INTENT_MODEL_PATH=artifacts/intent_model.joblib
ENV INTENT_AUTO_TRAIN=false

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
