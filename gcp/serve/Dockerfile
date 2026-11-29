# UA-DETRAC detector — CPU inference service for Cloud Run / Vertex AI.
# Build context: gcp/serve/  (put the exported model at gcp/serve/model/model.onnx first,
# or leave it out and set MODEL_URI=gs://... at deploy time).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY model/ /app/model/

# Cloud Run sets PORT, Vertex AI sets AIP_HTTP_PORT; default 8080.
# One worker: ONNX Runtime already uses every vCPU per request.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${AIP_HTTP_PORT:-${PORT:-8080}} --workers 1"]
