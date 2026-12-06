# PavanGPT backend image (works on Hugging Face Spaces "Docker" SDK, port 7860).
# Build context = project root. Weights are NOT baked in: they are downloaded at startup
# from MODEL_URL / TOKENIZER_URL (see README, "Deploy the backend").
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Hugging Face Spaces runs containers as user id 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY --chown=user:user ai_model ai_model
COPY --chown=user:user backend backend
RUN mkdir -p ai_model/checkpoints && chown -R user:user /app

USER user
WORKDIR /app/backend
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','7860'),timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
