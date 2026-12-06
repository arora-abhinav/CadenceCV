# API image (Railway). Build context = repo root:  docker build -f backend/api/Dockerfile .
FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY backend/api/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY backend backend
RUN useradd --create-home --uid 1000 api
USER api
# railway injects PORT
CMD ["sh", "-c", "uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
