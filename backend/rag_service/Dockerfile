# RAG service image (Railway). Build context = repo root:  docker build -f backend/rag_service/Dockerfile .
FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/app/.hf
WORKDIR /app
COPY backend/rag_service/requirements.txt /tmp/requirements.txt
RUN pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r /tmp/requirements.txt

# ml/rag/transformer_models is gitignored (railway builds from git), so bake the same encoder in at build time.
# Saved to the exact path sample_rag_system.py looks for, so it never downloads at runtime
COPY ml/rag/*.py ml/rag/
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('ml/rag/transformer_models/sentence_transformer.pkl')"

COPY backend backend
RUN useradd --create-home --uid 1000 rag && chown -R rag /app
USER rag
CMD ["sh", "-c", "uvicorn backend.rag_service.main:app --host 0.0.0.0 --port ${PORT:-8001} --proxy-headers"]
