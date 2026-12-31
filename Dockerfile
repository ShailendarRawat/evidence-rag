FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home app && chown app /app

# CPU-only PyTorch keeps the image far smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[embed,agent,serve]"

USER app
# Bake the embedding model into the image so the container starts offline
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
COPY --chown=app data/index ./data/index

ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "evidence_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
