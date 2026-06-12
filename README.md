# Production-Grade RAG System (Starter)

Production-ready RAG starter template using Python, LangChain, FastAPI, and Streamlit with modular clean architecture for extensibility.

## Tech Stack

- Python 3.11+
- FastAPI + Uvicorn
- LangChain
- OpenAI + HuggingFace embeddings (switchable)
- FAISS / Chroma / Qdrant (switchable)
- BM25 + dense + hybrid retrieval
- Cross-encoder reranking
- RAGAS-ready evaluation stubs
- Streamlit UI starter
- Docker + Docker Compose

## Project Structure

```text
app/
  api/
    deps.py
    routes.py
    schemas.py
  config/
    settings.py
  core/
    exceptions.py
    logging.py
  cli.py
  main.py
chunking/
  strategies.py
embeddings/
  base.py
  openai_embedding.py
  hf_embedding.py
  providers.py
evaluation/
  ragas_eval.py
  benchmark.py
  dataset_generator.py
ingestion/
  pdf_loader.py
  docx_loader.py
  text_loader.py
  ocr_loader.py
  loaders.py
processing/
  cleaner.py
  normalizer.py
  metadata_extractor.py
  deduplicator.py
  pipeline.py
retrieval/
  pipeline.py
reranker/
  rerankers.py
services/
  rag_service.py
ui/
  streamlit_app.py
utils/
  file_types.py
tests/
  test_health.py
```

## Key Features

- Modular ingestion for PDF, DOCX, TXT, and OCR-enabled image/scanned docs
- Text cleaning, normalization, metadata extraction, and deduplication
- Multiple chunking strategies: recursive, sliding window, token, semantic-ready
- Embedding provider abstraction with environment-based switching
- Vector store abstraction with similarity and metadata filtering hooks
- Dense + sparse BM25 + hybrid retrieval with reranking stage
- FastAPI endpoints for upload, search, ask, evaluate, and health
- Streamlit starter for document upload and chat-like Q/A
- Structured JSON logging and request timing middleware
- Evaluation module prepared for RAGAS integration
- Upload persistence to disk with configurable 100 MB default limit

## Environment Setup

1. Copy:

```bash
cp .env.example .env
```

2. Fill required secrets:

- `OPENAI_API_KEY`
- `COHERE_API_KEY` (optional, if using Cohere reranker later)
- `HF_TOKEN` (optional for private HF models)
- `UPLOAD_DIR` (default `./data/uploads`)
- `MAX_UPLOAD_SIZE_MB` (default `100`)

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Streamlit UI:

```bash
streamlit run ui/streamlit_app.py
```

For backend-only local setup:

```bash
pip install -r requirements/backend.txt
```

## Run with Docker

```bash
docker compose up --build
```

Docker images are split for size efficiency:

- `backend` uses `Dockerfile` + `requirements/backend.txt`
- `frontend` uses `Dockerfile.frontend` + `requirements/frontend.txt`
- Build context is reduced via `.dockerignore`
- Backend image installs CPU-only PyTorch to avoid downloading CUDA wheels in Docker builds
- Backend pins `transformers`/`sentence-transformers` to a CPU-compatible stable pair

Services:

- API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`
- Qdrant: `http://localhost:6333`

## API Endpoints

- `GET /api/health`
- `POST /api/documents/upload`
- `POST /api/search`
- `POST /api/ask`
- `POST /api/evaluate`

## Evaluation CLI

```bash
python -m app.cli evaluate
```

## Testing

```bash
pytest -q
```

Install test dependencies only:

```bash
pip install -r requirements/dev.txt
```

## Expected Docker Size

Approximate size expectations after optimization:

- Backend image: `~2.8GB` to `~5GB` (ML and OCR dependencies dominate)
- Frontend image: `~250MB` to `~500MB`
- Combined pull/build footprint is lower than a single shared monolithic image, and frontend rebuilds are significantly faster.

## Extensibility Ready

Designed extension points for:

- Redis caching
- Auth and multi-user support
- Rate limiting
- Guardrails
- Conversation memory
- LangSmith tracing
- Kubernetes deployment