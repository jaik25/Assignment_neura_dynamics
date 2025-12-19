# LangGraph + LangChain + LangSmith Demo

This repository demonstrates a simple AI pipeline using LangChain, a LangGraph-style pipeline, Qdrant vector DB, and LangSmith evaluation. It supports:

- Fetching real-time weather via OpenWeatherMap API.
- Retrieval-Augmented Generation (RAG) over a PDF document stored as embeddings in Qdrant.
- A simple Streamlit chat UI to interact with the system.

See `.env.example` for required environment variables.

Quick start
1. Copy `.env.example` to `.env` and fill keys.
2. Create a Python virtualenv and install:

```bash
pip install -r requirements.txt
```

3. Run Streamlit UI:

```bash
streamlit run "c:/Users/jaikij/OneDrive - Capgemini/Desktop/assignment/src/streamlit_app.py"
```

Tests

```bash
pytest -q
```

Notes

- Replace external-service keys in `.env` before running.
- LangSmith integration is included as instrumentation hooks; configure `LANGSMITH_API_KEY` to enable logging.
 - LangSmith integration is included as instrumentation hooks; configure `LANGSMITH_API_KEY` to enable logging.

LangSmith and local logs

- The project writes local LangSmith-style logs to the `artifacts/langsmith_local_logs.jsonl` file for easy screenshots. Set `LANGSMITH_API_KEY` to enable sending traces to LangSmith if you have an account.

Running Qdrant locally / Local fallback

- For full RAG functionality you can run a local Qdrant instance (Docker):

```bash
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

- If you prefer not to use Docker or don't have a Qdrant server, the project includes a local vector-store fallback (in-memory, numpy-based). The Streamlit app will automatically use the local store when Qdrant is unavailable, so you can run the demo without any external services.

```bash
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Running tests

```bash
pytest -q
```

Notes on tests

- Tests are written to avoid calling external APIs during normal runs (they mock network/LLM calls). If you want to run end-to-end ingestion and retrieval, supply `OPENAI_API_KEY`, `OPENWEATHER_API_KEY`, and run Qdrant locally.