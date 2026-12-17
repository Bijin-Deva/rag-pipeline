# NASA NTRS RAG

This project provides a retrieval-augmented generation (RAG) system over NASA
Technical Reports Server (NTRS) publications. It is organized as three
independently owned pipelines:

1. **Pipeline 1 — Data ingestion:** obtains NTRS metadata and full-text reports.
2. **Pipeline 2 — Chunking and embeddings:** extracts report content, creates
   retrieval chunks, and generates embeddings.
3. **Pipeline 3 — RAG agent:** retrieves relevant content and uses an Ollama
   language model to answer questions.

## Folder structure

- `config/` — shared project configuration.
- `data/raw/` — downloaded source reports.
- `data/metadata/` — metadata, download logs, and the SQLite manifest.
- `data/processed/` — extracted content and chunks.
- `data/vector_store/` — local vector database files.
- `ingestion/` — Pipeline 1 modules.
- `processing/` — Pipeline 2 modules.
- `rag/` — Pipeline 3 modules.
- `common/` — shared manifest and logging utilities.
- `tests/` — project tests.

Data directories are intended for local inputs and generated outputs. Large
downloaded and generated files should not be committed.

## Setup

1. Clone the repository and enter its root directory.
2. Install Python 3.12 and create a virtual environment:

   ```bash
   py -3.12 -m venv .venv
   ```

3. Activate the virtual environment and install the dependencies:

   ```bash
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` if you want to override the default Ollama host:

   ```bash
   cp .env.example .env
   ```

The project uses `pip` and `venv`, PyMuPDF for PDF fallback extraction,
LangChain text splitters for token-aware chunking, Ollama's `nomic-embed-text`
embedding model, a local Qdrant database, and an Ollama language model for
answers. Ollama must be running locally at `http://localhost:11434`.

## Run the pipeline

After Ollama is running, pull the configured models and run each stage:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
python -m processing.extract
python -m processing.chunk
python -m processing.embed
python -m rag.cli "What does the report say about the experiment?"
```

## Pipeline ownership

- **Pipeline 1:** `ingestion/`
- **Pipeline 2:** `processing/`
- **Pipeline 3:** `rag/`
- **Shared by all pipelines:** `common/` and `data/`
