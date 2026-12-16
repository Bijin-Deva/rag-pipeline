# NASA NTRS RAG

This project provides a foundation for a retrieval-augmented generation (RAG)
system over NASA Technical Reports Server (NTRS) publications. It is organized
as three independently owned pipelines:

1. **Pipeline 1 — Data ingestion:** obtains NTRS metadata and full-text reports.
2. **Pipeline 2 — Chunking and embeddings:** extracts report content, creates
   retrieval chunks, and generates embeddings.
3. **Pipeline 3 — RAG agent:** retrieves relevant content and uses it to answer
   questions. This pipeline will be implemented later.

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
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Install the shared baseline dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add credentials if needed:

   ```bash
   cp .env.example .env
   ```

## Pipeline ownership

- **Pipeline 1:** `ingestion/`
- **Pipeline 2:** `processing/`
- **Pipeline 3:** `rag/`
- **Shared by all pipelines:** `common/` and `data/`
