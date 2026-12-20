# NASA NTRS RAG

This project provides a retrieval-augmented generation (RAG) system over NASA Technical Reports Server (NTRS) publications. It is organized as three independently owned pipelines:

1. **Pipeline 1 — Data ingestion:** obtains NTRS metadata and full-text reports.
2. **Pipeline 2 — Chunking and embeddings:** extracts report content, creates
   retrieval chunks, and generates embeddings.
3. **Pipeline 3 — RAG agent:** retrieves relevant content and uses an Ollama
   language model to answer questions.

## Folder structure

- `config/` — shared project configuration.
- `data/raw/` — downloaded source reports.
- `data/metadata/` — metadata, download logs, and the SQLite manifest.
- `data/processed/` — structured extracted report records.
- `data/chunks/` — page-aware retrieval chunks.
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

### Pipeline 1 — ingest NASA reports

The original metadata export is streamed so it does not need to be loaded into
memory. The ingestion process queries NASA NTRS for each report ID, downloads
public PDF documents into `data/raw/<report_id>/`, and records outcomes in
`data/metadata/download_results.csv`.

Inspect the metadata and API before a full run:

```bash
python -m ingestion.inspect_metadata --limit 5
python -m ingestion.check_download_api --report-id 19930091025
```

Run a small test, then run the complete ingestion:

```bash
python -m ingestion.download_fulltext --limit 1
python -m ingestion.download_fulltext
```

The default run stops after **150 unique PDF files**. Existing valid PDFs
count toward this limit, and identical PDF content is removed or rejected so
the raw folder contains no duplicate files. Use `--pdf-limit` to override the
limit or `--limit` to cap the number of report IDs queried.

The CSV is resumable: successful report IDs are skipped on later runs, while
failed API or download results are retried.

### Pipelines 2 and 3

Extract the raw PDFs into transparent structured JSON records:

```bash
python -m processing.extract
```

This writes one file per raw report to `data/processed/<report_id>.json`.
Each record joins original NTRS metadata with PDF provenance, PyMuPDF
metadata, page text, extraction status, and DOI citations found in metadata
or page text. PDF internal metadata is kept separate from authoritative NTRS
metadata.

Create page-aware retrieval chunks from the structured records:

```bash
python -m processing.chunk
```

This writes one JSON file per report to `data/chunks/<report_id>.json`.
Chunking uses 500-token recursive chunks with a 75-token overlap, cleans
repeated OCR headers and disclaimer pages, preserves page ranges, and carries
report metadata needed for filtering and retrieval.

After Ollama is running, pull the configured models and run each stage:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
python -m processing.extract
python -m processing.chunk
python -m processing.embed --recreate
python -m rag.cli "What does the report say about the experiment?"
```

The RAG CLI uses `llama3.1:8b` for grounded answer generation. It includes
report ID, title, page range, source URL, and retrieved text in the prompt,
and requests citations for factual claims. It retrieves 10 chunks by default.

The `--recreate` option deletes the existing local Qdrant collection and
indexes the current chunk corpus from scratch. Use it when chunk text,
embedding model, or chunk metadata has changed.

## Pipeline ownership

- **Pipeline 1:** `ingestion/`
- **Pipeline 2:** `processing/`
- **Pipeline 3:** `rag/`
- **Shared by all pipelines:** `common/` and `data/`
