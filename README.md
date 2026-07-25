# RAG Engine

A minimal Retrieval-Augmented Generation (RAG) engine: it embeds documents with OpenAI's `text-embedding-3-small`, stores the vectors in a local ChromaDB collection, and answers questions by retrieving relevant chunks and grounding a `gpt-4o-mini` response in them.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY
```

## Usage

```bash
python rag_engine.py
```

`rag_engine.py` exposes `EnterpriseRAGEngine`, which:
- persists embeddings to disk via `chromadb.PersistentClient`
- chunks documents with overlap before ingestion
- supports metadata filtering (e.g. by department) at query time
- answers strictly from retrieved context, refusing to extrapolate

## examples/

`examples/basic_rag_example.py` is a smaller, single-file walkthrough of the same idea (in-memory store, no chunking) — useful for seeing the core RAG loop without the extra structure.
