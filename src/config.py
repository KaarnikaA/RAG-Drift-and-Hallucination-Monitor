# src/config.py
"""
Central config. Keep every path, model name, and tunable knob here so
nothing is hardcoded across notebooks/scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Data
CORPUS_DIR = ROOT / "data" / "corpus"          # clean baseline docs
DRIFT_CORPUS_DIR = ROOT / "data" / "drift_corpus"  # swapped-in / corrupted docs for drift runs
CHROMA_PERSIST_DIR = ROOT / "data" / "chroma_db"
CORPUS_PROFILES = {
    "baseline": {
        "dir": CORPUS_DIR,
        "collection_name": "rag_docs_baseline",
    },
    "drift": {
        "dir": DRIFT_CORPUS_DIR,
        "collection_name": "rag_docs_drift",
    },
}
# Metrics store
METRICS_DB_PATH = ROOT / "logs" / "metrics.db"

# Models
OLLAMA_MODEL = "llama3.2:3b"      # generation model, must be pulled locally via `ollama pull`
EMBEDDING_MODEL = "nomic-embed-text"  # or any ollama-served embedding model

# Retrieval
TOP_K = 4
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# RAGAS metrics to compute per query
RAGAS_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]