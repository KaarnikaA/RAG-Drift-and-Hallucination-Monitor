"""
Scores a RAG turn with RAGAS and logs the result, timestamped, to a
local SQLite metrics store.

Configured to use the LOCAL Ollama models for RAGAS's internal judging
and embedding steps, instead of RAGAS's OpenAI default — keeps this
fully offline and free, consistent with the rest of the pipeline.
"""
import sqlite3
import json
from datetime import datetime, timezone

from datasets import Dataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate, RunConfig
from config import METRICS_DB_PATH, OLLAMA_MODEL, EMBEDDING_MODEL

METRIC_MAP = {
  #  "faithfulness": faithfulness,
  #  "answer_relevancy": answer_relevancy,
    "context_recall": context_recall,
}


# Wrap local Ollama models so RAGAS's metrics use them instead of OpenAI.
# faithfulness/context_precision/context_recall need an LLM to judge;
# answer_relevancy additionally needs an embedding model to compare
# the generated answer against the question semantically.
# _ragas_llm = LangchainLLMWrapper(ChatOllama(model=OLLAMA_MODEL))
# _ragas_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBEDDING_MODEL))

_ragas_llm = LangchainLLMWrapper(
    ChatOllama(model=OLLAMA_MODEL, keep_alive="10m", timeout=180, temperature=0.0)
)
_ragas_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBEDDING_MODEL))

def _configured_metrics(metric_names: list[str]):
    """Returns metric objects with the local LLM/embeddings attached."""
    metrics = []
    for name in metric_names:
        metric = METRIC_MAP[name]
        metric.llm = _ragas_llm
        if name == "answer_relevancy":
            metric.embeddings = _ragas_embeddings
        metrics.append(metric)
    return metrics


def init_db():
    METRICS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(METRICS_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS query_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            question TEXT,
            answer TEXT,
            contexts TEXT,
            batch_label TEXT,
            faithfulness REAL,
            answer_relevancy REAL,
            context_precision REAL,
            context_recall REAL
        )
    """)
    conn.commit()
    return conn


def score_turn(turn: dict, ground_truth: str, metric_names: list[str] = None):
    metric_names = metric_names or list(METRIC_MAP.keys())
    dataset = Dataset.from_dict({
        "question": [turn["question"]],
        "answer": [turn["answer"]],
        "contexts": [turn["contexts"]],
        "ground_truth": [ground_truth],
    })
    metrics = _configured_metrics(metric_names)
    run_config = RunConfig(timeout=180, max_workers=1)
    result = evaluate(dataset, metrics=metrics, run_config=run_config)
    return {name: result[name][0] for name in metric_names}

# def score_turn(turn: dict, ground_truth: str, metric_names: list[str] = None):
#     """
#     turn: {"question": str, "contexts": list[str], "answer": str}
#     ground_truth: reference answer, required for context_recall/precision
#     """
#     metric_names = metric_names or list(METRIC_MAP.keys())
#     dataset = Dataset.from_dict({
#         "question": [turn["question"]],
#         "answer": [turn["answer"]],
#         "contexts": [turn["contexts"]],
#         "ground_truth": [ground_truth],
#     })
#     metrics = _configured_metrics(metric_names)
#     result = evaluate(dataset, metrics=metrics)
#     return {name: result[name][0] for name in metric_names}


def log_turn(conn, turn: dict, scores: dict, batch_label: str = "baseline"):
    conn.execute(
        """INSERT INTO query_metrics
           (timestamp, question, answer, contexts, batch_label,
            faithfulness, answer_relevancy, context_precision, context_recall)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now(timezone.utc).isoformat(),
            turn["question"],
            turn["answer"],
            json.dumps(turn["contexts"]),
            batch_label,
            scores.get("faithfulness"),
            scores.get("answer_relevancy"),
            scores.get("context_precision"),
            scores.get("context_recall"),
        ),
    )
    conn.commit()


if __name__ == "__main__":
    conn = init_db()
    fake_turn = {
        "question": "What is this corpus about?",
        "contexts": ["This corpus is a collection of notes on distributed systems."],
        "answer": "It's about distributed systems.",
    }
    scores = score_turn(fake_turn, ground_truth="Distributed systems notes.")
    log_turn(conn, fake_turn, scores, batch_label="baseline")
    print(scores)