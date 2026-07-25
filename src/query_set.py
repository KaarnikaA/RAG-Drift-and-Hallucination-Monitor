"""
Loads the static ground-truth query set used for RAGAS scoring
(Step 5) and drift comparison (Step 7). Keeping this as a small
loader (rather than inlining JSON parsing everywhere) means Step 5's
batch runner and any future ad-hoc scripts share one source of truth.
"""
import json
from pathlib import Path

from config import ROOT

QUERY_SET_PATH = ROOT / "data" / "query_set.json"


def load_query_set(path: Path = QUERY_SET_PATH) -> list[dict]:
    """Returns a list of {"id", "question", "ground_truth"} dicts."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Basic sanity check now, rather than a confusing KeyError deep in RAGAS later
    required_keys = {"id", "question", "ground_truth"}
    for item in data:
        missing = required_keys - item.keys()
        if missing:
            raise ValueError(f"Query set item {item.get('id', '?')} missing keys: {missing}")

    return data


if __name__ == "__main__":
    queries = load_query_set()
    print(f"Loaded {len(queries)} queries from {QUERY_SET_PATH}")
    for q in queries[:3]:
        print(f"  [{q['id']}] {q['question']}")