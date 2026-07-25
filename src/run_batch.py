"""
Batch runner: runs the full query set through the RAG pipeline against
a chosen corpus, scores each turn with RAGAS, and logs results to
metrics.db under a given batch_label.

This is the SAME script used for both:
  - Step 5: first baseline scoring run
  - Step 7: drift scoring run (just point --corpus at "drift")

Usage:
    python run_batch.py --corpus baseline --label baseline
    python run_batch.py --corpus drift    --label drift_prior_year
"""
import argparse
import time

from config import CORPUS_PROFILES
from rag_pipeline import build_index, get_collection, run_query
from query_set import load_query_set
from evaluate import init_db, score_turn, log_turn


def parse_args():
    parser = argparse.ArgumentParser(description="Batch-run and score the query set")
    parser.add_argument(
        "--corpus",
        choices=list(CORPUS_PROFILES.keys()),
        default="baseline",
        help="Which corpus profile to query against (from config.CORPUS_PROFILES).",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="batch_label to tag rows with in metrics.db. Defaults to the corpus name.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-embed the corpus before running (usually not needed after first build).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N queries (useful for a quick smoke test before a full run).",
    )
    return parser.parse_args()


def get_or_build_collection(profile: dict, rebuild: bool):
    collection_name = profile["collection_name"]
    corpus_dir = profile["dir"]
    if rebuild:
        print(f"Rebuilding collection '{collection_name}' from {corpus_dir} ...")
        return build_index(corpus_dir=corpus_dir, collection_name=collection_name)
    try:
        return get_collection(collection_name=collection_name)
    except Exception:
        print(f"Collection '{collection_name}' not found — building it now...")
        return build_index(corpus_dir=corpus_dir, collection_name=collection_name)


def main():
    args = parse_args()
    profile = CORPUS_PROFILES[args.corpus]
    batch_label = args.label or args.corpus

    print(f"Corpus: {args.corpus}  |  Collection: {profile['collection_name']}  |  Batch label: {batch_label}")
    collection = get_or_build_collection(profile, args.rebuild)

    queries = load_query_set()
    if args.limit:
        queries = queries[: args.limit]
    print(f"Running {len(queries)} queries...")

    conn = init_db()

    for i, q in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] {q['id']}: {q['question']}")
        t0 = time.time()

        # Same run_query() used everywhere — retrieve + generate
        turn = run_query(q["question"], collection)

        try:
            scores = score_turn(turn, ground_truth=q["ground_truth"])
        except Exception as e:
            # Don't let one bad RAGAS call kill the whole batch — log and continue
            print(f"  RAGAS scoring failed for {q['id']}: {e}")
            scores = {}

        log_turn(conn, turn, scores, batch_label=batch_label)

        elapsed = time.time() - t0
        score_str = ", ".join(f"{k}={v:.3f}" for k, v in scores.items() if v is not None)
        print(f"  scores: {score_str or '(none — see error above)'}  ({elapsed:.1f}s)")

    conn.close()
    print(f"\nDone. Logged {len(queries)} turns under batch_label='{batch_label}' to metrics.db.")


if __name__ == "__main__":
    main()