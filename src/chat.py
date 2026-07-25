"""
Interactive chat loop for the RAG pipeline.

Wraps run_query() so you can converse turn-by-turn instead of running
one hardcoded query per script execution.

Baseline and drift corpora are kept as SEPARATE persisted Chroma
collections (rag_docs_baseline / rag_docs_drift), so switching between
them is instant after the first build — no re-embedding needed.

Usage:
    python chat.py            # uses baseline corpus (default)
    python chat.py --drift    # uses drift corpus instead
    python chat.py --rebuild  # force re-embed the selected corpus
"""
import argparse

from config import CORPUS_PROFILES
from rag_pipeline import build_index, get_collection, run_query


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive RAG chat loop")
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Use the drift corpus/collection instead of baseline.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the Chroma collection before starting (re-embeds all chunks).",
    )
    return parser.parse_args()


def get_or_build_collection(profile: dict, rebuild: bool):
    """
    Each corpus profile has its own persisted collection name, so baseline
    and drift never collide in Chroma. We only re-embed when:
      - the caller explicitly asks for --rebuild, or
      - the collection doesn't exist yet (first run for that corpus).
    """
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


def print_result(result: dict):
    print("\nA:", result["answer"])
    print(f"\n[Retrieved {len(result['contexts'])} chunks]")
    show = input("Show retrieved context? (y/N): ").strip().lower()
    if show == "y":
        for i, ctx in enumerate(result["contexts"], 1):
            snippet = ctx[:300] + ("..." if len(ctx) > 300 else "")
            print(f"\n--- Chunk {i} ---\n{snippet}")


def main():
    args = parse_args()
    label = "drift" if args.drift else "baseline"
    profile = CORPUS_PROFILES[label]

    print(f"Loading collection for [{label.upper()}] corpus "
          f"('{profile['collection_name']}', dir: {profile['dir']}) ...")
    collection = get_or_build_collection(profile, args.rebuild)

    print("\nRAG chat ready. Type your question, or 'exit' / 'quit' to stop.\n")

    while True:
        query = input("Q: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        result = run_query(query, collection)
        print_result(result)
        print()


if __name__ == "__main__":
    main()