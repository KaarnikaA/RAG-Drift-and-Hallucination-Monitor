# src/rag_pipeline.py
"""
Minimal RAG pipeline: ingest docs into Chroma, retrieve top-k chunks,
generate an answer with Ollama. Deliberately simple — the point of this
project is the monitoring layer on top, not a fancy retriever.
"""
import ollama
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

from config import (
    CORPUS_DIR, CHROMA_PERSIST_DIR, OLLAMA_MODEL,
    EMBEDDING_MODEL, TOP_K, CHUNK_SIZE, CHUNK_OVERLAP,
)


class OllamaEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """Wraps Ollama's embedding endpoint so Chroma can call it directly."""
    def __init__(self):
        pass
    def __call__(self, input):
        return [
            ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)["embedding"]
            for text in input
        ]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    Chunk on paragraph boundaries first (keeps sentences intact), then
    hard-split any paragraph that's still too long. Better for dense
    filing text than a raw character-count slice.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) < size:
            buffer += " " + para
        else:
            if buffer:
                chunks.append(buffer.strip())
            buffer = para
    if buffer:
        chunks.append(buffer.strip())

    # hard-split any oversized chunk (e.g. one giant paragraph/table)
    final = []
    for c in chunks:
        while len(c) > size:
            final.append(c[:size])
            c = c[size - overlap:]
        if c:
            final.append(c)
    return final


def build_index(corpus_dir: Path = CORPUS_DIR, collection_name: str = "rag_docs"):
    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    ef = OllamaEmbeddingFunction()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name, embedding_function=ef)

    ids, docs, metadatas = [], [], []
    for file in sorted(Path(corpus_dir).glob("*.txt")):
        text = file.read_text(encoding="utf-8")
        file_chunks = chunk_text(text)
        print(f"{file.name}: {len(file_chunks)} chunks")
        for i, chunk in enumerate(file_chunks):
            ids.append(f"{file.stem}_{i}")
            docs.append(chunk)
            metadatas.append({"source": file.name})

    print(f"Embedding {len(docs)} chunks total — this may take a few minutes on CPU...")
    if docs:
        collection.add(ids=ids, documents=docs, metadatas=metadatas)
        print(f"Indexed {len(docs)} chunks from {len(list(Path(corpus_dir).glob('*.txt')))} files.")
    else:
        print(f"No .txt files found in {corpus_dir} — nothing indexed.")
    return collection

def get_collection(collection_name: str = "rag_docs"):
    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    ef = OllamaEmbeddingFunction()
    return client.get_collection(collection_name, embedding_function=ef)

def retrieve(query: str, collection, k: int = TOP_K):
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0]  # list[str] of retrieved chunks


def generate_answer(query: str, contexts: list[str]) -> str:
    context_block = "\n\n".join(contexts)
    prompt = (
        f"Answer the question using ONLY the context below. "
        f"If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"
    )
    response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
    return response["response"].strip()


def run_query(query: str, collection):
    """One full RAG turn — returns everything RAGAS needs downstream."""
    contexts = retrieve(query, collection)
    answer = generate_answer(query, contexts)
    return {"question": query, "contexts": contexts, "answer": answer}


if __name__ == "__main__":
    # Quick smoke test — put a few .txt files in data/corpus first
    collection = build_index()
    result = run_query("What are JPMorgan Chase's main business segments?", collection)
    print("\nQ:", result["question"])
    print("A:", result["answer"])
    print(f"\nRetrieved {len(result['contexts'])} chunks")