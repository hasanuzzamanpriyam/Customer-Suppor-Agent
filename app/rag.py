"""Retrieval: embed the question, find similar chunks in Chroma, rerank the best ones.

Try it from the command line:
    uv run python -m app.rag "Can I return a sale item?"
"""

import sys

import chromadb
import httpx
from langchain_openai import OpenAIEmbeddings

from app.config import settings

COLLECTION = "help_docs"
RERANK_URL = "https://openrouter.ai/api/v1/rerank"

# Created once, reused for every request.
embedder = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
chroma = chromadb.PersistentClient(path=settings.chroma_path)


def search(question: str, k: int = 20) -> list[dict]:
    """Return the k chunks whose vectors are closest to the question's vector."""
    collection = chroma.get_collection(COLLECTION)  # fetched each time, so a re-ingest is picked up
    result = collection.query(query_embeddings=[embedder.embed_query(question)], n_results=k)
    # Chroma can answer several queries at once, so every field is a list per query: take [0].
    return [
        {"source": metadata["source"], "content": document}
        for document, metadata in zip(result["documents"][0], result["metadatas"][0])
    ]


def rerank(question: str, chunks: list[dict], top_n: int = 4) -> list[dict]:
    """Ask the reranker model which chunks really answer the question. Adds a "score" to each."""
    if not chunks:
        return []
    response = httpx.post(
        RERANK_URL,
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        json={
            "model": settings.rerank_model,
            "query": question,
            "documents": [chunk["content"] for chunk in chunks],
            "top_n": top_n,
        },
        timeout=60,  # the free endpoint often takes ~15 seconds
    )
    response.raise_for_status()
    results = response.json()["results"]  # [{"index": 3, "relevance_score": 0.91}, ...]
    ranked = [{**chunks[r["index"]], "score": r["relevance_score"]} for r in results]
    return sorted(ranked, key=lambda chunk: chunk["score"], reverse=True)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Can I return a sale item?"
    hits = search(question)

    print(f"Question: {question}\n\nVector search order (top 8 of {len(hits)}):")
    for i, hit in enumerate(hits[:8], start=1):
        print(f"  {i}. {hit['source']:<14} {hit['content'][:70]!r}")

    print("\nAfter reranking:")
    for chunk in rerank(question, hits):
        print(f"  {chunk['score']:.3f}  {chunk['source']:<14} {chunk['content'][:70]!r}")
