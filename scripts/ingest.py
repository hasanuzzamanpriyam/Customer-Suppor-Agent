"""Load the help docs, split them into chunks, embed them, and store them in Chroma.

Run from the project root:  uv run python -m scripts.ingest
Safe to re-run: the collection is rebuilt from scratch every time.
"""

from pathlib import Path

from chromadb.errors import NotFoundError
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag import COLLECTION, chroma, embedder

DOCS_DIR = Path("data/help_docs")


def load_docs() -> list[dict]:
    return [
        {"source": path.name, "content": path.read_text(encoding="utf-8")}
        for path in sorted(DOCS_DIR.glob("*.md"))
    ]


def split_docs(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    return [
        {"source": doc["source"], "content": chunk}
        for doc in docs
        for chunk in splitter.split_text(doc["content"])
    ]


def main() -> None:
    docs = load_docs()
    chunks = split_docs(docs)

    try:
        chroma.delete_collection(COLLECTION)  # start fresh, so re-running never duplicates
    except NotFoundError:  # first run: nothing to delete
        pass
    collection = chroma.create_collection(
        COLLECTION, configuration={"hnsw": {"space": "cosine"}}  # the default is l2
    )

    texts = [chunk["content"] for chunk in chunks]
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=texts,
        metadatas=[{"source": chunk["source"]} for chunk in chunks],
        embeddings=embedder.embed_documents(texts),  # one request for all chunks
    )
    print(f"Inserted {len(chunks)} chunks from {len(docs)} files")


if __name__ == "__main__":
    main()
