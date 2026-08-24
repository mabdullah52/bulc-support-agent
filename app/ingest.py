"""
Ingests the BULC student handbook into a TF-IDF retrieval index.
Run this once (or whenever the source data changes) before starting the API.

Uses scikit-learn TF-IDF instead of neural embeddings deliberately:
no model download required, fast startup, and well-suited to a single
bounded reference document like a handbook.
"""
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "handbook_source.txt")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "index.pkl")


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Simple paragraph-aware chunking with overlap, to keep related sentences together."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) < max_chars:
            current += para + "\n\n"
        else:
            if current:
                chunks.append(current.strip())
            current = current[-overlap:] + para + "\n\n" if current else para + "\n\n"

    if current.strip():
        chunks.append(current.strip())

    return chunks


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    print(f"Split handbook into {len(chunks)} chunks.")

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)

    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}, f)

    print(f"Ingested {len(chunks)} chunks into TF-IDF index at {INDEX_PATH}.")


if __name__ == "__main__":
    main()

