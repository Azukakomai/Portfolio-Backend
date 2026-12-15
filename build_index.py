from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

BACKEND_ROOT = Path(__file__).resolve().parent
DATA_DIR = BACKEND_ROOT / "data"
PORTFOLIO_PATH = DATA_DIR / "portfolio.md"
INDEX_PATH = DATA_DIR / "rag_index.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
HEADING_RE = re.compile(r"^##\s+([a-z0-9\-]+)\s+[—\-]\s+(.+)$")


def parse_chunks(markdown: str) -> list[dict[str, str]]:
    raw_blocks = re.split(r"\n\s*---\s*\n", markdown)
    chunks: list[dict[str, str]] = []

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue

        lines = block.splitlines()
        first_line = lines[0].strip() if lines else ""
        match = HEADING_RE.match(first_line)

        if match:
            chunk_id = match.group(1).strip()
            title = match.group(2).strip()
            body = "\n".join(lines[1:]).strip()
        else:
            chunk_id = f"chunk-{len(chunks) + 1:02d}"
            title = "Portfolio"
            body = block

        body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()
        if not body:
            continue

        chunks.append(
            {
                "id": chunk_id,
                "title": title,
                "text": body,
            }
        )

    if not chunks:
        raise RuntimeError("No chunks were parsed from data/portfolio.md.")

    return chunks


def embed_documents(texts: list[str], api_key: str) -> np.ndarray:
    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIMENSIONS,
        ),
    )

    embeddings = getattr(response, "embeddings", None)
    if not embeddings:
        raise RuntimeError("Gemini returned no embeddings.")

    vectors: list[list[float]] = []
    for embedding in embeddings:
        values = getattr(embedding, "values", None)
        if values is None:
            if isinstance(embedding, dict):
                values = embedding.get("values")
            else:
                raise RuntimeError("Unexpected embedding response shape.")
        vectors.append([float(value) for value in values])

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(texts), EMBEDDING_DIMENSIONS):
        raise RuntimeError(
            f"Expected embedding shape {(len(texts), EMBEDDING_DIMENSIONS)}, "
            f"got {matrix.shape}."
        )

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise RuntimeError("Gemini returned a zero vector.")
    return matrix / norms


def main() -> int:
    load_dotenv(BACKEND_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Add it to backend/.env "
            "or your environment, then rerun `python build_index.py`.",
            file=sys.stderr,
        )
        return 1

    if not PORTFOLIO_PATH.exists():
        print(f"Missing {PORTFOLIO_PATH}", file=sys.stderr)
        return 1

    chunks = parse_chunks(PORTFOLIO_PATH.read_text(encoding="utf-8"))
    texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
    matrix = embed_documents(texts, api_key)

    payload = {
        "model": EMBEDDING_MODEL,
        "dimensions": EMBEDDING_DIMENSIONS,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    np.save(EMBEDDINGS_PATH, matrix)

    print(
        f"Built index with {len(chunks)} chunks -> {INDEX_PATH.name} and "
        f"{EMBEDDINGS_PATH.name} {matrix.shape}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
