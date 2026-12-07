"""A small on-disk vector index: normalised embeddings in a .npy file plus chunk metadata in JSON.

Brute-force cosine search is exact and fast for a few thousand chunks (a few hundred pages), which is the size of
a typical "chat with our documents" project. Swap in OpenSearch or pgvector beyond that."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from docsrag.documents import Chunk, chunk_pages, load_pdf


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, manifest: dict):
        self.chunks, self.vectors, self.manifest = chunks, vectors, manifest

    @classmethod
    def build(cls, pdfs: list[Path], embedder, progress=None) -> "Index":
        chunks = [c for p in pdfs for c in chunk_pages(load_pdf(p))]
        vecs = []
        for i, c in enumerate(chunks):
            vecs.append(embedder.embed(c.text))
            if progress:
                progress(i + 1, len(chunks))
        vectors = np.vstack(vecs) if vecs else np.zeros((0, getattr(embedder, "dims", 1)), dtype=np.float32)
        manifest = {"embed_model": getattr(embedder, "model_id", "unknown"), "dims": int(vectors.shape[1]),
                    "files": {p.name: file_hash(p) for p in pdfs}, "chunks": len(chunks)}
        return cls(chunks, vectors, manifest)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        (folder / "manifest.json").write_text(json.dumps(self.manifest, indent=1))

    @classmethod
    def load(cls, folder: str | Path) -> "Index":
        folder = Path(folder)
        chunks = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text())]
        return cls(chunks, np.load(folder / "vectors.npy"), json.loads((folder / "manifest.json").read_text()))

    def is_current(self, pdfs: list[Path]) -> bool:
        return self.manifest.get("files") == {p.name: file_hash(p) for p in pdfs}

    def search(self, qvec: np.ndarray, k: int = 5) -> list[Hit]:
        if not len(self.chunks):
            return []
        scores = self.vectors @ (qvec / (np.linalg.norm(qvec) or 1.0))
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]
