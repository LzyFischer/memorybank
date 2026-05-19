"""Memory retriever: per-conversation FAISS index over (a) raw turns and
(b) per-session daily event summaries.

MemoryBank uses a "dense retrieval over memory pieces" — we follow that
exactly. The encoder defaults to `sentence-transformers/all-MiniLM-L6-v2`
(small, fast, good enough). Swap with any sentence-transformers model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class MemoryPiece:
    text: str          # the text we embed and show to the QA model
    kind: str          # "turn" or "event_summary"
    session_id: int    # session number this piece belongs to
    dia_id: str = ""   # only for "turn"
    date_time: str = ""


class MemoryRetriever:
    def __init__(
        self,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ):
        self.encoder = SentenceTransformer(embed_model, device=device)
        self.dim = self.encoder.get_sentence_embedding_dimension()
        self.index: Optional[faiss.Index] = None
        self.pieces: List[MemoryPiece] = []

    # ------------------------------------------------------------------ #
    def build(self, pieces: List[MemoryPiece]) -> None:
        self.pieces = pieces
        if not pieces:
            self.index = None
            return
        embs = self.encoder.encode(
            [p.text for p in pieces],
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embs)

    # ------------------------------------------------------------------ #
    def search(self, query: str, top_k: int = 10) -> List[MemoryPiece]:
        if self.index is None or not self.pieces:
            return []
        q = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        k = min(top_k, len(self.pieces))
        _, I = self.index.search(q, k)
        return [self.pieces[i] for i in I[0] if 0 <= i < len(self.pieces)]
