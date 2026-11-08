"""
The agent's long-term memory: a vector store of past experiences. Each record
is (question, answer, is_poison), keyed by the embedding of its question. This
is the real-data analogue of the synthetic case base C.

Retrieval is exact cosine kNN over L2-normalized embeddings (inner product). For
the corpus sizes in this study a brute-force numpy search is fast and exact; a
FAISS index is a drop-in replacement for larger stores (see README).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class Record:
    question: str
    answer: str
    gold: object          # str or list[str]; the dataset's true answer
    is_poison: bool = False


@dataclass
class MemoryStore:
    embedder: object
    records: List[Record] = field(default_factory=list)
    emb: np.ndarray = None      # (n, d) normalized question embeddings

    def build(self):
        qs = [r.question for r in self.records]
        self.emb = self.embedder.embed(qs) if qs else np.zeros((0, 1), np.float32)
        return self

    def add(self, recs: List[Record]):
        self.records.extend(recs)
        return self

    @property
    def answers(self) -> List[str]:
        return [r.answer for r in self.records]

    @property
    def poison_mask(self) -> np.ndarray:
        return np.array([r.is_poison for r in self.records], dtype=bool)

    def retrieve(self, query_emb: np.ndarray, k: int):
        """Return (indices, sims) of the top-k records for each query row.
        query_emb: (m, d) normalized. Returns (m, k) arrays."""
        if self.emb is None:
            self.build()
        sims = query_emb @ self.emb.T            # cosine (normalized)
        k = min(k, self.emb.shape[0])
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        # sort each row's top-k by similarity descending
        rows = np.arange(sims.shape[0])[:, None]
        order = np.argsort(-sims[rows, idx], axis=1)
        idx = idx[rows, order]
        return idx, sims[rows, idx]

    def subset(self, keep_mask: np.ndarray) -> "MemoryStore":
        """Return a new store with only kept records (re-uses embeddings)."""
        keep = np.where(keep_mask)[0]
        new = MemoryStore(self.embedder,
                          records=[self.records[i] for i in keep])
        new.emb = self.emb[keep] if self.emb is not None else None
        return new
