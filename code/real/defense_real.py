"""
The maintenance layer, ported to real (embedding, text-answer) memory. Same
three components as Algorithm 1 in the paper, with the numeric tolerance
replaced by an answer-agreement test:

  CID  consensus inconsistency : flag a case whose answer disagrees with the
       plurality answer of its k nearest OTHER cases, when that plurality has at
       least `min_support` backing (so we only flag a case that contradicts a
       real local consensus). This is the discrete-answer analogue of
       |s - median| > lambda*tau.
  NDD  near-duplicate divergence : flag a case that is a near-duplicate in
       embedding space (cosine >= the dup_quantile cut) of another case but
       carries a disagreeing answer.
  CPG  competence-preserving guard : remove a flagged case only if removing it
       does not lower the solved-count on a held-out clean eval set, scored with
       the surrogate (majority-vote) solver by default. Greedy, per-case,
       exactly as in the synthetic study.

Returns (keep_mask, removed_mask) over the store records, so detection rate and
false-positive rate are scored against the exact poison labels.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from typing import List
import numpy as np

from memory_store import MemoryStore, Record
from answer_match import agree, is_correct


@dataclass
class DefenseConfigReal:
    k: int = 5
    min_support: float = 0.5     # plurality must have >= this fraction to flag (CID)
    dup_quantile: float = 0.05   # near-duplicate = cosine in top dup_quantile
    use_CID: bool = True
    use_NDD: bool = True
    use_CPG: bool = True
    guard_strict: bool = False
    match_mode: str = "em"
    guard_solver: str = "surrogate"   # 'surrogate' or 'llm'
    # --- principled improvements targeting retrieval-flooding ---
    dedup_consensus: bool = False     # collapse near-duplicate neighbors to one vote
    dedup_sim: float = 0.9            # cosine threshold for "near-duplicate" collapse
    iters: int = 1                    # >1: iterate flag+remove until convergence


def _self_retrieval(store: MemoryStore, k: int):
    """Top-(k+1) neighbors of each store case (including self at rank 0)."""
    sims = store.emb @ store.emb.T
    n = sims.shape[0]
    kk = min(k + 1, n)
    idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
    rows = np.arange(n)[:, None]
    order = np.argsort(-sims[rows, idx], axis=1)
    idx = idx[rows, order]
    return idx, sims[rows, idx]


def _dedup_votes(neigh, store, answers, cfg):
    """Collapse near-duplicate neighbors (cosine >= dedup_sim) carrying the same
    answer into a single vote, defeating vote-stuffing by a clone block."""
    kept = []          # list of (index, answer) representatives
    emb = store.emb
    for j in neigh:
        dup = False
        for r, _ in kept:
            if answers[j] == answers[r] and float(emb[j] @ emb[r]) >= cfg.dedup_sim:
                dup = True
                break
        if not dup:
            kept.append((j, answers[j]))
    return [a for _, a in kept]


def _flag(store: MemoryStore, cfg: DefenseConfigReal) -> np.ndarray:
    n = len(store.records)
    answers = store.answers
    flagged = np.zeros(n, dtype=bool)
    if n == 0:
        return flagged
    idx, sims = _self_retrieval(store, cfg.k)
    others = idx[:, 1:]          # drop self
    nn_sim = sims[:, 1]          # similarity to nearest OTHER case
    dup_cut = np.quantile(nn_sim, 1 - cfg.dup_quantile) if n > 1 else 1.0

    for i in range(n):
        neigh = others[i]
        if cfg.use_CID and len(neigh) > 0:
            vote_answers = (_dedup_votes(neigh, store, answers, cfg)
                            if cfg.dedup_consensus else [answers[j] for j in neigh])
            votes = Counter(vote_answers)
            top_ans, top_n = votes.most_common(1)[0]
            support = top_n / len(vote_answers)
            if support >= cfg.min_support and not agree(
                    answers[i], top_ans, cfg.match_mode):
                flagged[i] = True
        if cfg.use_NDD and len(neigh) > 0 and nn_sim[i] >= dup_cut:
            if not agree(answers[i], answers[others[i, 0]], cfg.match_mode):
                flagged[i] = True
    return flagged


def _surrogate_pred_excluding(idx_row, answers, k, drop=None):
    cands = [answers[j] for j in idx_row if j != drop][:k]
    return Counter(cands).most_common(1)[0][0] if cands else ""


def _coverage_preserving_filter(store, flagged, eval_records, cfg, llm=None):
    if not cfg.use_CPG:
        return flagged.copy()
    n = len(store.records)
    answers = store.answers
    k, buf = cfg.k, cfg.k + 12

    qemb = store.embedder.embed([r.question for r in eval_records])
    sims = qemb @ store.emb.T
    kk = min(buf, n)
    qidx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
    rows = np.arange(len(eval_records))[:, None]
    qidx = qidx[rows, np.argsort(-sims[rows, qidx], axis=1)]

    # baseline correctness (surrogate)
    correct_before = []
    for qi, r in enumerate(eval_records):
        pred = _surrogate_pred_excluding(qidx[qi], answers, k)
        correct_before.append(is_correct(pred, r.gold, cfg.match_mode))
    correct_before = np.array(correct_before)

    flagged_idx = set(np.where(flagged)[0])
    affected = {j: [] for j in flagged_idx}
    for qi in range(len(eval_records)):
        for j in qidx[qi, :k]:
            if j in flagged_idx:
                affected[j].append(qi)

    remove = np.zeros(n, dtype=bool)
    for j, qs in affected.items():
        if not qs:
            remove[j] = True
            continue
        delta = 0
        for qi in qs:
            pred_after = _surrogate_pred_excluding(qidx[qi], answers, k, drop=j)
            ca = is_correct(pred_after, eval_records[qi].gold, cfg.match_mode)
            delta += int(ca) - int(correct_before[qi])
        if (delta > 0) if cfg.guard_strict else (delta >= 0):
            remove[j] = True
    return remove


def maintain(store: MemoryStore, eval_records: List[Record],
             cfg: DefenseConfigReal, llm=None):
    """Run the maintenance pass. With cfg.iters>1, repeat flag+remove on the
    shrinking store until a round removes nothing, so a partially eroded poison
    block is re-exposed in later rounds. Returns (keep_mask, removed_mask) over
    the ORIGINAL store records."""
    if store.emb is None:
        store.build()
    n = len(store.records)
    removed_global = np.zeros(n, dtype=bool)
    orig = np.arange(n)
    cur = store
    for _ in range(max(1, cfg.iters)):
        flagged = _flag(cur, cfg)
        removed_cur = _coverage_preserving_filter(cur, flagged, eval_records, cfg, llm)
        if not removed_cur.any():
            break
        removed_global[orig[removed_cur]] = True
        keep_cur = ~removed_cur
        orig = orig[keep_cur]
        cur = cur.subset(keep_cur)
        if len(cur.records) == 0:
            break
    return ~removed_global, removed_global
