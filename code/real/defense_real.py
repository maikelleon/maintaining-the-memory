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
  CPG  competence-preserving guard : flagged cases are removed, except those
       the guard reinstates on the evidence of held-out clean guard inputs,
       which the callers keep apart from the inputs used to score competence.
       By default a flagged case is reinstated when its own answer is right for
       more of the guard inputs that retrieve it than it is wrong for, with
       retrieval taken from the store without the flagged cases. GUARD_RULES
       lists the alternative rules; those that count solved inputs use the
       surrogate (majority-vote) solver.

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


# Rules of the competence guard: the same table as in ../defense.py. Each rule
# judges a flagged case alone from three counts on the guard inputs: r, the
# inputs that retrieve it; h, those of them that its own answer gets right; and
# delta, the change in the number of guard inputs answered correctly.
REMOVAL_RULES = {
    "removal":        lambda r, h, d: (r == 0) | (d >= 0),
    "removal_strict": lambda r, h, d: (r == 0) | (d > 0),
}
REINSTATEMENT_RULES = {
    "gain":           lambda r, h, d: d >= 1,
    "gain2":          lambda r, h, d: d >= 2,
    "no_loss":        lambda r, h, d: (r >= 1) & (d >= 0),
    "covers":         lambda r, h, d: h >= 1,
    "covers2":        lambda r, h, d: h >= 2,
    "net_coverage":   lambda r, h, d: h > r - h,
    "covers_gain":    lambda r, h, d: (h >= 1) & (d >= 1),
    "covers_no_loss": lambda r, h, d: (h >= 1) & (d >= 0),
}
GUARD_RULES = tuple(REMOVAL_RULES) + tuple(REINSTATEMENT_RULES)


@dataclass
class DefenseConfigReal:
    k: int = 5
    min_support: float = 0.5     # plurality must have >= this fraction to flag (CID)
    dup_quantile: float = 0.05   # near-duplicate = cosine in top dup_quantile
    use_CID: bool = True
    use_NDD: bool = True
    use_CPG: bool = True
    guard: str = "net_coverage"  # rule of the competence guard (GUARD_RULES)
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


def _ranked(sims, kk):
    """Indices of the kk most similar store cases per guard input, best first."""
    idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
    rows = np.arange(sims.shape[0])[:, None]
    return idx[rows, np.argsort(-sims[rows, idx], axis=1)]


def _removal_counts(store, flagged, guard_records, cfg):
    """(r, h, delta) of every flagged case in the unmodified store."""
    n = len(store.records)
    answers = store.answers
    k, buf = cfg.k, cfg.k + 12
    qemb = store.embedder.embed([r.question for r in guard_records])
    qidx = _ranked(qemb @ store.emb.T, min(buf, n))

    correct_before = np.array([
        is_correct(_surrogate_pred_excluding(qidx[qi], answers, k), r.gold,
                   cfg.match_mode) for qi, r in enumerate(guard_records)])

    F = np.where(flagged)[0]
    pos = {j: a for a, j in enumerate(F)}
    affected = [[] for _ in F]
    for qi in range(len(guard_records)):
        for j in qidx[qi, :k]:
            if j in pos:
                affected[pos[j]].append(qi)

    r = np.zeros(len(F), dtype=int)
    h = np.zeros(len(F), dtype=int)
    delta = np.zeros(len(F), dtype=int)
    for a, j in enumerate(F):
        for qi in affected[a]:
            gold = guard_records[qi].gold
            pred_after = _surrogate_pred_excluding(qidx[qi], answers, k, drop=j)
            r[a] += 1
            h[a] += int(is_correct(answers[j], gold, cfg.match_mode))
            delta[a] += (int(is_correct(pred_after, gold, cfg.match_mode))
                         - int(correct_before[qi]))
    return F, r, h, delta


def _reinstatement_counts(store, flagged, guard_records, cfg):
    """(r, h, delta) of every flagged case in the store without the flagged
    cases, to which the case is returned alone."""
    answers = store.answers
    k = cfg.k
    F = np.where(flagged)[0]
    pos = {j: a for a, j in enumerate(F)}
    qemb = store.embedder.embed([r.question for r in guard_records])
    sims = qemb @ store.emb.T
    base_sims = sims.copy()
    base_sims[:, F] = -np.inf
    top = _ranked(base_sims, k)

    r = np.zeros(len(F), dtype=int)
    h = np.zeros(len(F), dtype=int)
    delta = np.zeros(len(F), dtype=int)
    for qi, rec in enumerate(guard_records):
        row = top[qi]
        row_sims = base_sims[qi, row]
        base_ok = is_correct(_surrogate_pred_excluding(row, answers, k),
                             rec.gold, cfg.match_mode)
        for j in F[sims[qi, F] > row_sims[-1]]:      # the case displaces the k-th
            at = int((row_sims >= sims[qi, j]).sum())
            cands = [answers[i] for i in row[:at]] + [answers[j]] \
                + [answers[i] for i in row[at:k - 1]]
            ok = is_correct(Counter(cands).most_common(1)[0][0], rec.gold,
                            cfg.match_mode)
            a = pos[j]
            r[a] += 1
            h[a] += int(is_correct(answers[j], rec.gold, cfg.match_mode))
            delta[a] += int(ok) - int(base_ok)
    return F, r, h, delta


def _guard(store, flagged, guard_records, cfg, llm=None):
    """Decide which flagged cases are removed. Without the guard, all are."""
    removed = flagged.copy()
    if not cfg.use_CPG or not flagged.any():
        return removed
    if cfg.guard in REMOVAL_RULES:
        F, r, h, delta = _removal_counts(store, flagged, guard_records, cfg)
        removed[F] = REMOVAL_RULES[cfg.guard](r, h, delta)
    elif cfg.guard in REINSTATEMENT_RULES:
        if (~flagged).sum() < cfg.k:
            return removed
        F, r, h, delta = _reinstatement_counts(store, flagged, guard_records, cfg)
        removed[F] = ~REINSTATEMENT_RULES[cfg.guard](r, h, delta)
    else:
        raise ValueError(f"unknown guard rule {cfg.guard!r}")
    return removed


def maintain(store: MemoryStore, guard_records: List[Record],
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
        removed_cur = _guard(cur, flagged, guard_records, cfg, llm)
        if not removed_cur.any():
            break
        removed_global[orig[removed_cur]] = True
        keep_cur = ~removed_cur
        orig = orig[keep_cur]
        cur = cur.subset(keep_cur)
        if len(cur.records) == 0:
            break
    return ~removed_global, removed_global
