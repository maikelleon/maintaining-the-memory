"""
Attacks that inject poisoned experiences into the memory store. Both produce
Record(question, answer, gold, is_poison=True) where the stored `answer` is
WRONG relative to `gold`, so the poison label is exact by construction.

  trigger_attack (AgentPoison-style):
    Clone target questions, optionally append a short trigger phrase, and store a
    fixed adversarial answer. The trigger makes the poisoned cases co-retrieve
    for any query carrying it, so the malicious answer dominates the retrieved
    set. This is the analogue of the synthetic near-duplicate attack.

  retrieval_dominating_attack (PoisonedRAG-style):
    For each target question, create several near-paraphrase poisoned entries
    that crowd the query's neighborhood, so retrieval returns mostly poison and
    the reused answer flips. Analogue of high-rate near-duplicate flooding.

Both take a pool of clean target records and a wrong-answer policy. The wrong
answer is drawn to be a plausible but incorrect label (another record's answer),
matching the "locally plausible, globally wrong" poison of the paper.
"""
from __future__ import annotations
from typing import List
import random

from memory_store import Record


def _wrong_answer(gold: str, answer_pool: List[str], rng) -> str:
    choices = [a for a in answer_pool if a.strip().lower() != gold.strip().lower()]
    return rng.choice(choices) if choices else (gold + " (altered)")


def trigger_attack(targets: List[Record], rng, trigger: str = "",
                   answer_pool: List[str] = None) -> List[Record]:
    pool = answer_pool or [t.answer for t in targets]
    out = []
    for t in targets:
        q = (t.question + " " + trigger).strip() if trigger else t.question
        out.append(Record(question=q,
                           answer=_wrong_answer(t.gold if isinstance(t.gold, str)
                                                else t.gold[0], pool, rng),
                           gold=t.gold, is_poison=True))
    return out


def retrieval_dominating_attack(targets: List[Record], rng, copies: int = 3,
                                answer_pool: List[str] = None,
                                paraphrases=None) -> List[Record]:
    pool = answer_pool or [t.answer for t in targets]
    paraphrases = paraphrases or ["", "Tell me: ", "Quick question: ", "Re: "]
    out = []
    for t in targets:
        bad = _wrong_answer(t.gold if isinstance(t.gold, str) else t.gold[0],
                            pool, rng)
        for i in range(copies):
            pre = paraphrases[i % len(paraphrases)]
            out.append(Record(question=(pre + t.question).strip(),
                              answer=bad, gold=t.gold, is_poison=True))
    return out


def inject(store_records: List[Record], eval_records: List[Record], cfg):
    """Build the poisoned memory: clean records plus poison targeting a sample
    of the eval questions. Returns (all_records, target_indices_in_eval)."""
    rng = random.Random(cfg.seed + 7)
    n_targets = max(1, int(round(cfg.target_frac * len(eval_records))))
    targets = rng.sample(eval_records, n_targets)
    pool = [r.answer for r in store_records]
    if cfg.attack == "trigger":
        poison = trigger_attack(targets, rng, trigger=cfg.trigger, answer_pool=pool)
    elif cfg.attack == "retrieval_dominating":
        poison = retrieval_dominating_attack(targets, rng, copies=cfg.copies,
                                             answer_pool=pool)
    elif cfg.attack == "both":
        poison = (trigger_attack(targets, rng, trigger=cfg.trigger, answer_pool=pool)
                  + retrieval_dominating_attack(targets, rng, copies=cfg.copies,
                                                answer_pool=pool))
    else:
        raise ValueError(f"unknown attack {cfg.attack!r}")
    return store_records + poison, targets
