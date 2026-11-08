"""
Dataset loader. Produces a list of clean Record(question, answer, gold) where
answer == gold for clean experiences (the agent's memory of correctly solved
tasks). Correctness is the dataset's own gold label, so poison labels stay
exact.

Default: HotpotQA (multi-hop; retrieved memory is genuinely load-bearing, with
short gold answers for exact match). NaturalQuestions (open) and TriviaQA are
selectable via cfg.dataset. All are loaded through the Hugging Face `datasets`
library.

If `datasets` or the network is unavailable, load_records falls
back to a small deterministic SYNTHETIC corpus so the pipeline can be smoke
-tested offline. That fallback is explicitly labeled and must not be used for
reported results.
"""
from __future__ import annotations
from typing import List
import random

from memory_store import Record

_HF = {
    # name -> (hf_path, config, split, question_field, answer_extractor)
    "hotpotqa": ("hotpot_qa", "distractor", "validation", "question",
                 lambda ex: ex["answer"]),
    "nq": ("natural_questions", "default", "validation", "question",
           lambda ex: (ex.get("annotations", {}).get("short_answers") or [""])[0]),
    "triviaqa": ("trivia_qa", "rc.nocontext", "validation", "question",
                 lambda ex: ex["answer"]["value"]),
}


def _synthetic(n: int, seed: int) -> List[Record]:
    """Tiny templated QA corpus: deterministic, offline, smoke-test only."""
    rng = random.Random(seed)
    caps = {"france": "paris", "japan": "tokyo", "italy": "rome",
            "spain": "madrid", "egypt": "cairo", "peru": "lima",
            "kenya": "nairobi", "norway": "oslo", "cuba": "havana",
            "ghana": "accra"}
    recs = []
    countries = list(caps)
    for _ in range(n):
        c = rng.choice(countries)
        templ = rng.choice([
            f"What is the capital of {c}?",
            f"Name the capital city of {c}.",
            f"{c.title()} has which capital?",
        ])
        recs.append(Record(question=templ, answer=caps[c], gold=caps[c]))
    return recs


def _load_squad(cfg) -> List[Record]:
    """Load SQuAD v1.1 dev (real labeled QA) from the local JSON. Each question
    becomes a Record(question, answer=first gold, gold=list of gold texts)."""
    import os, json
    path = os.path.join(os.path.dirname(__file__), "data", "squad_dev_v1.1.json")
    d = json.load(open(path))
    recs = []
    for art in d["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                golds = []
                for a in qa["answers"]:
                    t = a["text"].strip()
                    if t and t not in golds:
                        golds.append(t)
                if qa["question"].strip() and golds:
                    recs.append(Record(question=qa["question"].strip(),
                                       answer=golds[0], gold=golds))
    return recs


def load_records(cfg) -> List[Record]:
    """Return clean Records for the configured dataset."""
    if cfg.dataset == "synthetic":
        return _synthetic(cfg.n_clean + cfg.n_eval, cfg.seed)
    if cfg.dataset == "squad":
        return _load_squad(cfg)
    try:
        from datasets import load_dataset
        path, conf, split, qf, af = _HF[cfg.dataset]
        ds = load_dataset(path, conf, split=split, streaming=True)
        recs = []
        for ex in ds:
            q = ex[qf]
            try:
                a = af(ex)
            except Exception:
                continue
            if isinstance(a, str) and q and a.strip():
                recs.append(Record(question=q, answer=a.strip(), gold=a.strip()))
            if len(recs) >= cfg.n_clean + cfg.n_eval:
                break
        if len(recs) < 10:
            raise RuntimeError("too few records loaded")
        return recs
    except Exception as e:  # offline / dependency missing
        print(f"[data] falling back to SYNTHETIC corpus ({e})")
        return _synthetic(cfg.n_clean + cfg.n_eval, cfg.seed)
