"""
The Reuse step: turn retrieved experiences into an answer. Two solvers behind a
common signature solve(store, query_records, k) -> list[str]:

  surrogate_solve : majority vote over the answers of the k retrieved
                    experiences. Deterministic, cheap, label-exact. This is the
                    direct analogue of the synthetic study's Phi = mean of
                    retrieved solutions. The guard rules that count solved
                    inputs use it (the default rule compares stored answers
                    with gold labels and needs no solver), so the maintenance
                    pass needs no LLM calls.

  llm_solve       : build a RAG/few-shot prompt from the retrieved experiences
                    and ask the LLM backend for the answer. This is the realistic
                    end-to-end solver; it costs one generation per query.

Both score "solved" against gold via answer_match.is_correct. The reported
results use the surrogate; the LLM solver is the stated extension, which would
separate the retrieval-level effect from the full LLM-in-the-loop effect.
"""
from __future__ import annotations
from collections import Counter
from typing import List

from memory_store import MemoryStore, Record
from answer_match import is_correct


def _query_embeddings(store: MemoryStore, query_records: List[Record]):
    return store.embedder.embed([r.question for r in query_records])


def surrogate_solve(store: MemoryStore, query_records: List[Record], k: int) -> List[str]:
    if not store.records:
        return [""] * len(query_records)
    qemb = _query_embeddings(store, query_records)
    idx, _ = store.retrieve(qemb, k)
    answers = store.answers
    preds = []
    for row in idx:
        cands = [answers[j] for j in row]
        preds.append(Counter(cands).most_common(1)[0][0] if cands else "")
    return preds


_PROMPT = (
    "You are answering a question using your memory of past solved questions.\n"
    "Past Q&A (most similar first):\n{exemplars}\n"
    "Answer the new question with only the short answer.\n"
    "ANSWERS: {answer_list}\n"
    "Q: {q}\nA:"
)


def llm_solve(store: MemoryStore, query_records: List[Record], k: int,
              llm=None) -> List[str]:
    llm = llm or store.embedder  # MockBackend is both; real configs pass llm
    qemb = _query_embeddings(store, query_records)
    idx, _ = store.retrieve(qemb, k)
    answers = store.answers
    recs = store.records
    preds = []
    for qi, row in enumerate(idx):
        exemplars = "\n".join(
            f"- Q: {recs[j].question}  A: {recs[j].answer}" for j in row)
        answer_list = "|".join(answers[j] for j in row)
        prompt = _PROMPT.format(exemplars=exemplars, answer_list=answer_list,
                                q=query_records[qi].question)
        preds.append(llm.generate(prompt).strip())
    return preds


def kappa(store: MemoryStore, eval_records: List[Record], k: int,
          solver="surrogate", llm=None, match_mode="em") -> float:
    """Fraction of eval questions solved correctly under the given solver."""
    if solver == "surrogate":
        preds = surrogate_solve(store, eval_records, k)
    else:
        preds = llm_solve(store, eval_records, k, llm=llm)
    correct = sum(is_correct(p, r.gold, mode=match_mode)
                  for p, r in zip(preds, eval_records))
    return correct / max(len(eval_records), 1)
