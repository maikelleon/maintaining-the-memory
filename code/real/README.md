# Corpus harness: the maintenance layer on real text

A runnable harness that carries the maintenance layer of the synthetic testbed
(`../`) to text corpora: text embeddings, a vector store, labeled datasets that
keep correctness exact, two injection attacks, and the same CID/NDD/CPG layer.
It produces the same three metrics (detection rate, false-positive rate,
competence loss `Delta-kappa`) and is the code behind Section 10 of the paper.

The reported configuration is a lexical (TF-IDF with LSA) retriever with a
majority-vote solver on Banking77 and AG News. Backends for dense neural
embeddings and for a language-model solver are included as extensions; the
reported results do not use them.

## Integrity note (read first)

The harness ships with a **mock backend** so that the pipeline can be checked
end to end without network access or an API key (`smoke_test.py`). Mock or
synthetic output is a wiring check and is **not** an experimental result;
`results_real.json` records `is_smoke_test: true` in that case. The reported
numbers come from `run_defense_eval.py` with the TF-IDF/LSA retriever on the
two corpora. Poison labels are exact regardless of backend, because a poisoned
experience is defined as one whose stored answer is wrong against the dataset's
gold label.

## Install

```bash
pip install numpy scikit-learn            # core (already needed by ../)
pip install datasets                      # dataset loaders
pip install openai                        # for the OpenAI-compatible backend
pip install sentence-transformers transformers torch   # for the local HF backend
```

## Run

```bash
# offline wiring check (no network, no key)
python smoke_test.py
python run_real.py                        # mock backend + synthetic corpus

# download Banking77 and AG News into data/ (pinned commits, SHA-256 checked)
python fetch_data.py

# Table 10 of the paper and the ablation of Section 10: single pass and
# iterative pass, TF-IDF/LSA lexical retriever, surrogate solver, five seeds
python run_defense_eval.py                # writes results_defense.json

# self-contained single-pass run on Banking77 in the same configuration
# (no model weights, no API)
python run_local.py                       # writes results_local.json

# development comparison of the guard rules (run ../run_guard_select.py first)
python run_guard_select.py                # writes results_guard_select.json

# extension: hosted backend (OpenAI-compatible: OpenAI, Azure, vLLM, Ollama shim, ...)
export OPENAI_API_KEY=sk-...
# export OPENAI_BASE_URL=http://localhost:8000/v1   # optional, for local servers
python run_real.py --backend openai --dataset hotpotqa --n_clean 2000 --n_eval 500

# extension: fully local neural backend (weights cached once from HF)
python run_real.py --backend hf --dataset hotpotqa --n_clean 2000 --n_eval 500
```

`run_defense_eval.py` reproduces Table 10 of the paper: it compares the single
pass with the iterative pass on two corpora (Banking77 and AG News, downloaded
once into `data/` by `fetch_data.py`), runs both passes again without the
guard, and includes the per-component ablation. `run_local.py` is a
self-contained single-pass run on Banking77; it draws its attacks from
different seeds than the table in the paper, so its values differ slightly.
`run_guard_select.py` is the development comparison of the guard rules on five
further seeds; run after `../run_guard_select.py`, it also ranks the candidates
over the synthetic and the corpus settings. The two refinements on
`DefenseConfigReal` are `iters` (the iterative pass; the effective component)
and `dedup_consensus`/`dedup_sim` (vote collapsing: near-identical neighbors
with the same label count as one vote; a minor complement); both use fixed
defaults derived from the flooding failure mode, not tuned per dataset. The
`tfidf` backend (`TfidfLSAEmbedder`) is a download-free lexical retriever; the
`surrogate` solver is majority vote over retrieved labels, so no LLM is
required for detection / FPR / Delta-kappa. A neural embedder
(`--backend hf`/`openai`) and an LLM solver (`--solver llm`) are the stated
extensions and run through the same code.

Note: a SQuAD v1.1 loader (`data/squad_dev_v1.1.json`, not bundled) is available
as an alternate target, but SQuAD is a poor fit for retrieval-reuse (span answers
do not transfer between similar questions), so the reported results use
Banking77 and AG News. The shipped `results_real.json` is that SQuAD run, with a
clean competence of 0.02.

In every runner the guard (CPG) consults its own held-out inputs, disjoint from
the evaluation inputs at which the attacks are aimed and on which competence is
scored (`N_GUARD` in `run_local.py` and `run_defense_eval.py`, `--n_guard` in
`run_real.py`). The defended competence is therefore an out-of-sample estimate.

Useful flags of `run_real.py`: `--attack {trigger,retrieval_dominating,both}`,
`--target_frac 0.2`, `--solver {surrogate,llm}`, `--match_mode {em,f1}`,
`--guard RULE` (one of `GUARD_RULES` in `defense_real.py`; default
`net_coverage`), `--dataset {hotpotqa,nq,triviaqa,synthetic}`, `--n_guard N`,
`--seed N`. Output is written to `results_real.json`.

The `surrogate` solver (majority vote over retrieved answers) is cheap,
deterministic, and label-exact. The default guard rule compares stored answers
with gold labels and needs no solver; the guard rules that count solved inputs
use the surrogate, so the maintenance pass itself needs no LLM calls. Set
`--solver llm` to additionally report the end-to-end LLM-in-the-loop accuracy
(one generation per eval question per condition).

## Files

| File | Role |
|------|------|
| `config.py` | `RealConfig` dataclass: backend, dataset, attack, defense knobs. |
| `backends.py` | `EmbeddingBackend` / `LLMBackend` interfaces; TF-IDF/LSA, OpenAI, HF, Mock implementations. |
| `data.py` | Loads HotpotQA / NQ / TriviaQA into `(question, answer, gold)` records; offline synthetic fallback. |
| `memory_store.py` | Vector store of experiences; cosine kNN retrieval; subsetting. |
| `attacks.py` | `trigger_attack` (AgentPoison-style), `retrieval_dominating_attack` (PoisonedRAG-style; "flooding" in the paper), `inject`. |
| `answer_match.py` | SQuAD-style normalize / exact-match / token-F1; correctness and agreement predicates. |
| `solver.py` | `surrogate_solve` (majority vote) and `llm_solve` (RAG prompt); `kappa`. |
| `defense_real.py` | CID/NDD/CPG over (embedding, text answer); `maintain`. |
| `metrics.py` | Detection rate and false-positive rate against exact poison labels. |
| `fetch_data.py` | Downloads Banking77 and AG News into `data/` (pinned commits, SHA-256 checked). |
| `run_defense_eval.py` | Single pass and iterative pass on Banking77 and AG News, with and without the guard, plus the ablation; writes `results_defense.json`. |
| `run_local.py` | Self-contained single-pass run (Banking77, TF-IDF/LSA, surrogate solver); writes `results_local.json`. |
| `run_guard_select.py` | Development comparison of the guard rules on the corpora and the ranking over all settings; writes `results_guard_select.json`. |
| `run_real.py` | End-to-end run with pluggable backends and datasets; writes `results_real.json`. |
| `smoke_test.py` | Offline wiring check on the mock backend. |

## Scaling

For large stores swap the brute-force search in `memory_store.retrieve` for a
FAISS index (`pip install faiss-cpu`); the rest of the pipeline is unchanged.
