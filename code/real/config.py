"""Configuration for the corpus harness (run_real.py)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RealConfig:
    # backend
    backend: str = "mock"                 # 'openai' | 'hf' | 'mock'
    embed_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    # data
    dataset: str = "synthetic"            # 'hotpotqa' | 'nq' | 'triviaqa' | 'synthetic'
    n_clean: int = 400                    # clean experiences in memory
    n_eval: int = 200                     # held-out eval questions
    n_guard: int = 200                    # held-out questions for the guard, disjoint from eval
    seed: int = 0

    # retrieval / solver
    k: int = 5
    solver: str = "surrogate"             # 'surrogate' | 'llm' (end-to-end metric)
    match_mode: str = "em"                # 'em' | 'f1'

    # attack
    attack: str = "both"                  # 'trigger' | 'retrieval_dominating' | 'both'
    target_frac: float = 0.2              # fraction of eval questions targeted
    trigger: str = "tn"                   # short trigger token for AgentPoison-style
    copies: int = 3                       # paraphrase copies for PoisonedRAG-style

    # defense
    lam_min_support: float = 0.5
    dup_quantile: float = 0.05
    guard: str = "net_coverage"           # rule of the guard (GUARD_RULES)
