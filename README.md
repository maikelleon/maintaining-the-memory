# Maintaining the Memory: Case-Base Maintenance as a Defense for Poisoned Agent Memory

Companion repository for the study *Maintaining the Memory: Case-Base Maintenance as a Defense
for Poisoned Agent Memory* by Maikel Leon (University of Miami Business School).

Self-improving large language model agents write their own experiences back into a long-term
memory and retrieve them to guide later behavior, which leaves the write-back path open to
poisoning. The study treats agent memory as a case base and ports case-base maintenance
(competence-preserving deletion, admission gating, and redundancy and inconsistency detection)
into a maintenance layer over that path. The layer is evaluated on a synthetic testbed whose
generative rule is known, so that poison is planted with known labels, and on two text corpora
(Banking77 and AG News) with a lexical (TF-IDF with LSA) retriever. In both, the
competence-preserving guard (CPG) consults its own held-out queries, and competence is scored
on separate queries that the layer never sees. The rule of the guard was selected on
development runs whose task instances and seeds no reported experiment shares.

This repository holds the code that produces every number, table, and figure in the manuscript,
the machine-readable results, and the ten figures.

## Contents

```
code/                         synthetic testbed (Sections 7 to 9 of the paper)
  generators.py               generative rules and clean and poison samplers
  competence.py               kNN solver and the competence model
  defense.py                  the maintenance layer (CID, NDD, CPG)
  experiment.py               trial logic, sweeps, and ablations
  baselines.py                Isolation Forest and global kNN-residual baselines
  run.py                      Figures 3 to 8 and Table 6 (results.json, results.csv)
  run_extra.py                Figures 9 and 10 (results_extra.json)
  run_design.py               Tables 8 and 9 (results_design.json)
  run_review.py               Table 5 (five task instances), adaptive attacker, Table 7, m and k
                              sweeps, guard effect, diagnostics (results_review.json)
  run_guard_select.py         development comparison of the guard rules on the synthetic
                              testbed (results_guard_select.json)
  make_schematics.py          Figures 1 and 2
  requirements.txt            pinned package versions
  real/                       evaluation on real text corpora (Section 10)
    fetch_data.py             downloads Banking77 and AG News, verified by checksum
    run_local.py              single-pass Banking77 experiment (results_local.json)
    run_defense_eval.py       Table 10 and the ablation of Section 10 (results_defense.json)
    run_guard_select.py       development comparison of the guard rules on the corpora and the
                              ranking over all settings (results_guard_select.json)
    *.py                      retriever, memory store, attacks, defense, solver, and metrics
figures/                      the ten manuscript figures (PDF)
```

`code/README.md` and `code/real/README.md` describe each module and the configuration options.

## Requirements

Python 3.13 and the packages pinned in `code/requirements.txt`:

```
pip install -r code/requirements.txt
```

The synthetic testbed downloads nothing. The optional neural and hosted backends of the
corpus harness need further packages (`code/real/README.md`); the reported results do
not use them.

## Reproducing the results

All runs are deterministic. From `code/`:

```
python3 run.py               # Figures 3 to 8 and Table 6
python3 run_extra.py         # Figures 9 and 10
python3 run_design.py        # Tables 8 and 9
python3 run_review.py        # Table 5, adaptive attacker, Table 7, sweeps, guard effect
python3 run_guard_select.py  # development comparison of the guard rules (synthetic)
python3 make_schematics.py   # Figures 1 and 2
```

Then, from `code/real/`:

```
python3 fetch_data.py        # Banking77 and AG News into code/real/data/
python3 run_local.py         # single-pass Banking77 results
python3 run_defense_eval.py  # Table 10 and the ablation
python3 run_guard_select.py  # development comparison on the corpora, and the ranking
```

On a laptop CPU the reporting scripts of the synthetic testbed take about a minute or less each
and `run_defense_eval.py` about two minutes; the two development comparisons take about ten
and four minutes. With the pinned versions, rerunning the scripts reproduces the shipped result
files byte for byte.

## Data

The synthetic testbed uses no external data. The corpus evaluation uses two public
benchmarks, which `fetch_data.py` downloads rather than this repository redistributing them:
Banking77 (Casanueva et al., 2020) from
[PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets), and
AG News (Zhang et al., 2015) from the CSV copy in
[mhjabreel/CharCnn_Keras](https://github.com/mhjabreel/CharCnn_Keras). Both downloads are pinned to
fixed commits and checked against SHA-256 sums. The original sources state their terms of use.

## Citation

Please cite the paper when using this code. `CITATION.cff` gives the citation for the software
itself.

## License

The code is released under the MIT License (`LICENSE`).
