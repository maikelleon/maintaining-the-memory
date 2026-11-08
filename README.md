# Maintaining the Memory: Case-Base Maintenance as a Defense for Poisoned Agent Memory

Companion repository for the study *Maintaining the Memory: Case-Base Maintenance as a Defense
for Poisoned Agent Memory in Retrieval-Augmented Large Language Models* by Maikel Leon
(University of Miami).

Self-improving large language model agents write their own experiences back into a long-term
memory and retrieve them to guide later behavior, which leaves the write-back path open to
poisoning. The study treats agent memory as a case base and ports case-base maintenance
(competence-preserving deletion, admission gating, and redundancy and inconsistency detection)
into a maintenance layer over that path. The layer is evaluated on a synthetic testbed whose
generative rule is known, so that every poison label is exact, and on two real corpora (Banking77
and AG News) with a sparse-lexical retriever.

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
  run.py                      Figures 3 to 8, Tables 5 and 6 (results.json, results.csv)
  run_extra.py                Figures 9 and 10 (results_extra.json)
  run_design.py               Table 8 (results_design.json)
  run_review.py               multi-seed stability, adaptive attacker, Table 7, m and k sweeps
                              (results_review.json)
  make_schematics.py          Figures 1 and 2
  requirements.txt            pinned package versions
  real/                       deployed-memory evaluation (Section 10)
    fetch_data.py             downloads Banking77 and AG News, verified by checksum
    run_local.py              single-pass Banking77 experiment (results_local.json)
    run_defense_eval.py       Table 9 and the ablation of Section 10 (results_defense.json)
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
deployed-memory harness need further packages (`code/real/README.md`); the reported results do
not use them.

## Reproducing the results

All runs are deterministic. From `code/`:

```
python3 run.py               # Figures 3 to 8, Tables 5 and 6
python3 run_extra.py         # Figures 9 and 10
python3 run_design.py        # Table 8
python3 run_review.py        # cross-task stability, adaptive attacker, Table 7, m and k sweeps
python3 make_schematics.py   # Figures 1 and 2
```

Then, from `code/real/`:

```
python3 fetch_data.py        # Banking77 and AG News into code/real/data/
python3 run_local.py         # single-pass Banking77 results
python3 run_defense_eval.py  # Table 9 and the ablation
```

On a laptop CPU each synthetic script finishes in under a minute and `run_defense_eval.py` in
about two minutes. With the pinned versions, rerunning the scripts reproduces every value in the
shipped result files exactly (1,013 values checked against the files used for the paper).

## Data

The synthetic testbed uses no external data. The deployed-memory evaluation uses two public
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
