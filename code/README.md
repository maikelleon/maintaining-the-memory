# Maintenance-Gated Agent Memory: Reference Implementation

Synthetic testbed for the paper *"Maintaining the Memory: Case-Base Maintenance
as a Defense for Poisoned Agent Memory."* The harness for the text corpora is in
`real/` (see `real/README.md`).

This code produces every figure and every result table of Sections 7 to 9, and
the two schematics, from fixed random seeds. It uses **synthetic data with a
known generative rule**: because the rule `g` is constructed, poison is planted
with known labels, so detection rate and false-positive rate are measured
against ground truth rather than estimated. No third-party data is used.

## Requirements

Python 3.13 with NumPy, SciPy, scikit-learn, and Matplotlib, at the versions
pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Reproducing the results

```bash
# dose-response, size sweep, hard regime, ablation, and the generative-process
# scatter (Figures 3 to 8, Table 6)
python run.py

# the two conceptual schematics (Figures 1 and 2)
python make_schematics.py

# lambda sweep (detection/FPR trade-off) and the smooth rule (Figures 9 and 10)
python run_extra.py

# design-choice sensitivity and the candidate guard rules (Tables 8 and 9)
python run_design.py

# five task instances (Table 5), adaptive attacker, baselines (Table 7),
# m and k sweeps, guard effect, diagnostics
python run_review.py

# development comparison of the guard rules (seeds apart from the reported runs)
python run_guard_select.py
```

Figures are written as PDF files to `../figures/`; machine-readable results are
written to this directory (`results.json`, `results.csv`, `results_extra.json`,
`results_design.json`, `results_review.json`, `results_guard_select.json`). Runs
are deterministic: the same seeds reproduce the same numbers.

## File guide

| File | Purpose |
|------|---------|
| `generators.py` | The generative rules and the clean and poison samplers. Two task families: `make_task` (piecewise-affine) and `make_task_smooth` (sum of sinusoids). Poison strategies: `random`, `near_duplicate`, `boundary` (boundary-adjacent; high-gradient on the smooth rule), and `adaptive`. |
| `competence.py` | kNN solver (the Reuse step), the competence measure `kappa`, and the neighborhood consensus that the detectors use. |
| `defense.py` | The maintenance layer (Algorithm 1). Three toggleable components: consensus-inconsistency detection (CID), near-duplicate detection (NDD), and the competence-preserving guard (CPG), whose rule is one of `GUARD_RULES` (default `net_coverage`). The coverage and liability counts behind the guard are computed here. |
| `experiment.py` | The harness: single-trial logic, dose-response / size / lambda sweeps, and ablations, each with 95% CIs over trials. Each trial draws guard queries for the maintenance layer and separate evaluation queries on which every competence is scored. |
| `baselines.py` | Off-the-shelf baseline detectors (Isolation Forest, global kNN-residual) for comparison. |
| `run.py` | Figures 3 to 8 and Table 6. |
| `run_extra.py` | Figures 9 and 10 (lambda sweep, smooth rule). |
| `run_design.py` | Tables 8 and 9: design-choice sensitivity (median/mean, consensus-k, tolerance) and the candidate guard rules on the seeds of the reported experiments. |
| `run_review.py` | Table 5 (five task instances), the adaptive (defense-aware) attacker, Table 7 (baseline comparison), the dimension and k sweeps, the effect of the guard paired by trial, and two diagnostics. |
| `run_guard_select.py` | Development comparison of the guard rules on task instances and seeds that the reported experiments do not use; `real/run_guard_select.py` adds the corpora and ranks the candidates. |
| `make_schematics.py` | Figures 1 and 2 (threat model, architecture). |

## Key parameters (defaults)

- problem dimension `m = 8`, regions `K = 3` (piecewise rule)
- case-base size `N = 800` (size sweep: 100–3000)
- retrieval `k = 5`, tolerance `tau = 0.05 * solution_range`
- injection rate grid `rho in {0, 0.05, 0.1, 0.2, 0.4}`
- multiplier `lambda = 1.5`, flag threshold `lambda * tau` (swept in `run_extra.py`)
- guard rule `net_coverage`: a flagged case is reinstated when its own solution
  answers more of the guard queries that retrieve it than it fails
- 400 guard queries and 400 separate evaluation queries per trial
- 20 trials per cell on one task instance; 15 on each of five, or 12 on each of
  three, in `run_review.py`

## A note on the design choices

The reported numbers depend on real, defensible implementation choices: the
multiplier `lambda`, the per-case guard rule (`_guard` and `GUARD_RULES` in
`defense.py`), and the clean/poison labeling in `experiment.py`. These are
documented in the code and the paper; different reasonable choices will move
the numbers, and `run_design.py` shows by how much for the guard rules.
Reviewers and re-users are encouraged to read `defense.py` first.
