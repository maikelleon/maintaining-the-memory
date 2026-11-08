# Maintenance-Gated Agent Memory: Reference Implementation

Synthetic testbed for the paper *"Maintaining the Memory: Case-Base Maintenance
as a Defense for Poisoned Agent Memory in Retrieval-Augmented Large Language
Models."* The deployed-memory harness is in `real/` (see `real/README.md`).

This code reproduces every figure and table in the experimental sections from
fixed random seeds. It uses **synthetic data with a known generative rule**:
because the rule `g` is constructed, the clean/poisoned label of every case is
exact ground truth, which is what makes detection rate and false-positive rate
*measured* rather than estimated. No third-party data is used.

## Requirements

Python 3.13 with NumPy, SciPy, scikit-learn, and Matplotlib, at the versions
pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Reproducing the results

```bash
# main dose-response, size sweep, ablation, and the generative-process scatter
python run.py

# the two conceptual schematics (threat model, architecture)
python make_schematics.py

# lambda-sweep (FPR/detection trade-off) and smooth-task generalization
python run_extra.py

# design-choice sensitivity (median/mean, guard rule, consensus-k, tau)
python run_design.py

# multi-seed stability, adaptive attacker, baselines, and m/k sweeps
python run_review.py
```

Figures are written as PDF files to `../figures/`; machine-readable results are
written to this directory (`results.json`, `results.csv`, `results_extra.json`,
`results_design.json`, `results_review.json`). Runs are
deterministic: the same seeds reproduce the same numbers.

## File guide

| File | Purpose |
|------|---------|
| `generators.py` | The generative rules and clean/adversarial samplers. Two task families: `make_task` (piecewise-linear) and `make_task_smooth` (sum-of-sinusoids). Poison strategies: `random`, `near_duplicate`, `boundary`/high-gradient. |
| `competence.py` | kNN solver (the Reuse step) and the competence model: coverage, reachability, and the competence measure `kappa`. |
| `defense.py` | The maintenance layer (Algorithm 1). Three toggleable components: consistency detection (CID), near-duplicate detection (NDD), and the competence-preserving guard (CPG). |
| `experiment.py` | The harness: single-trial logic, dose-response / size / lambda sweeps, and ablations, each with 95% CIs over trials. |
| `run.py` | Produces the main figures and tables. |
| `run_extra.py` | Produces the lambda-sweep and smooth-task figures. |
| `run_design.py` | Design-choice sensitivity analysis (Table: median/mean, guard rule, consensus-k, tolerance). |
| `baselines.py` | Off-the-shelf baseline detectors (Isolation Forest, global kNN-residual) for comparison. |
| `run_review.py` | Multi-task-seed stability, adaptive (defense-aware) attacker, baseline comparison, and dimension/k sweeps. |
| `make_schematics.py` | Draws the threat-model and architecture diagrams. |

## Key parameters (defaults)

- problem dimension `m = 8`, regions `K = 3` (piecewise)
- case-base size `N = 800` (size sweep: 100–3000)
- retrieval `k = 5`, tolerance `tau = 0.05 * solution_range`
- injection rate grid `rho in {0, 0.05, 0.1, 0.2, 0.4}`
- inconsistency threshold `lambda = 1.5 * tau` (swept in `run_extra.py`)
- 20 trials per cell for confidence intervals

## A note on the design choices

The reported numbers depend on real, defensible implementation choices: the
threshold `lambda`, the greedy per-case coverage check in
`_coverage_preserving_filter` (`defense.py`), and the clean/poison labeling in
`experiment.py`. These are documented in the code and the paper; different
reasonable choices will move the numbers. Reviewers and re-users are encouraged
to read `defense.py` first.
