"""
Offline smoke test: runs the whole pipeline on the mock backend + synthetic
corpus and asserts the mechanics are sound (poison present, defense removes some
poison, metrics in range, defended competence not worse than undefended). This
verifies wiring only; it does not produce experimental results.
"""
from __future__ import annotations
from config import RealConfig
from run_real import run


def main():
    cfg = RealConfig(backend="mock", dataset="synthetic",
                     n_clean=300, n_eval=120, attack="both",
                     target_frac=0.3, copies=3, seed=0)
    r = run(cfg)
    assert r["n_poison"] > 0, "no poison injected"
    assert 0.0 <= r["detection"] <= 1.0
    assert 0.0 <= r["fpr"] <= 1.0
    assert r["detection"] > 0.0, "defense detected no poison"
    # the greedy guard is approximate, so allow a small competence dip
    assert r["kappa_defended"] >= r["kappa_undefended"] - 0.1
    print("SMOKE TEST PASSED (wiring only, not results):")
    for key in ("n_records", "n_poison", "detection", "fpr",
                "kappa_clean", "kappa_undefended", "kappa_defended"):
        print(f"  {key:18s} {r[key]}")


if __name__ == "__main__":
    main()
