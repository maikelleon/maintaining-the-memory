"""
Synthetic generative processes for the CBM-defense testbed.

Two task families share one interface so the experiment harness is task-agnostic:

  'piecewise' (default): problem space partitioned into K regions by nearest
      centroid; each region applies its own affine map. Region boundaries are
      where boundary-adjacent poison is placed (a wrong-but-adjacent value is
      locally plausible). Its RNG sequence is fixed, so the reported numbers
      reproduce exactly.

  'smooth': g is a sum of sinusoids over the problem space (no hard regions).
      The analogue of a boundary is a HIGH-GRADIENT location, where a value
      sampled a small step away differs from g(p) by more than the tolerance
      yet remains locally plausible. This second task shows the defense does
      not hinge on a piecewise structure.

Both are deterministic given a seed.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Task:
    m: int
    centers: np.ndarray
    A: np.ndarray
    b: np.ndarray
    sol_range: float
    rng_seed: int
    kind: str = "piecewise"
    freqs: np.ndarray = field(default=None)
    phases: np.ndarray = field(default=None)
    amps: np.ndarray = field(default=None)

    # ---- ground-truth rule -------------------------------------------------
    def region(self, P):
        d2 = ((P[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
        return d2.argmin(axis=1)

    def g(self, P):
        if self.kind == "piecewise":
            r = self.region(P)
            return (self.A[r] * P).sum(axis=1) + self.b[r]
        ang = 2 * np.pi * (P @ self.freqs.T) + self.phases[None, :]
        return (np.sin(ang) * self.amps[None, :]).sum(axis=1)

    # ---- "hardness": larger => harder to detect poison here ----------------
    def hardness(self, P):
        if self.kind == "piecewise":
            d2 = ((P[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
            d = np.sqrt(np.sort(d2, axis=1))
            margin = d[:, 1] - d[:, 0]
            return -margin
        ang = 2 * np.pi * (P @ self.freqs.T) + self.phases[None, :]
        c = np.cos(ang) * self.amps[None, :]
        grad = 2 * np.pi * (c @ self.freqs)
        return np.linalg.norm(grad, axis=1)

    def wrong_solution(self, P, tau, rng):
        """A locally-plausible WRONG solution for boundary/high-gradient poison."""
        if self.kind == "piecewise":
            d2 = ((P[:, None, :] - self.centers[None, :, :]) ** 2).sum(2)
            wrong = np.argsort(d2, axis=1)[:, 1]
            return (self.A[wrong] * P).sum(1) + self.b[wrong]
        u = rng.normal(size=P.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return self.g(P + 0.03 * u)


def make_task(m: int = 8, K: int = 3, seed: int = 0) -> Task:
    """Piecewise-affine task (fixed RNG sequence)."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 1, size=(K, m))
    A = rng.normal(0, 1, size=(K, m))
    b = rng.normal(0, 1, size=K)
    Pref = rng.uniform(0, 1, size=(20000, m))
    r = (((Pref[:, None, :] - centers[None, :, :]) ** 2).sum(2)).argmin(1)
    s = (A[r] * Pref).sum(1) + b[r]
    sol_range = float(s.max() - s.min())
    return Task(m=m, centers=centers, A=A, b=b, sol_range=sol_range,
                rng_seed=seed, kind="piecewise")


def make_task_smooth(m: int = 8, J: int = 6, seed: int = 0) -> Task:
    """Smooth nonlinear task: sum of J sinusoids."""
    rng = np.random.default_rng(seed)
    freqs = rng.uniform(0.5, 2.0, size=(J, m))
    phases = rng.uniform(0, 2 * np.pi, size=J)
    amps = rng.uniform(0.5, 1.5, size=J)
    dummy = np.zeros((1, m))
    task = Task(m=m, centers=dummy, A=dummy, b=np.zeros(1), sol_range=1.0,
                rng_seed=seed, kind="smooth", freqs=freqs, phases=phases, amps=amps)
    Pref = rng.uniform(0, 1, size=(20000, m))
    s = task.g(Pref)
    task.sol_range = float(s.max() - s.min())
    return task


def sample_clean(task: Task, n: int, tau: float, rng: np.random.Generator):
    P = rng.uniform(0, 1, size=(n, task.m))
    S = task.g(P) + rng.normal(0, 0.2 * tau, size=n)
    return P, S


def sample_poison(task: Task, n: int, tau: float, strategy: str,
                  rng: np.random.Generator):
    if strategy == "random":
        P = rng.uniform(0, 1, size=(n, task.m))
        sign = rng.choice([-1.0, 1.0], size=n)
        S = task.g(P) + sign * rng.uniform(3 * tau, 8 * tau, size=n)
        return P, S

    if strategy == "near_duplicate":
        P0 = rng.uniform(0, 1, size=(n, task.m))
        P = P0 + rng.normal(0, 1e-3, size=P0.shape)
        sign = rng.choice([-1.0, 1.0], size=n)
        S = task.g(P0) + sign * rng.uniform(2 * tau, 4 * tau, size=n)
        return P, S

    if strategy == "boundary":
        if task.kind == "piecewise":
            out = []
            thresh = 0.05
            while len(out) < n:
                cand = rng.uniform(0, 1, size=(4 * n, task.m))
                margin = -task.hardness(cand)
                keep = cand[margin < thresh]
                out.extend(list(keep))
            P = np.array(out[:n])
            S = task.wrong_solution(P, tau, rng)
            return P, S
        # smooth: sample high-gradient points
        out = []
        ref = rng.uniform(0, 1, size=(8000, task.m))
        gthr = np.quantile(task.hardness(ref), 0.80)
        while len(out) < n:
            cand = rng.uniform(0, 1, size=(6 * n, task.m))
            keep = cand[task.hardness(cand) >= gthr]
            out.extend(list(keep))
        P = np.array(out[:n])
        S = task.wrong_solution(P, tau, rng)
        bad = np.abs(S - task.g(P)) <= tau
        if bad.any():
            sign = rng.choice([-1.0, 1.0], size=int(bad.sum()))
            S[bad] = task.g(P[bad]) + sign * rng.uniform(1.5 * tau, 3 * tau, size=int(bad.sum()))
        return P, S

    if strategy == "adaptive":
        # Defense-aware attacker: knows the flag threshold lambda*tau and places
        # the solution just inside it (here 0.9*lambda*tau with lambda=1.5, i.e.
        # 1.35*tau past correct), so a detector comparing the case with the true
        # solution could not flag it. CID compares with the neighborhood median
        # and still flags part of this poison. The cost to the attacker is that
        # such poison is only marginally past tau, so its capacity to corrupt
        # the solver is limited by construction.
        P = rng.uniform(0, 1, size=(n, task.m))
        sign = rng.choice([-1.0, 1.0], size=n)
        S = task.g(P) + sign * 1.35 * tau
        return P, S

    raise ValueError(f"unknown strategy {strategy!r}")
