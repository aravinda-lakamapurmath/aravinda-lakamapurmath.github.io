#!/usr/bin/env python3
"""
How big is the "resample from p" bias, really?

The headline 74x from verify_speculative.py is NOT a constant. It is the ratio
of that bias to sampling noise under one specific setup: vocabulary 8, both
distributions drawn from a symmetric Dirichlet(1), 200,000 draws.

Two of those three choices inflate the ratio:
  - sampling noise shrinks as draws increase, so the RATIO grows with N while
    the bias itself does not move at all;
  - Dirichlet(1) pairs are wildly dissimilar, far worse than a real draft model.

This script measures the bias itself (absolute TV from the target) as the draft
gets closer to the target, which is the number that actually transfers.
"""

import numpy as np

RNG = np.random.default_rng(7)
V = 8
N = 400_000


def residual(p, q):
    r = np.maximum(p - q, 0.0)
    s = r.sum()
    return r / s if s > 0 else np.full(len(p), 1.0 / len(p))


def run(p, q, mode, rng):
    x = rng.choice(len(p), size=N, p=q)
    u = rng.random(N)
    acc = u < np.minimum(1.0, p[x] / q[x])
    k = int((~acc).sum())
    if k:
        x = x.copy()
        x[~acc] = rng.choice(len(p), size=k,
                             p=(residual(p, q) if mode == "correct" else p))
    f = np.bincount(x, minlength=len(p)) / N
    return 0.5 * np.abs(f - p).sum(), acc.mean()


print("Bias of the naive variant as the draft approaches the target.")
print("'blend' mixes the target into the draft: q = (1-b)*q0 + b*p.")
print("Higher blend = better draft = higher acceptance, as a real drafter would have.\n")
print(" blend   acceptance   naive TV    correct TV   sampling floor   naive/floor")
print(" " + "-" * 73)

floor_ref = None
for blend in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99):
    nv, cr, ac, fl = [], [], [], []
    for _ in range(25):
        p = RNG.dirichlet(np.ones(V))
        q0 = RNG.dirichlet(np.ones(V))
        q = (1 - blend) * q0 + blend * p
        q = q / q.sum()
        tvn, a = run(p, q, "naive", RNG)
        tvc, _ = run(p, q, "correct", RNG)
        xd = RNG.choice(V, size=N, p=p)
        tvf = 0.5 * np.abs(np.bincount(xd, minlength=V) / N - p).sum()
        nv.append(tvn); cr.append(tvc); ac.append(a); fl.append(tvf)
    nv, cr, ac, fl = map(np.mean, (nv, cr, ac, fl))
    print(f"  {blend:.2f}      {ac:.3f}      {nv:.5f}     {cr:.5f}      {fl:.5f}"
          f"         {nv/fl:6.1f}x")

print("""
Reading this honestly:

  * The correct algorithm sits at the sampling floor at every draft quality.
    That is the proof showing up in the numbers, not evidence for it.

  * The naive bias does NOT vanish for a good draft -- it shrinks roughly in
    proportion to how much the draft still disagrees with the target, which is
    exactly the mass the residual step exists to redistribute.

  * The ratio column is the one to distrust. It depends on sample size, since
    the floor falls as 1/sqrt(N) while the bias does not fall at all. Quote the
    absolute TV, or quote the ratio with N attached.

  * A real draft model's acceptance rate is commonly in the 0.6-0.8 range, so
    the middle rows are the regime that resembles production, not the top row.
""")
