#!/usr/bin/env python3
"""
The variable that actually decides whether an ANN index is worth building.

crossover.py produced an uncomfortable result: on 128-dim Gaussian data, exact
brute force beat HNSW at every N up to 200,000 and every recall target. Thread
pinning was checked and was not the cause (BLAS was already single-threaded).

The remaining suspect is the data. Isotropic Gaussian in 128 dimensions has
*maximal intrinsic dimensionality*: distances concentrate, every point is
roughly equidistant from every other, and the local neighbourhood structure a
navigable graph depends on barely exists. Real embeddings are not like that --
they lie near a much lower-dimensional manifold inside their ambient dimension.

So: hold ambient dimension and N fixed, vary ONLY the intrinsic dimension, and
see whether that is what decides it.

Data: m-dimensional Gaussian latent -> random linear map -> 128 ambient dims,
plus a little full-dimensional noise. m = 128 reproduces the hard case.
"""
import time, gc
import numpy as np
import hnswlib

RNG = np.random.default_rng(5)
D, K, NQ, N = 128, 10, 200, 100_000
EFS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072)
TARGET = 0.95


def manifold(n, m, noise=0.01):
    """n points whose intrinsic dimension is m, living in D ambient dims."""
    A = RNG.standard_normal((m, D)).astype(np.float32) / np.sqrt(m)
    z = RNG.standard_normal((n, m)).astype(np.float32)
    x = z @ A
    if noise:
        x += noise * RNG.standard_normal((n, D)).astype(np.float32)
    return np.ascontiguousarray(x)


def exact_knn(base, q, k=K, chunk=50):
    out = np.empty((len(q), k), dtype=np.int64)
    bn = (base * base).sum(1)
    for i in range(0, len(q), chunk):
        c = q[i:i + chunk]
        d2 = bn[None, :] - 2.0 * (c @ base.T) + (c * c).sum(1)[:, None]
        part = np.argpartition(d2, k, axis=1)[:, :k]
        rows = np.arange(len(c))[:, None]
        out[i:i + chunk] = part[rows, np.argsort(d2[rows, part], axis=1)]
    return out


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def timed(fn, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


print(f"N = {N:,}   ambient dim = {D}   k = {K}   {NQ} queries")
print(f"M = 16, efConstruction = 200. Target recall {TARGET:.2f}.")
print("Only the INTRINSIC dimension m changes between rows.\n")
print(f"{'m':>5} {'exact us':>9} {'build s':>8} {'ef':>6} {'recall':>8} {'hnsw us':>9} {'speedup':>9}")
print("-" * 62)

for m in (2, 4, 8, 16, 32, 64, 128):
    base = manifold(N, m)
    qs = manifold(NQ, m)
    truth = exact_knn(base, qs)
    ex_us = timed(lambda: exact_knn(base, qs)) / NQ * 1e6

    ix = hnswlib.Index(space='l2', dim=D)
    ix.init_index(max_elements=N, ef_construction=200, M=16, random_seed=100)
    ix.set_num_threads(2)
    t0 = time.perf_counter(); ix.add_items(base, np.arange(N))
    build_s = time.perf_counter() - t0
    ix.set_num_threads(1)

    hit = None
    for ef in EFS:
        ix.set_ef(ef)
        lab, _ = ix.knn_query(qs, k=K)
        r = recall(lab, truth)
        if r >= TARGET:
            us = timed(lambda: ix.knn_query(qs, k=K)) / NQ * 1e6
            hit = (ef, r, us); break
    if hit:
        ef, r, us = hit
        sp = ex_us / us
        flag = "" if sp >= 1 else "  SLOWER"
        print(f"{m:>5} {ex_us:>9.1f} {build_s:>8.1f} {ef:>6} {r:>8.4f} {us:>9.1f} {sp:>8.2f}x{flag}")
    else:
        print(f"{m:>5} {ex_us:>9.1f} {build_s:>8.1f} {'--':>6} {'not reached':>8}")
    del ix, base, qs, truth; gc.collect()

print("""
Reading this:
  Ambient dimension, N, M and efConstruction are identical on every row.
  The only thing that changed is how many dimensions the data actually uses.
  If the speedup column moves across orders of magnitude, then intrinsic
  dimensionality -- not dataset size -- is what decides whether building an
  index is worth it at all.""")
