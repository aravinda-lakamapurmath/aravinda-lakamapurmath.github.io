#!/usr/bin/env python3
"""
Does approximate nearest-neighbour search have a recall cliff?

Measured against hnswlib (the reference implementation, Malkov & Yashunin,
arXiv:1603.09320) with EXACT brute-force ground truth, on CPU. No GPU, no paid
service, no network. numpy + hnswlib only.

The question is posed neutrally. A "cliff" would mean recall collapses sharply
past some parameter or dimensionality threshold. Smooth, gradual decay is a
different phenomenon and would mean the cliff framing is wrong. This script
reports whichever it finds.

Ground truth is exact: full pairwise distances, argpartition, no approximation.
"""
import time, os, gc, tempfile
import numpy as np
import hnswlib

RNG = np.random.default_rng(7)
K = 10


# ------------------------------------------------------------------ datasets
def uniform_data(n, d):
    """Random Gaussian — the hardest case: no cluster structure to exploit."""
    return RNG.standard_normal((n, d), dtype=np.float32)


def clustered_data(n, d, n_clusters=60, spread=0.14):
    """Closer to real embeddings: points concentrated near a few centroids."""
    c = RNG.standard_normal((n_clusters, d), dtype=np.float32)
    who = RNG.integers(0, n_clusters, n)
    return (c[who] + spread * RNG.standard_normal((n, d)).astype(np.float32)).astype(np.float32)


def exact_knn(base, queries, k=K, chunk=64):
    """Exact ground truth by full scan. Squared L2; argpartition then sort."""
    out = np.empty((len(queries), k), dtype=np.int64)
    bn = (base * base).sum(1)
    for i in range(0, len(queries), chunk):
        q = queries[i:i + chunk]
        d2 = bn[None, :] - 2.0 * (q @ base.T) + (q * q).sum(1)[:, None]
        part = np.argpartition(d2, k, axis=1)[:, :k]
        rows = np.arange(len(q))[:, None]
        out[i:i + chunk] = part[rows, np.argsort(d2[rows, part], axis=1)]
    return out


def recall_at_k(found, truth):
    """Mean fraction of the true k neighbours retrieved. Ties are not special-cased:
    a tie returning an equally-distant different id counts as a miss, so this is
    a slight under-estimate on degenerate data. Gaussian data has no exact ties."""
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


# -------------------------------------------------------------------- harness
def build(base, M, efC, seed=100):
    d = base.shape[1]
    ix = hnswlib.Index(space='l2', dim=d)
    ix.init_index(max_elements=len(base), ef_construction=efC, M=M, random_seed=seed)
    ix.set_num_threads(2)
    t0 = time.perf_counter()
    ix.add_items(base, np.arange(len(base)))
    return ix, time.perf_counter() - t0


def query(ix, queries, ef, reps=3):
    ix.set_ef(ef)
    ix.set_num_threads(1)                      # per-query latency, not throughput
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        lab, _ = ix.knn_query(queries, k=K)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return lab, best / len(queries) * 1e6      # microseconds per query


def index_bytes(ix):
    """Measured, not estimated: serialise and stat the file."""
    p = os.path.join(tempfile.gettempdir(), 'ix.bin')
    ix.save_index(p)
    n = os.path.getsize(p)
    os.remove(p)
    return n


def brute_force_latency(base, queries, reps=2):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        exact_knn(base, queries)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best / len(queries) * 1e6


N, NQ = 30_000, 400
print(f"N = {N:,} base vectors, {NQ} queries, k = {K}, exact brute-force ground truth")
print(f"hnswlib reference implementation, L2, CPU only\n")

# ===========================================================================
# 1. ef sweep. Is recall a smooth function of the search budget, or a cliff?
# ===========================================================================
print("=" * 78)
print("1. RECALL vs efSearch   (M=16, efConstruction=200, 64-dim Gaussian)")
print("=" * 78)
base = uniform_data(N, 64); qs = uniform_data(NQ, 64)
truth = exact_knn(base, qs)
ix, bt = build(base, 16, 200)
print(f"   build {bt:.1f}s   index {index_bytes(ix)/1e6:.1f} MB")
print(f"\n    ef    recall@10   us/query   vs previous")
prev = None
ef_curve = []
for ef in (10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
    lab, us = query(ix, qs, ef)
    r = recall_at_k(lab, truth)
    delta = "" if prev is None else f"{r - prev:+.4f}"
    print(f"   {ef:4d}     {r:.4f}      {us:7.1f}    {delta}")
    ef_curve.append((ef, r, us)); prev = r
bf_us = brute_force_latency(base, qs)
print(f"\n   exact brute force: {bf_us:.1f} us/query, recall 1.0000 by definition")
print(f"   at ef=64 HNSW is {bf_us / [u for e,r,u in ef_curve if e==64][0]:.0f}x faster than exact")
del ix; gc.collect()

# ===========================================================================
# 2. Dimensionality. This is where a cliff is most often claimed to live.
# ===========================================================================
print("\n" + "=" * 78)
print("2. RECALL vs DIMENSIONALITY   (M=16, efC=200, ef=64, Gaussian)")
print("=" * 78)
print("    dim   recall@10   us/query   build s   index MB   graph B/elem")
dim_rows = []
for d in (8, 16, 32, 64, 128, 256, 512):
    b = uniform_data(N, d); q = uniform_data(NQ, d)
    t = exact_knn(b, q)
    ix, bt = build(b, 16, 200)
    lab, us = query(ix, q, 64)
    r = recall_at_k(lab, t)
    ib = index_bytes(ix)
    graph_b = (ib - N * d * 4) / N          # subtract raw vector storage
    print(f"   {d:4d}     {r:.4f}    {us:7.1f}    {bt:6.1f}    {ib/1e6:7.1f}    {graph_b:8.1f}")
    dim_rows.append((d, r, us, bt, graph_b))
    del ix, b, q, t; gc.collect()

# ===========================================================================
# 3. M sweep, at fixed search budget. Memory/recall trade.
# ===========================================================================
print("\n" + "=" * 78)
print("3. RECALL vs M   (efC=200, ef=64, 128-dim Gaussian)")
print("=" * 78)
b = uniform_data(N, 128); q = uniform_data(NQ, 128); t = exact_knn(b, q)
print("      M   recall@10   us/query   build s   graph B/elem   M*8-10 predicts")
for M in (4, 8, 16, 32, 48, 64):
    ix, bt = build(b, M, 200)
    lab, us = query(ix, q, 64)
    r = recall_at_k(lab, t)
    graph_b = (index_bytes(ix) - N * 128 * 4) / N
    print(f"   {M:4d}     {r:.4f}    {us:7.1f}    {bt:6.1f}    {graph_b:10.1f}       {M*8}-{M*10}")
    del ix; gc.collect()

# ===========================================================================
# 4. efConstruction. Build cost vs attainable quality.
# ===========================================================================
print("\n" + "=" * 78)
print("4. RECALL vs efConstruction   (M=16, ef=64, 128-dim Gaussian)")
print("=" * 78)
print("    efC   recall@10   build s")
for efC in (10, 20, 40, 80, 160, 320):
    ix, bt = build(b, 16, efC)
    lab, us = query(ix, q, 64)
    print(f"   {efC:4d}     {recall_at_k(lab, t):.4f}    {bt:6.1f}")
    del ix; gc.collect()
del b, q, t; gc.collect()

# ===========================================================================
# 5. Structure. Does cluster structure rescue high dimensions?
# ===========================================================================
print("\n" + "=" * 78)
print("5. GAUSSIAN vs CLUSTERED   (M=16, efC=200, ef=64)")
print("=" * 78)
print("    dim   gaussian   clustered   difference")
for d in (32, 128, 512):
    row = []
    for maker in (uniform_data, clustered_data):
        b = maker(N, d); q = maker(NQ, d); t = exact_knn(b, q)
        ix, _ = build(b, 16, 200)
        lab, _ = query(ix, q, 64, reps=1)
        row.append(recall_at_k(lab, t))
        del ix, b, q, t; gc.collect()
    print(f"   {d:4d}     {row[0]:.4f}     {row[1]:.4f}      {row[1]-row[0]:+.4f}")

print("\nDone. Every recall figure is measured against exact brute force.")
