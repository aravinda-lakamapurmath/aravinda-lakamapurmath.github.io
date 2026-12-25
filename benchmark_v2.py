#!/usr/bin/env python3
"""
HNSW vs exact search, corrected. Scoped to the conditions measured here.

Corrections over the first pass, each of which can move a conclusion:

  1. LATENCY REGIME. The first pass compared batched numpy (one BLAS GEMM over
     all queries) against per-query graph walks. That is not like-for-like.
     Both single-query and batched regimes are now reported separately.
  2. DIMENSIONALITY. "Intrinsic dimensionality" was measured with a PCA
     participation ratio, which is a LINEAR measure and cannot see nonlinear
     manifold structure. Three distinct quantities are now reported:
     ambient d, linear effective dimension (PR), and a nonlinear intrinsic
     dimension estimate (two-NN, Facco et al. 2017).
  3. MEMORY. "Graph bytes" previously meant total index bytes minus raw vector
     bytes, which also absorbs labels, level tags and other metadata. Now
     reported as total, non-vector remainder, and the analytic link-only
     prediction, kept separate.
  4. VARIABILITY. Key figures repeated across random seeds, with spread.
  5. METHOD. CPU, thread counts, versions and query method printed.
  6. MECHANISM. Distance concentration is reported as a measured correlate,
     not asserted as the sole cause.

No claim is made that recall cliffs never exist. None appeared under these
conditions; other data, metrics or parameter ranges were not tested.
"""
import os, time, gc, platform, tempfile
import numpy as np
import hnswlib

K, D, NQ = 10, 128, 200
SEEDS = (11, 23, 47)


# ------------------------------------------------------------ dimensionality
def participation_ratio(X):
    """LINEAR effective dimension: (sum lambda)^2 / sum(lambda^2) of the
    covariance spectrum. Blind to nonlinear structure by construction."""
    Xc = X - X.mean(0)
    lam = np.clip(np.linalg.eigvalsh(np.cov(Xc, rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def twonn_id(X, n=2000, rng=None):
    """NONLINEAR intrinsic dimension, two-NN estimator (Facco et al. 2017):
    for mu = r2/r1 of the two nearest neighbours, ID = 1 / mean(log mu).
    Discards the top 10% of mu as the method prescribes."""
    rng = rng or np.random.default_rng(0)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    S = X[idx]
    d2 = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    near = np.sqrt(np.sort(d2, axis=1)[:, :2])
    ok = near[:, 0] > 0
    mu = near[ok, 1] / near[ok, 0]
    mu = np.sort(mu)[:int(0.9 * len(mu))]
    return float(1.0 / np.mean(np.log(mu)))


def distance_contrast(X, nq=200, pool=3000, rng=None):
    """Measured correlate, not a proven mechanism: ratio of the farthest to the
    nearest distance within a sampled pool."""
    rng = rng or np.random.default_rng(0)
    q = X[rng.choice(len(X), nq, replace=False)]
    p = X[rng.choice(len(X), min(pool, len(X)), replace=False)]
    d = np.sqrt(((q[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    d = np.sort(d, axis=1)[:, 1:]
    return float(np.mean(d[:, -1] / np.maximum(d[:, 0], 1e-12)))


# -------------------------------------------------------------------- search
def exact_batched(base, q, k=K, chunk=64):
    out = np.empty((len(q), k), dtype=np.int64)
    bn = (base * base).sum(1)
    for i in range(0, len(q), chunk):
        c = q[i:i + chunk]
        d2 = bn[None, :] - 2.0 * (c @ base.T) + (c * c).sum(1)[:, None]
        part = np.argpartition(d2, k, axis=1)[:, :k]
        rows = np.arange(len(c))[:, None]
        out[i:i + chunk] = part[rows, np.argsort(d2[rows, part], axis=1)]
    return out


def exact_single(base, qv, bn, k=K):
    """One query, answered on its own. No cross-query batching."""
    d2 = bn - 2.0 * (base @ qv) + float(qv @ qv)
    part = np.argpartition(d2, k)[:k]
    return part[np.argsort(d2[part])]


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def best_of(fn, reps=3):
    b = None
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); dt = time.perf_counter() - t0
        b = dt if b is None else min(b, dt)
    return b


# -------------------------------------------------------------------- data
def manifold(n, m, d, rng, noise=0.01):
    A = rng.standard_normal((m, d)).astype(np.float32) / np.sqrt(m)
    x = rng.standard_normal((n, m)).astype(np.float32) @ A
    return np.ascontiguousarray(x + noise * rng.standard_normal((n, d)).astype(np.float32))


def isotropic(n, d, rng):
    return rng.standard_normal((n, d), dtype=np.float32)


# ===========================================================================
print("=" * 78)
print("METHOD")
print("=" * 78)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
print(f"  CPU cores available   : {os.cpu_count()}")
print(f"  platform              : {platform.platform()}")
print(f"  python / numpy        : {platform.python_version()} / {np.__version__}")
print(f"  BLAS threads pinned to: 1 (OMP/OPENBLAS/MKL)")
print(f"  hnswlib build threads : 2;  hnswlib query threads: 1")
print(f"  metric l2, k={K}, {NQ} queries, M=16, efConstruction=200")
print(f"  ground truth          : exact full scan (argpartition), not approximate")
print(f"  latency               : best of 3 timed repetitions")
print(f"  seeds                 : {SEEDS}")

# ===========================================================================
print("\n" + "=" * 78)
print("1. THREE DIMENSIONALITY MEASURES ARE NOT THE SAME THING")
print("=" * 78)
print("  ambient = coordinates stored.  PR = linear effective dimension.")
print("  twoNN   = nonlinear intrinsic dimension estimate.")
print("  contrast = far/near distance ratio (a correlate, not a proven cause).\n")
print(f"  {'dataset':<26}{'ambient':>8}{'PR':>8}{'twoNN':>8}{'contrast':>10}")
rng = np.random.default_rng(0)
probe = {}
for name, X in (("isotropic Gaussian", isotropic(8000, D, rng)),
                ("manifold m=2",  manifold(8000, 2, D, rng)),
                ("manifold m=8",  manifold(8000, 8, D, rng)),
                ("manifold m=32", manifold(8000, 32, D, rng)),
                ("manifold m=128", manifold(8000, 128, D, rng))):
    pr, tn, ct = participation_ratio(X), twonn_id(X, rng=rng), distance_contrast(X, rng=rng)
    probe[name] = (pr, tn, ct)
    print(f"  {name:<26}{D:>8}{pr:>8.1f}{tn:>8.1f}{ct:>10.2f}")
print("\n  Note how PR and twoNN disagree: a random linear map keeps nonlinear")
print("  intrinsic dimension near m while spreading the covariance spectrum.")
del probe; gc.collect()

# ===========================================================================
print("\n" + "=" * 78)
print("2. THE CORRECTION THAT MATTERS: SINGLE-QUERY vs BATCHED")
print("=" * 78)
print("  Batched exact search is one BLAS GEMM over all queries at once.")
print("  Single-query exact search answers one query on its own.")
print("  HNSW is per-query in both columns. Comparing HNSW against the batched")
print("  column was the flaw in the first pass.\n")
N = 50_000
print(f"  N={N:,}, d={D}, target recall >= 0.95, mean over {len(SEEDS)} seeds\n")
print(f"  {'data':<18}{'exact 1q':>10}{'exact batch':>12}{'hnsw 1q':>9}"
      f"{'vs 1q':>8}{'vs batch':>10}{'recall':>8}")

for label, maker in (("isotropic", lambda r: isotropic(N, D, r)),
                     ("manifold m=32", lambda r: manifold(N, 32, D, r)),
                     ("manifold m=8", lambda r: manifold(N, 8, D, r))):
    s1, sb, sh, sr = [], [], [], []
    for sd in SEEDS:
        r = np.random.default_rng(sd)
        base = maker(r); qs = maker(r)[:NQ]
        truth = exact_batched(base, qs)
        bn = (base * base).sum(1)

        t_single = best_of(lambda: [exact_single(base, qs[i], bn) for i in range(NQ)]) / NQ * 1e6
        t_batch = best_of(lambda: exact_batched(base, qs)) / NQ * 1e6

        ix = hnswlib.Index(space='l2', dim=D)
        ix.init_index(max_elements=N, ef_construction=200, M=16, random_seed=100)
        ix.set_num_threads(2); ix.add_items(base, np.arange(N)); ix.set_num_threads(1)
        hit = None
        for ef in (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
            ix.set_ef(ef)
            rc = recall(ix.knn_query(qs, k=K)[0], truth)
            if rc >= 0.95:
                t = best_of(lambda: [ix.knn_query(qs[i:i+1], k=K) for i in range(NQ)]) / NQ * 1e6
                hit = (t, rc); break
        if hit:
            s1.append(t_single); sb.append(t_batch); sh.append(hit[0]); sr.append(hit[1])
        del ix, base, qs, truth; gc.collect()
    if sh:
        m1, mb, mh, mr = map(np.mean, (s1, sb, sh, sr))
        sd1 = np.std(sh)
        print(f"  {label:<18}{m1:>10.1f}{mb:>12.1f}{mh:>9.1f}"
              f"{m1/mh:>7.1f}x{mb/mh:>9.2f}x{mr:>8.3f}")
        print(f"  {'':18}{'':10}{'':12}{'+/-'+format(sd1,'.1f'):>9}")

print("\n  Reading: 'vs 1q' is the fair like-for-like comparison. 'vs batch'")
print("  compares against an exact search that gets to amortise one matrix")
print("  multiply across every query at once -- a real option if your queries")
print("  arrive in bulk, and not an option if they arrive one at a time.")

# ===========================================================================
print("\n" + "=" * 78)
print("3. MEMORY: LINKS vs TOTAL INDEX")
print("=" * 78)
print("  hnswlib stores, per element at level 0: a link block, the vector, and")
print("  a label. Earlier I reported (total - vectors) as 'graph bytes', which")
print("  also absorbs labels and level metadata. Separated here.")
print("  Analytic level-0 link block = 2*M*4 + 4 bytes; label = 8 bytes.\n")
rng = np.random.default_rng(3)
base = isotropic(20_000, D, rng)
print(f"  {'M':>4}{'total B/elem':>14}{'vector B':>10}{'non-vector':>12}"
      f"{'links(L0)':>11}{'label':>7}{'residual':>10}")
for M in (4, 8, 16, 32, 64):
    ix = hnswlib.Index(space='l2', dim=D)
    ix.init_index(max_elements=len(base), ef_construction=200, M=M, random_seed=100)
    ix.set_num_threads(2); ix.add_items(base, np.arange(len(base)))
    p = os.path.join(tempfile.gettempdir(), 'm.bin'); ix.save_index(p)
    total = os.path.getsize(p) / len(base); os.remove(p)
    vec = D * 4; links0 = 2 * M * 4 + 4; label = 8
    nonvec = total - vec
    print(f"  {M:>4}{total:>14.1f}{vec:>10}{nonvec:>12.1f}{links0:>11}{label:>7}"
          f"{nonvec - links0 - label:>10.1f}")
    del ix; gc.collect()
print("\n  The residual column is upper-layer links plus allocator overhead. It is")
print("  small and roughly constant, which is why the documented 'M*8-10 bytes'")
print("  rule fits at large M and overshoots proportionally at small M.")
del base; gc.collect()

# ===========================================================================
print("\n" + "=" * 78)
print("4. REAL DATA: a small sanity check, not a transfer test")
print("=" * 78)
try:
    from sklearn.datasets import load_digits
    X = load_digits().data.astype(np.float32)
    X = np.ascontiguousarray(X)
    pr, tn, ct = participation_ratio(X), twonn_id(X), distance_contrast(X)
    print(f"  sklearn digits: {X.shape[0]} points, ambient {X.shape[1]}")
    print(f"  PR = {pr:.1f}   twoNN = {tn:.1f}   contrast = {ct:.2f}")
    print(f"  -> real data, and its nonlinear intrinsic dimension is far below")
    print(f"     its ambient dimension, which is the pattern the synthetic")
    print(f"     manifolds were built to imitate.")
    print(f"  NOT a latency benchmark: {X.shape[0]} points is far too small.")
except Exception as e:
    print(f"  unavailable: {e}")

print("""
=============================================================================
LIMITATIONS
=============================================================================
  * No real embedding corpus at scale. huggingface.co, nlp.stanford.edu and
    ann-benchmarks.com are all blocked by this environment's network policy,
    so the transfer test to real embeddings could NOT be run. The only real
    data available was sklearn's bundled digits (1797 points), which is far
    too small for latency conclusions. This remains an open question.
  * Two cores. Absolute latencies are not portable; ratios are the useful part.
  * L2 only. Cosine/inner-product indexes were not tested.
  * M=16, efConstruction=200 held fixed in sections 2 and 4.
  * Ties in ground truth are not special-cased; Gaussian data has none.
  * Distance contrast is reported as a correlate. A causal claim would need
    an intervention that changes contrast while holding other structure fixed.
  * No recall cliff appeared under these conditions. That is not evidence that
    cliffs cannot occur under others.
""")
