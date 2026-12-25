#!/usr/bin/env python3
"""
Cross-implementation validation before publishing any benchmark figure.

Four things must agree between numpy and hnswlib or the recall numbers mean
nothing:
  1. the distance METRIC (is hnswlib 'l2' squared or not?)
  2. numerical PRECISION (my ground truth uses the expansion
     ||a||^2 - 2a.b + ||b||^2 in float32, which is prone to catastrophic
     cancellation; hnswlib sums squared differences directly)
  3. TOP-K SELECTION (ordering, and behaviour under ties)
  4. that reported RECALL accompanies every reported latency

Also settles what the +/- figures in the write-up mean.
"""
import numpy as np, hnswlib, time

rng = np.random.default_rng(31)
D, N, NQ, K = 128, 20_000, 300, 10
base = rng.standard_normal((N, D), dtype=np.float32)
qs = rng.standard_normal((NQ, D), dtype=np.float32)

print("=" * 76)
print("1. METRIC EQUIVALENCE  — is hnswlib 'l2' squared euclidean?")
print("=" * 76)
ix = hnswlib.Index(space='l2', dim=D)
ix.init_index(max_elements=N, ef_construction=200, M=16, random_seed=1)
ix.set_num_threads(2); ix.add_items(base, np.arange(N)); ix.set_num_threads(1)
ix.set_ef(400)
lab, dist = ix.knn_query(qs[:5], k=3)
for i in range(3):
    j = lab[0][i]
    diff = base[j].astype(np.float64) - qs[0].astype(np.float64)
    sq = float((diff * diff).sum()); eu = float(np.sqrt(sq))
    print(f"   hnswlib={dist[0][i]:.5f}   squared L2={sq:.5f}   plain L2={eu:.5f}"
          f"   -> {'SQUARED' if abs(dist[0][i]-sq) < 1e-2 else 'PLAIN'}")
print("   Both my ground truth and hnswlib therefore rank by squared L2.")
print("   Squared and plain L2 induce the SAME ordering, so top-k is unaffected either way.")

print("\n" + "=" * 76)
print("2. PRECISION  — does the float32 expansion change the ground truth?")
print("=" * 76)

def gt_expansion_f32(b, q, k=K, chunk=64):
    """What I used: ||a||^2 - 2a.b + ||b||^2, float32."""
    out = np.empty((len(q), k), np.int64); bn = (b * b).sum(1)
    for i in range(0, len(q), chunk):
        c = q[i:i+chunk]
        d2 = bn[None, :] - 2.0 * (c @ b.T) + (c * c).sum(1)[:, None]
        p = np.argpartition(d2, k, axis=1)[:, :k]
        r = np.arange(len(c))[:, None]
        out[i:i+chunk] = p[r, np.argsort(d2[r, p], axis=1)]
    return out

def gt_direct_f64(b, q, k=K, chunk=16):
    """Reference: sum of squared differences, float64. No cancellation."""
    b64 = b.astype(np.float64)
    out = np.empty((len(q), k), np.int64)
    for i in range(0, len(q), chunk):
        c = q[i:i+chunk].astype(np.float64)
        d2 = ((b64[None, :, :] - c[:, None, :]) ** 2).sum(-1)
        p = np.argpartition(d2, k, axis=1)[:, :k]
        r = np.arange(len(c))[:, None]
        out[i:i+chunk] = p[r, np.argsort(d2[r, p], axis=1)]
    return out

sub = qs[:120]
A = gt_expansion_f32(base, sub)
B = gt_direct_f64(base, sub)
exact_same = np.mean([list(a) == list(b) for a, b in zip(A, B)])
setwise = np.mean([len(set(a) & set(b)) / K for a, b in zip(A, B)])
print(f"   identical ordered top-{K} lists : {exact_same*100:.1f}% of queries")
print(f"   set agreement on top-{K}        : {setwise*100:.3f}%")
if setwise < 1.0:
    bad = [i for i, (a, b) in enumerate(zip(A, B)) if set(a) != set(b)]
    print(f"   queries differing: {len(bad)} of {len(sub)}")
    i = bad[0]
    d64 = ((base.astype(np.float64) - sub[i].astype(np.float64)) ** 2).sum(1)
    only_a, only_b = set(A[i]) - set(B[i]), set(B[i]) - set(A[i])
    for x, y in zip(sorted(only_a), sorted(only_b)):
        print(f"     swapped ids {x} and {y}: true d2 {d64[x]:.6f} vs {d64[y]:.6f}"
              f"  (gap {abs(d64[x]-d64[y]):.2e})")
else:
    print("   -> the float32 expansion did NOT change which neighbours are selected here")

print("\n" + "=" * 76)
print("3. TOP-K SELECTION — ordering and ties")
print("=" * 76)
d64 = ((base.astype(np.float64) - qs[0].astype(np.float64)) ** 2).sum(1)
srt = np.sort(d64)[:K+1]
print(f"   smallest gap between consecutive true neighbours of q0: {np.min(np.diff(srt)):.3e}")
print(f"   exact duplicate distances among all {N} points: "
      f"{len(d64) - len(np.unique(d64))}")
print("   -> continuous Gaussian data produces no exact ties, so tie policy is moot here.")
print("   Recall is computed as a SET intersection, so ordering within the k does not matter.")

print("\n" + "=" * 76)
print("4. RECALL REPORTED ALONGSIDE LATENCY")
print("=" * 76)
truth = gt_direct_f64(base, qs)   # strongest reference
def recall(f, t): return float(np.mean([len(set(a) & set(b))/K for a, b in zip(f, t)]))
def best(fn, r=3):
    o=None
    for _ in range(r):
        t0=time.perf_counter(); fn(); dt=time.perf_counter()-t0
        o=dt if o is None else min(o,dt)
    return o
print(f"   {'ef':>5}{'recall@10':>12}{'us/query':>11}")
for ef in (16, 32, 64, 128, 256, 512):
    ix.set_ef(ef)
    r = recall(ix.knn_query(qs, k=K)[0], truth)
    us = best(lambda: [ix.knn_query(qs[i:i+1], k=K) for i in range(NQ)])/NQ*1e6
    print(f"   {ef:>5}{r:>12.4f}{us:>11.1f}")
print("   Every latency above is paired with the recall actually achieved at that ef.")

print("\n" + "=" * 76)
print("5. WHAT THE +/- FIGURES MEAN")
print("=" * 76)
vals = []
for sd in (11, 23, 47):
    r2 = np.random.default_rng(sd)
    b2 = r2.standard_normal((N, D), dtype=np.float32)
    q2 = r2.standard_normal((NQ, D), dtype=np.float32)
    t2 = gt_direct_f64(b2, q2[:60])
    j = hnswlib.Index(space='l2', dim=D)
    j.init_index(max_elements=N, ef_construction=200, M=16, random_seed=100)
    j.set_num_threads(2); j.add_items(b2, np.arange(N)); j.set_num_threads(1)
    hit = None
    for ef in (64, 128, 256, 512, 1024, 2048):
        j.set_ef(ef)
        rc = recall(j.knn_query(q2[:60], k=K)[0], t2)
        if rc >= 0.95:
            us = best(lambda: [j.knn_query(q2[i:i+1], k=K) for i in range(60)])/60*1e6
            hit = (ef, rc, us); break
    if hit: vals.append(hit); print(f"   seed {sd}: ef={hit[0]:>5}  recall={hit[1]:.4f}  {hit[2]:.1f} us")
if len(vals) > 1:
    a = np.array([v[2] for v in vals])
    sd_ = a.std(ddof=1); se = sd_/np.sqrt(len(a))
    print(f"\n   mean {a.mean():.1f} us   SAMPLE STANDARD DEVIATION {sd_:.1f} us"
          f"   standard error {se:.1f} us  (n={len(a)})")
    print("   The write-up's +/- figures are SAMPLE STANDARD DEVIATIONS across seeds,")
    print("   describing spread between independently built indexes -- NOT standard errors,")
    print("   and NOT within-index timing jitter. With n=3 both are weakly determined.")
print("""
NOTE ON INTERPRETATION
   Latency spread across seeds does NOT by itself demonstrate 'erratic traversal'.
   It is consistent with that, but also with differing graph quality between
   builds, differing ef needed to reach the target, and ordinary machine noise.
   Distinguishing them needs per-query distance-computation counts, which this
   does not measure. No mechanism is claimed from the spread alone.
""")
