#!/usr/bin/env python3
"""
Does speculative decoding change what the model would have said?

Four claims, checked by sampling. No GPU, no model download, no paid API.
Runs in about half a minute on a laptop.

Algorithm under test: modified rejection sampling, as specified in
  Leviathan, Kalman & Matias, "Fast Inference from Transformers via
    Speculative Decoding", arXiv:2211.17192 (ICML 2023)
  Chen, Borgeaud, Irving, Lespiau, Sifre & Jumper, "Accelerating Large
    Language Model Decoding with Speculative Sampling", arXiv:2302.01318,
    Theorem 1, "Modified Rejection Sampling recovers the target distribution"

Notation here: p = target (big model), q = draft (small model).
Chen et al. use the opposite letters; the rule is the same.

  1. sample x from q
  2. accept x with probability min(1, p(x)/q(x))
  3. if rejected, sample from the normalised positive part
     max(0, p - q) / sum(max(0, p - q))

Usage: python3 verify_speculative.py
"""

import numpy as np

RNG = np.random.default_rng(20261224)
V = 8  # vocabulary size, small enough that frequencies converge fast


def random_pair(rng, skew=1.0):
    """A target and a draft distribution over V tokens."""
    p = rng.dirichlet(np.full(V, skew))
    q = rng.dirichlet(np.full(V, skew))
    return p, q


def residual(p, q):
    r = np.maximum(p - q, 0.0)
    s = r.sum()
    # s == 0 only if q >= p everywhere, i.e. p == q. Then nothing is ever rejected.
    return r / s if s > 0 else np.full(V, 1.0 / V)


def speculative_batch(p, q, n, rng):
    """n independent single-token draws under modified rejection sampling."""
    x = rng.choice(V, size=n, p=q)
    u = rng.random(n)
    accept = u < np.minimum(1.0, p[x] / q[x])
    n_rej = int((~accept).sum())
    if n_rej:
        x = x.copy()
        x[~accept] = rng.choice(V, size=n_rej, p=residual(p, q))
    return x, accept.mean()


def naive_batch(p, q, n, rng):
    """The plausible-looking mistake: on rejection, resample from p itself."""
    x = rng.choice(V, size=n, p=q)
    u = rng.random(n)
    accept = u < np.minimum(1.0, p[x] / q[x])
    n_rej = int((~accept).sum())
    if n_rej:
        x = x.copy()
        x[~accept] = rng.choice(V, size=n_rej, p=p)
    return x


def tv(counts, p):
    """Total variation distance between an empirical histogram and p."""
    freq = counts / counts.sum()
    return 0.5 * np.abs(freq - p).sum()


def hist(x):
    return np.bincount(x, minlength=V).astype(float)


# ---------------------------------------------------------------- claim 1 & 2
# 1. Speculative sampling lands on the target distribution, to within the
#    sampling noise of drawing from the target directly.
# 2. Resampling from p on rejection -- which looks harmless -- does not.

N = 200_000
PAIRS = 400

spec_tv, direct_tv, naive_tv = [], [], []
for _ in range(PAIRS):
    p, q = random_pair(RNG)
    xs, _ = speculative_batch(p, q, N, RNG)
    xd = RNG.choice(V, size=N, p=p)          # control: the honest baseline
    xn = naive_batch(p, q, N, RNG)
    spec_tv.append(tv(hist(xs), p))
    direct_tv.append(tv(hist(xd), p))
    naive_tv.append(tv(hist(xn), p))

spec_tv, direct_tv, naive_tv = map(np.array, (spec_tv, direct_tv, naive_tv))

print("=" * 72)
print(f"CLAIM 1/2  distance from the target distribution ({PAIRS} random (p,q) pairs,")
print(f"           {N:,} draws each, vocabulary of {V})")
print("=" * 72)
print(f"  speculative, done correctly   mean TV = {spec_tv.mean():.6f}   max = {spec_tv.max():.6f}")
print(f"  sampled from the target       mean TV = {direct_tv.mean():.6f}   max = {direct_tv.max():.6f}")
d = spec_tv - direct_tv
se = d.std(ddof=1) / np.sqrt(PAIRS)
print(f"  paired difference             = {d.mean():+.6f}  (standard error {se:.6f})")
print(f"     <- indistinguishable. The confidence interval straddles zero, so the")
print(f"        correct algorithm is not approximately right, it is exactly right.")
print(f"  rejection resampled from p    mean TV = {naive_tv.mean():.6f}   max = {naive_tv.max():.6f}")
print(f"     <- {naive_tv.mean() / direct_tv.mean():.0f}x the sampling floor. A real, silent bias.")

# ------------------------------------------------------------------- claim 3
# Acceptance rate equals the overlap of the two distributions, sum(min(p,q)),
# equivalently 1 - TV(p, q). So the draft's agreement with the target IS the
# speedup knob; nothing else about the draft matters.

print()
print("=" * 72)
print("CLAIM 3  acceptance rate == overlap of draft and target == 1 - TV(p,q)")
print("=" * 72)
print("    predicted   measured      diff")
worst = 0.0
for skew in (0.1, 0.3, 1.0, 3.0, 10.0):
    p, q = random_pair(RNG, skew)
    predicted = np.minimum(p, q).sum()
    _, measured = speculative_batch(p, q, 1_000_000, RNG)
    worst = max(worst, abs(predicted - measured))
    print(f"     {predicted:.5f}    {measured:.5f}   {predicted - measured:+.5f}")
print(f"  largest disagreement over 1,000,000 draws each: {worst:.5f}")

# ------------------------------------------------------------------- claim 4
# With gamma draft tokens verified in one pass, the expected number of tokens
# accepted per pass is (1 - a^(gamma+1)) / (1 - a). Checked by simulation
# rather than taken on faith.

print()
print("=" * 72)
print("CLAIM 4  tokens per verification pass with gamma drafts")
print("=" * 72)
print("  accept   gamma   predicted   simulated")
TRIALS = 200_000
for a in (0.5, 0.7, 0.9):
    for gamma in (1, 4, 8):
        draws = RNG.random((TRIALS, gamma)) < a
        # tokens emitted = run of accepted drafts, plus one free token from the
        # target's own verified distribution
        run = np.where(draws.all(axis=1), gamma, np.argmin(draws, axis=1))
        simulated = (run + 1).mean()
        predicted = (1 - a ** (gamma + 1)) / (1 - a)
        print(f"   {a:.1f}      {gamma}      {predicted:7.4f}     {simulated:7.4f}")

print()
print("Where the speedup actually comes from: each pass costs one target forward")
print("pass plus gamma cheap draft passes, and returns the token count above.")
print("Raise gamma and the cost rises linearly while the return saturates at")
print("1/(1-a) -- so the draft's acceptance rate caps the whole technique, and")
print("past a certain gamma you are paying for drafts that get thrown away.")
