"""The resampler's low-pass FFT, searched from nothing: its size, how many
zeros go before the signal, and where the spectrum is cut
(docs/compat-findings.md, "Resampler").

No value is assumed. Every candidate is scored by max |candidate - Praat|
against Praat's "Resample" (precision 50) on noise.

  A  Ratio 2 with an odd length, where every output lands on an input
     sample, so the interpolation stage is the identity and the output is
     the low-pass alone. Every FFT size N from n to 12288 (powers of two or
     not), every number of leading zeros a from 0 to N - n, every cut index
     within 4 of N/2.
  B  How N depends on n: for odd n, every power of two from the first that
     holds n up to 16 times that (and at least to 65536), every a, every cut index within 4. The
     lengths at which N steps up are found by bisection.
  C  Other rate pairs, with the interpolation stage (Boersma 1993 eq. 22)
     applied: three powers of two, every a, cut indices within 3 of
     floor(up * N).

The cut index p is in the packed real-FFT layout (Re 0, Re 1, Im 1, Re 2,
Im 2, ...): every entry from p on is zeroed. An odd p removes whole bins,
and then the result does not depend on a at all (a circular shift commutes
with the filter); those candidates are printed with a = "any".

    python scripts/compat/resample_pad.py A B C
"""
import sys

import numpy as np
import parselmouth
from parselmouth.praat import call

from praatfan.formant import _interpolate_eq22


def praat(x, fs, to):
    r = call(parselmouth.Sound(x, fs), "Resample", to, 50)
    return r.values[0], r.xs() * fs - 0.5  # values, positions in input samples


def candidates(x, N, p, interp):
    """max |error| of the low-pass (N, p) for every a in 0..N-n.

    `interp(v)` maps a filtered signal of len(x) to the outputs compared and
    is linear; returns a function ref -> (errors per a, or one error with
    a = None when the result does not depend on a)."""
    n = len(x)
    X = np.fft.rfft(x, N)
    m = np.arange(n)
    if p % 2 == 1:  # whole bins from (p + 1) / 2 on
        b = (p + 1) // 2
        Y = X.copy(); Y[b:] = 0
        out = interp(np.fft.irfft(Y, N)[:n])
        return lambda ref: (None, np.array([np.max(np.abs(out - ref))]))
    b = p // 2  # bins above b removed, bin b keeps its real part
    if not 0 < b < N / 2:
        return None
    Y = X.copy(); Y[b:] = 0
    base = interp(np.fft.irfft(Y, N)[:n])
    phi = 2 * np.pi * b / N
    ic, isn = interp(np.cos(phi * m)), interp(np.sin(phi * m))
    a = np.arange(N - n + 1)
    c = (2.0 / N) * (X[b] * np.exp(-1j * phi * a)).real  # Re of bin b after a zeros
    ca, sa = np.cos(phi * a), np.sin(phi * a)

    def score(ref):
        d = base - ref
        err = np.empty(len(a))
        for s in range(0, len(a), 4096):
            e = slice(s, s + 4096)
            out = d[None, :] + c[e, None] * (ca[e, None] * ic[None, :] - sa[e, None] * isn[None, :])
            err[e] = np.max(np.abs(out), axis=1)
        return a, err
    return score


def best_of(x, ref, sizes, cuts, interp):
    """Best (error, N, a, p), where a is "any" or the list of every a within
    a factor 100 of the best error for that (N, p); and the best error among
    all other (N, p)."""
    rows = []
    for N in sizes:
        for p in cuts(N):
            sc = candidates(x, N, p, interp)
            if sc is None:
                continue
            a, err = sc(ref)
            e = float(err.min())
            exact = "any" if a is None else [int(v) for v in a[err <= max(100 * e, 1e-11)]]
            others = float(np.min(err[err > max(100 * e, 1e-11)], initial=np.inf))
            rows.append((e, N, exact, p, others))
        rows = sorted(rows, key=lambda r: r[0])[:2]
    e, N, a, p, others = rows[0]
    return e, N, a, p, min(others, rows[1][0] if len(rows) > 1 else np.inf)


def show(a):
    """The exact a values: their smallest member and their spacing."""
    if a == "any":
        return "any"
    if len(a) == 1:
        return f"{a[0]}"
    gaps = sorted(set(np.diff(a).tolist()))
    return f"{a[0]} + k*{gaps[0]}" if len(gaps) == 1 else f"{a[:4]}..."


def ratio2(n, seed):
    assert n % 2 == 1
    x = np.random.default_rng(seed).standard_normal(n) * 0.1
    y, pos = praat(x, 16000.0, 8000.0)
    k = np.round(pos).astype(int)
    assert np.allclose(pos, k, atol=1e-6)
    if len(k) > 96:
        sel = np.unique(np.linspace(0, len(k) - 1, 96).astype(int))
        k, y = k[sel], y[sel]
    return x, y, (lambda v: v[k])


def stage_a():
    print("A: ratio 2, every N in n..12288, every a, cut within 4 of N/2")
    print("     n  max|diff|       N               a  p - N/2  best other")
    for n in (51, 151, 301):
        x, y, interp = ratio2(n, n)
        e, N, a, p, nxt = best_of(x, y, range(n, 12289), lambda N: range(N // 2 - 4, N // 2 + 5), interp)
        print(f"  {n:4d}  {e:.1e}  {N:6d}  {show(a):>14}  {p - N // 2:+d}    {nxt:.1e}")
        sys.stdout.flush()


def pow2_from(n, octaves=5, at_least=0):
    """Powers of two from the first that holds n, `octaves` of them, and on
    up to `at_least`."""
    N = 1
    while N < n:
        N *= 2
    out = [N << i for i in range(octaves)]
    while out[-1] < at_least:
        out.append(out[-1] * 2)
    return out


def stage_b():
    print("B: ratio 2, powers of two up to 16x and at least 65536, every a: the winner by length")
    print("       n  max|diff|       N               a  p - N/2  best other")
    seen = {}

    def run(n):
        if n not in seen:
            x, y, interp = ratio2(n, 7 * n)
            e, N, a, p, nxt = best_of(x, y, pow2_from(n, at_least=65536), lambda N: range(N // 2 - 4, N // 2 + 5), interp)
            seen[n] = (N, a)
            print(f"  {n:6d}  {e:.1e}  {N:6d}  {show(a):>14}  {p - N // 2:+d}    {nxt:.1e}")
            sys.stdout.flush()
        return seen[n][0]

    grid = [51, 501, 1501, 2501, 3501, 5001, 7001, 9001, 13001, 17001]
    for n in grid:
        run(n)
    steps = []
    for lo, hi in zip(grid, grid[1:]):
        if seen[lo][0] != seen[hi][0]:
            a, b = lo, hi
            while b - a > 2:
                mid = (a + b) // 2
                mid += 1 - mid % 2
                if run(mid) == seen[lo][0]:
                    a = mid
                else:
                    b = mid
            steps.append((a, seen[a][0], b, seen[b][0]))
    for a, Na, b, Nb in steps:
        print(f"  step: n = {a} uses N = {Na}, n = {b} uses N = {Nb}   (N - n at the last smaller one: {Na - a})")
    common = None
    for N, a in seen.values():
        if a != "any":
            common = set(a) if common is None else common & set(a)
    print("  a values exact at every length tried:", sorted(common)[:6])


def stage_c():
    print("C: other rates, with eq. 22 interpolation; three powers of two, every a")
    print("   rates               n  max|diff|       N               a  p - floor(up N)  best other")
    common = None
    for fs, to, n in ((16000.0, 11000.0, 3000), (16000.0, 11000.0, 7001), (22050.0, 16000.0, 5000),
                      (48000.0, 11000.0, 9000), (44100.0, 10000.0, 6000), (8000.0, 5000.0, 2500),
                      (44100.0, 11025.0, 6500), (16000.0, 10000.0, 4000)):
        x = np.random.default_rng(int(fs) + n).standard_normal(n) * 0.1
        y, pos = praat(x, fs, to)
        ratio = fs / to
        # outputs at the start, the middle and the end
        ms = sorted(set(list(range(0, 24)) + list(range(len(y) // 2, len(y) // 2 + 24))
                        + list(range(len(y) - 24, len(y)))))
        x0 = pos[0]

        def interp(v, ms=ms, n=n, ratio=ratio, x0=x0):
            return np.array([_interpolate_eq22(v, 0, n, m, m + 1, ratio, 50, x0)[0] for m in ms])

        up = to / fs
        e, N, a, p, nxt = best_of(x, y[ms], pow2_from(n, 3),
                                  lambda N: range(int(np.floor(up * N)) - 3, int(np.floor(up * N)) + 4), interp)
        if a != "any":
            common = set(a) if common is None else common & set(a)
        print(f"   {fs:.0f} -> {to:.0f}  {n:5d}  {e:.1e}  {N:6d}  {show(a):>14}  {p - int(np.floor(up * N)):+d}    {nxt:.1e}")
        sys.stdout.flush()
    print("  a values exact in every case where a matters:", sorted(common)[:6])


if __name__ == "__main__":
    for s in sys.argv[1:] or ["A", "B", "C"]:
        {"A": stage_a, "B": stage_b, "C": stage_c}[s]()
