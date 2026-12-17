"""Which samples count towards the "local absolute peak" of Boersma (1993)
eq. 23 (docs/compat-findings.md, "The local peak, read from Praat").

Praat stores, per pitch frame, the ratio local peak / global peak (the
frame's "intensity"). A sound that is faint noise plus one unit sample
makes that ratio large exactly in the frames whose peak region contains
the unit sample, so the region can be read without assuming a rule:

  d = (index of the unit sample) - (frame time * rate - 0.5)

is the offset of the unit sample from the frame centre, in samples. With
a time step of one sample every offset is visited. The script prints the
lowest and highest offset that counts, and scores generated rules for the
region against the observed on/off pattern, each with an equal chance.
For the autocorrelation method it also reads the weight as a function of
offset and compares it with generated window shapes.

    python scripts/compat/local_peak_region.py
"""
import itertools
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

CONFIGS = [(sr, floor, n) for sr in (16000.0, 22050.0) for floor in (75.0, 110.0, 150.0, 230.0)
           for n in (2400, 2531)]


def observe(method, sr, floor, n, seed):
    rng = np.random.default_rng(seed)
    x = 1e-4 * rng.standard_normal(n)
    p = n // 2 + 3
    x[p] = 1.0
    pit = call(parselmouth.Sound(x, sr), f"To Pitch ({method})", 1.0 / sr, floor, 15, "no",
               0.03, 0.45, 0.01, 0.35, 0.14, 600)
    ts = pit.xs()
    ratio = np.array([pit.get_frame(i + 1).intensity for i in range(len(ts))])
    return p - (ts * sr - 0.5), ratio


def region_rules():
    """name -> function(period in samples, d) -> counted?"""
    rules = {}
    halves = {
        "P/2": lambda P: 0.5 * P,
        "floor(P/2)": lambda P: math.floor(0.5 * P),
        "round(P/2)": lambda P: math.floor(0.5 * P + 0.5),
        "ceil(P/2)": lambda P: math.ceil(0.5 * P),
        "(floor(P)-1)/2": lambda P: 0.5 * (math.floor(P) - 1),
        "(round(P)-1)/2": lambda P: 0.5 * (math.floor(P + 0.5) - 1),
        "(ceil(P)-1)/2": lambda P: 0.5 * (math.ceil(P) - 1),
        "(floor(P)+1)/2": lambda P: 0.5 * (math.floor(P) + 1),
        "P": lambda P: P,
        "1.5 P": lambda P: 1.5 * P,
        "P/4": lambda P: 0.25 * P,
    }
    for (name, h), strict in itertools.product(halves.items(), (False, True)):
        if strict:
            rules[f"|d| <  {name}"] = lambda P, d, h=h: np.abs(d) < h(P)
        else:
            rules[f"|d| <= {name}"] = lambda P, d, h=h: np.abs(d) <= h(P)
    # a run of L whole samples from index rnd(c - L/2 + e), c the frame centre
    # (t * rate - 0.5): the unit sample at offset d is entry -rnd(-d - L/2 + e)
    rounders = (("floor", np.floor), ("round", lambda v: np.floor(v + 0.5)), ("ceil", np.ceil))
    scalar = (("floor", math.floor), ("round", lambda v: math.floor(v + 0.5)), ("ceil", math.ceil))
    for a, (lname, lr), c in itertools.product((1, 2), scalar, range(-3, 4)):
        for (rname, rnd), e in itertools.product(rounders, (0.0, 0.5, 1.0)):
            def rule(P, d, a=a, lr=lr, c=c, rnd=rnd, e=e):
                L = a * lr(P / a) + c
                k = -rnd(-d - 0.5 * L + e)
                return (k >= 0) & (k < L)
            length = (f"{a} " if a > 1 else "") + f"{lname}(P" + (f"/{a})" if a > 1 else ")") + (f" {c:+d}" if c else "")
            rules[f"run of L = {length} samples from {rname}(centre - L/2 {e:+g})"] = rule
    return rules


def shapes():
    out = {"flat": lambda u, P: np.ones_like(u)}
    for k in (1.0, 2.0, 3.0, 6.0):
        out[f"Hann over {k:g} periods"] = lambda d, P, k=k: 0.5 + 0.5 * np.cos(2 * np.pi * d / (k * P))
        out[f"Hamming over {k:g} periods"] = lambda d, P, k=k: 0.54 + 0.46 * np.cos(2 * np.pi * d / (k * P))
        out[f"triangle over {k:g} periods"] = lambda d, P, k=k: 1 - np.abs(d) / (0.5 * k * P)
        out[f"Gaussian (Boersma postscript) over {k:g} periods"] = (
            lambda d, P, k=k: (np.exp(-12 * (d / (k * P)) ** 2) - math.exp(-12)) / (1 - math.exp(-12)))
    return out


def main():
    rules = region_rules()
    for method in ("ac", "cc"):
        print(f"== To Pitch ({method}) ==")
        obs = []
        for i, (sr, floor, n) in enumerate(CONFIGS):
            d, ratio = observe(method, sr, floor, n, i)
            on = ratio > 0.1
            P = sr / floor
            obs.append((P, d, ratio, on))
            print(f"  rate {sr:g}, floor {floor:g} (period {P:8.3f} samples), {n} samples: counted offsets "
                  f"{d[on].min():+9.3f} .. {d[on].max():+9.3f} ({int(on.sum())} frames); "
                  f"highest ratio outside {ratio[~on].max():.4f}")
        scored = []
        for name, rule in rules.items():
            wrong = sum(int(np.sum(rule(P, d) != on)) for P, d, _, on in obs)
            exact = sum(int(np.array_equal(rule(P, d), on)) for P, d, _, on in obs)
            scored.append((wrong, -exact, name))
        scored.sort()
        print(f"  region rules ({len(rules)} generated), best first: configurations exact / frames wrong")
        for wrong, exact, name in scored[:8]:
            print(f"    {-exact:2d}/{len(obs)}  {wrong:5d}  {name}")
        print("  weight inside the region, relative to its highest value: rms difference from each shape")
        rows = []
        for name, shape in shapes().items():
            sq, cnt = 0.0, 0
            for P, d, ratio, on in obs:
                w = ratio[on] / ratio[on].max()
                s = shape(d[on], P)
                sq += float(np.sum((w - s / s.max()) ** 2))
                cnt += int(on.sum())
            rows.append((math.sqrt(sq / cnt), name))
        rows.sort()
        for r, name in rows[:4]:
            print(f"    {r:.2e}  {name}")


if __name__ == "__main__":
    main()
