"""The resampled sound's time axis, bit for bit (docs/compat-findings.md,
"Resampler"): which floating-point arrangement gives Praat's sample period
dx and first sample time x1 exactly, and how the position of an output in
input samples is formed.

parselmouth reports dx and x1 of Praat's resampled sound as doubles, so
both are scored by exact equality over random lengths and rate pairs. The
candidates are generated: for dx every way to form 1/new from old, new and
the input period; for x1 every grouping of the terms of
dur/2 - (n_out - 1)*dx/2 (see t1_forms.py), with each alternative for dur
and each candidate dx. Positions cannot be read from Praat; their
arrangements are scored by the error of the full compat resampler against
Praat on long sounds, where position rounding dominates.

    python scripts/compat/resample_axis_forms.py
"""
import itertools
import math
import os
import sys
from collections import defaultdict

import numpy as np
import parselmouth
from parselmouth.praat import call

sys.path.insert(0, os.path.dirname(__file__))
from t1_forms import trees  # noqa: E402

from praatfan.formant import _lowpass_block, _lowpass_fft_size, _interpolate_eq22  # noqa: E402
from praatfan._rounding import rhalf  # noqa: E402

RATES = [8000.0, 10000.0, 11025.0, 16000.0, 22050.0, 24000.0, 44100.0, 48000.0]
TARGETS = [5000.0, 8000.0, 10000.0, 11000.0, 16000.0]


def dx_forms(old, new):
    dxi = 1.0 / old
    return {
        "1/new": 1.0 / new,
        "dxi*old/new": dxi * old / new,
        "dxi*(old/new)": dxi * (old / new),
        "dxi/(new/old)": dxi / (new / old),
        "(old/new)/old": (old / new) / old,
        "1/(old*(new/old))": 1.0 / (old * (new / old)),
    }


def span_forms(c, old, new):
    """Every way tried to form c output periods, c * (1/new), from c, old,
    new and the input period dxi = 1/old."""
    dxi = 1.0 / old
    out = {
        "c/new": c / new,
        "c*(1/new)": c * (1.0 / new),
        "c*dxi*old/new": c * dxi * old / new,
        "c*(dxi*old/new)": c * (dxi * old / new),
        "(c*dxi)/(new/old)": (c * dxi) / (new / old),
        "(c/(new/old))*dxi": (c / (new / old)) * dxi,
        "c*(dxi/(new/old))": c * (dxi / (new / old)),
        "c*old/new*dxi": c * old / new * dxi,
        "(c/new)*old*dxi": (c / new) * old * dxi,
    }
    for rn, r in (("(old/new)", old / new), ("(1/(new/old))", 1.0 / (new / old))):
        out[f"(c*dxi)*{rn}"] = (c * dxi) * r
        out[f"(c*{rn})*dxi"] = (c * r) * dxi
        out[f"c*(dxi*{rn})"] = c * (dxi * r)
    return out


def x1_forms(n, old, new, nout):
    dxi = 1.0 / old
    x1i = 0.5 * dxi
    xn = x1i + (n - 1) * dxi
    half = lambda name, v: (name + "/2", v / 2.0)
    neg = lambda name, v: ("-" + name, -v)
    durs = {
        "n/old": [half("n/old", n / old)],
        "n*dxi": [half("n*dxi", n * dxi)],
        "x1i+(n-1)*dxi": [("x1i", x1i), half("(n-1)*dxi", (n - 1) * dxi)],
        "x1i-dxi+n*dxi": [("x1i", x1i), neg(*half("dxi", dxi)), half("n*dxi", n * dxi)],
        "x1i+xN": [half("x1i", x1i), half("xN", xn)],
    }
    whole = span_forms(nout - 1, old, new)
    full = span_forms(nout, old, new)
    one = span_forms(1, old, new)
    spans = [[neg(*half(k.replace("c", "(nout-1)", 1), v))] for k, v in whole.items()]
    spans += [[neg(*half(k.replace("c", "nout", 1), full[k])), half(k.replace("c", "1", 1), one[k])] for k in full]
    for d, sp in itertools.product(durs.values(), spans):
        yield from trees(d + sp)


def axis():
    rng = np.random.default_rng(1)
    cases = []
    for old in RATES:
        for new in TARGETS:
            if new >= old:
                continue
            for n in rng.integers(50, 60000, 6):
                n = int(n)
                r = call(parselmouth.Sound(np.zeros(n), old), "Resample", new, 50)
                cases.append((n, old, new, r.nx, r.dx, r.x1))
    print(f"{len(cases)} sounds")
    hit = defaultdict(int)
    for n, old, new, nout, dx, x1 in cases:
        for name, v in dx_forms(old, new).items():
            hit[name] += v == dx
    print("dx, exact on:")
    for name, c in sorted(hit.items(), key=lambda kv: -kv[1]):
        print(f"  {c:4d}/{len(cases)}  {name}")
    lengths = sum(int(rhalf(n * new / old)) == nout for n, old, new, nout, *_ in cases)
    print(f"length round(n*new/old) (half away from zero): {lengths}/{len(cases)}")
    hit = defaultdict(int)
    for n, old, new, nout, dx, x1 in cases:
        for name, v in x1_forms(n, old, new, nout):
            hit[name] += v == x1
    by = defaultdict(list)
    for name, c in hit.items():
        by[c].append(name)
    best = max(by)
    print(f"x1: {len(hit)} arrangements; exact on {best}/{len(cases)}: {len(by[best])} arrangements")
    for name in sorted(by[best], key=len)[:10]:
        print("   ", name)
    print("    next scores:", ", ".join(f"{s} ({len(by[s])})" for s in sorted(by, reverse=True)[1:5]))


POS = {
    "x0 + k*ratio, x0 = x1*old - 0.5, ratio = old/new": lambda k, x1, dx, old, new: (x1 * old - 0.5) + k * (old / new),
    "(x1 + k*dx)*old - 0.5": lambda k, x1, dx, old, new: (x1 + k * dx) * old - 0.5,
    "(x1 + k*dx - x1i)/dxi": lambda k, x1, dx, old, new: (x1 + k * dx - 0.5 / old) / (1.0 / old),
    "(x1 + k*dx - x1i)*old": lambda k, x1, dx, old, new: (x1 + k * dx - 0.5 / old) * old,
    "((x1 + k*dx - x1i)/dxi + 1) - 1": lambda k, x1, dx, old, new: ((x1 + k * dx - 0.5 / old) / (1.0 / old) + 1.0) - 1.0,
    "((x1 + k*dx - x1i)*old + 1) - 1": lambda k, x1, dx, old, new: ((x1 + k * dx - 0.5 / old) * old + 1.0) - 1.0,
    "(x1 - x1i)/dxi + k*dx/dxi": lambda k, x1, dx, old, new: (x1 - 0.5 / old) / (1.0 / old) + k * dx / (1.0 / old),
    "(x1 + k*dx)/dxi - 0.5": lambda k, x1, dx, old, new: (x1 + k * dx) / (1.0 / old) - 0.5,
    "((x1 + k*dx)/dxi - 0.5 + 1) - 1": lambda k, x1, dx, old, new: ((x1 + k * dx) / (1.0 / old) - 0.5 + 1.0) - 1.0,
}


def positions():
    print("positions: max |ours - Praat| over 240 outputs spread through each sound")
    cases = [(16000.0, 11000.0, 300000), (44100.0, 10000.0, 300000), (48000.0, 11000.0, 250001),
             (22050.0, 16000.0, 199999), (8000.0, 11000.0, 150000), (10000.0, 44100.0, 60000)]
    rows = defaultdict(list)
    for old, new, n in cases:
        x = np.random.default_rng(n).standard_normal(n) * 0.1
        r = call(parselmouth.Sound(x, old), "Resample", new, 50)
        y = r.values[0]
        f = x if new > old else _lowpass_block(x, new / old, _lowpass_fft_size(n), compat=True)
        ks = np.unique(np.linspace(0, len(y) - 1, 240).astype(int))
        for name, fn in POS.items():
            worst = 0.0
            for k in ks:
                pos = fn(int(k), r.x1, r.dx, old, new)
                # one output at position pos: x0 = pos, m = 0
                v = _interpolate_eq22(f, 0, n, 0, 1, 1.0, 50, pos)[0]
                worst = max(worst, abs(v - y[k]))
            rows[name].append(worst)
    for name, w in sorted(rows.items(), key=lambda kv: max(kv[1])):
        print(f"  worst {max(w):.1e}   " + " ".join(f"{v:.0e}" for v in w) + f"   {name}")


if __name__ == "__main__":
    axis()
    positions()
