"""First frame time, bit for bit: every arrangement of the centred-grid
formula, generated mechanically (docs/compat-findings.md, "Frame times").

Algebraically the first frame time is  dur/2 - (nf - 1)*dt/2  for every
analysis. In floating point the result depends on how the terms are formed
and in which order they are added. This script writes the formula as a sum
of signed terms in every combination of the alternatives below, adds the
terms in every possible order and grouping, and counts the dev-set files on
which  t1 + i*dt  equals every one of Praat's frame times exactly.

Halving is exact in binary floating point, so where the division by two
sits cannot matter and is not varied. Subtraction is the addition of the
negated term, also exactly, so only the grouping of additions is varied.

  duration half, on the original sound (x1 = 0.5*dx, dx = 1/sr):
    N/sr | N*dx | x1 + (N-1)*dx | x1 + (N-1)/sr | x1 + N*dx - dx | x1 - dx + N/sr
  frame half:
    (nf-1)*dt | nf*dt - dt
  formants run on the resampled sound (n samples at sr2, first sample at
  x1r), so the duration half is one of
    N/fs | N*(1/fs) | x1r + (n-1)*dx2 | x1r + (n-1)/sr2 | x1r + n*dx2 - dx2
    | x1r + n/sr2 - dx2 | x1r - 0.5*dx2 + 0.5*n*dx2 (halved terms kept apart)

    python scripts/compat/t1_forms.py
"""
import glob
import itertools
import os
from collections import defaultdict

import numpy as np
import soundfile as sf

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
STEPS = {"pitch_ac_t": 0.75 / 75, "pitch_cc_t": 0.25 / 75, "hnr_ac_t": 0.75 / 75,
         "hnr_cc_t": 0.75 / 75, "int_t": 0.8 / 100, "fmt_t": 0.025 / 4}


def trees(items):
    """Every way to add the (name, value) items two at a time."""
    if len(items) == 1:
        yield items[0]
        return
    seen = set()
    for i, j in itertools.combinations(range(len(items)), 2):
        a, b = items[i], items[j]
        name = "(" + " + ".join(sorted((a[0], b[0]))) + ")"
        rest = [items[k] for k in range(len(items)) if k not in (i, j)] + [(name, a[1] + b[1])]
        for t in trees(rest):
            if t[0] not in seen:
                seen.add(t[0])
                yield t


def forms(key, N, fs, nf, dt):
    half = lambda name, v: (name + "/2", v / 2.0)
    neg = lambda name, v: ("-" + name, -v)
    if key != "fmt_t":
        sr = fs; dx = 1.0 / sr; x1 = 0.5 * dx
        durs = {
            "N/sr": [half("N/sr", N / sr)],
            "N*dx": [half("N*dx", N * dx)],
            "x1+(N-1)*dx": [("x1", x1), half("(N-1)*dx", (N - 1) * dx)],
            "x1+(N-1)/sr": [("x1", x1), half("(N-1)/sr", (N - 1) / sr)],
            "x1+N*dx-dx": [("x1", x1), half("N*dx", N * dx), neg(*half("dx", dx))],
            "x1-dx+N/sr": [("x1", x1), half("N/sr", N / sr), neg(*half("dx", dx))],
        }
    else:
        sr = 11000.0; dx = 1.0 / sr
        n = int(np.floor(N * sr / fs + 0.5))
        x1 = (N / fs - (n - 1) / sr) / 2.0
        durs = {
            "N/fs": [half("N/fs", N / fs)],
            "N*(1/fs)": [half("N*(1/fs)", N * (1.0 / fs))],
            "x1r+(n-1)*dx": [("x1r", x1), half("(n-1)*dx", (n - 1) * dx)],
            "x1r+(n-1)/sr": [("x1r", x1), half("(n-1)/sr", (n - 1) / sr)],
            "x1r+n*dx-dx": [("x1r", x1), half("n*dx", n * dx), neg(*half("dx", dx))],
            "x1r+n/sr-dx": [("x1r", x1), half("n/sr", n / sr), neg(*half("dx", dx))],
        }
    frames = {
        "(nf-1)*dt": [neg(*half("(nf-1)*dt", (nf - 1) * dt))],
        "nf*dt-dt": [neg(*half("nf*dt", nf * dt)), half("dt", dt)],
    }
    for d, f in itertools.product(durs.values(), frames.values()):
        yield from trees(d + f)


def main():
    files = sorted(glob.glob(ROOT + "/dev/*.wav"))
    info = [(sf.info(f).frames, float(sf.info(f).samplerate),
             np.load(os.path.join(ROOT, "praat", os.path.basename(f)[:-4] + ".npz"))) for f in files]
    for key, dt in STEPS.items():
        hits = defaultdict(list)
        for fi, (N, fs, ref) in enumerate(info):
            T = ref[key]
            nf = len(T)
            grid = np.arange(nf) * dt
            for name, t1 in forms(key, N, fs, nf, dt):
                if np.array_equal(t1 + grid, T):
                    hits[name].append(fi)
                else:
                    hits[name]  # count the form
        by_score = defaultdict(list)
        for name, h in hits.items():
            by_score[len(h)].append(name)
        best = max(by_score)
        behaviours = len({tuple(h) for h in hits.values()})
        print(f"{key}: {len(hits)} arrangements, {behaviours} distinct behaviours; "
              f"exact on {best}/{len(files)} files: {len(by_score[best])} arrangements")
        for name in sorted(by_score[best], key=len)[:6]:
            print(f"    {name}")
        rest = sorted((s for s in by_score if s != best), reverse=True)[:4]
        print("    next scores: " + ", ".join(f"{s}/{len(files)} ({len(by_score[s])})" for s in rest))


if __name__ == "__main__":
    main()
