"""Pitch compat: which rule places a frame's window on the samples
(docs/compat-findings.md, "Frame times").

Where Praat puts a frame is read from Praat's own output, with no
assumption about the rule: the analysis is run twice, with every frame
centred on floor(t*sr) and on floor(t*sr) + 1, and a frame counts as
resolved when one run reproduces Praat's strength (1e-6) and voicing and the
other is at least 1e-5 off. That gives, per frame, the index of the
window's first sample.

The candidates are generated, not picked. A candidate gives the first
sample as  R(position + shift) + correction  with every combination of
  - a time: the frame time t (the result is then moved back by half the
    window length in samples, an integer), or the window's own start
    t - wd/2 (wd = the window duration in seconds, not rounded to samples);
    also t with wd*sr/2 or (wd/2)/dx subtracted after the division;
  - six ways to write the position of a time u: (u - x1)/dx, (u - x1)*sr,
    u/dx - x1/dx, u*sr - x1*sr, u*sr - 0.5, u/dx - 0.5, x1 = 0.5*dx;
  - a shift of -1, -0.5, 0, 0.5 or 1 sample;
  - floor, ceil, round half away from zero, round half to even;
  - an integer correction of -2..2.

    python scripts/compat/center_index_forms.py METHOD N_FILES [FLOOR]

METHOD is ac or cc; Praat's reference is computed here (parselmouth) at the
given pitch floor (default 75 Hz), so floors whose window is not a whole
number of samples can be tested.
"""
import glob
import itertools
import math
import os
import sys
from collections import defaultdict

import numpy as np

import praatfan.pitch as P
from praatfan.sound import Sound

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")


def rhalf(v):
    return math.copysign(math.floor(abs(v) + 0.5), v)


ROUND = {"floor": math.floor, "ceil": math.ceil, "round": rhalf, "rint": lambda v: float(np.rint(v))}
POS = {
    "(u - x1)/dx": lambda u, sr, dx, x1: (u - x1) / dx,
    "(u - x1)*sr": lambda u, sr, dx, x1: (u - x1) * sr,
    "u/dx - x1/dx": lambda u, sr, dx, x1: u / dx - x1 / dx,
    "u*sr - x1*sr": lambda u, sr, dx, x1: u * sr - x1 * sr,
    "u*sr - 0.5": lambda u, sr, dx, x1: u * sr - 0.5,
    "u/dx - 0.5": lambda u, sr, dx, x1: u / dx - 0.5,
}
SHIFTS = (-1.0, -0.5, 0.0, 0.5, 1.0)
# how the window enters: name, time used, amount subtracted after the division, integer moved back
WINDOW = {
    "u = t, minus half the window in samples": lambda t, wd, sr, half_n: (t, 0.0, half_n),
    "u = t - wd/2": lambda t, wd, sr, half_n: (t - wd / 2.0, 0.0, 0),
    "u = t, minus wd*sr/2": lambda t, wd, sr, half_n: (t, wd * sr / 2.0, 0),
    "u = t, minus (wd/2)/dx": lambda t, wd, sr, half_n: (t, (wd / 2.0) / (1.0 / sr), 0),
}


def candidates():
    for (wn, wf), (pn, pf), s, (rn, rf), c in itertools.product(
            WINDOW.items(), POS.items(), SHIFTS, ROUND.items(), range(-2, 3)):
        name = f"{rn}({pn} {s:+g}) {c:+d}  [{wn}]"

        def fn(t, sr, wd, half_n, wf=wf, pf=pf, s=s, rf=rf, c=c):
            u, sub, back = wf(t, wd, sr, half_n)
            return int(rf(pf(u, sr, 1.0 / sr, 0.5 / sr) - sub + s)) + c - back
        yield name, fn


def main():
    import parselmouth
    from parselmouth.praat import call
    method = sys.argv[1]
    nfiles = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 75.0
    files = sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:nfiles]
    frames = []    # (t, sr, wd, half_n, first sample of the window, is tie)
    unresolved = 0
    for f in files:
        ps = parselmouth.Sound(f)
        pp = call(ps, f"To Pitch ({method})", 0, floor, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
        T = pp.xs()
        sa = pp.selected_array
        Fz, S = np.nan_to_num(sa["frequency"]), sa["strength"]
        snd = Sound.from_file(f)
        sr = float(snd.sample_rate)
        wd = (3.0 if method == "ac" else 2.0) / floor
        half = wd * sr / 2.0
        half_n = int(rhalf(half)) if method == "cc" else int(math.floor(half))
        runs = {}
        for side in (0, 1):
            P._center_index_hook = lambda t, sr_, idx, side=side: int(math.floor(t * sr_)) + side
            try:
                p = P.sound_to_pitch(snd, 0.0, floor, 600.0, method=method, compat=True)
            finally:
                P._center_index_hook = None
            runs[side] = (np.nan_to_num(p.values()), np.asarray(p.strengths()))
        assert len(T) == len(runs[0][0]), "frame count"
        for i, t in enumerate(T):
            v = t * sr
            err = [abs(runs[s][1][i] - S[i]) + (1.0 if (runs[s][0][i] > 0) != (Fz[i] > 0) else 0.0)
                   for s in (0, 1)]
            if min(err) < 1e-6 and max(err) > 1e-5:
                first = int(math.floor(v)) + int(err[1] < err[0]) - half_n
                frames.append((t, sr, wd, half_n, first))
            else:
                unresolved += 1
    print(f"{method}, floor {floor:g} Hz (half window {half:.4f} samples): {len(files)} files; "
          f"{len(frames)} frames resolved, {unresolved} not")
    groups = defaultdict(list)
    total = 0
    for name, fn in candidates():
        total += 1
        got = tuple(fn(t, sr, wd, hn) == first for t, sr, wd, hn, first in frames)
        groups[got].append(name)
    rows = sorted(((sum(g), names) for g, names in groups.items()), reverse=True)
    print(f"{total} candidates, {len(groups)} distinct behaviours; right on:")
    for score, names in rows[:6]:
        kinds = sorted({n.split("[")[1].rstrip("]") for n in names})
        print(f"  {score}/{len(frames)}  {len(names):3d} forms ({'; '.join(kinds)}), e.g. {'; '.join(n.split('  [')[0] for n in names[:2])}")


if __name__ == "__main__":
    main()
