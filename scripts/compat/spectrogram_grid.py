"""Praat's spectrogram grid, checked against the rules written down in
docs/compat-findings.md ("Spectrogram (not implemented)").

Those rules were found by trial in 2026-12 without a saved script. This is
the record: for each setting it reads the grid of Praat's Spectrogram
(number of frames and bands, steps, first centers) and compares it with
the rules, and for the two size rules it scores alternatives (window length
counted once or twice; rounding up, down or to nearest).

    python scripts/compat/spectrogram_grid.py
"""
import itertools
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

RNG = np.random.default_rng(31)
SETTINGS = [(sr, window, fmax, tstep, fstep)
            for sr in (16000.0, 22050.0, 44100.0) for window in (0.005, 0.025, 0.05)
            for fmax, tstep, fstep in ((5000.0, 0.002, 20.0), (4000.0, 0.01, 50.0))]


def observe(sr, window, fmax, tstep, fstep, n):
    s = call(parselmouth.Sound(0.1 * RNG.standard_normal(n), sr), "To Spectrogram", window, fmax, tstep, fstep, "Gaussian")
    return dict(nx=s.nx, dx=s.dx, x1=s.x1, ny=s.ny, dy=s.dy, y1=s.y1)


rows = []
for sr, window, fmax, tstep, fstep in SETTINGS:
    n = int(0.731 * sr)
    rows.append(((sr, window, fmax, tstep, fstep, n), observe(sr, window, fmax, tstep, fstep, n)))

# 1. the steps actually used
ok = sum(abs(o["dx"] - max(tstep, window / (8 * math.sqrt(math.pi)))) < 1e-12 for (sr, window, fmax, tstep, fstep, n), o in rows)
print(f"time step = max(requested, window / (8 sqrt(pi))): {ok}/{len(rows)}")

# 2. FFT size and bands per output band, with alternatives
pow2 = lambda v: 1 << max(0, math.ceil(math.log2(v) - 1e-12))
size_forms = {f"smallest power of two >= max({k} window samples, rate / step)": k for k in (1, 2, 4)}
band_forms = {"floor": math.floor, "ceil": math.ceil, "round": lambda v: math.floor(v + 0.5)}
for (sname, k), (bname, g) in itertools.product(size_forms.items(), band_forms.items()):
    hits = 0
    for (sr, window, fmax, tstep, fstep, n), o in rows:
        step = max(fstep, math.sqrt(math.pi) / (8 * window))
        nfft = pow2(max(k * window * sr, sr / step))
        bands = max(1, g(step / (sr / nfft)))
        dy = bands * sr / nfft
        hits += (abs(o["dy"] - dy) < 1e-9 and abs(o["y1"] - 0.5 * (bands - 1) * sr / nfft) < 1e-9 and o["ny"] == math.floor(fmax / dy))
    print(f"   {hits:2d}/{len(rows)}  {sname}; bins per band = {bname}(step / bin width)")

# 3. the time grid, with alternatives for the span the frames are centered in
for name, span in {"duration - window": lambda d, w: d - w, "duration - 2 window": lambda d, w: d - 2 * w,
                   "duration - 4 window": lambda d, w: d - 4 * w, "duration": lambda d, w: d}.items():
    hits = 0
    for (sr, window, fmax, tstep, fstep, n), o in rows:
        dur = n / sr
        nx = math.floor(span(dur, window) / o["dx"]) + 1
        hits += (nx == o["nx"] and abs(o["x1"] - 0.5 * (dur - (nx - 1) * o["dx"])) < 1e-9)
    print(f"   {hits:2d}/{len(rows)}  frames: floor(({name}) / step) + 1, centered in the sound")
