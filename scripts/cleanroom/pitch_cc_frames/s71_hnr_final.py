"""s71: FINAL Harmonicity (cc) check: Praat value vs 10*log10(r/(1-r)) of model.hnr_frame, for ppw in
(0.5, 1, 1.37, 2, 3, 4.5) x 6 (sr, floor) x 2 time steps x 3 signals; silence threshold 0.
Per run: frames, frames where Praat is defined, max |dB difference| and max |dr|, for three candidate-range rules.
Interior frames only (first and last frame reported separately)."""
import numpy as np, itertools
from common import *
from model import hnr_frame
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
def sigs(sr, n, F):
    rng = np.random.default_rng(7); tt = np.arange(n) / sr
    a = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
    b = rng.standard_normal(n) * 0.1
    per = int(sr / (1.31 * F)); kk = np.arange(n)
    c = sum(np.cos(2 * np.pi * h * kk / per + h) / h for h in range(1, 9)) * (1 + 0.2 * np.sin(2 * np.pi * 2.3 * tt)) * 0.1
    return {"harmonic+noise": a, "white": b, "integer_period_AM": c}
def run(a):
    sr, F, ts, ppw = a
    n = int(sr * (0.07 + (ppw + 1) / F)); out = []
    for nm, x in sigs(sr, n, F).items():
        t, v = hnr(x, sr, ts, F, 0.0, ppw)
        line = f"sr {sr} F {F} ts {ts} ppw {ppw} {nm}: frames {len(t)} defined {int(np.sum(v > -199))}"
        oks = []
        for rule in ("P", "Lr-1", "Lr"):
            d = []; edge = []
            for j, (ti, vi) in enumerate(zip(t, v)):
                r, lag, _ = hnr_frame(x, sr, F, ti, ppw, rule)
                pv = 10 * np.log10(r / (1 - r)) if 0 < r < 1 else -200.0
                (edge if j in (0, len(t) - 1) else d).append(abs(pv - vi))
            line += f" | rule {rule}: interior max|dB| {max(d):.1e}, edge frames {max(edge):.1e}"
            oks.append(max(d) < 1e-6)
        out.append((oks, line))
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(sr, F, ts, ppw) for (sr, F), ts, ppw in itertools.product(((16000, 75.0), (16000, 93.0), (22050, 110.5), (8000, 77.0), (11025, 61.0), (44100, 80.0)), (0.0101, 0.00737), (0.5, 1.0, 1.37, 2.0, 3.0, 4.5))]
    with Pool(20) as pool: res = [o for r in pool.map(run, jobs, chunksize=1) for o in r]
    for oks, line in res: print(line)
    for j, rule in enumerate(("P", "Lr-1", "Lr")):
        print(f"SUMMARY rule {rule}: {sum(o[0][j] for o in res)} of {len(res)} runs with interior max|dB| < 1e-6")
    for ppw in (0.5, 1.0, 1.37, 2.0, 3.0, 4.5):
        sub = [o for o in res if f" ppw {ppw} " in o[1]]
        print(f"   ppw {ppw}: " + ", ".join(f"rule {rule}: {sum(o[0][j] for o in sub)}/{len(sub)}" for j, rule in enumerate(("P", "Lr-1", "Lr"))))
