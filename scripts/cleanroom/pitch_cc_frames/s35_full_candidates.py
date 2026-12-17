"""s35: full prediction of the candidate list (lags and strengths) vs Praat, many settings.
Signals: white noise, low-passed noise, integer-period pulse-like periodic signal with slow AM, non-integer
period harmonic signal. Reports per setting: frames, candidates in Praat / predicted / matched (|dlag|<1e-3),
max |dlag|, max |dstrength| over matched, split into 'interior' (floor(lag) <= M-3) and 'top' (last two lags)."""
import numpy as np, sys
from common import *
from model import *
from s12_model_raw import lp_noise

def signals(sr, n):
    t = np.arange(n) / sr
    per = int(sr / 137)   # integer period in samples
    k = np.arange(n)
    integer = sum(np.cos(2 * np.pi * h * k / per + h) / h for h in range(1, 9)) * (1 + 0.2 * np.sin(2 * np.pi * 2.3 * t)) * 0.1
    harm = sum(np.sin(2 * np.pi * h * 151.3 * t + 0.3 * h * h) / h for h in range(1, 7)) * 0.1 * np.exp(-1.5 * t)
    return {"white": lp_noise(n, sr, sr, 5), "lp": lp_noise(n, sr, sr / 8, 4), "integer_period": integer, "harmonic": harm}

def run(a):
    sr, F, ts, va = a
    n = int(0.12 * sr)
    P = sr / F; M = 2 * int(P // 2) - 2
    res = []
    for name, x in signals(sr, n).items():
        fr = frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400, va=va))
        npr = npred = nmatch = 0; dl = [0.0]; ds = [0.0]; dstop = [0.0]; clipped = 0
        for t, inten, cands in fr[1:-1]:
            pred, r = candidates(x, sr, F, t, va)
            pc = [(sr / f, s) for f, s in cands if f > 0]
            npr += len(pc); npred += len(pred)
            for lag, s in pc:
                if not pred: continue
                j = int(np.argmin([abs(lag - q[0]) for q in pred]))
                if abs(lag - pred[j][0]) < 1e-3:
                    nmatch += 1; dl.append(abs(lag - pred[j][0]))
                    sp = pred[j][1]
                    if s == 1.0 and sp > 1: clipped += 1; sp = 1.0
                    (ds if int(lag) <= M - 3 else dstop).append(abs(s - sp))
        res.append(f"sr {sr} F {F} ts {ts} va {int(va)} {name}: frames {len(fr)-2} praat {npr} pred {npred} matched {nmatch} max|dlag| {max(dl):.1e} max|ds| interior {max(ds):.1e} top {max(dstop):.1e} clipped@1 {clipped}")
    return res

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = []
    for sr, Fs in ((16000, (75, 77, 80, 90, 93, 100, 110.5, 125)), (22050, (75, 93)), (11025, (75, 110.5)), (8000, (75, 93)), (44100, (75, 110.5))):
        for F in Fs:
            for ts in (0.0101, 0.00737):
                jobs.append((sr, float(F), ts, False))
    jobs += [(16000, 75.0, 0.0101, True), (22050, 93.0, 0.00737, True), (8000, 110.5, 0.0101, True)]
    with Pool(20) as pool:
        for res in pool.map(run, jobs, chunksize=1):
            for l in res: print(l)
