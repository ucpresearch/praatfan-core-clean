"""s39: FINAL Pitch (cc) check of model.candidates against Praat. For each setting (sr, floor, time step,
very_accurate, voicing threshold) x 4 signals: number of Praat voiced candidates, number predicted, number
matched one-to-one (|dlag| < 1e-3), max |dlag|, max |dstrength|, separately for raw peaks L <= M-2 and L = M-1.
A setting 'passes' if the candidate sets are identical and max|ds| < 1e-9 (L <= M-2)."""
import numpy as np, sys
from common import *
from model import *
from s35_full_candidates import signals

def run(a):
    sr, F, ts, va, vt = a
    n = int(0.12 * sr)
    P = sr / F; M = 2 * int(P // 2) - 2
    res = []
    for name, x in signals(sr, n).items():
        fr = frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400, va=va, vt=vt))
        npr = npred = nmatch = 0; dl = [0.0]; ds = [0.0]; dstop = [0.0]; dltop = [0.0]
        for t, inten, cands in fr[1:-1]:
            pred, r = candidates(x, sr, F, t, va, vt)
            pc = [(sr / f, s) for f, s in cands if f > 0]
            npr += len(pc); npred += len(pred)
            used = set()
            for lag, s in pc:
                if not pred: continue
                j = int(np.argmin([abs(lag - q[0]) for q in pred]))
                if abs(lag - pred[j][0]) < 1e-3 and j not in used:
                    used.add(j); nmatch += 1
                    top = pred[j][2] >= M - 1
                    (dltop if top else dl).append(abs(lag - pred[j][0]))
                    (dstop if top else ds).append(abs(s - pred[j][1]))
        ok = (npr == npred == nmatch) and max(ds) < 1e-9
        res.append((ok, name, f"sr {sr} F {F} ts {ts} va {int(va)} vt {vt} {name}: frames {len(fr)-2} praat {npr} pred {npred} matched {nmatch} | L<=M-2: max|dlag| {max(dl):.1e} max|ds| {max(ds):.1e} | L=M-1 (n={len(dstop)-1}): max|dlag| {max(dltop):.1e} max|ds| {max(dstop):.1e}"))
    return res

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = []
    for sr, Fs in ((16000, (75, 77, 80, 90, 93, 100, 110.5, 125)), (22050, (75, 93, 110.5)), (11025, (75, 93, 110.5)), (8000, (75, 93, 110.5)), (44100, (75, 93, 110.5))):
        for F in Fs:
            for ts in (0.0101, 0.00737):
                jobs.append((sr, float(F), ts, False, 0.0))
    jobs += [(16000, 75.0, 0.0101, True, 0.0), (22050, 93.0, 0.00737, True, 0.0), (8000, 110.5, 0.0101, True, 0.0), (16000, 93.0, 0.0101, False, 0.3), (11025, 75.0, 0.00737, True, 0.2)]
    with Pool(20) as pool:
        out = [l for res in pool.map(run, jobs, chunksize=1) for l in res]
    for ok, name, l in out: print("PASS" if ok else "FAIL", l)
    print(f"SUMMARY: {sum(o[0] for o in out)} of {len(out)} (setting x signal) pass; settings {len(jobs)}")
    for nm in ("white", "lp", "integer_period", "harmonic"):
        sub = [o for o in out if o[1] == nm]; print(f"   {nm}: {sum(o[0] for o in sub)} of {len(sub)}")
