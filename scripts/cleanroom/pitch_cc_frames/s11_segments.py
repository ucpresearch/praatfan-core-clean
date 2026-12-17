"""s11: for many (sr, F, frame) measure with impulses:
 s1,e1 = first/last a for which the pair (a, a+L0) yields a candidate at lag L0   (segment 1 extent)
 mlo,mhi = first/last b where a far third impulse changes the strength            (whole-frame support)
 Lc = largest L0 that yields a candidate
Prints offsets relative to c = t*sr-0.5 and P = sr/F. Writes s11_out.json."""
import numpy as np, json
from common import *

def cand(x, sr, F, ts, i, L0):
    fr = frames(pitch_cc(x, sr, F, sr * 0.5, time_step=ts, maxc=30))
    t, inten, c = fr[i]
    best = [s for f, s in c if f > 0 and abs(sr / f - L0) < 0.3]
    return t, (max(best) if best else 0.0)

def measure(sr, F, ts, n, i):
    P = sr / F
    fr = frames(pitch_cc(np.ones(n) * 0.01, sr, F, sr * 0.5, time_step=ts))
    t = fr[i][0]; c = t * sr - 0.5
    L0 = int(P / 3)
    def seen(a):
        x = np.zeros(n); x[a] = 1; x[a + L0] = 1
        return cand(x, sr, F, ts, i, L0)[1] > 0
    s1 = min(a for a in range(int(c - P) - 6, int(c - P) + 7) if seen(a))
    e1 = max(a for a in range(int(c) - 25, int(c) + 8) if seen(a))
    a0 = int(c - P / 2 - L0 / 2)
    def third(b):
        x = np.zeros(n); x[a0] = 1; x[a0 + L0] = 1; x[b] += 0.5
        return cand(x, sr, F, ts, i, L0)[1]
    x = np.zeros(n); x[a0] = 1; x[a0 + L0] = 1
    ref = cand(x, sr, F, ts, i, L0)[1]
    mlo = min(b for b in range(int(c - P) - 6, int(c - P) + 7) if abs(third(b) - ref) > 1e-9)
    mhi = max(b for b in range(int(c + P) - 12, int(c + P) + 7) if abs(third(b) - ref) > 1e-9)
    Lc = 0
    for L in range(int(P) - 20, int(P) + 6):
        x = np.zeros(n); x[s1 + 2] = 1; x[s1 + 2 + L] = 1
        if cand(x, sr, F, ts, i, L)[1] > 0: Lc = L
    return dict(sr=sr, F=F, ts=ts, t=t, c=c, P=P, s1=s1, e1=e1, mlo=mlo, mhi=mhi, Lc=Lc)

def run(a):
    return measure(*a)

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = []
    for sr, Fs in ((16000, (75, 77, 80, 90, 93, 100, 110.5, 125, 61, 83.3)), (22050, (75, 93, 110.5)), (11025, (75, 93, 110.5)),
                   (8000, (75, 93, 110.5)), (44100, (75, 93, 110.5))):
        for F in Fs:
            for ts in (0.0101, 0.00737):
                n = int(sr * 0.08)
                for i in (1, 2, 3):
                    jobs.append((sr, float(F), ts, n, i))
    with Pool(20) as pool:
        out = pool.map(run, jobs, chunksize=1)
    json.dump(out, open("s11_out.json", "w"))
    for r in out:
        c, P = r["c"], r["P"]
        print(f"sr {r['sr']} F {r['F']} P {P:.4f} c {c:.4f} c-P {c-P:.4f} | s1 {r['s1']} e1 {r['e1']} M {r['e1']-r['s1']+1} mlo {r['mlo']} mhi {r['mhi']} n {r['mhi']-r['mlo']+1} Lc {r['Lc']}"
              f" | P-M {P-(r['e1']-r['s1']+1):.3f} P-Lc {P-r['Lc']:.3f} e1-c {r['e1']-c:.3f}")
