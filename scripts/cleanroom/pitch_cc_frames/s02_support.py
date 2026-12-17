"""s02: which samples does each Pitch(cc) frame's CANDIDATE list depend on? Perturb single samples.
v1 compared intensity too: every sample moved every frame's intensity, except in the frame
holding the global peak (partial output kept in s02_out_v1_with_intensity.txt).
v2 (this): candidates only. Writes s02_out.json for rule fitting in s03."""
import numpy as np, sys, json
from common import *

def support(sr, F, n, ts, seed=0, ceiling=None, eps=1e-3, va=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 0.1
    x[n // 2] = 0.9   # fixed global peak so perturbations never change it
    ceiling = ceiling or sr / 2 * 0.9
    base = frames(pitch_cc(x, sr, F, ceiling, time_step=ts, va=va))
    nf = len(base)
    lo = np.full(nf, n, dtype=int); hi = np.full(nf, -1, dtype=int); cnt = np.zeros(nf, dtype=int)
    csig = lambda f: sig(f)[1:]
    bs = [csig(f) for f in base]
    for k in range(n):
        y = x.copy(); y[k] += eps
        fr = frames(pitch_cc(y, sr, F, ceiling, time_step=ts, va=va))
        assert len(fr) == nf
        for i in range(nf):
            s = csig(fr[i])
            if s.shape != bs[i].shape or not np.array_equal(s, bs[i]):
                lo[i] = min(lo[i], k); hi[i] = max(hi[i], k); cnt[i] += 1
    return [b[0] for b in base], lo, hi, cnt

def run(a):
    sr, F, ts = a
    n = int(sr * 0.06) + 7
    times, lo, hi, cnt = support(sr, F, n, ts)
    return dict(sr=sr, F=F, n=n, ts=ts, times=times, lo=lo.tolist(), hi=hi.tolist(), cnt=cnt.tolist())

if __name__ == "__main__":
    from multiprocessing import Pool
    settings = []
    for F in (75, 77, 80, 90, 93, 100, 110.5, 125):
        settings.append((16000, F))
    for sr in (22050, 11025, 8000, 44100):
        for F in (75, 93, 110.5):
            settings.append((sr, F))
    jobs = [(sr, F, ts) for sr, F in settings for ts in (0.0101, 0.00737)]
    with Pool(16) as pool:
        out = pool.map(run, jobs, chunksize=1)
    for rec in out:
        sr, F, ts, times, lo, hi, cnt = (rec[k] for k in ("sr", "F", "ts", "times", "lo", "hi", "cnt"))
        P = sr / F
        c = np.array(times) * sr - 0.5   # frame center in sample-index units (sample k centered at (k+0.5)/sr)
        print(f"sr {sr} F {F} ts {ts} P {P:.4f} nfr {len(times)} t1 {times[0]:.6f} n {rec['n']}")
        for i in range(len(times)):
            print(f"   t {times[i]:.6f} c {c[i]:.4f} lo {lo[i]} hi {hi[i]} len {hi[i]-lo[i]+1} cnt {cnt[i]} c-lo {c[i]-lo[i]:.4f} hi-c {hi[i]-c[i]:.4f}")
    json.dump(out, open("s02_out.json", "w"))
