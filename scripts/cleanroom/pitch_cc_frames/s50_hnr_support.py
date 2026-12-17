"""s50: Harmonicity (cc): which samples does a frame depend on, for periods_per_window in several values?
Single-sample perturbation; silence threshold 0 so every frame is 'voiced'. Prints lo, hi relative to
c = t*sr - 0.5 and P = sr/F. Writes s50_out.json."""
import numpy as np, json
from common import *

def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()

def run(a):
    sr, F, ts, ppw = a
    n = int(sr * (0.035 + (ppw + 1) / F)) + 5
    out = None
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(n) * 0.1; x[n // 2] = 0.9
        t, base = hnr(x, sr, ts, F, 0.0, ppw)
        lo = np.full(len(t), n); hi = np.full(len(t), -1); cnt = np.zeros(len(t), int)
        for k in range(n):
            y = x.copy(); y[k] += 1e-3
            _, v = hnr(y, sr, ts, F, 0.0, ppw)
            ch = v != base
            lo[ch] = np.minimum(lo[ch], k); hi[ch] = np.maximum(hi[ch], k); cnt += ch
        if out is None: out = [lo, hi, cnt == hi - lo + 1]
        else: out = [np.minimum(out[0], lo), np.maximum(out[1], hi), out[2] & (cnt == hi - lo + 1)]
    return dict(sr=sr, F=F, ts=ts, ppw=ppw, n=n, times=t.tolist(), lo=out[0].tolist(), hi=out[1].tolist(), contiguous=bool(out[2].all()), undefined=int(np.sum(base == -200)))

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(sr, F, ts, ppw) for sr, F in ((16000, 75.0), (16000, 93.0), (16000, 110.5), (16000, 80.0), (8000, 77.0), (22050, 93.0), (11025, 61.0))
            for ts in (0.0101, 0.00737) for ppw in (1.0, 2.0, 3.0, 4.5, 0.5, 1.37)]
    with Pool(20) as pool: out = pool.map(run, jobs, chunksize=1)
    json.dump(out, open("s50_out.json", "w"))
    for r in out:
        c = np.array(r["times"]) * r["sr"] - 0.5; P = r["sr"] / r["F"]
        i = len(c) // 2
        print(f"sr {r['sr']} F {r['F']} ts {r['ts']} ppw {r['ppw']} P {P:.3f} contiguous {r['contiguous']} undefined {r['undefined']} | frame c {c[i]:.3f} lo {r['lo'][i]} hi {r['hi'][i]} len {r['hi'][i]-r['lo'][i]+1} | (c-lo)/P {(c[i]-r['lo'][i])/P:.4f} (hi-c)/P {(r['hi'][i]-c[i])/P:.4f}")
