"""s80: Formant (burg): which samples does a frame depend on? sr = 2*ceiling (no resampling).
Single-sample perturbation; many window lengths that are not a whole number of samples. Writes s80_out.json."""
import numpy as np, json
from common import *

def fmt(x, sr, ts, nform, ceil, wl, pre):
    f = call(mk(x, sr), "To Formant (burg)", ts, nform, ceil, wl, pre)
    nf = call(f, "Get number of frames")
    t = np.array([call(f, "Get time from frame number", i + 1) for i in range(nf)])
    v = np.array([[call(f, "Get value at time", j, ti, "Hertz", "Linear") for j in (1, 2, 3)] + [call(f, "Get bandwidth at time", j, ti, "Hertz", "Linear") for j in (1, 2)] for ti in t])
    return t, np.nan_to_num(v, nan=-1.0)

def run(a):
    sr, wl, ts, pre = a
    n = int(sr * (2 * wl + 0.04)) + 3
    lo = hi = None; contig = True
    for seed in (0, 1):
        rng = np.random.default_rng(seed); x = rng.standard_normal(n) * 0.1
        t, base = fmt(x, sr, ts, 5, sr / 2, wl, pre)
        l = np.full(len(t), n); h = np.full(len(t), -1); cnt = np.zeros(len(t), int)
        for k in range(n):
            y = x.copy(); y[k] += 0.05
            _, v = fmt(y, sr, ts, 5, sr / 2, wl, pre)
            ch = np.any(v != base, axis=1)
            l[ch] = np.minimum(l[ch], k); h[ch] = np.maximum(h[ch], k); cnt += ch
        contig &= bool(np.all(cnt == h - l + 1))
        lo = l if lo is None else np.minimum(lo, l); hi = h if hi is None else np.maximum(hi, h)
    return dict(sr=sr, wl=wl, ts=ts, pre=pre, n=n, times=t.tolist(), lo=lo.tolist(), hi=hi.tolist(), contiguous=contig)

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(sr, wl, ts, pre) for sr in (11000, 10000, 8000) for wl in (0.025, 0.0251, 0.02, 0.0133, 0.03017, 0.01, 0.0077, 0.0205) for ts in (0.0101, 0.00737) for pre in (50.0,)]
    jobs += [(11000, 0.025, 0.0101, 1e6), (11000, 0.0133, 0.00737, 1000.0)]
    with Pool(20) as pool: out = pool.map(run, jobs, chunksize=1)
    json.dump(out, open("s80_out.json", "w"))
    for r in out:
        c = np.array(r["times"]) * r["sr"] - 0.5; W = r["wl"] * r["sr"]
        i = len(c) // 2
        print(f"sr {r['sr']} wl {r['wl']} (W={W:.3f} samples) ts {r['ts']} pre {r['pre']} frames {len(c)} t1 {r['times'][0]:.6f} contiguous {r['contiguous']} | c {c[i]:.3f} lo {r['lo'][i]} hi {r['hi'][i]} len {r['hi'][i]-r['lo'][i]+1} c-lo {c[i]-r['lo'][i]:.3f} hi-c {r['hi'][i]-c[i]:.3f}")
