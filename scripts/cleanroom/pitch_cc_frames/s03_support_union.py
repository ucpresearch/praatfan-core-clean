"""s03: like s02 but union over 3 seeds, max_candidates 60, two ceilings; more (sr,F).
Outermost lags may have no candidate in one noise sample, so take the union. Writes s03_out.json."""
import numpy as np, sys, json
from common import *

def support(sr, F, n, ts, seed, ceiling, maxc=60, eps=1e-3):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 0.1
    x[n // 2] = 0.9
    kw = dict(time_step=ts, maxc=maxc)
    base = frames(pitch_cc(x, sr, F, ceiling, **kw))
    nf = len(base)
    lo = np.full(nf, n, dtype=int); hi = np.full(nf, -1, dtype=int); cnt = np.zeros(nf, dtype=int)
    csig = lambda f: sig(f)[1:]
    bs = [csig(f) for f in base]
    for k in range(n):
        y = x.copy(); y[k] += eps
        fr = frames(pitch_cc(y, sr, F, ceiling, **kw))
        for i in range(nf):
            s = csig(fr[i])
            if s.shape != bs[i].shape or not np.array_equal(s, bs[i]):
                lo[i] = min(lo[i], k); hi[i] = max(hi[i], k); cnt[i] += 1
    return [b[0] for b in base], lo, hi, cnt

def run(a):
    sr, F, ts, ceilfrac = a
    n = int(sr * 0.06) + 7
    ceiling = sr / 2 * ceilfrac
    los, his, contig = [], [], True
    for seed in (0, 1, 2):
        times, lo, hi, cnt = support(sr, F, n, ts, seed, ceiling)
        los.append(lo); his.append(hi); contig &= bool(np.all(cnt == hi - lo + 1))
    return dict(sr=sr, F=F, n=n, ts=ts, ceiling=ceiling, times=times, lo=np.min(los, 0).tolist(), hi=np.max(his, 0).tolist(),
                lo_all=np.array(los).tolist(), hi_all=np.array(his).tolist(), contiguous=contig)

if __name__ == "__main__":
    from multiprocessing import Pool
    settings = [(16000, F) for F in (75, 77, 80, 90, 93, 100, 110.5, 125, 83.3, 61)]
    for sr in (22050, 11025, 8000, 44100):
        for F in (75, 93, 110.5):
            settings.append((sr, F))
    jobs = [(sr, F, ts, cf) for sr, F in settings for ts in (0.0101, 0.00737) for cf in (0.9, 0.25)]
    with Pool(20) as pool:
        out = pool.map(run, jobs, chunksize=1)
    json.dump(out, open("s03_out.json", "w"))
    for rec in out:
        c = np.array(rec["times"]) * rec["sr"] - 0.5
        same = (np.ptp(np.array(rec["lo_all"]),0).max() == 0) and (np.ptp(np.array(rec["hi_all"]),0).max() == 0)
        print(f"sr {rec['sr']} F {rec['F']} ts {rec['ts']} ceil {rec['ceiling']:.1f} P {rec['sr']/rec['F']:.4f} contiguous {rec['contiguous']} seeds_agree {same}")
        for i in range(len(c)):
            print(f"   c {c[i]:.4f} lo {rec['lo'][i]} hi {rec['hi'][i]} len {rec['hi'][i]-rec['lo'][i]+1}")
    json.dump(out, open("s03_out.json", "w"))
