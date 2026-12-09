"""Score an arm against the cached Praat outputs on the compat dev set.

    python scripts/compat/score.py ARM [analysis ...]

ARM is a function name in scripts/compat/arms.py; it maps a WAV path and an
analysis name to the same keys devset.py caches. Per-frame metrics only."""
import os, sys, glob, importlib.util
import numpy as np

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("arms", os.path.join(HERE, "arms.py"))
arms = importlib.util.module_from_spec(spec); spec.loader.exec_module(arms)


def q(x, p):
    return np.percentile(x, p) if len(x) else np.nan


def score_pitch(P, A, m):
    t0, t1 = P[f"pitch_{m}_t"], A[f"pitch_{m}_t"]
    if len(t0) != len(t1) or np.max(np.abs(t0 - t1)) > 1e-9:
        return {"grid_mismatch": 1}
    f0, f1 = np.nan_to_num(P[f"pitch_{m}_f"]), np.nan_to_num(A[f"pitch_{m}_f"])
    v0, v1 = f0 > 0, f1 > 0
    both = v0 & v1
    d = np.abs(f0[both] - f1[both])
    s = A[f"pitch_{m}_s"][both] - P[f"pitch_{m}_s"][both]
    return {"frames": len(f0), "ref_only": int(np.sum(v0 & ~v1)), "arm_only": int(np.sum(v1 & ~v0)),
            "both": int(both.sum()), "octave": int(np.sum(d > 0.1 * f0[both])),
            "dF0": d[d <= 0.1 * f0[both]], "dS": s}


def hnr_state(v):
    return np.where(np.isnan(v), 0, np.where(v <= -199, 1, 2))


def score_hnr(P, A, m):
    a, b = P[f"hnr_{m}_v"], A[f"hnr_{m}_v"]
    if len(a) != len(b):
        return {"grid_mismatch": 1}
    sa, sb = hnr_state(a), hnr_state(b)
    fin = (sa == 2) & (sb == 2)
    return {"frames": len(a), "state_disagree": int(np.sum(sa != sb)),
            "ref_floor_arm_finite": int(np.sum((sa == 1) & (sb == 2))),
            "ref_finite_arm_floor": int(np.sum((sa == 2) & (sb == 1))),
            "dH": b[fin] - a[fin]}


def score_int(P, A):
    a, b = P["int_v"], A["int_v"]
    if len(a) != len(b):
        return {"grid_mismatch": 1}
    fin = np.isfinite(a) & np.isfinite(b)
    return {"frames": len(a), "finite_mismatch": int(np.sum(np.isfinite(a) != np.isfinite(b))),
            "dI": b[fin] - a[fin]}


def score_fmt(P, A):
    if len(P["fmt_t"]) != len(A["fmt_t"]) or np.max(np.abs(P["fmt_t"] - A["fmt_t"])) > 1e-9:
        return {"grid_mismatch": 1}
    out = {"frames": len(P["fmt_t"]), "n_mismatch": int(np.sum(P["fmt_n"] != A["fmt_n"]))}
    for k in (1, 2, 3):
        a, b = P[f"fmt_F{k}"], A[f"fmt_F{k}"]
        ok = np.isfinite(a) & np.isfinite(b)
        out[f"dF{k}"] = np.abs(b[ok] - a[ok])
    return out


def _one(job):
    arm_name, f, which = job
    arm = getattr(arms, arm_name)
    P = dict(np.load(os.path.join(ROOT, "praat", os.path.basename(f)[:-4] + ".npz")))
    out = []
    for w in which:
        A = arm(f, w)
        r = (score_pitch(P, A, w[-2:]) if w.startswith("pitch") else
             score_hnr(P, A, w[-2:]) if w.startswith("hnr") else
             score_int(P, A) if w == "int" else score_fmt(P, A))
        r["files"] = 1
        out.append((w, r))
    return out


def main():
    which = sys.argv[2:] or ["pitch_ac", "pitch_cc", "hnr_ac", "hnr_cc", "int", "fmt"]
    files = sorted(glob.glob(os.path.join(ROOT, "dev", "*.wav")))
    if os.environ.get("ONLY"):
        files = [f for f in files if os.environ["ONLY"] in f]
    from multiprocessing import Pool
    with Pool(int(os.environ.get("P", "6"))) as pool:
        per_file = pool.map(_one, [(sys.argv[1], f, tuple(which)) for f in files])
    acc = {}
    for f, results in zip(files, per_file):
        corpus = os.path.basename(f).split("_")[0]
        for w, r in results:
            for key in ((w, corpus), (w, "all")):
                d = acc.setdefault(key, {})
                for k, v in r.items():
                    if isinstance(v, np.ndarray):
                        d.setdefault(k, []).append(v)
                    else:
                        d[k] = d.get(k, 0) + v
    for (w, c), d in sorted(acc.items()):
        parts = [f"{w:8} {c:8}"]
        for k, v in d.items():
            if isinstance(v, list):
                x = np.concatenate(v) if v else np.array([])
                if k == "dS" or k == "dH" or k == "dI":
                    parts.append(f"{k} mean {np.mean(x):+.4f} med|.| {np.median(np.abs(x)):.4f} p99|.| {q(np.abs(x),99):.3f} max {np.max(np.abs(x)) if len(x) else 0:.3f}")
                else:
                    parts.append(f"{k} med {np.median(x):.5f} p99 {q(x,99):.4f} max {np.max(x) if len(x) else 0:.3f}")
            else:
                parts.append(f"{k} {v}")
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
