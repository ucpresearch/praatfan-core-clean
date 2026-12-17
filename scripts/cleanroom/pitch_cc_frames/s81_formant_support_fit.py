"""s81: fit rules to the Formant (burg) supports of s80. With pre-emphasis the first window sample is lo+1
(one extra earlier sample comes in through pre-emphasis; s80 with pre-emphasis from 1e6 Hz shows lo one higher).
c = t*sr - 0.5, W = window_length*sr. Families: R1(c+a) -/+ R2(W+b) + k and R(c -/+ W + a) + k."""
import numpy as np, json, itertools
recs = [r for r in json.load(open("s80_out.json")) if r["contiguous"]]
R = {"floor": np.floor, "ceil": np.ceil, "round": lambda v: np.floor(v + 0.5)}
def fit(which, sign):
    sc = []
    for r1, a, r2, b, k in itertools.product(R, (-0.5, 0, 0.5), R, (-0.5, 0, 0.5), range(-2, 3)):
        ok = tot = 0
        for r in recs:
            c = np.array(r["times"]) * r["sr"] - 0.5; W = r["wl"] * r["sr"]
            obs = np.array(r[which]) + (1 if which == "lo" and r["pre"] < 1e5 else 0)
            pred = R[r1](c + a) + sign * R[r2](W + b) + k
            ok += int(np.sum(pred == obs)); tot += len(obs)
        sc.append((ok, tot, f"A: {r1}(c{a:+}) {'+' if sign > 0 else '-'} {r2}(W{b:+}) {k:+}"))
    for r1, a, k in itertools.product(R, (-1, -0.5, 0, 0.5, 1), range(-2, 3)):
        ok = tot = 0
        for r in recs:
            c = np.array(r["times"]) * r["sr"] - 0.5; W = r["wl"] * r["sr"]
            obs = np.array(r[which]) + (1 if which == "lo" and r["pre"] < 1e5 else 0)
            ok += int(np.sum(R[r1](c + sign * W + a) + k == obs)); tot += len(obs)
        sc.append((ok, tot, f"B: {r1}(c {'+' if sign > 0 else '-'} W {a:+}) {k:+}"))
    sc.sort(reverse=True)
    print(f"== first window sample" if which == "lo" else "== last window sample", "(frames fit, frames):")
    for s in sc[:6]: print("   ", s)
fit("lo", -1); fit("hi", +1)
print("settings used:", len(recs), "of", len(json.load(open("s80_out.json"))), "(non-contiguous ones dropped: window lengths 0.01 and 0.0077 s)")
for r in recs:
    if abs(r["wl"] - 0.0133) < 1e-9 and r["sr"] == 11000:
        c = np.array(r["times"]) * r["sr"] - 0.5; W = r["wl"] * r["sr"]
        print("W", W, "pre", r["pre"], [(round(ci, 3), lo, hi, hi - lo) for ci, lo, hi in zip(c, r["lo"], r["hi"])])
