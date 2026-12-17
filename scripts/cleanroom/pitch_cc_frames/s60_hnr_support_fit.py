"""s60: fit rules to the Harmonicity (cc) frame supports measured in s50 (single-sample perturbation).
hw = (ppw+1)/2*P (half window in samples), k = floor(c), M = 2*floor(ppw*P/2)-2, start = floor(c-hw)."""
import numpy as np, json, collections
recs = json.load(open("s50_out.json"))
lo_rules = {
 "floor(c-hw)": lambda c, P, ppw: np.floor(c - (ppw + 1) / 2 * P),
 "floor(c)-floor(hw)": lambda c, P, ppw: np.floor(c) - np.floor((ppw + 1) / 2 * P),
 "floor(c)-floor(hw)+1": lambda c, P, ppw: np.floor(c) - np.floor((ppw + 1) / 2 * P) + 1,
 "min(floor(c-hw), floor(c)-floor(P)+1)": lambda c, P, ppw: np.minimum(np.floor(c - (ppw + 1) / 2 * P), np.floor(c) - np.floor(P) + 1),
}
def M_(P, ppw): return 2 * np.floor(ppw * P / 2) - 2
hi_rules = {
 "floor(c)+floor(hw)": lambda c, P, ppw: np.floor(c) + np.floor((ppw + 1) / 2 * P),
 "start+M+floor(P)": lambda c, P, ppw: np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + np.floor(P),
 "start+M+floor(P)+1": lambda c, P, ppw: np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + np.floor(P) + 1,
 "start+M+floor(P)+2": lambda c, P, ppw: np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + np.floor(P) + 2,
 "start+2M-1": lambda c, P, ppw: np.floor(c - (ppw + 1) / 2 * P) + 2 * M_(P, ppw) - 1,
 "max(start+2M-1 if ppw<=1 else start+M+floor(P)+1, floor(c)+floor(P))": lambda c, P, ppw: np.maximum(np.floor(c - (ppw + 1) / 2 * P) + (2 * M_(P, ppw) - 1 if ppw <= 1 else M_(P, ppw) + np.floor(P) + 1), np.floor(c) + np.floor(P)),
 "max(start+M+min(M,floor(P)+k)-1, floor(c)+floor(P)) k=1": lambda c, P, ppw: np.maximum(np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + min(M_(P, ppw), np.floor(P) + 1) - 1, np.floor(c) + np.floor(P)),
 "same k=2": lambda c, P, ppw: np.maximum(np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + min(M_(P, ppw), np.floor(P) + 2) - 1, np.floor(c) + np.floor(P)),
 "same k=3": lambda c, P, ppw: np.maximum(np.floor(c - (ppw + 1) / 2 * P) + M_(P, ppw) + min(M_(P, ppw), np.floor(P) + 3) - 1, np.floor(c) + np.floor(P)),
}
for which, rules in (("lo", lo_rules), ("hi", hi_rules)):
    print(f"== {which}: fits per ppw (frames fit / frames), all settings")
    for nm, fn in rules.items():
        per = collections.OrderedDict()
        for r in recs:
            c = np.array(r["times"]) * r["sr"] - 0.5; P = r["sr"] / r["F"]
            pred = fn(c, P, r["ppw"]); obs = np.array(r[which])
            if which == "lo": pred = np.maximum(pred, 0)
            a = per.setdefault(r["ppw"], [0, 0]); a[0] += int(np.sum(pred == obs)); a[1] += len(obs)
        print(f"   {nm}: " + " ".join(f"ppw{p}:{a[0]}/{a[1]}" for p, a in per.items()))
r = [q for q in recs if q["ppw"] == 2.0][0]
c = np.array(r["times"]) * r["sr"] - 0.5; P = r["sr"] / r["F"]
print("example ppw 2:", [(round(ci, 2), lo, hi, round(hi - ci, 2)) for ci, lo, hi in zip(c, r["lo"], r["hi"])][:4], "P", P, "M", M_(P, 2.0))
r = [q for q in recs if q["ppw"] == 0.5][0]
c = np.array(r["times"]) * r["sr"] - 0.5
print("example ppw 0.5:", [(round(ci, 2), lo, hi, round(ci - lo, 2), round(hi - ci, 2)) for ci, lo, hi in zip(c, r["lo"], r["hi"])][:4], "P", P, "M", M_(P, 0.5))
