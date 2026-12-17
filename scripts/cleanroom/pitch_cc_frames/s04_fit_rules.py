"""s04: systematic rule fit for the Pitch(cc) frame support found in s03.
c = t*sr - 0.5 (frame centre in 0-based sample-index units), P = sr/F.
Families:  A: R1(c+a) -/+ R2(P+b) + k      B: R1(c -/+ P + a) + k
and for the length: R(2P+a)+k.
Reports the number of settings (and frames) each rule fits; frames whose rounding argument is within
1e-6 of a tie are reported separately."""
import numpy as np, json, itertools, sys
fn = sys.argv[1] if len(sys.argv) > 1 else "s03_out.json"
recs = json.load(open(fn))
R = {"floor": np.floor, "ceil": np.ceil, "round": lambda v: np.floor(v + 0.5)}
offs = [-1, -0.5, 0, 0.5, 1]
ks = range(-3, 4)
def near_tie(v):
    f = v - np.floor(v)
    return (np.minimum(f, 1 - f) < 1e-6) | (np.abs(f - 0.5) < 1e-6)

def evaluate(target, sign):
    res = []
    for r1, a in itertools.product(R, offs):
        for r2, b in itertools.product(R, offs):
            for k in ks:
                res.append((f"A: {r1}(c{a:+}) {'+' if sign>0 else '-'} {r2}(P{b:+}) {k:+}",
                            lambda c, P, r1=r1, a=a, r2=r2, b=b, k=k: R[r1](c + a) + sign * R[r2](P + b) + k,
                            lambda c, P, a=a, b=b: near_tie(c + a) | near_tie(P + b)))
    for r1, a in itertools.product(R, [-1, -0.5, 0, 0.5, 1]):
        for k in ks:
            res.append((f"B: {r1}(c {'+' if sign>0 else '-'} P {a:+}) {k:+}",
                        lambda c, P, r1=r1, a=a, k=k: R[r1](c + sign * P + a) + k,
                        lambda c, P, a=a: near_tie(c + sign * P + a)))
    score = []
    for name, f, tie in res:
        nset = 0; nfr = 0; ntie_bad = 0; ntot = 0
        for rec in recs:
            c = np.array(rec["times"]) * rec["sr"] - 0.5; P = rec["sr"] / rec["F"]
            ok = f(c, P) == np.array(rec[target]); t = tie(c, P) & np.ones(len(c), bool)
            ntot += len(c); nfr += int(ok.sum()); ntie_bad += int((~ok & t).sum())
            nset += bool(np.all(ok | t))
        score.append((nset, nfr, ntie_bad, name))
    score.sort(reverse=True)
    print(f"== {target}: {len(recs)} settings, {ntot} frames; top rules (settings fit allowing ties, frames fit exactly, misfits that are float ties)")
    for s in score[:12]: print("  ", s)

evaluate("lo", -1)
evaluate("hi", +1)
# length
print("== length hi-lo+1")
sc = []
for r, a, k in itertools.product(R, [-1, -0.5, 0, 0.5, 1], range(-3, 4)):
    n = 0; tot = 0; vals = set()
    for rec in recs:
        P = rec["sr"] / rec["F"]; L = np.array(rec["hi"]) - np.array(rec["lo"]) + 1
        n += int(np.sum(L == R[r](2 * P + a) + k)); tot += len(L)
    sc.append((n, tot, f"{r}(2P{a:+}){k:+}"))
sc.sort(reverse=True)
for s in sc[:6]: print("  ", s)
for rec in recs[::8]:
    P = rec["sr"] / rec["F"]; L = np.array(rec["hi"]) - np.array(rec["lo"]) + 1
    print("   P", round(P, 4), "2P", round(2 * P, 4), "lengths", L.tolist())
