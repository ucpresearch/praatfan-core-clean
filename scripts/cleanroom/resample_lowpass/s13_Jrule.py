"""Step 13: rule for J (number of kept real coefficients, order DC,re1,im1,...) as a function of
(old, new, NF).  For 60 random rate pairs (old in 4000..96000, new/old in 0.05..0.999, integers) plus the six
required pairs, and n in {150, 2500, 7000} (NF = 4096, 8192, 16384), sweep EVERY J in 0..NF and record the winner.
Then score candidate closed forms.  u = new/old*NF."""
import numpy as np
from s07_J import sweepJ
rng = np.random.default_rng(7)
pairs = [(16000, 8000), (16000, 11000), (22050, 16000), (44100, 10000), (48000, 11000), (8000, 5000)]
for _ in range(60):
    old = int(rng.integers(4000, 96001)); new = int(old * rng.uniform(0.05, 0.999))
    pairs.append((old, new))
# exact-integer and near-integer u cases
pairs += [(4096, 1001), (4096, 1000), (8192, 3001), (8192, 3003), (4096, 3000), (4096, 2999), (16384, 12345), (16384, 4097)]
rows = []
for old, new in pairs:
    for n in (150, 2500, 7000):
        out, NF = sweepJ(n, old, new, verbose=False)
        J, e, J2, e2 = out["seg"]
        rows.append((old, new, NF, new / old * NF, J, e, e2))
rows = np.array(rows)
u = rows[:, 3]; J = rows[:, 4]
print(f"{len(rows)} cases; worst winning err {rows[:,5].max():.2e}; smallest runner-up err {rows[:,6].min():.2e}")
print("parity of winning J: even", int((J % 2 == 0).sum()), "odd", int((J % 2 == 1).sum()))
print("distribution of u - J: min %.4f max %.4f" % ((u - J).min(), (u - J).max()))
cands = {}
for off in range(-6, 7):
    cands[f"floor(u)+({off})"] = np.floor(u) + off
    cands[f"ceil(u)+({off})"] = np.ceil(u) + off
    cands[f"round(u)+({off})"] = np.round(u) + off
    cands[f"2*floor(u/2)+({off})"] = 2 * np.floor(u / 2) + off
    cands[f"2*ceil(u/2)+({off})"] = 2 * np.ceil(u / 2) + off
    cands[f"2*round(u/2)+({off})"] = 2 * np.round(u / 2) + off
sc = sorted(((int((v != J).sum()), k) for k, v in cands.items()))
print("candidate rules, number of mismatches out of", len(J)); 
for s in sc[:8]: print("   ", s)
print("sample rows (old,new,NF,u,J):")
for r in rows[:: 17]: print("   ", int(r[0]), int(r[1]), int(r[2]), f"{r[3]:.4f}", int(r[4]))
np.save("s13_rows.npy", rows)
