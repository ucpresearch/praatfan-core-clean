"""The longest lag at which a pitch candidate can sit, read from Praat
(docs/compat-findings.md, "The longest candidate lag").

White noise plus one copy of itself delayed by L samples has a single
correlation peak, at lag L. For L around rate / floor the script looks in
Praat's candidate lists for a candidate within 1 % of rate / L and reports
the share of frames that have one. Generated forms for the longest lag
are then compared with the longest L that is found.

    python scripts/compat/longest_lag.py
"""
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

def _forms():
    """base forms rnd(P) + c, each also as "the largest odd (even) lag not
    above it": 63 in all."""
    forms = {}
    for rname, rnd in (("floor", math.floor), ("round", lambda v: math.floor(v + 0.5)), ("ceil", math.ceil)):
        for c in range(-4, 3):
            base = f"{rname}(P)" + (f" {c:+d}" if c else "")
            forms[base] = lambda P, rnd=rnd, c=c: rnd(P) + c
            forms[f"largest odd lag <= {base}"] = lambda P, rnd=rnd, c=c: (rnd(P) + c) - (1 - (rnd(P) + c) % 2)
            forms[f"largest even lag <= {base}"] = lambda P, rnd=rnd, c=c: (rnd(P) + c) - (rnd(P) + c) % 2
    return forms


FORMS = _forms()


def share(method, sr, floor, lag, base):
    n = len(base) - 600
    x = 0.1 * (base[600:] + base[600 - lag:600 - lag + n])
    pit = call(parselmouth.Sound(x, sr), f"To Pitch ({method})", 0, floor, 15, "no", 0.03, 0.2, 0.0, 0.0, 0.0, 600)
    hit = 0
    for i in range(1, pit.n_frames + 1):
        hit += any(c.frequency > 0 and abs(c.frequency * lag / sr - 1) < 0.01 for c in pit.get_frame(i).candidates)
    return hit / pit.n_frames


def main():
    for method in ("ac", "cc"):
        print(f"== To Pitch ({method}) ==")
        found = []
        for sr, floor in ((16000.0, 75.0), (16000.0, 77.0), (16000.0, 93.0), (16000.0, 110.5), (22050.0, 75.0),
                          (22050.0, 81.0), (11025.0, 71.3), (8000.0, 64.0), (16000.0, 100.0), (44100.0, 75.0)):
            P = sr / floor
            base = np.random.default_rng(int(sr + floor)).standard_normal(int(sr) + 600)
            lags = range(math.floor(P) - 5, math.floor(P) + 5)
            shares = [(lag, share(method, sr, floor, lag, base)) for lag in lags]
            longest = max((lag for lag, s in shares if s > 0.2), default=None)
            found.append((P, longest))
            print(f"  rate {sr:g}, floor {floor:g}, P = {P:8.3f}: " + " ".join(f"{lag}:{s:.2f}" for lag, s in shares)
                  + f"  -> longest {longest}")
        scored = sorted(((sum(int(f(P) == L) for P, L in found), name) for name, f in FORMS.items()), reverse=True)
        print(f"  {len(FORMS)} generated forms, best first")
        for hits, name in scored[:4]:
            print(f"  {hits:2d}/{len(found)}  longest lag = {name}")


if __name__ == "__main__":
    main()
