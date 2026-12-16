"""Step 15: final verification.  max|model - Praat| on Gaussian noise per rate pair and n (precision 50).
Output positions from Praat's own x1/dx with the step-17 arithmetic:
   pos_k = ((r.x1 + k*r.dx - s.x1)/s.dx + 1.0) - 1.0      (pass 'old' as argv[1] to use r.xs()*old-0.5 instead)"""
import numpy as np
import sys, parselmouth
from parselmouth.praat import call
from resample_model import resample_down, fft_size
pairs = [(16000, 8000), (16000, 11000), (22050, 16000), (44100, 10000), (48000, 11000), (8000, 5000), (44100, 44099), (48000, 3000)]
ns = [10, 47, 48, 49, 200, 301, 1000, 2096, 2097, 5000, 6192, 6193, 20001, 70000, 300000]
print("n".rjust(7), "NF".rjust(7), *[f"{o}->{w}".rjust(13) for o, w in pairs])
worst = 0
for n in ns:
    row = []
    for old, new in pairs:
        x = np.random.default_rng(n + new).standard_normal(n)
        snd = parselmouth.Sound(x, sampling_frequency=old); r = call(snd, "Resample", new, 50); y = r.values[0]
        pos = ((r.x1 + np.arange(len(y)) * r.dx - snd.x1) / snd.dx + 1.0) - 1.0
        if len(sys.argv) > 1 and sys.argv[1] == "old": pos = r.xs() * old - 0.5
        e = np.abs(resample_down(x, old, new, pos) - y).max() if len(y) else float("nan"); row.append(e); worst = max(worst, e)
    print(f"{n:7d} {fft_size(n):7d}", *[f"{e:13.2e}" for e in row], flush=True)
print("worst:", worst)
