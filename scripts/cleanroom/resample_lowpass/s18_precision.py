"""Step 18: does the same model hold for other Precision values (stage 1 unchanged, stage-2 depth = Precision)?"""
import numpy as np, parselmouth
from parselmouth.praat import call
from resample_model import resample_down
print("prec".rjust(5), "16000->11000 n=777".rjust(20), "44100->10000 n=5000".rjust(20), "16000->8000 n=1000".rjust(20))
for prec in (1, 2, 3, 4, 10, 49, 50, 51, 200, 700):
    row = []
    for old, new, n in ((16000, 11000, 777), (44100, 10000, 5000), (16000, 8000, 1000)):
        x = np.random.default_rng(prec).standard_normal(n)
        s = parselmouth.Sound(x, sampling_frequency=old); r = call(s, "Resample", new, prec); y = r.values[0]
        pos = ((r.x1 + np.arange(len(y)) * r.dx - s.x1) / s.dx + 1.0) - 1.0
        row.append(np.abs(resample_down(x, old, new, pos, depth=prec) - y).max())
    print(f"{prec:5d}", *[f"{e:20.2e}" for e in row])
