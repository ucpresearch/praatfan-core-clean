"""First forward-model check with the values read off the N=4096 fit: o=1000, T=N-2, U=205; then other n with guesses."""
import numpy as np
from common import *
from fwd import *
rng = np.random.default_rng(3)
for n, N, o, U in ((2096, 4096, 1000, 205), (2000, 4096, 1000, 205), (2000, 4096, 1048, 205), (49, 4096, 1000, 205), (49, 4096, 2023, 205),(49, 4096, 2024, 205),
                   (48, 2048, 1000, 102), (48, 2048, 1000, 103), (5, 2048, 1000, 103), (5, 2048, 1000, 102)):
    x = rng.standard_normal(n); y = praat(x, 8000, 16000, 50)[0]
    print(n, N, o, U, "max err %.3e" % np.max(np.abs(fwd(x, N, o, taper(N, N-2, U)) - y)))
