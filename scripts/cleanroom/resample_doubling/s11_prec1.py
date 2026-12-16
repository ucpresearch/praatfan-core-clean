"""Precision 1 in the general (non-doubling) case: my first-look residual was large. Look at the matrix."""
import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=4, suppress=True)
n = 6
for old, new in ((8000, 24000), (8000, 11000)):
    A = np.array([praat(np.eye(n)[j], old, new, 1)[0] for j in range(n)]).T
    y, pos, *_ = praat(np.arange(n, dtype=float), old, new, 1)
    print(old, new, "pos:", pos); print("ramp out:", y); print(A)
