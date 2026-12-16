"""Where does the kernel (impulse at 0, outputs 0..3) change as n grows? Print only changes."""
import numpy as np
from common import *
prev = None
for n in list(range(1, 3000)) + [2**k + d for k in range(12, 18) for d in (-1, 0, 1)] + [2**k - 48 + d for k in range(12, 18) for d in (-1,0,1,2)]:
    e = np.zeros(n); e[0] = 1
    try: c = praat(e, 8000, 16000, 50)[0][:4]
    except Exception as ex: print(n, "ERR", ex); continue
    if prev is None or np.max(np.abs(c[:len(prev)] - prev[:len(c)])) > 1e-14:
        print("%6d  1-h0=%.15f  h1=%.15f h2=%.15f" % (n, 1-c[0], c[1], c[2] if len(c)>2 else np.nan))
    prev = c
