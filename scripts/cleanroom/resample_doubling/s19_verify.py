"""Final verification of model.py against Praat on unit noise; also the grid (length, x1, dx)."""
import numpy as np, parselmouth
from parselmouth.praat import call
from model import *
rng = np.random.default_rng(2026)
ns = [1, 2, 3, 5, 6, 7, 16, 47, 48, 49, 100, 101, 999, 1000, 2096, 2097, 4095, 6192, 6193, 14384, 14385, 50001, 100000]
olds = [8000.0, 5500.0, 44100.0, 12345.678, 1.0]
precs = [1, 2, 10, 50, 200]
print("max |model - Praat| over old rates %s ; rows n, columns Precision %s ; last col: grid ok (len,x1,dx)" % (olds, precs))
worst = 0
for n in ns:
    row = []; ok = True
    for prec in precs:
        m = 0
        for old in olds:
            x = rng.standard_normal(n)
            s = parselmouth.Sound(x, old); r = call(s, "Resample", 2*old, prec)
            m = max(m, np.max(np.abs(resample_double(x) - r.values[0])))
            nout, x1, dx = grid_double(s.x1, s.dx, n)
            ok &= (r.values.shape[1] == nout) and abs(r.x1 - x1) < 1e-12*abs(s.dx) and r.dx == dx
        row.append(m); worst = max(worst, m)
    print("%7d  " % n + "  ".join("%.2e" % v for v in row) + "   " + str(bool(ok)))
print("overall worst: %.3e" % worst)
print("\nextra cases")
for (old, new, n, prec, kw) in [(8000.0, 16000.004, 3001, 50, {}), (8000.0, 15999.995, 3000, 3, {}), (22050.0, 44100.0, 12345, 50, dict(start_time=0.37)),
                                (16000.0, 32000.0, 777, 50, dict(start_time=-1.5)), (1e-3, 2e-3, 400, 50, {}), (3e6, 6e6, 4000, 50, {})]:
    x = rng.standard_normal(n) * 1000
    s = parselmouth.Sound(x, old, **kw); r = call(s, "Resample", new, prec)
    nout, x1, dx = grid_double(s.x1, s.dx, n)
    print("  old=%g new=%r n=%d prec=%d %s (noise x1000): max err %.2e | len %d/%d  x1 err %.1e dx equal %s | trigger pred %s"
          % (old, new, n, prec, kw, np.max(np.abs(resample_double(x) - r.values[0])), r.values.shape[1], nout, r.x1 - x1, r.dx == dx, is_doubling(old, new)))
print("\nstereo (2 channels): each channel processed independently?")
x = rng.standard_normal((2, 500)); s = parselmouth.Sound(x, 8000.0); r = call(s, "Resample", 16000.0, 50)
print("  max err", max(np.max(np.abs(resample_double(x[c]) - r.values[c])) for c in range(2)))
print("\ngeneral case grid, for comparison (old=8000): new, n -> nout, n*new/old, x1*new, centre shift (out centre - in centre)/dx_in")
for new in (11000.0, 12000.0, 15999.0, 16001.0, 24000.0, 32000.0, 16000.0):
    for n in (20, 21, 1000):
        s = parselmouth.Sound(np.zeros(n), 8000.0); r = call(s, "Resample", new, 50); no = r.values.shape[1]
        print("  %7g %5d -> %5d  %9.3f  x1*new=%.6f  dx*new=%.9f  centre shift %.3e" % (new, n, no, n*new/8000, r.x1*new, r.dx*new, ((r.x1+(no-1)*r.dx/2) - (s.x1+(n-1)*s.dx/2))/s.dx))
