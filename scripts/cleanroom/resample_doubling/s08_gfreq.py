"""g(s), s=i+2j: remove period-4 nuisance, fit a single sinusoid a*cos(w s)+b*sin(w s) with w scanned finely. Report w/pi."""
import numpy as np
for n in (12, 48, 49, 80):
    g = np.load("g_%d.npy" % n); s = np.arange(len(g)).astype(float)
    best = []
    for u in np.linspace(0.40, 0.60, 200001):   # w/pi
        w = np.pi*u
        X = np.stack([np.ones_like(s), np.cos(np.pi*s/2), np.sin(np.pi*s/2), np.cos(np.pi*s), np.cos(w*s), np.sin(w*s)], 1)
        if abs(u-0.5) < 1e-9: continue
        c, *_ = np.linalg.lstsq(X, g, rcond=None)
        best.append((np.max(np.abs(X@c-g)), u, c[4], c[5]))
    best.sort()
    print(n, ["%.2e u=%.6f a=%.3e b=%.3e" % t for t in best[:3]])
