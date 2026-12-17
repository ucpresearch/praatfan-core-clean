"""s09: numeric models (no lag interpolation) for the s08 impulse data, to discriminate hypotheses on
the mean window and on sample 386. Observed (F=75, c=599.5, pair 450/550, third impulse 0.5 at b):
 none: 0.7045908643   b=386: 0.663156849  b=387..397: 0.662546857  b=486..520: 0.591968331
 b=598..606: 0.629204855  b=696..812: 0.704219968"""
import numpy as np, itertools
obs = {None: 0.7045908643, 386: 0.663156849, 390: 0.662546857, 500: 0.591968331, 600: 0.629204855, 750: 0.704219968}
n = 1200; L = 100
def model(b, s1, M, m0, m1, K):
    x = np.zeros(n); x[450] = 1; x[550] = 1
    if b is not None: x[b] += 0.5
    m = x[m0:m1 + 1].sum() / K
    y = x - m
    u = y[s1:s1 + M]; v = y[s1 + L:s1 + L + M]
    return np.dot(u, v) / np.sqrt(np.dot(u, u) * np.dot(v, v))
res = []
for s1, e1 in itertools.product((386, 387), (595, 596)):
    M = e1 - s1 + 1
    for m0, m1 in itertools.product((385, 386, 387), (811, 812, 813)):
        for K in sorted({m1 - m0 + 1, 426, 427, 428}):
            err = max(abs(model(b, s1, M, m0, m1, K) - o) for b, o in obs.items())
            res.append((err, s1, e1, m0, m1, K))
res.sort()
for r in res[:10]: print("maxerr %.3e seg1 [%d,%d] mean over [%d,%d] / %d" % r)
