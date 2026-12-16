"""Step 12: stage-2 edge rule.  Measured (step 11): eff. depth d=min(P, i0+1, n-1-i0);
 outside [0,n-1] -> 1 tap (nearest), d=1 -> 2 taps, d=2 -> 4 taps summing to 1, d>=3 -> 2d taps (eq.22).
Fit the 4-tap rule: Keys cubic-convolution family with parameter a (every a in [-3,3] step 0.0005),
Lagrange cubic, and eq.22 with depth 2.  Also check 2-tap = linear, 1-tap = nearest.
Data: exact weights from impulses, upsampling 8000->11000, 5000->8000, 8000->9000 (many phases)."""
import numpy as np
from s11_upweights import wmatrix
def keys(t, a):   # weights for taps -1,0,1,2 at phase t
    def h(s):
        s = abs(s)
        if s <= 1: return (a + 2) * s**3 - (a + 3) * s**2 + 1
        if s < 2: return a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
        return 0.0
    return np.array([h(t + 1), h(t), h(1 - t), h(2 - t)])
def lagr(t):
    return np.array([-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2, -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6])
def sinc2(t):
    out = []
    for i in (-1, 0, 1, 2):
        d = abs(t - i); den = (t + 2) if i <= 0 else (1 - t + 2)
        out.append(np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / den)))
    return np.array(out)
data = []; lin_err = 0; near_err = 0; n1 = n2 = 0
for old, new, n in ((8000, 11000, 60), (5000, 8000, 60), (8000, 9000, 61), (8000, 15999, 40)):
    W, pos = wmatrix(n, old, new)
    for k, x in enumerate(pos):
        i0 = int(np.floor(x)); t = x - i0
        if x < 0: near_err = max(near_err, np.abs(W[k] - np.eye(n)[0]).max()); n1 += 1; continue
        if x > n - 1: near_err = max(near_err, np.abs(W[k] - np.eye(n)[n - 1]).max()); n1 += 1; continue
        d = min(50, i0 + 1, n - 1 - i0)
        if d == 1 and t > 0:
            w = np.zeros(n); w[i0] = 1 - t; w[i0 + 1] = t; lin_err = max(lin_err, np.abs(W[k] - w).max()); n2 += 1
        if d == 2 and t > 0:
            rest = np.delete(W[k], np.arange(i0 - 1, i0 + 3))
            data.append((t, W[k, i0 - 1:i0 + 3], np.abs(rest).max()))
print(f"nearest-sample outside the signal: {n1} outputs, max err {near_err:.2e}")
print(f"linear for depth 1: {n2} outputs, max err {lin_err:.2e}")
print(f"depth-2 outputs: {len(data)}; max weight outside the 4 taps: {max(d[2] for d in data):.2e}")
A = np.arange(-3, 3.00001, 0.0005)
errs = np.array([max(np.abs(keys(t, a) - w).max() for t, w, _ in data) for a in A])
o = np.argsort(errs)
print(f"Keys a sweep [-3,3] step 0.0005: best a={A[o[0]]:.4f} err={errs[o[0]]:.2e}; next a={A[o[1]]:.4f} err={errs[o[1]]:.2e}")
print(f"Lagrange cubic err={max(np.abs(lagr(t) - w).max() for t, w, _ in data):.2e}")
print(f"eq.22 depth 2 err={max(np.abs(sinc2(t) - w).max() for t, w, _ in data):.2e}")
