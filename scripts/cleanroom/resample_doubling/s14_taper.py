"""From the fitted a_k,b_k: per-bin pair gains  hi=(a+|b|)/2, lo=(a-|b|)/2 ; print in units of 1/U where U = 1/|b| at top."""
import numpy as np, sys
N, n = int(sys.argv[1]), int(sys.argv[2])
a, b = np.load("ab_%d_%d.npy" % (N, n)); K = N//2
U = 1/np.abs(b[K-1]); print("N", N, "U = 1/|b_top| =", U, "  0.05*N =", 0.05*N, " 0.025*N=", .025*N)
hi = (a.real + np.abs(b))/2*U; lo = (a.real - np.abs(b))/2*U
ks = np.where(np.abs(a.real - 2) > 1e-9)[0]; ks = ks[(ks > 0) & (ks < K)]
print("transition bins:", ks.min(), "..", ks.max(), " count", len(ks))
q = K-1-ks
print("max |hi-(2q+1)|, |lo-2q| over transition:", np.max(np.abs(hi[ks]-(2*q+1))), np.max(np.abs(lo[ks]-2*q)))
print("bins just below transition (k, hi, lo):", [(int(k), round(hi[k], 6), round(lo[k], 6)) for k in range(ks.min()-2, ks.min()+2)])
# phase of b: b_k ~ +-|b| exp(-i*2*pi*k*c/N); estimate c from phase slope over transition (unwrapped by search)
ph = np.angle(b[ks]); best = []
for c2 in range(0, 2*N):   # c in half-sample steps
    c = c2/2
    for sgn in (1, -1):
        r = np.abs(np.exp(1j*ph) - sgn*np.exp(-2j*np.pi*ks*c/N)).max(); best.append((r, c, sgn))
best.sort(); print("phase model b_k = sgn*|b|*exp(-2 pi i k c/N): best (err, c, sgn):", best[:4])
print("DC: Re(a0+b0) =", (a[0]+b[0]).real, " Nyquist: a_K+b_K =", a[K]+b[K])
