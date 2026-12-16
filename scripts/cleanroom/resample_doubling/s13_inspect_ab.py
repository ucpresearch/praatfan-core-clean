"""Inspect fitted per-bin gains a_k (shift-invariant) and b_k (mirror) from s10."""
import numpy as np, sys
np.set_printoptions(linewidth=220, precision=6, suppress=True)
N, n = int(sys.argv[1]), int(sys.argv[2])
a, b = np.load("ab_%d_%d.npy" % (N, n)); K = N//2
print("max |a_k - 1| for k<=", [(kk, "%.1e" % np.max(np.abs(a[:kk+1]-1))) for kk in (K//2, int(.9*K), int(.94*K), int(.95*K)-1, int(.95*K), int(.95*K)+1, int(.96*K))])
print("max |Im a|", np.max(np.abs(a.imag[:-1])), " max|b| below .9K", np.max(np.abs(b[:int(.9*K)])))
print("first k with |a-1|>1e-9:", np.argmax(np.abs(a-1) > 1e-9), " = %.6f K" % (np.argmax(np.abs(a-1) > 1e-9)/K))
k0 = np.argmax(np.abs(a-1) > 1e-9)
print("k, Re a, |b|, arg b/pi  around transition start and at the top:")
for kk in list(range(k0-2, k0+6)) + list(range((k0+K)//2-2, (k0+K)//2+3)) + list(range(K-6, K+1)):
    print("  %5d  %.12f  %.3e  % .6f   Re b % .3e Im b % .3e" % (kk, a[kk].real, abs(b[kk]), np.angle(b[kk])/np.pi, b[kk].real, b[kk].imag))
