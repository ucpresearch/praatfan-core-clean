"""Step 4: with (N,K,c=1) from step 3, the edge bin keeps ONE real basis function b(i)=cos(theta*i+psi),
theta=2 pi K/N.  L[i,p] = (1/N)[1+2 sum_{k<K} cos(2 pi k (i-p)/N)] + (2/N) b(i) b(p).
Sweep psi = theta*o + phi for EVERY integer buffer offset o in [0,N) and phi in {0 (cos), -pi/2 (sin)}.
Also a continuous-psi fit, to see whether psi sits on that grid at all."""
import numpy as np, sys
from common import *
def base(N, K, rows, n):
    d = (rows[:, None] - np.arange(n)[None, :]).astype(float)
    k = np.arange(1, K)
    out = np.ones_like(d)
    for kk in k: out += 2 * np.cos(2 * np.pi * kk * d / N)
    return out / N
def run(n, N, K):
    M = np.load(f"M_{n}.npy"); rows = np.load(f"rows_{n}.npy")
    R = M - base(N, K, rows, n)                 # should be (2/N) b(i) b(p)
    th = 2 * np.pi * K / N
    print(f"n={n} N={N} K={K}: |residual after full bins| max={np.abs(R).max():.3e} (2/N={2/N:.3e})")
    u, s, vt = np.linalg.svd(R); print("   singular values of residual:", s[:4])
    res = []
    for name, phi in (("cos", 0.0), ("sin", -np.pi / 2)):
        for o in range(N):
            bi = np.cos(th * (rows + o) + phi); bp = np.cos(th * (np.arange(n) + o) + phi)
            e = np.abs(R - 2 / N * np.outer(bi, bp)).max()
            res.append((e, name, o))
    res.sort()
    print("   best (err, basis, offset):")
    for r in res[:10]: print(f"      {r[0]:.3e} {r[1]} o={r[2]}")
    tie = [r for r in res if r[0] < 10 * max(res[0][0], 1e-16)]
    print(f"   {len(tie)} candidates tied within 10x of best; first non-tied err={res[len(tie)][0]:.3e}")
    print("   tied:", [(r[1], r[2]) for r in tie])
    # continuous psi
    ps = np.linspace(0, np.pi, 200001)
    # R = (1/N)[cos(th(i-p)) + cos(th(i+p)+2psi)]
    i = rows[:, None]; p = np.arange(n)[None, :]
    G = N * R - np.cos(th * (i - p)); a = th * (i + p)
    # G = cos(a+2psi) = cos a cos2psi - sin a sin2psi  -> linear LS
    A = np.stack([np.cos(a).ravel(), -np.sin(a).ravel()], 1); c, *_ = np.linalg.lstsq(A, G.ravel(), rcond=None)
    print(f"   continuous fit: amplitude={np.hypot(*c):.12f}  2psi={np.arctan2(c[1], c[0]):.12f} rad  psi/theta mod N/(2K)... 2psi/(2theta)={np.arctan2(c[1], c[0])/(2*th):.9f}")
if __name__ == "__main__":
    n, N, K = map(int, sys.argv[1:4]); run(n, N, K)
