"""Model of Pitch (cc) frame correlation, built up from measurements s06-s11. Parameters are hypotheses."""
import numpy as np

def frame_bounds(sr, F, t):
    P = sr / F; c = t * sr - 0.5
    return int(np.floor(c - P)), int(np.floor(c) + np.floor(P))

def raw_r(x, sr, F, t, mean_lo="sym", mean_hi=0, div=0, Moff=0, norm="both", Lmax=None):
    """r[L] for L = 0..Lmax. Segment 1 = M samples from the frame start; segment 2 = same, L later."""
    P = sr / F
    s, e = frame_bounds(sr, F, t)
    if mean_lo == "sym":   # s14: mean window = floor(P) samples each side of the frame centre
        c = t * sr - 0.5; hp = int(np.floor(P)); k = int(np.floor(c))
        seg = x[k - hp + 1:k + hp + 1 + mean_hi]
    else:
        seg = x[s + mean_lo:e + 1 + mean_hi]
    m = seg.sum() / (len(seg) + div)
    w = x[s:e + 1].astype(float) - m
    M = 2 * int(np.floor(P / 2)) - 2 + Moff
    if Lmax is None: Lmax = len(w) - M
    Lmax = min(Lmax, len(w) - M)
    u = w[:M]; eu = np.dot(u, u)
    r = np.zeros(Lmax + 1)
    for L in range(Lmax + 1):
        v = w[L:L + M]
        ev = np.dot(v, v) if norm == "both" else eu
        r[L] = np.dot(u, v) / np.sqrt(eu * ev) if eu * ev > 0 else 0.0
    return r

def sinc_interp(r, tau, depth, wtype="boersma"):
    """Boersma (1993) eq. 22 as I remember it (PDF not available here): windowed-sinc with raised cosine
    of half-width (phi + depth). r indexed by integer lag; tau fractional lag."""
    nl = int(np.floor(tau)); nr = nl + 1
    phil = tau - nl; phir = 1 - phil
    if phil == 0: return r[nl]
    tot = 0.0
    for n in range(1, depth + 1):
        for idx, phi in ((nl - n + 1, phil), (nr + n - 1, phir)):
            if 0 <= idx < len(r):
                a = phi + n - 1
                if wtype == "boersma": win = 0.5 + 0.5 * np.cos(np.pi * a / (phi + depth))
                elif wtype == "half": win = 0.5 + 0.5 * np.cos(np.pi * a / (depth + 0.5))
                elif wtype == "int": win = 0.5 + 0.5 * np.cos(np.pi * a / depth) if a < depth else 0.0
                else: win = 1.0
                tot += r[idx] * np.sinc(a) * win
    return tot

def interp_fast(r, tau, d, mirror=True):
    """Vectorised windowed sinc of depth d at fractional lag tau; r = raw r for lags 0..len(r)-1;
    r(-k)=r(k) if mirror; terms beyond the last lag are skipped."""
    nl = int(np.floor(tau)); phil = tau - nl; phir = 1 - phil
    if phil == 0: return r[nl]
    n = np.arange(1, d + 1)
    il = nl - n + 1; ir = nl + n
    al = phil + n - 1; ar = phir + n - 1
    wl = np.sinc(al) * (0.5 + 0.5 * np.cos(np.pi * al / (phil + d)))
    wr = np.sinc(ar) * (0.5 + 0.5 * np.cos(np.pi * ar / (phir + d)))
    N = len(r)
    if mirror:
        ok = np.abs(il) < N; tot = np.dot(r[np.abs(il[ok])], wl[ok])
    else:
        ok = il >= 0; tot = np.dot(r[il[ok]], wl[ok])
    ok = ir < N
    return tot + np.dot(r[ir[ok]], wr[ok])

def depth_at(tau, M, D):
    return max(1, min(D, M - int(np.floor(tau))))

def interp_rule(r, tau, M, D):
    """Interpolated r at fractional lag tau (s13-s41): depth d = min(D, M - floor(tau));
    d >= 3: windowed sinc (mirror at lag 0); d == 2: Catmull-Rom cubic through the 4 neighbours (s41);
    d == 1: linear (not separately verified; the maximiser then sits at the integer lag)."""
    if tau >= M: return r[M]
    d = depth_at(tau, M, D)
    nl = int(np.floor(tau)); p = tau - nl
    if d >= 3: return interp_fast(r, tau, d)
    if d == 2:
        y = r[nl - 1:nl + 3]
        return 0.5 * ((2 * y[1]) + (-y[0] + y[2]) * p + (2 * y[0] - 5 * y[1] + 4 * y[2] - y[3]) * p * p + (-y[0] + 3 * y[1] - 3 * y[2] + y[3]) * p ** 3)
    return r[nl] * (1 - p) + r[nl + 1] * p

def candidates(x, sr, F, t, very_accurate=False, vt=0.0):
    """Predicted voiced candidates [(lag, strength, L, parabola_vertex)] of one Pitch (cc) frame.
    Keep raw local maxima r[L] > r[L-1], r[L] >= r[L+1], r[L] > 0.5*vt (s37), L = 2..M-1;
    first-pass lag = parabola vertex; D = 700 if very_accurate or vertex < 10/3 samples (s34), else 70;
    lag = arg max of interp_rule in [L-1, L+1]; strength s, replaced by 1/s if s > 1 (s38)."""
    from scipy.optimize import minimize_scalar
    P = sr / F; M = 2 * int(np.floor(P / 2)) - 2
    r = raw_r(x, sr, F, t, Lmax=M)
    out = []
    for L in range(2, M):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] > 0.5 * vt:
            y0, y1, y2 = r[L - 1], r[L], r[L + 1]
            v = L + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            D = 700 if (very_accurate or v < 10.0 / 3.0) else 70
            g = lambda u: -interp_rule(r, u, M, D)
            o = minimize_scalar(g, bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-12))
            s = -o.fun
            if s > 1: s = 1 / s
            out.append((o.x, s, L, v))
    return out, r

# ---------- generalisation to periods_per_window (Harmonicity cc), s50-s53 ----------
def raw_r_ppw(x, sr, F, t, ppw, Lmax, mean="P"):
    dx = 1.0 / sr; x1 = 0.5 / sr; P = sr / F
    half = 0.5 * (ppw + 1.0) / F                      # half window duration
    k = int(np.floor((t - x1) / dx))
    start = max(0, int(np.floor((t - half - x1) / dx)))
    hp = int(np.floor(half * sr))
    M = 2 * int(np.floor(ppw * P / 2)) - 2
    if mean == "hw": m = x[k - hp + 1:k + hp + 1].mean()          # s53 (wrong for ppw != 1)
    elif mean == "P": q = int(np.floor(P)); m = x[max(0, k - q + 1):k + q + 1].mean()   # s55/s56
    elif mean == "seg1": m = x[start:start + M].mean()
    elif mean == "span": m = x[start:start + M + Lmax].mean()
    elif mean == "none": m = 0.0
    w = x[start:start + M + Lmax].astype(float) - m
    u = w[:M]; eu = np.dot(u, u)
    r = np.zeros(Lmax + 1)
    for L in range(Lmax + 1):
        v = w[L:L + M]
        if len(v) < M: r = r[:L]; break
        r[L] = np.dot(u, v) / np.sqrt(eu * np.dot(v, v))
    return r, M

def candidates_ppw(x, sr, F, t, ppw, Lmax, very_accurate=True, vt=0.0, mean="P"):
    from scipy.optimize import minimize_scalar
    r, M = raw_r_ppw(x, sr, F, t, ppw, Lmax, mean)
    N = len(r) - 1
    out = []
    for L in range(2, N):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] > 0.5 * vt:
            y0, y1, y2 = r[L - 1], r[L], r[L + 1]
            v = L + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            D = 700 if (very_accurate or v < 10.0 / 3.0) else 70
            o = minimize_scalar(lambda u: -interp_rule(r, u, N, D), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-12))
            s = -o.fun
            if s > 1: s = 1 / s
            out.append((o.x, s, L, v))
    return out, r

# ---------- final Harmonicity (cc) model (s70/s71) ----------
def hnr_frame(x, sr, F, t, ppw, Lc_rule="P"):
    """Predicted r (strongest candidate) for one Harmonicity (cc) frame.
    M = 2*floor(ppw*P/2)-2; raw r(L) for L = 0..Lr, Lr = min(M, floor(M/ppw)+2), zero for Lr < L <= M;
    mean over k-floor(P)+1..k+floor(P); interpolation as Pitch (cc) with very_accurate (depth min(700, M-floor(lag)))."""
    from scipy.optimize import minimize_scalar
    P = sr / F; dx = 1.0 / sr; x1 = 0.5 / sr; half = 0.5 * (ppw + 1.0) / F
    k = int(np.floor((t - x1) / dx)); start = max(0, int(np.floor((t - half - x1) / dx)))
    M = 2 * int(np.floor(ppw * P / 2)) - 2; Lr = min(M, int(np.floor(M / ppw)) + 2)
    q = int(np.floor(P)); m = x[max(0, k - q + 1):k + q + 1].mean()
    w = x[start:start + M + Lr] - m
    u = w[:M]; eu = np.dot(u, u); cs = np.cumsum(np.concatenate([[0.0], w * w]))
    r = np.zeros(M + 1)
    for L in range(Lr + 1):
        den = eu * (cs[L + M] - cs[L])
        r[L] = np.dot(u, w[L:L + M]) / np.sqrt(den) if den > 0 else 0.0
    Lc = {"P": int(np.floor(P)), "Lr-1": Lr - 1, "Lr": min(Lr, M - 1)}[Lc_rule]
    best = 0.0; lag = 0.0
    for L in range(2, min(Lc, M - 1) + 1):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] > 0 and r[L] > best - 0.1:
            o = minimize_scalar(lambda z: -interp_rule(r, z, M, 700), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-12))
            s = -o.fun
            if s > 1: s = 1 / s
            if s > best: best = s; lag = o.x
    return best, lag, (start, start + M + Lr - 1, k - q + 1, k + q)
