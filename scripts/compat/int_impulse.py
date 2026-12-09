"""Trace Praat's intensity window with unit impulses (subtract mean off):
one frame's value for an impulse at sample k is 10 log10(w_k / sum(w) / 4e-10),
so sweeping k across the frame gives the weights directly."""
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.special import i0

sr, minp, N = 16000, 100.0, 16000
base = None
ks = list(range(7400, 8600, 1))
vals = {}
for k in ks:
    x = np.zeros(N); x[k] = 1.0
    it = call(parselmouth.Sound(x, sr), "To Intensity", minp, 0, "no")
    t = it.xs(); v = it.values[0]
    j = int(np.argmin(np.abs(t - 0.5)))
    vals[k] = (t[j], v[j])
tj = vals[ks[0]][0]
w = np.array([4e-10 * 10 ** (vals[k][1] / 10) if np.isfinite(vals[k][1]) and vals[k][1] > -299 else 0.0 for k in ks])
print("frame time", tj, "-> sample position", tj * sr - 0.5)
nz = np.nonzero(w)[0]
print("nonzero weights for k in", ks[nz[0]], "..", ks[nz[-1]], "count", len(nz))
peak_k = ks[int(np.argmax(w))]
print("peak at k =", peak_k, " weights around peak:", w[np.argmax(w) - 2: np.argmax(w) + 3] / w.max())
ws = w / w.sum()
print("sum of probed weights (fraction of total):", w.sum() * 1.0)
# compare with Kaiser-20 at exact sample times
T = 6.4 / minp
for name, pos in (("exact (k+0.5)/sr", (np.array(ks) + 0.5) / sr), ("exact k/sr", np.array(ks) / sr)):
    xx = (pos - tj) / (T / 2)
    kw = np.where(np.abs(xx) <= 1, i0(20 * np.sqrt(np.clip(1 - xx * xx, 0, None))) / i0(20), 0.0)
    kw = kw / kw.sum()
    print(f"{name}: max |w_praat - w_kaiser| / max = {np.max(np.abs(ws - kw)) / ws.max():.2e}")
np.save("/tmp/claude-1000/s/292680402401/scratchpad/int_w.npy", np.c_[ks, w])
