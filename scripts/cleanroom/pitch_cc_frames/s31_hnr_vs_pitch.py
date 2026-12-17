"""s31: Harmonicity (cc) with periods_per_window = 1 against Pitch (cc) with the same time step and floor.
Which pitch settings make 10*log10(s/(1-s)) of the frame's selected candidate equal the HNR value?
Grid over voicing threshold, octave cost, ceiling, costs; silence threshold shared."""
import numpy as np, itertools
from common import *
from s12_model_raw import lp_noise
sr = 16000; n = 6000
rng = np.random.default_rng(2)
t = np.arange(n) / sr
x = 0.4 * np.sin(2 * np.pi * 140 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(n)
x[:1500] *= 0.02   # a quiet stretch
ts, F, sil = 0.01, 75.0, 0.1
h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, 1.0)
hv = h.values[0]; nf = len(hv)
ht = np.array([call(h, "Get time from frame number", i + 1) for i in range(nf)])
print("HNR frames", nf, "t1", ht[0], "values sample", np.round(hv[::40], 4))
res = []
for vt, oc, ceil, ojc, vuv, maxc in itertools.product((0.0, 0.45), (0.0, 0.01), (sr / 2, 600.0, sr / 2 * 0.999), (0.0, 0.35), (0.0, 0.14), (15,)):
    p = call(mk(x, sr), "To Pitch (cc)", ts, F, maxc, False, sil, vt, oc, ojc, vuv, ceil)
    if p.get_number_of_frames() != nf: res.append((9e9, "nframes differ", vt, oc, ceil, ojc, vuv)); continue
    d = []
    for i in range(nf):
        fr = p.get_frame(i + 1); c = fr.selected
        s = c.strength
        if c.frequency == 0: v = -200.0
        else: v = -200.0 if s <= 0 else 10 * np.log10(s / (1 - s)) if s < 1 else np.inf
        d.append(v - hv[i])
    d = np.array(d)
    res.append((np.max(np.abs(d)), int(np.sum(np.abs(d) > 1e-9)), vt, oc, ceil, ojc, vuv))
res.sort(key=lambda r: r[0])
for r in res[:10]: print(r)
print("pitch t1", p.get_time_from_frame_number(1), "n unvoiced(-200) in HNR:", int(np.sum(hv == -200)))
