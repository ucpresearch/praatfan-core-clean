"""Frame times bit for bit (compat-findings.md, "Frame times").

Praat's frame times are cached by devset.py for every analysis. This script
tries arrangements of the same centered-grid formula and counts the dev-set
files on which an arrangement reproduces every frame time exactly. Result
(2026-12-09): for pitch AC/CC, HNR AC/CC and intensity,

    t1 = mid - (nf * dt) / 2 + dt / 2,   mid = (n * (1 / sr)) / 2

is exact on 70/70 files (with mid = x1 - dx/2 + dur/2 as well); the forms
we used before match 0-58/70. Formant runs on the resampled sound and has
its own form (fmt_t1_forms.py).
"""
import os, glob
from collections import Counter
import numpy as np
import soundfile as sf

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
STEPS = {"pitch_ac_t": 0.75 / 75, "pitch_cc_t": 0.25 / 75, "hnr_ac_t": 0.75 / 75,
         "hnr_cc_t": 0.75 / 75, "int_t": 0.8 / 100}


def forms(N, sr, nf, dt):
    dx = 1 / sr; x1 = 0.5 * dx; dur = N * dx
    mids = {"mid=x1-dx/2+dur/2": x1 - 0.5 * dx + 0.5 * dur, "mid=dur/2": 0.5 * dur,
            "mid=x1+(N-1)dx/2": x1 + 0.5 * (N - 1) * dx}
    out = {"(dur-(nf-1)dt)/2": (dur - (nf - 1) * dt) / 2.0,
           "dur/2-((nf-1)dt)/2": dur / 2.0 - ((nf - 1) * dt) / 2.0}
    for mn, m in mids.items():
        out[mn + "; m-(nf*dt)/2+dt/2"] = m - (nf * dt) / 2 + dt / 2
        out[mn + "; m-0.5*((nf-1)*dt)"] = m - 0.5 * ((nf - 1) * dt)
        out[mn + "; m-0.5*(nf*dt-dt)"] = m - 0.5 * (nf * dt - dt)
    return out


def main():
    files = sorted(glob.glob(ROOT + "/dev/*.wav"))
    for key, dt in STEPS.items():
        c = Counter()
        for f in files:
            T = np.load(os.path.join(ROOT, "praat", os.path.basename(f)[:-4] + ".npz"))[key]
            N = sf.info(f).frames; sr = float(sf.info(f).samplerate); nf = len(T)
            for name, t1 in forms(N, sr, nf, dt).items():
                c[name] += bool(np.all(t1 + np.arange(nf) * dt == T))
        print(key)
        for name, v in sorted(c.items(), key=lambda kv: -kv[1]):
            print(f"  {v:2d}/{len(files)}  {name}")


if __name__ == "__main__":
    main()
