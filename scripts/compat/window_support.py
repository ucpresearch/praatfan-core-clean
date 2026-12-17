"""Which samples a frame depends on, read from Praat (docs/compat-findings.md,
"Window lengths, read from Praat").

Change one sample of a noise sound and analyse again with a time step of
0.731 samples: the frames whose values change at all are the frames that use
that sample (the pitch analyses run at voicing threshold 0.02, so that
noise frames keep candidates to compare). With

  d = (index of the changed sample) - (frame time * rate - 0.5)

the offsets d that change give the extent of the analysis window in whole
samples, with no rule assumed. The settings are chosen so the nominal
window W (in samples) is not a whole number. Generated rules for the run
of samples (length and start) are then scored against the observed
pattern, each with an equal chance; the generator is the one used for the
local peak (local_peak_region.py), with W in place of the period.

Nominal W: formant 2 x "window length"; pitch (ac) 3 periods of the floor,
(cc) 2 periods; harmonicity 2 x "periods per window" (ac), 2 periods (cc);
intensity 6.4 periods. Formant analysis runs at ceiling = Nyquist (no
resampling) and pre-emphasis from 1e9 Hz (none), so only the window acts.

    python scripts/compat/window_support.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

from local_peak_region import region_rules

# time step in samples: not a whole number, so the frame centres fall at
# every fraction of a sample and no offset is an exact tie
STEP = 0.731


def values(kind, x, sr, setting):
    snd = parselmouth.Sound(x, sr)
    if kind == "formant":
        f = call(snd, "To Formant (burg)", STEP / sr, 5, sr / 2, setting, 1e9)
        ts = f.xs()
        v = np.array([call(f, "Get value at time", 1, t, "Hertz", "Linear") for t in ts])
        return ts, np.nan_to_num(v)
    if kind in ("pitch ac", "pitch cc"):
        p = call(snd, f"To Pitch ({kind[-2:]})", STEP / sr, setting, 15, "no", 0.03, 0.02, 0.01, 0.35, 0.14, 600)
        v = np.array([sum(c.strength * (1 + c.frequency) for c in p.get_frame(i + 1).candidates) for i in range(p.n_frames)])
        return p.xs(), v
    if kind in ("harmonicity ac", "harmonicity cc"):
        h = call(snd, f"To Harmonicity ({kind[-2:]})", STEP / sr, setting, 0.0, 4.5 if kind.endswith("ac") else 1.0)
        return h.xs(), h.values[0].copy()
    it = call(snd, "To Intensity", setting, STEP / sr, "no")
    return it.xs(), it.values[0].copy()


def nominal(kind, sr, setting):
    return {"formant": 2 * setting * sr, "pitch ac": 3 * sr / setting, "pitch cc": 2 * sr / setting,
            "harmonicity ac": 9 * sr / setting, "harmonicity cc": 2 * sr / setting,
            "intensity": 6.4 * sr / setting}[kind]


SETTINGS = {
    "formant": [0.025, 0.02513, 0.0333, 0.0123, 0.0249, 0.0207],
    "pitch ac": [75.0, 77.0, 85.0, 93.0, 110.5, 71.3],
    "pitch cc": [75.0, 77.0, 85.0, 93.0, 110.5, 71.3],
    "harmonicity ac": [75.0, 77.0, 85.0, 93.0, 110.5, 71.3],
    "harmonicity cc": [75.0, 77.0, 85.0, 93.0, 110.5, 71.3],
    "intensity": [75.0, 77.0, 85.0, 93.0, 110.5, 71.3],
}


def main():
    rules = region_rules()
    for kind, settings in SETTINGS.items():
        print(f"== {kind} ==")
        obs = []
        for j, setting in enumerate(settings):
            for sr in (16000.0, 11025.0):
                W = nominal(kind, sr, setting)
                n = int(3 * W) + 4000 + 17 * j
                rng = np.random.default_rng(j)
                x = 0.1 * rng.standard_normal(n)
                p = n // 2 + j
                y = x.copy()
                y[p] += 0.05
                ts, a = values(kind, x, sr, setting)
                ts2, b = values(kind, y, sr, setting)
                assert len(ts) == len(ts2)
                d = p - (ts * sr - 0.5)
                on = a != b
                inside = (d >= d[on].min()) & (d <= d[on].max())
                obs.append((W, d, on))
                print(f"  rate {sr:g}, setting {setting:g}: W = {W:9.3f}; offsets used {d[on].min():+9.2f} .. {d[on].max():+9.2f}, "
                      f"{int(on.sum())} frames ({int(np.sum(inside & ~on))} unchanged in between)")
        scored = []
        for name, rule in rules.items():
            wrong = sum(int(np.sum(rule(W, d) != on)) for W, d, on in obs)
            exact = sum(int(np.array_equal(rule(W, d), on)) for W, d, on in obs)
            scored.append((wrong, -exact, name.replace("(P", "(W").replace(" P", " W")))
        scored.sort()
        print(f"  rules ({len(rules)} generated), best first: settings exact / frames wrong")
        for wrong, exact, name in scored[:5]:
            print(f"    {-exact:2d}/{len(obs)}  {wrong:5d}  {name}")


if __name__ == "__main__":
    main()
