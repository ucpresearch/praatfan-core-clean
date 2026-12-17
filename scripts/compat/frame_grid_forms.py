"""Frame grids read from Praat: the automatic time step, how much of the
sound the frames must leave free, and where the first frame sits
(docs/compat-findings.md, "Frame grids").

Nothing is assumed about the constants. For each analysis, sounds of
random length are analyzed at random settings and Praat's frame count nx,
period dx and first time x1 are read.

  step    dx times the pitch floor (or divided by the window length) is
          printed as observed: the automatic time step in its own unit.
  margin  if nx = floor((duration - M)/dx) + 1 for some margin M, each
          sound bounds M between duration - nx*dx (exclusive) and
          duration - (nx - 1)*dx (inclusive). M is expressed in the
          analysis's unit (periods of the floor; window lengths) and the
          bounds of all sounds are intersected. An empty intersection
          means no margin of that form exists.
  first   x1 is compared with three placements: frames centered in the
          sound, starting M/2 after the start, ending M/2 before the end.
  ties    lengths where (duration - M)/dx is a whole number, to see
          whether Praat's count takes that frame: scored for the duration
          written n/sr and n*(1/sr), with and without a 1e-9 allowance.
  ours    the default engine's frame count and first time on the same
          sounds.

    python scripts/compat/frame_grid_forms.py
"""
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

import praatfan
from praatfan.formant import sound_to_formant_burg
from praatfan.harmonicity import sound_to_harmonicity_ac, sound_to_harmonicity_cc
from praatfan.intensity import sound_to_intensity
from praatfan.pitch import sound_to_pitch
from praatfan.sound import Sound

RATES = [8000, 11025, 16000, 22050, 44100]
FLOORS = [50.0, 60.0, 75.0, 77.0, 90.0, 100.0, 125.0, 133.0, 150.0, 200.0]


def praat_pitch(m):
    return lambda s, p: call(s, f"To Pitch ({m})", 0, p, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)


def ours_pitch(m):
    return lambda x, sr, p: sound_to_pitch(Sound(x, sr), 0.0, p, 600.0, method=m)


# name, parameter choices, unit of the margin and step in seconds, Praat call, our call
ANALYSES = [
    ("pitch AC (unit: 1/floor)", FLOORS, lambda p: 1.0 / p, praat_pitch("ac"), ours_pitch("ac"), None),
    ("pitch CC (unit: 1/floor)", FLOORS, lambda p: 1.0 / p, praat_pitch("cc"), ours_pitch("cc"), None),
    ("harmonicity AC, 4.5 periods, step 0.01 (unit: 1/floor)", FLOORS, lambda p: 1.0 / p,
     lambda s, p: call(s, "To Harmonicity (ac)", 0.01, p, 0.1, 4.5),
     lambda x, sr, p: sound_to_harmonicity_ac(Sound(x, sr), 0.01, p, 0.1, 4.5), 0.01),
    ("harmonicity AC, 3 periods, step 0.01 (unit: 1/floor)", FLOORS, lambda p: 1.0 / p,
     lambda s, p: call(s, "To Harmonicity (ac)", 0.01, p, 0.1, 3.0),
     lambda x, sr, p: sound_to_harmonicity_ac(Sound(x, sr), 0.01, p, 0.1, 3.0), 0.01),
    ("harmonicity CC, 1 period, step 0.01 (unit: 1/floor)", FLOORS, lambda p: 1.0 / p,
     lambda s, p: call(s, "To Harmonicity (cc)", 0.01, p, 0.1, 1.0),
     lambda x, sr, p: sound_to_harmonicity_cc(Sound(x, sr), 0.01, p, 0.1, 1.0), 0.01),
    ("harmonicity CC, 2 periods, step 0.01 (unit: 1/floor)", FLOORS, lambda p: 1.0 / p,
     lambda s, p: call(s, "To Harmonicity (cc)", 0.01, p, 0.1, 2.0),
     lambda x, sr, p: sound_to_harmonicity_cc(Sound(x, sr), 0.01, p, 0.1, 2.0), 0.01),
    ("intensity (unit: 1/minimum pitch)", FLOORS, lambda p: 1.0 / p,
     lambda s, p: call(s, "To Intensity", p, 0, "yes"),
     lambda x, sr, p: sound_to_intensity(Sound(x, sr), p, 0.0), None),
    ("formant, ceiling = Nyquist (unit: window length)", [0.01, 0.02, 0.025, 0.03, 0.04], lambda p: p,
     lambda s, p: call(s, "To Formant (burg)", 0, 5, s.sampling_frequency / 2, p, 50),
     lambda x, sr, p: sound_to_formant_burg(Sound(x, sr), 0.0, 5, sr / 2, p, 50.0), None),
]


def grid_of(obj):
    if hasattr(obj, "xs"):
        t = obj.xs()
    else:
        t = np.asarray(obj.times() if callable(getattr(obj, "times", None)) else obj.times)
    return len(t), float(t[0])


def run(name, params, unit, praat, ours, fixed_step, rng, count=160):
    print(name)
    lo, hi = -math.inf, math.inf
    steps = {}
    cases = []
    for _ in range(count):
        sr = int(rng.choice(RATES))
        p = float(rng.choice(params))
        n = int(rng.integers(int(0.25 * sr), int(1.2 * sr)))
        x = rng.standard_normal(n) * 0.01
        try:
            r = praat(parselmouth.Sound(x, float(sr)), p)
        except Exception:
            continue
        nx, dx, x1 = r.nx, r.dx, r.x1
        u = unit(p)
        dur = n / sr
        steps[round(dx / u, 9)] = steps.get(round(dx / u, 9), 0) + 1
        lo = max(lo, (dur - nx * dx) / u)
        hi = min(hi, (dur - (nx - 1) * dx) / u)
        cases.append((x, sr, p, n, nx, dx, x1))
    if fixed_step is None:
        print("  step / unit, as observed:", ", ".join(f"{k:g} ({v} sounds)" for k, v in sorted(steps.items())))
    empty = lo > hi + 1e-9
    print(f"  margin / unit: above {lo:.5f}, at most {hi:.5f}" + ("   (EMPTY: no such margin)" if empty else ""))
    margin = None
    if not empty:
        # the value with the fewest decimals in the interval (its upper end
        # is included, so that end is tried first)
        for digits in range(0, 6):
            for c in (round(hi, digits), round((lo + hi) / 2, digits)):
                if lo - 1e-9 < c <= hi + 1e-9 and margin is None:
                    margin = c
            if margin is not None:
                break
        print(f"  value with the fewest decimals in that interval: {margin:g}; {len(cases)} sounds")
    tally = {"centered": 0, "from the start": 0, "from the end": 0}
    for x, sr, p, n, nx, dx, x1 in cases:
        dur = n / sr
        m = (margin or 0.0) * unit(p)
        forms = {"centered": (dur - (nx - 1) * dx) / 2, "from the start": m / 2,
                 "from the end": dur - m / 2 - (nx - 1) * dx}
        for k, v in forms.items():
            tally[k] += abs(v - x1) < 1e-9
    print("  first frame within 1e-9 of:", ", ".join(f"{k} {v}/{len(cases)}" for k, v in tally.items()))
    same_n = same_t = 0
    for x, sr, p, n, nx, dx, x1 in cases:
        try:
            on, ot = grid_of(ours(x, float(sr), p))
        except Exception:
            continue
        same_n += on == nx
        same_t += on == nx and abs(ot - x1) < 1e-9
    print(f"  default engine: same count {same_n}/{len(cases)}, same count and first time {same_t}/{len(cases)}")
    return margin


def ties(name, params, unit, praat, margin, fixed_step, step_unit):
    """Sounds where (duration - margin)/dx is a whole number."""
    rows = {"n/sr": 0, "n*(1/sr)": 0, "n/sr + 1e-9": 0, "n*(1/sr) + 1e-9": 0}
    total = 0
    for sr in (8000, 16000, 10000, 44100):
        for p in params:
            u = unit(p)
            dx = fixed_step if fixed_step is not None else step_unit * u
            for k in (20, 37, 64):
                n_real = (margin * u + k * dx) * sr
                n = int(round(n_real))
                if abs(n_real - n) > 1e-6 or n < 64:
                    continue
                try:
                    r = praat(parselmouth.Sound(np.zeros(n) + 1e-3, float(sr)), p)
                except Exception:
                    continue
                total += 1
                for nm, dur in (("n/sr", n / sr), ("n*(1/sr)", n * (1.0 / sr))):
                    rows[nm] += int(math.floor((dur - margin * u) / r.dx)) + 1 == r.nx
                    rows[nm + " + 1e-9"] += int(math.floor((dur - margin * u) / r.dx + 1e-9)) + 1 == r.nx
    print(f"  exact ties ({total} sounds): count reproduced with duration "
          + ", ".join(f"{k}: {v}" for k, v in rows.items()))


def main():
    rng = np.random.default_rng(11)
    praatfan.set_backend("praatfan")
    for name, params, unit, praat, ours, fixed in ANALYSES:
        margin = run(name, params, unit, praat, ours, fixed, rng)
        if margin is not None:
            step_unit = {"pitch AC": 0.75, "pitch CC": 0.25, "intensity": 0.8, "formant": 0.25}
            su = next((v for k, v in step_unit.items() if name.startswith(k)), None)
            # the step used for ties is the one observed above; printed there
            ties(name, params, unit, praat, margin, fixed, su)


if __name__ == "__main__":
    main()
