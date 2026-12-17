"""Checks behind rows of docs/provenance.md that had no recorded experiment
(docs/compat-findings.md, "Default-mode checks").

1. Pitch with "very accurate": how much of the sound the frames leave free.
2. Query units: semitones, mel, ERB, Bark, and intensity's interpolation.
3. Spectrum: number of bins and bin width, "fast" on and off.
4. Extract part: which samples are taken.
5. Formant bandwidth from a root.

    python scripts/compat/default_checks.py
"""
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

import praatfan.formant as formant_module
import praatfan.pitch as pitch_module
from praatfan.intensity import sound_to_intensity
from praatfan.sound import Sound

RNG = np.random.default_rng(20261217)


def very_accurate_frames():
    print("== 1. Pitch (ac), very accurate: frames ==")
    low, high, same = -math.inf, math.inf, 0
    runs = 120
    for _ in range(runs):
        sr = float(RNG.choice([8000, 11025, 16000, 22050]))
        floor = float(RNG.uniform(60, 150))
        n = int(RNG.integers(int(0.25 * sr), int(0.6 * sr)))
        x = 0.1 * RNG.standard_normal(n)
        pitch = call(parselmouth.Sound(x, sr), "To Pitch (ac)", 0, floor, 15, "yes", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
        duration, step, frames = n * (1.0 / sr), 0.75 / floor, pitch.n_frames
        # frames = floor((duration - M) / step) + 1 bounds M from both sides
        low = max(low, (duration - frames * step) * floor)
        high = min(high, (duration - (frames - 1) * step) * floor)
        ours = pitch_module.sound_to_pitch(Sound(x, sr), 0.0, floor, 600.0, very_accurate=True)
        same += ours.n_frames == frames and abs(ours.frames[0].time - pitch.get_time_from_frame_number(1)) < 1e-12
    print(f"  the frames leave ({low:.4f}, {high:.4f}] periods of the floor free")
    print(f"  default engine: same count and first time in {same} of {runs}")


def query_units():
    print("== 2. Query units ==")
    sr = 16000.0
    t = np.arange(int(sr)) / sr
    x = 0.1 * np.sin(2 * np.pi * (150 * t + 60 * t * t)) + 0.001 * RNG.standard_normal(len(t))
    sound = parselmouth.Sound(x, sr)
    pitch = call(sound, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    times = np.linspace(0.2, 0.8, 25)
    hertz = np.array([call(pitch, "Get value at time", u, "Hertz", "Linear") for u in times])
    forms = {
        "semitones re 100 Hz": {"12 log2(f / 100)": lambda f: 12 * np.log2(f / 100)},
        "mel": {"1127 ln(1 + f / 700)  [default engine]": lambda f: 1127 * np.log(1 + f / 700),
                "2595 log10(1 + f / 700)": lambda f: 2595 * np.log10(1 + f / 700),
                "550 ln(1 + f / 550)": lambda f: 550 * np.log(1 + f / 550),
                "1000 log2(1 + f / 1000)": lambda f: 1000 * np.log2(1 + f / 1000)},
        "ERB": {"21.4 log10(0.00437 f + 1)  [default engine]": lambda f: 21.4 * np.log10(0.00437 * f + 1),
                "11.17 ln((f + 312) / (f + 14680)) + 43": lambda f: 11.17 * np.log((f + 312) / (f + 14680)) + 43},
    }
    for unit, candidates in forms.items():
        theirs = np.array([call(pitch, "Get value at time", u, unit, "Linear") for u in times])
        for name, form in candidates.items():
            print(f"  pitch in {unit:<20} {name:<46} max difference {np.max(np.abs(form(hertz) - theirs)):.1e}")
    formant = call(sound, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    f1 = np.array([call(formant, "Get value at time", 1, u, "Hertz", "Linear") for u in times])
    bark = np.array([call(formant, "Get value at time", 1, u, "Bark", "Linear") for u in times])
    for name, form in {"7 asinh(f / 650)  [default engine]": lambda f: 7 * np.arcsinh(f / 650),
                       "13 atan(0.00076 f) + 3.5 atan((f / 7500)^2)": lambda f: 13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2),
                       "26.81 f / (1960 + f) - 0.53": lambda f: 26.81 * f / (1960 + f) - 0.53}.items():
        print(f"  formant in Bark             {name:<46} max difference {np.max(np.abs(form(f1) - bark)):.1e}")
    intensity = call(sound, "To Intensity", 100, 0, "yes")
    ours = sound_to_intensity(Sound(x, sr), 100.0, 0.0, compat=True)
    plain = np.array([intensity.get_value(u) for u in times])
    for method in ("Nearest", "Linear", "Cubic", "Sinc70"):
        named = np.array([call(intensity, "Get value at time", u, method) for u in times])
        print(f"  intensity query without a method vs {method:<8} max difference {np.max(np.abs(named - plain)):.1e}")
    for method in ("nearest", "linear", "cubic"):
        mine = np.array([ours.get_value_at_time(u, method) for u in times])
        theirs = np.array([call(intensity, "Get value at time", u, method.capitalize()) for u in times])
        print(f"  our {method:<8} query on Praat-equal frames vs Praat's: max difference {np.max(np.abs(mine - theirs)):.1e} dB")


def query_interpolation():
    """Where a query between two frames interpolates: in Hertz, then
    converted, or in the unit. And what it answers next to an unvoiced frame."""
    print("== 2b. Queries between frames ==")
    rng = np.random.default_rng(22)
    sr = 16000.0
    t = np.arange(int(1.2 * sr)) / sr
    x = 0.1 * np.sin(2 * np.pi * (120 * t + 150 * t * t)) + 0.001 * rng.standard_normal(len(t))
    x[int(0.5 * sr):int(0.7 * sr)] = 0.0005 * rng.standard_normal(int(0.7 * sr) - int(0.5 * sr))
    sound = parselmouth.Sound(x, sr)
    pitch = call(sound, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    f = pitch.selected_array["frequency"]
    t0 = pitch.get_time_from_frame_number(1); dt = pitch.time_step
    scales = {"Hertz": (lambda v: v, lambda v: v),
              "Hertz (logarithmic)": (np.log, np.exp),
              "logHertz": (np.log10, lambda v: v),
              "mel": (lambda v: 550 * np.log(1 + v / 550), lambda v: v),
              "ERB": (lambda v: 11.17 * np.log((v + 312) / (v + 14680)) + 43, lambda v: v),
              "semitones re 100 Hz": (lambda v: 12 * np.log2(v / 100), lambda v: v)}
    pairs = [i for i in range(len(f) - 1) if f[i] > 0 and f[i + 1] > 0][::3]
    for unit, (forward, back) in scales.items():
        in_unit = in_hertz = 0.0
        for i in pairs:
            for frac in (0.234, 0.5, 0.81):
                theirs = call(pitch, "Get value at time", t0 + (i + frac) * dt, unit, "Linear")
                in_unit = max(in_unit, abs(back(forward(f[i]) * (1 - frac) + forward(f[i + 1]) * frac) - theirs))
                plain = f[i] * (1 - frac) + f[i + 1] * frac
                in_hertz = max(in_hertz, abs((plain if unit == "Hertz (logarithmic)" else forward(plain)) - theirs))
        print(f"  pitch in {unit:<20} interpolated in the unit: {in_unit:.1e}; in Hertz, then converted: {in_hertz:.1e}")
    try:
        call(pitch, "Get value at time", 0.3, "semitones", "Linear"); print('  unit "semitones" without a reference: accepted')
    except Exception:
        print('  unit "semitones" without a reference: refused by Praat')
    seen = {}
    for i in range(len(f) - 1):
        if (f[i] > 0) != (f[i + 1] > 0):
            for frac in (0.1, 0.3, 0.49, 0.51, 0.7, 0.9):
                v = call(pitch, "Get value at time", t0 + (i + frac) * dt, "Hertz", "Linear")
                nearer = f[i] if frac < 0.5 else f[i + 1]
                got = "undefined" if np.isnan(v) else "the voiced frame's value"
                want = "the voiced frame's value" if nearer > 0 else "undefined"
                seen[got == want] = seen.get(got == want, 0) + 1
    print(f"  next to an unvoiced frame, 'the nearer frame's value, undefined if that frame is unvoiced' holds in "
          f"{seen.get(True, 0)}/{sum(seen.values())} queries")
    formant = call(sound, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    ft0 = call(formant, "Get time from frame number", 1); fdt = call(formant, "Get time step")
    in_unit = in_hertz = 0.0
    for i in range(10, 40):
        a = call(formant, "Get value at time", 1, ft0 + i * fdt, "Hertz", "Linear"); b = call(formant, "Get value at time", 1, ft0 + (i + 1) * fdt, "Hertz", "Linear")
        theirs = call(formant, "Get value at time", 1, ft0 + (i + 0.37) * fdt, "Bark", "Linear")
        bark = lambda v: 7 * np.arcsinh(v / 650)
        in_unit = max(in_unit, abs(bark(a) * 0.63 + bark(b) * 0.37 - theirs)); in_hertz = max(in_hertz, abs(bark(a * 0.63 + b * 0.37) - theirs))
    print(f"  formant in Bark             interpolated in the unit: {in_unit:.1e}; in Hertz, then converted: {in_hertz:.1e}")
    for c in (0.1, 0.3, 0.123456):
        values = call(parselmouth.Sound(np.full(16000, c), sr), "To Intensity", 100, 0, "yes").values[0]
        print(f"  intensity of a constant {c}: {values.min():.1f} .. {values.max():.1f} dB")


def spectrum_size():
    print("== 3. Spectrum: bins and bin width ==")
    sr = 16000.0
    agree = total = 0
    worst = 0.0
    for n in (1000, 1023, 1024, 1025, 3000, 4096, 4099):
        x = 0.1 * RNG.standard_normal(n)
        for fast in (True, False):
            theirs = call(parselmouth.Sound(x, sr), "To Spectrum", "yes" if fast else "no")
            bins, width = call(theirs, "Get number of bins"), call(theirs, "Get bin width")
            padded = 1 << (n - 1).bit_length() if fast else n
            ours = Sound(x, sr).to_spectrum(fast=fast)
            total += 1
            agree += (bins == padded // 2 + 1) and abs(width - sr / padded) < 1e-12 and ours.n_bins == bins
            if ours.n_bins == bins:
                re = np.array([call(theirs, "Get real value in bin", i) for i in range(1, bins + 1)])
                worst = max(worst, float(np.max(np.abs(re - ours.real))) / float(np.max(np.abs(re))))
            print(f"  n {n:5d} fast {str(fast):5}: Praat {bins} bins of {width:.6f} Hz; ours {ours.n_bins}")
    print(f"  bins = N/2 + 1 and width = rate/N with N = n (fast off) or the next power of two (fast on), "
          f"and ours the same: {agree} of {total}")
    print(f"  real parts, ours vs Praat, worst relative difference: {worst:.1e}")


def extract_part():
    print("== 4. Extract part ==")
    sr = 16000.0
    x = 0.1 * RNG.standard_normal(int(sr))
    sound = parselmouth.Sound(x, sr)
    forms = {"round both ends (default engine)": lambda a, b: (math.floor(a * sr + 0.5), math.floor(b * sr + 0.5)),
             "sample centers inside [a, b]": lambda a, b: (math.ceil(a * sr - 0.5), math.floor(b * sr - 0.5) + 1),
             "floor both ends": lambda a, b: (math.floor(a * sr), math.floor(b * sr)),
             "floor start, ceil end": lambda a, b: (math.floor(a * sr), math.ceil(b * sr))}
    hits = {name: 0 for name in forms}
    ours_same = 0
    runs = 300
    for _ in range(runs):
        a = float(RNG.uniform(0.05, 0.5)); b = a + float(RNG.uniform(0.01, 0.4))
        part = call(sound, "Extract part", a, b, "rectangular", 1.0, "no").values[0]
        for name, form in forms.items():
            lo, hi = form(a, b)
            hits[name] += (hi - lo == len(part)) and np.array_equal(x[lo:hi], part)
        mine = Sound(x, sr).extract_part(a, b).samples
        ours_same += len(mine) == len(part) and np.array_equal(mine, part)
    for name in forms:
        print(f"  {name:<34} same samples in {hits[name]} of {runs}")
    print(f"  default engine's extract_part: same samples in {ours_same} of {runs}")


def bandwidth():
    print("== 5. Formant bandwidth ==")
    sr = 11000.0
    x = 0.1 * RNG.standard_normal(int(sr))
    theirs = call(parselmouth.Sound(x, sr), "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    ours = formant_module.sound_to_formant_burg(Sound(x, sr), 0.0, 5, 5500.0, 0.025, 50.0, compat=True)
    ratio = []
    for i, frame in enumerate(ours.frames):
        t = theirs.get_time_from_frame_number(i + 1)
        for k, formant in enumerate(frame.formants):
            if abs(theirs.get_value_at_time(k + 1, t) - formant.frequency) < 1e-6:
                ratio.append(theirs.get_bandwidth_at_time(k + 1, t) / formant.bandwidth)
    ratio = np.array(ratio)
    print(f"  Praat's bandwidth / (-ln|z| * rate / pi) over {len(ratio)} formants with equal frequency: "
          f"{ratio.min():.12f} .. {ratio.max():.12f}")
    print("  (-ln|z| * rate / (2 pi) would give 2)")


if __name__ == "__main__":
    very_accurate_frames()
    query_units()
    query_interpolation()
    spectrum_size()
    extract_part()
    bandwidth()
