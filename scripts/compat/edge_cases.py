"""Behavior at the edges, read from Praat (docs/compat-findings.md,
"Edge cases, read from Praat").

1. Pre-emphasis: is the first sample filtered?
2. Formants: which frequencies and bandwidths are reported at all?
3. Formants in digital silence.
4. Spectrum band energy: how a band that does not end on bin centers is
   counted (three forms), and a band above the Nyquist frequency.
5. Settings that Praat refuses.

    python scripts/compat/edge_cases.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

from praatfan.sound import Sound

RNG = np.random.default_rng(20261217)


def pre_emphasis():
    print("== 1. Pre-emphasis ==")
    sr = 8000.0
    x = 0.1 * RNG.standard_normal(256)
    for from_hz in (50.0, 200.0):
        y = call(parselmouth.Sound(x, sr), "Filter (pre-emphasis)", from_hz).values[0]
        a = np.exp(-2 * np.pi * from_hz / sr)
        forms = {"first sample kept as it is": np.concatenate(([x[0]], x[1:] - a * x[:-1])),
                 "first sample times (1 - a)": np.concatenate(([x[0] * (1 - a)], x[1:] - a * x[:-1])),
                 "first sample set to 0": np.concatenate(([0.0], x[1:] - a * x[:-1]))}
        # the command rescales its result, so shapes are compared at equal peak
        for name, ref in forms.items():
            diff = np.max(np.abs(y / np.max(np.abs(y)) - ref / np.max(np.abs(ref))))
            print(f"  from {from_hz:5.0f} Hz  {name:<28} max difference {diff:.1e}")


def formant_range():
    print("== 2. Formant frequencies and bandwidths that are reported ==")
    sr = 16000.0
    x = 0.1 * RNG.standard_normal(int(20 * sr))
    for ceiling in (5500.0, 5000.0, 4000.0, 3000.0):
        formant = call(parselmouth.Sound(x, sr), "To Formant (burg)", 0, 5, ceiling, 0.025, 50)
        frequencies, bandwidths = [], []
        for i in range(1, formant.n_frames + 1):
            t = formant.get_time_from_frame_number(i)
            for k in range(1, call(formant, "Get number of formants", i) + 1):
                frequencies.append(formant.get_value_at_time(k, t))
                bandwidths.append(formant.get_bandwidth_at_time(k, t))
        print(f"  ceiling {ceiling:.0f}: {len(frequencies)} formants, frequency {min(frequencies):.2f} .. "
              f"{max(frequencies):.2f} Hz (ceiling - {ceiling - max(frequencies):.2f}), "
              f"smallest bandwidth {min(bandwidths):.3g} Hz")


def formant_low_end():
    """a strong tone gliding from 20 to 150 Hz in weak noise puts a pole
    pair on the tone; the lowest F1 that is reported shows the lower bound"""
    sr = 16000.0
    t = np.arange(int(20 * sr)) / sr
    x = np.sin(2 * np.pi * (20.0 * t + 0.5 * 6.5 * t * t)) + 0.001 * RNG.standard_normal(len(t))
    for ceiling in (5500.0, 4000.0):
        formant = call(parselmouth.Sound(x, sr), "To Formant (burg)", 0, 5, ceiling, 0.025, 50)
        lowest = np.inf
        for i in range(1, formant.n_frames + 1):
            if call(formant, "Get number of formants", i) > 0:
                lowest = min(lowest, formant.get_value_at_time(1, formant.get_time_from_frame_number(i)))
        print(f"  ceiling {ceiling:.0f}, tone gliding 20 -> 150 Hz: lowest frequency reported {lowest:.2f} Hz")


def silence():
    print("== 3. Formants in digital silence ==")
    formant = call(parselmouth.Sound(np.zeros(16000), 16000.0), "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    counts = {call(formant, "Get number of formants", i) for i in range(1, formant.n_frames + 1)}
    print(f"  Praat: formants per frame {sorted(counts)}, F1 at 0.5 s = {formant.get_value_at_time(1, 0.5)}")
    ours = Sound(np.zeros(16000), 16000.0).to_formant_burg(0.0, 5, 5500.0, 0.025, 50.0)
    f1 = ours.formant_values(1)
    print(f"  ours (Python): F1 defined in {int(np.sum(np.isfinite(f1)))} of {len(f1)} frames")


def band_energy():
    print("== 4. Spectrum band energy ==")
    sr = 8000.0
    x = 0.1 * RNG.standard_normal(256)
    spectrum = call(parselmouth.Sound(x, sr), "To Spectrum", "no")
    n_bins = call(spectrum, "Get number of bins")
    df = call(spectrum, "Get bin width")
    power = np.array([call(spectrum, "Get real value in bin", i) ** 2 + call(spectrum, "Get imaginary value in bin", i) ** 2
                      for i in range(1, n_bins + 1)])
    centers = np.arange(n_bins) * df
    nyquist = centers[-1]

    def whole_bins(f1, f2):       # every bin from floor(f1 / df) to ceil(f2 / df); ends counted once
        lo, hi = max(0, int(np.floor(f1 / df))), min(n_bins - 1, int(np.ceil(f2 / df)))
        weight = np.full(n_bins, 2.0); weight[0] = weight[-1] = 1.0
        return float(np.sum((weight * power)[lo:hi + 1]) * df)

    def centers_inside(f1, f2):   # bins whose center lies in the band
        keep = (centers >= f1) & (centers <= f2)
        return float(2.0 * np.sum(power[keep]) * df)

    def rectangles(f1, f2):       # each bin is a rectangle df wide around its center, cut at 0, Nyquist and the band
        lo = np.maximum(np.maximum(centers - df / 2, 0.0), f1)
        hi = np.minimum(np.minimum(centers + df / 2, nyquist), f2)
        return float(2.0 * np.sum(power * np.maximum(hi - lo, 0.0)))

    forms = {"whole bins floor..ceil (default mode)": whole_bins, "bins with center inside": centers_inside,
             "rectangles cut at the band": rectangles}
    bands = [(0.0, nyquist)] + [tuple(sorted(RNG.uniform(0, nyquist, 2))) for _ in range(300)]
    worst = {name: 0.0 for name in forms}
    for f1, f2 in bands:
        ref = call(spectrum, "Get band energy", f1, f2)
        for name, form in forms.items():
            worst[name] = max(worst[name], abs(form(f1, f2) - ref) / max(ref, 1e-300))
    for name in forms:
        print(f"  {name:<40} worst relative difference over {len(bands)} bands: {worst[name]:.1e}")
    print(f"  whole spectrum vs sum(x^2) / rate: {abs(call(spectrum, 'Get band energy', 0, 0) * sr / np.sum(x ** 2) - 1):.1e}")
    print(f"  band above Nyquist ({nyquist + 100:.0f} .. {nyquist + 1000:.0f} Hz): {call(spectrum, 'Get band energy', nyquist + 100, nyquist + 1000)}")
    ours = Sound(x, sr).to_spectrum(fast=False)
    worst_ours = max(abs(ours.get_band_energy(f1, f2) - whole_bins(f1, f2)) / whole_bins(f1, f2) for f1, f2 in bands)
    print(f"  ours (Python) vs the whole-bins form: {worst_ours:.1e}")
    worst_compat = 0.0
    for f1, f2 in bands:
        ref = call(spectrum, "Get band energy", f1, f2)
        worst_compat = max(worst_compat, abs(ours.get_band_energy(f1, f2, compat=True) - ref) / max(ref, 1e-300))
    print(f"  ours (Python, compat) vs Praat: {worst_compat:.1e}")


def band_energy_odd():
    """A spectrum made without padding from an odd number of samples has its
    last bin center below half the sample rate. Where does the top bin end?"""
    print("== 4b. Band energy, spectrum of an odd number of samples ==")
    rng = np.random.default_rng(404)
    sr = 16000.0
    forms = {"last bin cut at its center": lambda top, df: top,
             "last bin cut at half the sample rate": lambda top, df: sr / 2,
             "last bin not cut": lambda top, df: top + df / 2}
    worst = {name: 0.0 for name in forms}
    worst_compat = 0.0
    count = 0
    for n in (401, 513, 1001, 255, 77):
        x = 0.1 * rng.standard_normal(n)
        spectrum = call(parselmouth.Sound(x, sr), "To Spectrum", "no")
        n_bins = call(spectrum, "Get number of bins"); df = call(spectrum, "Get bin width")
        power = np.array([call(spectrum, "Get real value in bin", i) ** 2 + call(spectrum, "Get imaginary value in bin", i) ** 2
                          for i in range(1, n_bins + 1)])
        centers = np.arange(n_bins) * df
        ours = Sound(x, sr).to_spectrum(fast=False)
        bands = [(0.0, sr / 2), (sr / 2 - 10, sr / 2)] + [tuple(sorted(rng.uniform(0, sr / 2, 2))) for _ in range(60)]
        for f1, f2 in bands:
            ref = call(spectrum, "Get band energy", f1, f2); count += 1
            for name, end in forms.items():
                lo = np.maximum(np.maximum(centers - df / 2, 0.0), f1)
                hi = np.minimum(np.minimum(centers + df / 2, end(centers[-1], df)), f2)
                worst[name] = max(worst[name], abs(2.0 * np.sum(power * np.maximum(hi - lo, 0.0)) - ref) / max(ref, 1e-300))
            worst_compat = max(worst_compat, abs(ours.get_band_energy(f1, f2, compat=True) - ref) / max(ref, 1e-300))
    for name in forms:
        print(f"  {name:<40} worst relative difference over {count} bands: {worst[name]:.1e}")
    print(f"  ours (Python, compat) vs Praat: {worst_compat:.1e}")
    x = 0.1 * rng.standard_normal(400)
    spectrum = call(parselmouth.Sound(x, sr), "To Spectrum", "no")
    whole = call(spectrum, "Get band energy", 0, 0)
    ours = Sound(x, sr).to_spectrum(fast=False)
    for f1, f2 in ((200, 100), (200, 200), (3000, 0), (9000, 100)):
        print(f"  band {f1} .. {f2} Hz: {call(spectrum, 'Get band energy', f1, f2) / whole:.6f} of the whole spectrum; "
              f"band {min(f1, f2) if f2 else f1} .. {max(f1, f2) if f2 else 8000}: {call(spectrum, 'Get band energy', min(f1, f2) if f2 else f1, max(f1, f2) if f2 else 8000) / whole:.6f}; "
              f"ours (compat): {ours.get_band_energy(f1, f2, compat=True) / whole:.6f}")


def refusals():
    print("== 5. Settings that Praat refuses ==")
    sound = parselmouth.Sound(0.1 * RNG.standard_normal(16000), 16000.0)
    tries = {"pitch (ac), 1 candidate": ("To Pitch (ac)", 0, 75, 1, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600),
             "pitch (ac), 2 candidates": ("To Pitch (ac)", 0, 75, 2, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600),
             "harmonicity (cc), time step 0": ("To Harmonicity (cc)", 0.0, 75, 0.1, 1.0),
             "harmonicity (ac), time step 0": ("To Harmonicity (ac)", 0.0, 75, 0.1, 4.5),
             "harmonicity (ac), 2.9 periods per window": ("To Harmonicity (ac)", 0.01, 75, 0.1, 2.9),
             "harmonicity (ac), 3 periods per window": ("To Harmonicity (ac)", 0.01, 75, 0.1, 3.0)}
    for name, arguments in tries.items():
        try:
            call(sound, *arguments)
            print(f"  {name:<42} accepted")
        except parselmouth.PraatError:
            print(f"  {name:<42} refused")


if __name__ == "__main__":
    pre_emphasis()
    formant_range()
    formant_low_end()
    silence()
    band_energy()
    band_energy_odd()
    refusals()
