"""Values Praat reports that the manual does not state, read directly
(docs/compat-findings.md, "Markers and references"). Nothing is fitted:
each number below is what Praat prints for a constructed sound.

  1. harmonicity of silence, of a constant, and of a pure tone;
  2. intensity of silence;
  3. the intensity reference: a sine of amplitude A has mean square A^2/2,
     so the reference is A^2/2 / 10^(dB/10), read at several amplitudes;
  4. whether formant analysis resamples upward: a sound sampled below
     twice the ceiling is analyzed directly, and after Praat's own
     Resample to twice the ceiling followed by an analysis that needs no
     further resampling (ceiling = Nyquist). If the two agree, To Formant
     resampled it upward itself;
  5. the depth To Formant resamples with: the same comparison when
     downsampling, with Resample at depths 1 to 100.

    python scripts/compat/markers_and_references.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call


def formants(snd, ceiling):
    f = call(snd, "To Formant (burg)", 0, 5, ceiling, 0.025, 50)
    out = []
    for i in range(1, call(f, "Get number of frames") + 1):
        t = call(f, "Get time from frame number", i)
        out.append([call(f, "Get value at time", k, t, "Hertz", "Linear") for k in (1, 2, 3)])
    return np.array(out, float)


def main():
    sr = 16000.0
    t = (np.arange(int(sr)) + 0.5) / sr
    zeros, const, tone = np.zeros(int(sr)), np.full(int(sr), 0.3), 0.3 * np.sin(2 * np.pi * 200 * t)
    print("1. harmonicity (dB): distinct values over all frames")
    for m, ppw in (("ac", 4.5), ("cc", 1.0)):
        for name, x in (("silence", zeros), ("constant 0.3", const), ("200 Hz tone", tone)):
            v = call(parselmouth.Sound(x, sr), f"To Harmonicity ({m})", 0.01, 75, 0.1, ppw).values[0]
            u = np.unique(np.round(v, 6))
            shown = ", ".join(f"{a:g}" for a in u[:4]) + (" ..." if len(u) > 4 else "")
            print(f"   {m} {name:13s}: {len(u)} distinct: {shown}   (min {v.min():g}, max {v.max():g})")
    print("2. intensity of silence (dB):",
          np.unique(call(parselmouth.Sound(zeros, sr), "To Intensity", 100, 0, "yes").values[0]))
    print("3. intensity reference, from sines (middle frame):")
    for amp in (1e-4, 1e-2, 0.5):
        x = amp * np.sin(2 * np.pi * 1000 * t)
        it = call(parselmouth.Sound(x, sr), "To Intensity", 100, 0, "yes")
        db = it.values[0][it.nx // 2]
        print(f"   amplitude {amp:g}: {db:.6f} dB -> reference mean square {amp * amp / 2 / 10 ** (db / 10):.6e}")
    rng = np.random.default_rng(3)
    print("4. formants of a sound sampled below twice the ceiling (noise through three resonances)")
    for low, ceiling in ((8000.0, 5500.0), (10000.0, 5500.0), (8000.0, 5000.0)):
        n = int(low)
        x = rng.standard_normal(n)
        for fc, bw in ((700.0, 80.0), (1800.0, 120.0), (2900.0, 160.0)):
            r = np.exp(-np.pi * bw / low)
            a1, a2 = -2 * r * np.cos(2 * np.pi * fc / low), r * r
            y = np.zeros(n)
            for i in range(n):
                y[i] = x[i] - a1 * (y[i - 1] if i > 0 else 0) - a2 * (y[i - 2] if i > 1 else 0)
            x = y / np.max(np.abs(y))
        s = parselmouth.Sound(x, low)
        direct = formants(s, ceiling)
        up = formants(call(s, "Resample", 2 * ceiling, 50), ceiling)
        own = formants(s, low / 2)
        same = direct.shape == up.shape
        d_up = np.nanmax(np.abs(direct - up)) if same else float("nan")
        d_own = np.nanmax(np.abs(direct[:, 0] - own[:len(direct), 0])) if len(own) >= len(direct) else float("nan")
        print(f"   {low:g} Hz sound, ceiling {ceiling:g}: frames {len(direct)} vs {len(up)} after Resample; "
              f"max |difference| {d_up:.2e} Hz; against analyzing at its own rate {d_own:.1f} Hz")
    print("5. depth of the resampling inside To Formant (16 kHz noise, ceiling 5500): max |F1..F3 difference|")
    x = rng.standard_normal(16000) * 0.1
    s = parselmouth.Sound(x, 16000.0)
    direct = formants(s, 5500.0)
    rows = []
    for depth in list(range(1, 101)):
        other = formants(call(s, "Resample", 11000, depth), 5500.0)
        d = np.nanmax(np.abs(direct - other)) if other.shape == direct.shape else float("inf")
        rows.append((d, depth))
    rows.sort()
    print("   best depths:", ", ".join(f"{k} ({d:.1e} Hz)" for d, k in rows[:4]))


if __name__ == "__main__":
    main()
