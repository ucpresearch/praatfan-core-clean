"""Is Praat's sinc refinement more *accurate*, not just closer to Praat?
Signals with a known F0, analysed with compat off (parabola) and on (sinc).
Pulse trains follow Boersma (1993) eq. 32 (band-limited pulses + white
noise); sines follow eq. 31. Reports |F0 error| on voiced frames.
    PYTHONPATH=src python scripts/compat/synthetic_truth.py"""
import numpy as np
from praatfan.sound import Sound
import praatfan.pitch as P

SR, DUR = 16000.0, 1.0
rng = np.random.default_rng(7)


def pulse_train(f0, snr):
    t = np.arange(int(SR * DUR)) / SR
    x = np.zeros_like(t)
    for m in range(-5, int(DUR * f0) + 6):
        x += np.sinc(SR * (t - m / f0 - 0.1234 / f0))  # band-limited pulse
    x *= np.sqrt(SR / f0) / np.sqrt(1 - f0 / SR) / np.sqrt(SR / f0)
    x /= np.max(np.abs(x))
    return x + 10 ** (-snr / 20) * rng.standard_normal(len(t)) * np.std(x)


def sine(f0, snr):
    t = np.arange(int(SR * DUR)) / SR
    x = np.sin(2 * np.pi * f0 * t + 0.3)
    return x + 10 ** (-snr / 20) * rng.standard_normal(len(t)) * np.std(x)


print(f"{'signal':8s} {'F0':>6s} {'SNR':>4s} {'method':6s} | median |dF0| Hz: parabola   sinc    ratio")
for kind, gen in (("pulses", pulse_train), ("sine", sine)):
    for f0 in (100.3, 187.7, 311.1, 470.9):
        for snr in (40, 10):
            x = gen(f0, snr)
            for m in ("ac", "cc"):
                err = {}
                for compat in (False, True):
                    p = P.sound_to_pitch(Sound(x, SR), method=m, compat=compat)
                    v = np.array([fr.frequency for fr in p.frames])
                    v = v[v > 0][3:-3]
                    err[compat] = np.median(np.abs(v - f0)) if len(v) else np.nan
                print(f"{kind:8s} {f0:6.1f} {snr:4d} {m:6s} | {err[False]:12.2e} {err[True]:9.2e} {err[False] / err[True]:7.1f}x")
