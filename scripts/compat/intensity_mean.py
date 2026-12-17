"""Which mean "Subtract mean" removes in To Intensity, read from Praat
(docs/compat-findings.md, "Intensity: which mean is subtracted").

The manual says the mean is subtracted first; it does not say whether the
mean is the plain average of the frame or the window-weighted one. One
unit sample in silence tells them apart without knowing the window. With
no subtraction a frame's energy is E0 = w_d / sum(w), the relative weight
at the unit sample's offset d. With subtraction:

  plain mean 1/N:           E = E0 (1 - 1/N)^2 + (1 - E0) / N^2
  weighted mean w_d/sum(w): E = E0 (1 - E0)

Near the window's edge E0 goes to zero, so the first form stays near
1/N^2 and the second vanishes. N is the number of frames the unit sample
reaches at a time step of one sample.

    python scripts/compat/intensity_mean.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

REFERENCE = 4e-10


def energies(x, sr, floor, subtract):
    it = call(parselmouth.Sound(x, sr), "To Intensity", floor, 1.0 / sr, "yes" if subtract else "no")
    return it.xs(), 10 ** (it.values[0] / 10) * REFERENCE


def main():
    for sr, floor in ((16000.0, 100.0), (22050.0, 77.0), (8000.0, 131.0)):
        n = int(sr * 0.5)
        x = np.zeros(n)
        p = n // 2 + 1
        x[p] = 1.0
        ts, e0 = energies(x, sr, floor, False)
        _, e1 = energies(x, sr, floor, True)
        on = e0 > 1e-29                                 # silence is reported as -300 dB
        count = int(on.sum())
        d = (p - (ts * sr - 0.5))[on]
        e0, e1 = e0[on], e1[on]
        plain = e0 * (1 - 1 / count) ** 2 + (1 - e0) / count ** 2
        weighted = e0 * (1 - e0)
        print(f"rate {sr:g}, floor {floor:g}: the unit sample reaches {count} frames; sum of relative weights {e0.sum():.6f}")
        print("   offset   no subtraction   subtracted     plain mean     weighted mean")
        order = np.argsort(d)
        for k in (0, 1, 3, count // 8, count // 4, count // 2):
            i = order[k]
            print(f"   {d[i]:+7.1f}   {e0[i]:.6e}   {e1[i]:.6e}   {plain[i]:.6e}   {weighted[i]:.6e}")
        rel = lambda model: float(np.max(np.abs(model - e1) / e1))
        print(f"   largest relative difference over all {count} frames: plain mean {rel(plain):.2e}, "
              f"weighted mean {rel(weighted):.2e}")


if __name__ == "__main__":
    main()
