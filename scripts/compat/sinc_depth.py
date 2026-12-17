"""The depth of the eq. 22 sinc interpolation in pitch analysis, read from
Praat (docs/compat-findings.md, "S: sinc refinement" and "The sinc depth,
swept").

Boersma (1993) eq. 22 refines a correlation peak with a windowed sinc over
N samples on each side; the paper leaves N open. The script runs compat
pitch analysis (AC and CC) with every depth in DEPTHS and compares the
strongest candidate of each frame, frequency and strength, with Praat's
(frames where both picked the same peak).
Signals: harmonic complexes whose period is not a whole number of samples,
with noise, so that the refined position and height depend on the depth.

    python scripts/compat/sinc_depth.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

import praatfan.pitch as pitch_module
from praatfan.sound import Sound

DEPTHS = (1, 2, 5, 10, 20, 30, 40, 50, 60, 65, 68, 69, 70, 71, 72, 75, 80, 100, 150, 300)


def signals():
    rng = np.random.default_rng(20261217)
    for sr, f0 in ((16000.0, 103.7), (16000.0, 211.3), (22050.0, 137.9), (11025.0, 96.1), (8000.0, 181.7)):
        t = np.arange(int(0.6 * sr)) / sr
        phase = 2 * np.pi * (f0 * t + 4.0 * np.sin(2 * np.pi * 3.1 * t))
        x = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.1 + 0.01 * rng.standard_normal(len(t))
        yield sr, f0, x


def set_depth(depth):
    pitch_module.COMPAT_SINC_DEPTH = depth
    defaults = list(pitch_module._sinc_eq22.__defaults__)
    defaults[0] = depth
    pitch_module._sinc_eq22.__defaults__ = tuple(defaults)


def best(frame_candidates):
    """(frequency, strength) of the strongest voiced candidate, or None"""
    voiced = [(c[1], c[0]) for c in frame_candidates if c[0] > 0]
    return max(voiced) if voiced else None


def main():
    reference = {}
    for method in ("ac", "cc"):
        for sr, f0, x in signals():
            pit = call(parselmouth.Sound(x, sr), f"To Pitch ({method})", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
            reference[method, sr, f0] = [best([(c.frequency, c.strength) for c in pit.get_frame(i).candidates])
                                         for i in range(1, pit.n_frames + 1)]
    for method in ("ac", "cc"):
        print(f"== To Pitch ({method}) ==")
        print(f"  {'depth':>5}  {'median |dF| Hz':>15}  {'max |dF| Hz':>12}  {'median |dr|':>12}  {'max |dr|':>10}  frames")
        rows = []
        for depth in DEPTHS:
            set_depth(depth)
            d_f, d_r = [], []
            for sr, f0, x in signals():
                ours = pitch_module.sound_to_pitch(Sound(x, sr), 0.0, 75.0, 600.0, method=method, compat=True)
                theirs = reference[method, sr, f0]
                assert ours.n_frames == len(theirs)
                for frame, ref in zip(ours.frames, theirs):
                    mine = best([(c.frequency, c.strength) for c in frame.candidates])
                    if mine is None or ref is None or abs(mine[1] / ref[1] - 1) > 0.02:
                        continue    # unvoiced, or the two picked different peaks
                    d_r.append(abs(mine[0] - ref[0])); d_f.append(abs(mine[1] - ref[1]))
            rows.append((np.median(d_f), depth))
            print(f"  {depth:>5}  {np.median(d_f):>15.3e}  {np.max(d_f):>12.3e}  {np.median(d_r):>12.3e}  {np.max(d_r):>10.3e}  {len(d_f)}")
        rows.sort()
        print(f"  closest in frequency: depth {rows[0][1]} (median {rows[0][0]:.3e} Hz); next: depth {rows[1][1]} ({rows[1][0]:.3e} Hz)")
    set_depth(70)


if __name__ == "__main__":
    main()
