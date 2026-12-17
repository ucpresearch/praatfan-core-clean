"""Rules for pitch candidates, read from the candidate lists Praat stores in
each Pitch frame (docs/compat-findings.md, "Candidate rules, read from
Praat"). No analysis of ours is involved in parts 1 to 4; part 5 runs
Praat's own candidates through the path finder of Boersma (1993) eq. 27.

  1. the weakest voiced candidate Praat keeps, as a fraction of the
     voicing threshold;
  2. the shortest lag a candidate can have (rate / highest frequency);
  3. whether candidates above the pitch ceiling are stored, and whether
     one is ever selected;
  4. how many candidates a frame can hold, against generated forms in the
     "Max. number of candidates" setting n, the floor and the ceiling;
  5. where the octave cost of eq. 24 is anchored: with strength
     r - OctaveCost * log2(A / f), which A reproduces Praat's selection.

    python scripts/compat/candidate_rules.py
"""
import math

import numpy as np
import parselmouth
from parselmouth.praat import call

import praatfan.pitch as P


def voiced_like(sr, seconds, seed):
    """A gliding harmonic complex whose level and added noise both drift,
    so that many frames sit near the voicing decision."""
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = 90 + 180 * (0.5 + 0.5 * np.sin(2 * np.pi * (0.7 + 0.2 * seed) * t + seed))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 9))
    env = np.clip(np.sin(2 * np.pi * 1.3 * t + 0.4 * seed), 0, None) ** 2
    noise = rng.standard_normal(n) * (0.05 + 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.9 * t + 2 * seed)))
    y = env * x + 0.3 * noise
    return 0.5 * y / np.max(np.abs(y))


def pitch(x, sr, method, floor=75.0, n=15, st=0.03, vt=0.45, oc=0.01, oj=0.35, vu=0.14, ceiling=600.0):
    return call(parselmouth.Sound(x, sr), f"To Pitch ({method})", 0, floor, n, "no", st, vt, oc, oj, vu, ceiling)


def lists(pit):
    out = []
    for i in range(1, pit.n_frames + 1):
        fr = pit.get_frame(i)
        out.append((fr.intensity, [(c.frequency, c.strength) for c in fr.candidates]))
    return out


def main():
    sounds = [(sr, voiced_like(sr, 3.0, seed)) for seed, sr in enumerate((16000.0, 22050.0, 8000.0, 16000.0))]
    for method in ("ac", "cc"):
        print(f"== To Pitch ({method}) ==")

        print("  1. weakest voiced candidate kept / voicing threshold (and how many candidates in all)")
        for vt in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
            s = np.array([st for sr, x in sounds for _, cs in lists(pitch(x, sr, method, vt=vt)) for f, st in cs if f > 0])
            below = {k: int(np.sum(s < k * vt)) for k in (1 / 4, 1 / 3, 1 / 2, 2 / 3, 1.0)}
            print(f"     threshold {vt:4.2f}: weakest {s.min() / vt:.4f} of it, {len(s):6d} candidates; below "
                  + ", ".join(f"{k:.2f}: {v}" for k, v in below.items()))

        print("  2./3. shortest lag, candidates above the ceiling, and selected values above it")
        for sr, x in sounds[:3]:
            for ceiling in (300.0, 600.0):
                pit = pitch(x, sr, method, vt=0.1, ceiling=ceiling)
                f = np.array([f for _, cs in lists(pit) for f, _ in cs if f > 0])
                sel = np.nan_to_num(pit.selected_array["frequency"])
                print(f"     rate {sr:g}, ceiling {ceiling:g}: highest candidate {f.max():9.2f} Hz = rate / {sr / f.max():.3f}; "
                      f"{int(np.sum(f > ceiling)):5d} of {len(f)} above the ceiling; selected above it: {int(np.sum(sel > ceiling))}")

        print("  4. most candidates in one frame (white noise, threshold 0.01), against generated forms")
        rng = np.random.default_rng(7)
        noise = 0.1 * rng.standard_normal(24000)
        forms = {
            "n": lambda n, r: n,
            "n - 1": lambda n, r: n - 1,
            "n + 1": lambda n, r: n + 1,
            "max(n, floor(ceiling/floor))": lambda n, r: max(n, math.floor(r)),
            "max(n, ceil(ceiling/floor))": lambda n, r: max(n, math.ceil(r)),
            "max(n, round(ceiling/floor))": lambda n, r: max(n, math.floor(r + 0.5)),
            "max(n, floor(ceiling/floor) + 1)": lambda n, r: max(n, math.floor(r) + 1),
            "max(n, floor(ceiling/floor) - 1)": lambda n, r: max(n, math.floor(r) - 1),
            "n + floor(ceiling/floor)": lambda n, r: n + math.floor(r),
            "max(n, floor(ceiling/floor) / 2)": lambda n, r: max(n, math.floor(r) // 2),
        }
        cases = []
        for floor, ceiling in ((75.0, 600.0), (75.0, 1900.0), (60.0, 1000.0), (100.0, 2050.0), (40.0, 700.0), (75.0, 1330.0)):
            for n in (2, 3, 5, 10, 15, 20, 30):
                most = max(len(cs) for _, cs in lists(pitch(noise, 16000.0, method, floor=floor, n=n, vt=0.01, ceiling=ceiling)))
                cases.append((n, ceiling / floor, most))
        print("     observed (n, ceiling/floor -> most): " + ", ".join(f"({n}, {r:.2f} -> {m})" for n, r, m in cases[:14]) + " ...")
        scored = sorted(((sum(int(f(n, r) == m) for n, r, m in cases), name) for name, f in forms.items()), reverse=True)
        for hits, name in scored[:4]:
            print(f"     {hits:2d}/{len(cases)}  {name}")

        print("  5. octave-cost anchor A: Praat's candidates through the eq. 27 path finder")
        settings = [(75.0, 600.0, 0.01), (75.0, 600.0, 0.1), (100.0, 400.0, 0.05), (60.0, 800.0, 0.2)]
        anchors = {
            "ceiling": lambda fl, ce, sr: ce,
            "floor (eq. 24 as printed)": lambda fl, ce, sr: fl,
            "Nyquist": lambda fl, ce, sr: sr / 2,
            "rate": lambda fl, ce, sr: sr,
            "2 x ceiling": lambda fl, ce, sr: 2 * ce,
            "ceiling / 2": lambda fl, ce, sr: ce / 2,
            "sqrt(floor x ceiling)": lambda fl, ce, sr: math.sqrt(fl * ce),
            "no octave term": None,
        }
        vt, st, oj, vu = 0.45, 0.03, 0.35, 0.14
        rows = []
        for name, anchor in anchors.items():
            frames_total = voicing = other = 0
            for floor, ceiling, oc in settings:
                for sr, x in sounds:
                    pit = pitch(x, sr, method, floor=floor, vt=vt, st=st, oc=oc, oj=oj, vu=vu, ceiling=ceiling)
                    frames = []
                    for (li, cs), t in zip(lists(pit), pit.xs()):
                        cands = [P.PitchCandidate(0.0, vt + max(0.0, 2.0 - li * (1.0 + vt) / st))]
                        for f, s in cs:
                            if 0 < f <= ceiling:
                                bonus = 0.0 if anchor is None else -oc * math.log2(anchor(floor, ceiling, sr) / f)
                                cands.append(P.PitchCandidate(f, s + bonus))
                        cands.sort(key=lambda c: -c.strength)
                        frames.append(P.PitchFrame(t, cands, li))
                    P._viterbi_path(frames, pit.time_step, oj, vu)
                    ours = np.array([fr.frequency for fr in frames])
                    ref = np.nan_to_num(pit.selected_array["frequency"])
                    frames_total += len(ref)
                    voicing += int(np.sum((ours > 0) != (ref > 0)))
                    both = (ours > 0) & (ref > 0)
                    other += int(np.sum(np.abs(ours[both] - ref[both]) > 1e-6))
            rows.append((voicing + other, voicing, other, name, frames_total))
        rows.sort()
        for _, voicing, other, name, total in rows:
            print(f"     {name:26s}: voicing differs {voicing:5d}, other candidate chosen {other:5d}  (of {total} frames)")


if __name__ == "__main__":
    main()
