"""How stable are voicing decisions when part of a recording is left out,
for different choices of the silence reference? (docs/compat-findings.md,
"The silence reference: stability under leaving out part of a file";
docs/provenance.md, the 99.99th-percentile row.)

Boersma's (1993) eq. 23 compares each frame's local peak with one global
value for the whole sound. Praat's output follows the absolute maximum;
praatfan's default uses the 99.99th percentile of |x|. A global value makes
every frame depend on the rest of the file. This script measures how much:

  for each recording and each statistic S
    reference = S(|x|) over the whole file      -> voicing per frame
    20 times: leave out a random 10 % of the file (one-second blocks),
              reference = S(|x|) over what is left
              -> voicing per frame, compared on the frames that are left

The analysis itself always runs on the whole file with an explicit
reference, so nothing else changes between the runs. Reported per
statistic: how far the reference moves, and how many frames change their
voicing decision or their F0 by more than 1 %.

"Rule acts on" is the number of frames whose voicing the silence rule
decides at all with that statistic (against a run with the rule switched
off): a statistic that never acts is trivially stable.

No audio is in the repository. Give long recordings as arguments (mono, or
the first channel is taken unless "path:2" names the second):

    python scripts/compat/silence_reference_stability.py FILE [FILE ...]
"""
import sys

import numpy as np
import soundfile as sf

import praatfan_rust

STATISTICS = {
    "maximum": lambda a: a[-1],
    "99.999th pct": lambda a: a[int((len(a) - 1) * 0.99999)],
    "99.99th pct": lambda a: a[int((len(a) - 1) * 0.9999)],
    "99.9th pct": lambda a: a[int((len(a) - 1) * 0.999)],
    "99th pct": lambda a: a[int((len(a) - 1) * 0.99)],
    "95th pct": lambda a: a[int((len(a) - 1) * 0.95)],
}
REPLICATES = 20
LEFT_OUT = 0.10


def load(spec):
    path, _, channel = spec.partition(":")
    data, sr = sf.read(path, always_2d=True)
    return data[:, int(channel) - 1 if channel else 0].astype(np.float64), float(sr)


def analyze(sound, reference, method, cache):
    key = (method, float(reference))
    if key not in cache:
        run = sound.to_pitch_ac_referenced if method == "ac" else sound.to_pitch_cc_referenced
        pitch = run(reference_peak=float(reference))
        f0 = np.asarray(pitch.values(), dtype=float)
        cache[key] = (np.asarray(pitch.xs(), dtype=float), np.where(np.isfinite(f0), f0, 0.0))
    return cache[key]


def main(specs):
    rng = np.random.default_rng(20261217)
    totals = {(m, s): [] for m in ("ac", "cc") for s in STATISTICS}
    for spec in specs:
        x, sr = load(spec)
        name = spec.rsplit("/", 1)[-1]
        n = len(x)
        magnitude = np.abs(x)
        block = int(sr)
        n_blocks = n // block
        sound = praatfan_rust.Sound(x, sr)
        cache = {}
        whole = np.sort(magnitude)
        drops = [rng.choice(n_blocks, size=int(round(LEFT_OUT * n_blocks)), replace=False) for _ in range(REPLICATES)]
        print(f"== {name}: {n / sr:.0f} s at {sr:.0f} Hz ==")
        print(f"  {'statistic':<13} {'method':<3} {'reference moves (max)':>22} {'rule acts on / 10,000':>22} {'voicing flips / 10,000 frames':>32} {'F0 moves > 1 % / 10,000':>26}")
        for label, statistic in STATISTICS.items():
            full_reference = statistic(whole)
            references, kept_masks = [], []
            for drop in drops:
                keep = np.ones(n, dtype=bool)
                for b in drop:
                    keep[b * block:(b + 1) * block] = False
                references.append(statistic(np.sort(magnitude[keep])))
                kept_masks.append(keep)
            moved = max(abs(r / full_reference - 1) for r in references)
            for method in ("ac", "cc"):
                times, base = analyze(sound, full_reference, method, cache)
                _, rule_off = analyze(sound, 1e-12, method, cache)
                acts = 1e4 * np.mean((base > 0) != (rule_off > 0))
                index = np.minimum((times * sr).astype(int), n - 1)
                flips, shifts = [], []
                for reference, keep in zip(references, kept_masks):
                    _, f0 = analyze(sound, reference, method, cache)
                    frames = keep[index]
                    flips.append(1e4 * np.sum(((f0 > 0) != (base > 0)) & frames) / np.sum(frames))
                    both = (f0 > 0) & (base > 0) & frames
                    shifts.append(1e4 * np.sum(np.abs(f0[both] / base[both] - 1) > 0.01) / np.sum(frames))
                totals[method, label].append((np.mean(flips), np.max(flips), np.mean(shifts), acts))
                print(f"  {label:<13} {method:<3} {100 * moved:>20.1f} % {acts:>22.1f} "
                      f"{'mean %.1f, worst %.1f' % (np.mean(flips), np.max(flips)):>32} {'mean %.1f' % np.mean(shifts):>26}")
    print(f"== all {len(specs)} recordings ==")
    print(f"  {'statistic':<13} {'method':<3} {'rule acts on / 10,000':>22} {'voicing flips / 10,000 frames':>40} {'F0 moves > 1 % / 10,000':>26}")
    for (method, label), rows in totals.items():
        rows = np.array(rows)
        print(f"  {label:<13} {method:<3} {rows[:, 3].mean():>22.1f} "
              f"{'mean %.1f, worst replicate %.1f' % (rows[:, 0].mean(), rows[:, 1].max()):>40} {'mean %.1f' % rows[:, 2].mean():>26}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
