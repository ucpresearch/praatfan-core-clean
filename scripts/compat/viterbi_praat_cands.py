"""Stage 3: Praat's own candidates and intensities through our path finder
(eq. 23 unvoiced strength, eq. 24 octave cost, eq. 27 transitions). If this
reproduces Praat's selected F0, the path finder agrees and differences are
upstream."""
import os, sys, glob
import numpy as np
import parselmouth
from parselmouth.praat import call
import praatfan.pitch as P

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
m = sys.argv[1]
VT, ST, OC, OJ, VU, CEIL = 0.45, 0.03, 0.01, 0.35, 0.14, 600.0
drop_above = "keep_above" not in sys.argv
files = sorted(glob.glob(ROOT + "/dev/*.wav"))
tot = vo = av = bv = fd = 0
for f in files:
    pp = call(parselmouth.Sound(f), f"To Pitch ({m})", 0, 75, 15, "no", ST, VT, OC, OJ, VU, CEIL)
    frames = []
    for i in range(1, pp.n_frames + 1):
        pf = pp.get_frame(i)
        li = pf.intensity
        cands = [P.PitchCandidate(0.0, VT + max(0.0, 2.0 - li * (1.0 + VT) / ST))]
        for c in pf.candidates:
            if c.frequency > 0 and (c.frequency <= CEIL or not drop_above):
                cands.append(P.PitchCandidate(c.frequency, c.strength - OC * np.log2(CEIL / c.frequency)))
        cands.sort(key=lambda c: -c.strength)
        frames.append(P.PitchFrame(pp.xs()[i - 1], cands, li))
    P._viterbi_path(frames, pp.time_step, OJ, VU)
    ours = np.array([fr.frequency for fr in frames])
    ref = np.nan_to_num(pp.selected_array["frequency"])
    tot += len(ref)
    vo += int(np.sum((ours > 0) != (ref > 0)))
    av += int(np.sum((ours > 0) & (ref == 0))); bv += int(np.sum((ours == 0) & (ref > 0)))
    both = (ours > 0) & (ref > 0)
    fd += int(np.sum(np.abs(ours[both] - ref[both]) > 1e-6))
print(f"{m} {'drop' if drop_above else 'keep'}-above-ceiling: frames {tot} voicing differs {vo} (ours-only {av}, Praat-only {bv}); voiced, different candidate {fd}")
