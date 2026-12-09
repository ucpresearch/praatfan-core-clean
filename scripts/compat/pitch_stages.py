"""Pitch candidates against Praat's own frames (parselmouth exposes each
frame's intensity and candidates), using an arms.py flag set.
    python scripts/compat/pitch_stages.py ac|cc FLAGS [ONLY-substring]"""
import os, sys, glob, importlib.util
import numpy as np
import parselmouth
from parselmouth.praat import call

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("arms", os.path.join(HERE, "arms.py"))
arms = importlib.util.module_from_spec(spec); spec.loader.exec_module(arms)
P = arms._P
ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
m, flags = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(ROOT + "/dev/*.wav"))
if len(sys.argv) > 3:
    files = [f for f in files if sys.argv[3] in f]
COMPAT = flags == "compat"
arms.FLAGS = "" if COMPAT else flags
if not COMPAT:
  P._find_autocorrelation_peaks, P._find_cc_peaks = (arms._eq22_ac if "E" in flags else arms._sinc_ac), arms._sinc_cc
if "E" in flags and not COMPAT:
    P._compute_autocorrelation = arms._acorr_stash
shift = arms.OC * np.log2(arms.CEIL / arms.FLOOR) if "O" in flags else 0.0

dI, missing, extra, dF, dS, worst = [], 0, 0, [], [], []
for f in files:
    snd = parselmouth.Sound(f)
    pp = call(snd, f"To Pitch ({m})", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    ours = arms._snd(f)
    kw = {"reference_peak": float(np.max(np.abs(ours.samples)))} if "M" in flags else {}
    op = P.sound_to_pitch(ours, method=m, compat=True) if COMPAT else P.sound_to_pitch(ours, method=m, **kw)
    for i, fr in enumerate(op.frames):
        pf = pp.get_frame(i + 1)
        dI.append(fr.intensity - pf.intensity)
        pc = sorted((c.frequency, c.strength) for c in pf.candidates if 0 < c.frequency <= 600)
        oc = sorted((c.frequency, c.strength + (0.0 if COMPAT else arms.OC * np.log2(arms.FLOOR / c.frequency) + shift))
                    for c in fr.candidates if c.frequency > 0)
        used = set()
        for F, S in pc:
            j = min(range(len(oc)), key=lambda k: abs(oc[k][0] - F), default=None)
            if j is not None and abs(oc[j][0] - F) < 0.03 * F and j not in used:
                used.add(j); dF.append(oc[j][0] - F); dS.append(oc[j][1] - S)
                worst.append((abs(oc[j][0] - F), os.path.basename(f)[:16], i, F, S, oc[j][0], oc[j][1]))
            else:
                missing += 1
        extra += len(oc) - len(used)
dI, dF, dS = map(np.array, (dI, dF, dS))
print(f"{m} {flags}: frames {len(dI)}")
print(f"  intensity  ours-Praat: med|.| {np.median(np.abs(dI)):.2e} p99 {np.percentile(np.abs(dI),99):.2e} max {np.max(np.abs(dI)):.2e}")
print(f"  Praat cands (<=ceiling) we lack: {missing}; ours unmatched: {extra}; matched {len(dF)}")
print(f"  matched |dF| med {np.median(np.abs(dF)):.2e} p90 {np.percentile(np.abs(dF),90):.2e} p99 {np.percentile(np.abs(dF),99):.2e} max {np.max(np.abs(dF)):.3f}")
print(f"  matched dS  med|.| {np.median(np.abs(dS)):.2e} p90 {np.percentile(np.abs(dS),90):.2e} p99 {np.percentile(np.abs(dS),99):.2e} mean {dS.mean():+.2e}")
for w in sorted(worst)[-6:]:
    print("  worst", w)
