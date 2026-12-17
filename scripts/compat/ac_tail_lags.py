"""Black-box (compat AC): how does Praat's AC eq. 22 treat lags past the usable r?
Variants: clamp (current: repeat normalized_correlation[last]), zero past len-1, zero past half window."""
import sys, glob, os, numpy as np, parselmouth
from parselmouth.praat import call
sys.path.insert(0, "src")
from praatfan import pitch as P
from praatfan.sound import Sound as PS
orig = P._sinc_eq22
MODE = {"m": "clamp"}
def variant(r, x, depth=P.COMPAT_SINC_DEPTH, mirror=True):
    if not mirror or MODE["m"] == "clamp":
        return orig(r, x, depth, mirror)
    lim = len(r) - 1 if MODE["m"] == "zero_end" else (len(r) - 1) // 2
    i0 = int(np.floor(x)); fraction_left = x - i0
    i = np.arange(i0 - depth + 1, i0 + depth + 1)
    a = np.abs(i)
    v = np.where(a <= lim, r[np.minimum(a, len(r) - 1)], 0.0)
    phi = x - i
    den = np.where(i <= i0, fraction_left + depth, (1.0 - fraction_left) + depth)
    return float(np.sum(v * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))
P._sinc_eq22 = variant
files = sorted(glob.glob(os.path.expanduser("~/local/scr/praatfan-compat/dev/timit_*.wav")))[:12]
for sr_target, floor in [(8000, 250), (16000, 150), (16000, 200)]:
    for mode in ["clamp", "zero_end", "zero_half"]:
        MODE["m"] = mode
        dfs = []; vmis = 0; n = 0
        for f in files:
            ps = parselmouth.Sound(f)
            if ps.sampling_frequency != sr_target:
                ps = call(ps, "Resample", sr_target, 50)
            x = ps.values[0].astype(np.float64)
            pp = call(ps, "To Pitch (ac)", 0, floor, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
            ours = PS(x, sr_target).to_pitch(time_step=0, pitch_floor=floor, pitch_ceiling=600, method="ac", compat=True)
            f0 = np.asarray(ours.values())
            nf = call(pp, "Get number of frames")
            ref = np.array([call(pp, "Get value in frame", i + 1, "Hertz") for i in range(nf)])
            m = min(len(ref), len(f0)); a = np.nan_to_num(ref[:m]); b = np.nan_to_num(f0[:m])
            both = (a > 0) & (b > 0)
            vmis += int(((a > 0) != (b > 0)).sum()); n += m
            dfs.extend(np.abs(a[both] - b[both]))
        d = np.array(dfs)
        print(f"sr={sr_target} floor={floor} {mode:9s} frames={n} voicing_mis={vmis} |dF| median={np.median(d):.2e} p99={np.percentile(d,99):.3f} max={d.max():.2f}", flush=True)
