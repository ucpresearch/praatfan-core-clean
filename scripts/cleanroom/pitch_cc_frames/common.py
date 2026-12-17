"""Shared helpers. Only numpy + parselmouth."""
import numpy as np
import parselmouth
from parselmouth.praat import call

def mk(x, sr):
    return parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))

def pitch_cc(x, sr, floor, ceiling, time_step=0.0, maxc=15, va=False, sil=0.0, vt=0.0,
             oc=0.0, ojc=0.0, vuv=0.0):
    return call(mk(x, sr), "To Pitch (cc)", time_step, floor, maxc, va, sil, vt, oc, ojc, vuv, ceiling)

def frames(p):
    """list of (time, intensity, [(freq,strength),...])"""
    out = []
    for i in range(p.get_number_of_frames()):
        f = p.get_frame(i + 1)
        c = [(float(k.frequency), float(k.strength)) for k in f.candidates]
        out.append((p.get_time_from_frame_number(i + 1), float(f.intensity), c))
    return out

def sig(fr):
    """flat array signature of one frame for change detection"""
    t, inten, c = fr
    return np.array([inten] + [v for fc in c for v in fc])
