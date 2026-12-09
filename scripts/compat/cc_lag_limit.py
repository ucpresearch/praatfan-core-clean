"""Pitch CC: the last lag at which Praat counts a peak (compat-findings.md,
"Pitch (CC)", "The lag limit").

A pure tone of integer period m (samples) is analysed by "To Pitch (cc)";
Praat lists a candidate at sr/m in mid-file frames only while m <= M. The
script finds M for many sample rates and floors. Result (2026-12-09, all 42
settings incl. the ones in the document): M is the largest odd number
<= floor(sr/floor) - 3.
"""
import numpy as np, parselmouth, math, sys
from parselmouth.praat import call
from multiprocessing import Pool
def found(sr, floor, period):
    n=int(sr*0.6); t=np.arange(n); x=np.cos(2*np.pi*t/period)
    p=call(parselmouth.Sound(x,sr),"To Pitch (cc)",0,floor,15,"no",0.03,0.45,0.01,0.35,0.14,600)
    k=p.n_frames//2
    return all(any(abs(c.frequency-sr/period)<0.01*sr/period for c in p.get_frame(j+1).candidates) for j in (k,k+1,k+2))
def M(args):
    sr,floor=args
    Pf=sr/floor; m=int(Pf)+1
    while m>0 and not found(sr,floor,m): m-=1
    return sr,floor,Pf,m
jobs = ([(16000, f) for f in np.arange(70, 81, 0.5)]
        + [(11025, f) for f in (75, 77, 79, 81, 83, 85)]
        + [(22050, f) for f in (70, 72, 74, 76, 78, 80)]
        + [(16000, 60), (8000, 70), (44100, 100)])
if __name__ == "__main__":
    with Pool(12) as p:
        bad = 0
        for sr, floor, Pf, m in p.map(M, jobs):
            rule = math.floor(Pf) - 3
            rule -= (rule % 2 == 0)
            bad += m != rule
            print(f"{sr} {floor:5.1f} sr/floor {Pf:8.3f} M {m} rule {rule}")
        print("settings where the rule fails:", bad)
