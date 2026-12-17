"""Formant compat: which floating-point arrangement of the frame index
reproduces Praat at exact-integer frame positions (compat-findings.md,
"Formant", "Frame times and ties"). For tie frames, Praat's own resampled
sound decides between the two candidate starts; the index formulas are then
scored on Praat's exact frame times and x1.
    python scripts/compat/fmt_tie_index.py timit_FADG0_SI1279.wav
"""
import os, sys, numpy as np, parselmouth
from parselmouth.praat import call
sys.path.insert(0,"src")
import praatfan.formant as F
ROOT=os.path.expanduser("~/local/scr/praatfan-compat")
name=sys.argv[1]
P=dict(np.load(os.path.join(ROOT,"praat",name[:-4]+".npz")))
s=parselmouth.Sound(ROOT+"/dev/"+name)
r=call(s,"Resample",11000,50); y=r.values[0]; sr=11000.0
x1=r.x1; dx=r.dx
alpha=np.exp(-2*np.pi*50/sr); pe=np.empty(len(y)); pe[0]=y[0]; pe[1:]=y[1:]-alpha*y[:-1]
n=550; win=F._gaussian_window_compat(n); hw=n//2
def f123(a0):
    if a0<0 or a0+n>len(pe): return None
    pts=F._roots_to_formants(F._lpc_roots(F._burg_lpc(pe[a0:a0+n]*win,10)),sr,min_freq=50.0,max_freq=5450.0)[:5]
    return [p.frequency for p in pts[:3]]
truth={}
T=P["fmt_t"]
for i,t in enumerate(T):
    pos=(t-x1)*sr
    if abs(pos-round(pos))>1e-6: continue
    k=int(round(pos)); res=[]
    for kk in (k-1,k):
        g=f123(kk-hw+1)
        if g is None: break
        res.append(np.nanmax(np.abs(np.array(g[:3])-np.array([P[f"fmt_F{j}"][i] for j in (1,2,3)]))))
    if len(res)==2 and min(res)<1e-3 and max(res)>1e-3:
        truth[i]=(k-1) if res[0]<res[1] else k
print(name,"tie frames resolved:",len(truth), "x1",repr(x1),"dx",repr(dx))
forms={
 "floor((t-x1)*sr)": lambda t: np.floor((t-x1)*sr),
 "floor((t-x1)/dx)": lambda t: np.floor((t-x1)/dx),
 "floor(t/dx - x1/dx)": lambda t: np.floor(t/dx-x1/dx),
 "floor((t-x1)/dx+1)-1": lambda t: np.floor((t-x1)/dx+1.0)-1,
 "floor(t*sr - x1*sr)": lambda t: np.floor(t*sr-x1*sr),
 "ceil((t-x1)/dx-0.5)...": lambda t: np.ceil((t-x1)/dx)-1,
}
for nm,fn in forms.items():
    ok=sum(int(fn(T[i]))==k for i,k in truth.items())
    print(f"  {nm:28s} {ok}/{len(truth)}")
