"""Formant compat: t1 arrangements tested for bit-equality with Praat's frame
times over the dev set (compat-findings.md, "Formant", "Frame times and
ties"). Only x1 + 0.5*(n*dx - dx - (nf-1)*dt) matches 70/70.
"""
import os, glob, numpy as np, soundfile as sf
ROOT=os.path.expanduser("~/local/scr/praatfan-compat")
files=sorted(glob.glob(ROOT+"/dev/*.wav"))
data=[]
for f in files:
    P=dict(np.load(os.path.join(ROOT,"praat",os.path.basename(f)[:-4]+".npz")))
    N=sf.info(f).frames; fs=float(sf.info(f).samplerate); data.append((N,fs,P["fmt_t"]))
sr=11000.0; dt=0.025/4; wl2=0.05
def forms(N,fs,nf_t):
    n=int(np.floor(N*sr/fs+0.5)); dx=1/sr
    x1=(N/fs-(n-1)/sr)/2.0
    xmax=N/fs; xmax2=N*(1/fs)
    out={}
    nf=len(nf_t)
    out["x1+((n-1)/sr-(nf-1)dt)/2"]=x1+((n-1)/sr-(nf-1)*dt)/2.0
    out["x1+0.5*((n-1)*dx-(nf-1)dt)"]=x1+0.5*((n-1)*dx-(nf-1)*dt)
    out["x1+((n-1)*dx-(nf-1)dt)/2"]=x1+((n-1)*dx-(nf-1)*dt)/2.0
    out["0.5*(x1+x1+(n-1)dx-(nf-1)dt)"]=0.5*(x1+(x1+(n-1)*dx)-(nf-1)*dt)
    out["x1-0.5dx+0.5*(n*dx-(nf-1)dt)"]=x1-0.5*dx+0.5*(n*dx-(nf-1)*dt)
    out["(x1-0.5dx)+0.5*(n*dx-(nf-1)dt)"]=(x1-0.5*dx)+0.5*(n*dx-(nf-1)*dt)
    out["x1+0.5*(n*dx-dx-(nf-1)dt)"]=x1+0.5*(n*dx-dx-(nf-1)*dt)
    out["0.5*(xmax-(nf-1)dt)"]=0.5*(xmax-(nf-1)*dt)
    out["0.5*(xmax2-(nf-1)dt)"]=0.5*(xmax2-(nf-1)*dt)
    out["(xmax2-(nf-1)dt)/2"]=(xmax2-(nf-1)*dt)/2
    out["x1+0.5*((n-1)dx)-0.5*(nf-1)dt"]=x1+0.5*((n-1)*dx)-0.5*(nf-1)*dt
    out["x1-0.5dx + 0.5*(n*dx - (nf-1)*dt)"]=x1-0.5*dx+0.5*(n*dx-(nf-1)*dt)
    return out
from collections import Counter
c1=Counter(); call_=Counter()
for N,fs,T in data:
    for k,t1 in forms(N,fs,T).items():
        c1[k]+= t1==T[0]
        call_[k]+= np.all(t1+np.arange(len(T))*dt==T)
for k in c1: print(f"{k:40s} t1 {c1[k]:2d}/70  all t {call_[k]:2d}/70")
