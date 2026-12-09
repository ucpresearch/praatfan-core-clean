"""Build the compat dev set: 60 TIMIT TEST sentences (one per speaker,
deterministic) and 10 one-minute Buckeye chunks, as 16-bit mono WAV copies
in ~/local/scr/praatfan-compat/dev/ (corpora are licensed: never commit).
Then cache Praat's outputs (parselmouth) for every analysis at defaults."""
import os, sys, glob, json, hashlib
import numpy as np
import soundfile as sf

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
DEV = os.path.join(ROOT, "dev")


def build():
    os.makedirs(DEV, exist_ok=True)
    timit = sorted(glob.glob(os.path.expanduser("~/local/scr/TIMIT/TEST/DR*/*/SI*.WAV")))
    by_spk = {}
    for p in timit:
        by_spk.setdefault(p.split("/")[-2], []).append(p)
    spk = sorted(by_spk)
    pick = [sorted(by_spk[s])[0] for s in spk[:: max(1, len(spk) // 60)]][:60]
    for p in pick:
        out = os.path.join(DEV, "timit_" + p.split("/")[-2] + "_" + os.path.basename(p)[:-4] + ".wav")
        if not os.path.exists(out):
            x, sr = sf.read(p)  # NIST SPHERE, uncompressed
            sf.write(out, x, sr, subtype="PCM_16")
    bk = sorted(glob.glob(os.path.expanduser("~/local/scr/buckeye/files/*.wav")))
    for p in bk[:: max(1, len(bk) // 10)][:10]:
        out = os.path.join(DEV, "buckeye_" + os.path.basename(p)[:-4] + "_60s.wav")
        if not os.path.exists(out):
            info = sf.info(p)
            start = int(min(120.0, info.duration / 3) * info.samplerate)
            x, sr = sf.read(p, start=start, frames=int(60 * info.samplerate))
            if x.ndim > 1:
                x = x[:, 0]
            sf.write(out, x, sr, subtype="PCM_16")
    files = sorted(glob.glob(os.path.join(DEV, "*.wav")))
    print(len(files), "files,", sum(sf.info(f).duration for f in files) / 60, "min")


def praat_cache(path):
    """Praat's outputs at defaults, one npz per file."""
    import parselmouth
    from parselmouth.praat import call
    out = os.path.join(ROOT, "praat", os.path.basename(path)[:-4] + ".npz")
    if os.path.exists(out):
        return
    snd = parselmouth.Sound(path)
    d = {}
    for m in ("ac", "cc"):
        p = call(snd, f"To Pitch ({m})", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
        sa = p.selected_array
        d[f"pitch_{m}_t"] = p.xs(); d[f"pitch_{m}_f"] = sa["frequency"]; d[f"pitch_{m}_s"] = sa["strength"]
    for m, ppw in (("ac", 4.5), ("cc", 1.0)):
        h = call(snd, f"To Harmonicity ({m})", 0.01, 75, 0.1, ppw)
        d[f"hnr_{m}_t"] = h.xs(); d[f"hnr_{m}_v"] = h.values[0]
    it = call(snd, "To Intensity", 100, 0, "yes")
    d["int_t"] = it.xs(); d["int_v"] = it.values[0]
    fo = call(snd, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    n = call(fo, "Get number of frames")
    d["fmt_t"] = fo.xs()
    d["fmt_n"] = np.array([call(fo, "Get number of formants", i + 1) for i in range(n)])
    for k in (1, 2, 3):
        d[f"fmt_F{k}"] = np.array([fo.get_value_at_time(k, t) for t in d["fmt_t"]])
        d[f"fmt_B{k}"] = np.array([fo.get_bandwidth_at_time(k, t) for t in d["fmt_t"]])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + ".tmp.npz", **d); os.replace(out + ".tmp.npz", out)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        from multiprocessing import Pool
        files = sorted(glob.glob(os.path.join(DEV, "*.wav")))
        with Pool(int(os.environ.get("P", "4"))) as pool:
            pool.map(praat_cache, files)
        print("cached", len(glob.glob(os.path.join(ROOT, "praat", "*.npz"))))
