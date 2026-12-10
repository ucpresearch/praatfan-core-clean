"""Black-box: where does Praat's MP3 decode start and end, relative to ours?

For each generated MP3 (several encoders, sample rates, tag on/off, lengths)
we decode it three ways:
  - Praat (parselmouth),
  - praatfan_rust with gapless=False (every decoded frame kept: "kept"),
  - praatfan_rust with gapless=True (encoder delay/padding trimmed).
Praat's samples equal ours up to float32 rounding, so we locate Praat's
first sample inside the kept stream by cross-correlation and report how many
samples Praat drops at the start (head) and at the end (tail).

Praat's length is (complete frames followed by >= 8 more bytes) x samples
per frame - 625 (column pred_ok); see docs/compat-findings.md.

Usage: python scripts/compat/mp3_window.py SOURCE.wav OUTDIR [--quick]
Needs ffmpeg and lame on PATH. Writes OUTDIR/mp3_window.csv.
"""
import csv
import os
import subprocess
import sys

import numpy as np
import parselmouth
import praatfan_rust as pr
from scipy.signal import fftconvolve


BITRATES = {  # kbps, by (mpeg1?) and index; layer III only
    True: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    False: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def count_frames(path):
    """Walk MPEG layer III frame headers (ID3v2 skipped).
    Returns (complete frames, frames followed by >= 8 more bytes,
    samples per frame). The second count is what Praat decodes."""
    b = open(path, "rb").read()
    i = 0
    if b[:3] == b"ID3":
        i = 10 + ((b[6] << 21) | (b[7] << 14) | (b[8] << 7) | b[9])
    n = praat = 0
    spf = None
    while i + 4 <= len(b):
        h = int.from_bytes(b[i:i + 4], "big")
        if (h >> 21) & 0x7FF != 0x7FF:
            break
        ver = (h >> 19) & 3
        layer = (h >> 17) & 3
        br = (h >> 12) & 15
        sri = (h >> 10) & 3
        pad = (h >> 9) & 1
        if layer != 1 or ver == 1 or br in (0, 15) or sri == 3:
            break
        mpeg1 = ver == 3
        sr = RATES[ver][sri]
        spf = 1152 if mpeg1 else 576
        size = (144 if mpeg1 else 72) * BITRATES[mpeg1][br] * 1000 // sr + pad
        if i + size > len(b):
            break
        n += 1
        praat += i + size + 8 <= len(b)
        i += size
    return n, praat, spf


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


PAD = 2304  # Praat may start before our kept stream (an Info frame we skip)


def locate(needle, hay):
    """Index in hay where needle[0] sits (needle is a contiguous window of hay,
    possibly starting up to PAD samples before it). May be negative."""
    hay = np.concatenate([np.zeros(PAD), hay, np.zeros(PAD)])
    k = min(len(needle), 8192)
    seg = needle[:k]
    corr = fftconvolve(hay, seg[::-1], mode="valid")
    e = np.sqrt(fftconvolve(hay * hay, np.ones(k), mode="valid").clip(1e-30))
    i = int(np.argmax(corr / e))
    m = min(len(needle), len(hay) - i)
    err = float(np.max(np.abs(needle[:m] - hay[i:i + m])))
    return i - PAD, err


def encode(src, rate, enc, tag, out):
    wav = out + ".src.wav"
    run(["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", wav])
    if enc == "lame":
        cmd = ["lame", "--quiet", "-b", "64", "--resample", str(rate / 1000)]
        if not tag:
            cmd.append("-t")
        run(cmd + [wav, out])
    elif enc == "lame_vbr":
        cmd = ["lame", "--quiet", "-V", "4", "--resample", str(rate / 1000)]
        if not tag:
            cmd.append("-t")
        run(cmd + [wav, out])
    elif enc == "ffmpeg":
        cmd = ["ffmpeg", "-y", "-i", wav, "-c:a", "libmp3lame", "-b:a", "64k"]
        if not tag:
            cmd += ["-write_xing", "0"]
        run(cmd + [out])
    elif enc == "shine":
        run(["ffmpeg", "-y", "-i", wav, "-c:a", "libshine", "-b:a", "64k", out])
    os.remove(wav)


def main():
    src, outdir = sys.argv[1], sys.argv[2]
    quick = "--quick" in sys.argv
    os.makedirs(outdir, exist_ok=True)
    rates = [24000, 16000, 44100] if quick else [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000]
    cuts = [None] if quick else [None, 0.7311, 1.2345]
    encs = [("lame", True), ("lame", False), ("ffmpeg", True), ("ffmpeg", False),
            ("lame_vbr", True), ("lame_vbr", False), ("shine", False)]
    rows = []
    for cut in cuts:
        s = src
        if cut is not None:
            s = os.path.join(outdir, f"cut{cut}.wav")
            run(["ffmpeg", "-y", "-i", src, "-t", str(cut), s])
        for rate in rates:
            for enc, tag in encs:
                name = f"{enc}_{'tag' if tag else 'notag'}_{rate}_{cut}.mp3"
                out = os.path.join(outdir, name)
                try:
                    encode(s, rate, enc, tag, out)
                except subprocess.CalledProcessError:
                    print("encode failed", name)
                    continue
                try:
                    p = parselmouth.Sound(out).values[0]
                except Exception as exc:  # noqa: BLE001
                    print("praat failed", name, exc)
                    continue
                kept = np.asarray(pr.Sound(out, gapless=False).values()).ravel()
                trim = np.asarray(pr.Sound(out, gapless=True).values()).ravel()
                ph, perr = locate(p, kept)
                th, terr = locate(trim, kept)
                sr = int(round(parselmouth.Sound(out).sampling_frequency))
                frame = 1152 if sr >= 32000 else 576
                has_info = b"Info" in open(out, "rb").read(2000) or b"Xing" in open(out, "rb").read(2000)
                nfr, npraat, spf = count_frames(out)
                predicted = npraat * spf - 625
                row = dict(nfr=nfr, predicted=predicted, pred_ok=predicted == len(p),
                    file=name, enc=enc, tag=tag, rate=rate, sr=sr, info=has_info, cut=cut, frame=frame,
                    kept=len(kept), frames=len(kept) / frame, trim=len(trim), praat=len(p),
                    trim_head=th, trim_tail=len(kept) - th - len(trim),
                    praat_head=ph, praat_tail=len(kept) - ph - len(p),
                    praat_err=perr, trim_err=terr,
                )
                rows.append(row)
                print({k: row[k] for k in ("file", "sr", "info", "nfr", "pred_ok", "kept", "trim_head", "trim_tail", "praat_head", "praat_tail", "praat_err")}, flush=True)
    with open(os.path.join(outdir, "mp3_window.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
