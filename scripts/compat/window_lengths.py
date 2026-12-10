"""compat = "praat" against Praat at settings whose analysis windows are not
a whole number of samples (docs/compat-findings.md, "Window lengths that are
not whole samples").

Runs the pipe binary in compat mode and parselmouth on the same files and
prints, per setting, the median, 99th percentile and maximum of
|ours - Praat| over the frames both define, plus the number of frames only
one of them defines.

    python scripts/compat/window_lengths.py fmt ac cc hnr int

BIN names the binary (default rust/target/release/praatfan-open-pipe), FL a
comma-separated list of pitch floors.
"""
import json
import os
import subprocess
import sys

import numpy as np
import parselmouth
from parselmouth.praat import call

BIN = os.environ.get("BIN", "rust/target/release/praatfan-open-pipe")
FLOORS = [float(v) for v in os.environ.get(
    "FL", "75,77,70,85,60,100,93,110.5,65,82,90,120,55,71.3,97").split(",")]
FILES = [
    "tests/fixtures/one_two_three_four_five_16k.wav",
    "tests/fixtures/tam-haʃaʁav-haɡadol-mono.wav",
    "tests/fixtures/one_two_three_four_five.wav",
]
# (ceiling, window length, number of formants)
FORMANT = [(5500, 0.025, 5), (5000, 0.02513, 5), (4444, 0.02, 5), (5123, 0.02, 5),
           (5500, 0.0333, 5), (4321, 0.02, 5), (3000, 0.0333, 3.5), (5000, 0.0251, 5),
           (5000, 0.0249, 5), (6000, 0.0123, 5)]


def pipe(path, analyses):
    request = {"wav_path": path, "compat": "praat", "analyses": analyses}
    out = subprocess.run([BIN], input=json.dumps(request), capture_output=True, text=True)
    response = json.loads(out.stdout)
    assert response["ok"], response
    return response["results"]


def arr(values):
    return np.array([np.nan if v is None else v for v in values], float)


def voiced(f0):
    f0 = np.asarray(f0, float)
    return np.where(f0 == 0, np.nan, f0)


def stats(ours, praat):
    ours, praat = np.asarray(ours, float), np.asarray(praat, float)
    if ours.shape != praat.shape:
        return f"SHAPE {ours.shape} {praat.shape}"
    both = np.isfinite(ours) & np.isfinite(praat)
    one = int((np.isfinite(ours) != np.isfinite(praat)).sum())
    d = np.abs(ours[both] - praat[both])
    if not len(d):
        return "no common frames"
    return f"med {np.median(d):.1e} p99 {np.percentile(d, 99):.1e} max {d.max():.1e} mism {one}"


def praat_formant(snd, n, ceiling, window, k):
    f = call(snd, "To Formant (burg)", 0, n, ceiling, window, 50)
    return np.array([
        call(f, "Get value at time", k, call(f, "Get time from frame number", i), "Hertz", "Linear")
        for i in range(1, call(f, "Get number of frames") + 1)])


def main(what):
    for path in FILES:
        tag = os.path.basename(path)[-12:]
        snd = parselmouth.Sound(path)
        sr = snd.sampling_frequency
        if "fmt" in what:
            for ceiling, window, n in FORMANT:
                r = pipe(path, [{"type": "formant_burg", "max_num_formants": n,
                                 "max_formant_hz": ceiling, "window_length": window}])[0]
                print(tag, "fmt", ceiling, window, n, f"{2 * window * 2 * ceiling:.2f}",
                      "F1", stats(arr(r["F1"]), praat_formant(snd, n, ceiling, window, 1)),
                      "F2", stats(arr(r["F2"]), praat_formant(snd, n, ceiling, window, 2)))
        for fl in FLOORS:
            for kind, command, periods in (("ac", "To Pitch (ac)", 3), ("cc", "To Pitch (cc)", 2)):
                if kind not in what:
                    continue
                want = call(snd, command, 0, fl, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14,
                            600).selected_array["frequency"]
                r = pipe(path, [{"type": "pitch_" + kind, "pitch_floor": fl}])[0]
                print(tag, kind, fl, f"{periods / fl * sr:.2f}",
                      stats(voiced(arr(r["frequencies"])), voiced(want)))
            if "hnr" in what:
                r = pipe(path, [{"type": "harmonicity_ac", "min_pitch": fl},
                                {"type": "harmonicity_cc", "min_pitch": fl}])
                want = call(snd, "To Harmonicity (ac)", 0.01, fl, 0.1, 4.5).values[0]
                print(tag, "hac", fl, f"{9 / fl * sr:.2f}", stats(arr(r[0]["values"]), want))
                want = call(snd, "To Harmonicity (cc)", 0.01, fl, 0.1, 1.0).values[0]
                print(tag, "hcc", fl, f"{2 / fl * sr:.2f}", stats(arr(r[1]["values"]), want))
            if "int" in what:
                want = call(snd, "To Intensity", fl, 0, "yes").values[0]
                r = pipe(path, [{"type": "intensity", "min_pitch": fl}])[0]
                print(tag, "int", fl, f"{6.4 / fl * sr:.2f}", stats(arr(r["values"]), want))


if __name__ == "__main__":
    main(sys.argv[1:] or ["fmt", "ac", "cc", "hnr", "int"])
