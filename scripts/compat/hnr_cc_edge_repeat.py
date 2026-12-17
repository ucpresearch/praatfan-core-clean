"""Does Praat give the same Harmonicity (cc) twice for the same sound?
(docs/compat-findings.md, "Cross-correlation frames, derived in a clean
directory").

The same noise goes through "To Harmonicity (cc)" six times per setting.
Frames whose value differs between the calls are listed. At 0.5 periods
per window an edge frame can differ from call to call, so the output of
this script is not the same on every run and it is not part of
run_all.py.

    python scripts/compat/hnr_cc_edge_repeat.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

rng = np.random.default_rng(7)
for sr, floor in ((8000.0, 77.0), (11025.0, 61.0), (16000.0, 75.0)):
    x = 0.1 * rng.standard_normal(int(0.3 * sr))
    for periods in (0.5, 1.0, 4.5):
        values = np.array([call(parselmouth.Sound(x, sr), "To Harmonicity (cc)", 0.00737, floor, 0.0, periods).values[0]
                           for _ in range(6)])
        spread = np.ptp(values, axis=0)
        print(f"rate {sr:.0f} floor {floor:.0f} periods {periods}: {values.shape[1]} frames, "
              f"differing between calls: {np.nonzero(spread > 0)[0].tolist()}, largest spread {spread.max():.3g} dB")
