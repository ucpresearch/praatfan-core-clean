"""Frequency units of pitch queries.

Default mode: mel and ERB use the scales 1127 ln(1 + f/700) (O'Shaughnessy
1987) and 21.4 log10(0.00437 f + 1) (Glasberg & Moore 1990).
compat="praat": the scales Praat's output follows, read from its queries
(scripts/compat/default_checks.py): 550 ln(1 + f/550) and
11.17 ln((f + 312) / (f + 14680)) + 43.

An unknown unit is an error in both modes: a query never falls back to
Hertz without saying so.
"""
import re

import numpy as np

_SEMITONES = re.compile(r"^semitones re ([0-9.]+) hz$")


def convert_pitch_unit(value, unit="Hertz", compat=False):
    """Convert a frequency in Hz (a number or an array) to `unit`: "Hertz",
    "semitones" or "semitones re <n> Hz", "mel", "ERB", or "logHertz"
    (also spelled "Hertz (logarithmic)"); case is ignored."""
    name = unit.strip().lower() if isinstance(unit, str) else None
    if name == "hertz":
        return value
    if name == "semitones":
        return 12.0 * np.log2(value / 100.0)
    match = _SEMITONES.match(name) if name else None
    if match and float(match.group(1)) > 0:
        return 12.0 * np.log2(value / float(match.group(1)))
    if name == "mel":
        if compat:
            return 550.0 * np.log(1.0 + value / 550.0)
        return 1127.0 * np.log(1.0 + value / 700.0)
    if name == "erb":
        if compat:
            return 11.17 * np.log((value + 312.0) / (value + 14680.0)) + 43.0
        return 21.4 * np.log10(0.00437 * value + 1.0)
    if name in ("loghertz", "hertz (logarithmic)"):
        return np.log10(value)
    raise ValueError(
        f"unknown pitch unit {unit!r} (expected Hertz, semitones, \"semitones re <n> Hz\", "
        f"mel, ERB or logHertz)")
