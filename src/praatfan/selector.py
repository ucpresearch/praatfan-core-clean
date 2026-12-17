"""
Backend selector and unified API for acoustic analysis.

This module provides a unified interface for acoustic analysis that works with
multiple backends (praatfan_rust, praatfan_gpl, praatfan_wasm, praatfan,
parselmouth). The
key design principle is that user code should work identically regardless of
which backend is installed or selected.

Architecture Overview:
----------------------
1. Unified Result Types (UnifiedPitch, UnifiedFormant, etc.)
   - Wrap backend-specific result objects
   - Provide consistent API for accessing analysis results
   - Handle differences in method names, return types, and data structures

2. Backend Detection Functions (_try_import_*)
   - Check availability of each backend
   - Distinguish between Python and Rust versions of praatfan

3. Backend Adapters (ParselmouthSound, PraatfanPythonSound, etc.)
   - Wrap backend-specific Sound objects
   - Translate unified API calls to backend-specific method calls
   - Handle parameter differences (e.g., 0.0 vs None for auto time_step)

4. Unified Sound Class
   - Public API that users interact with
   - Delegates to appropriate backend adapter
   - Provides fallback implementations for methods not in all backends

Backend Selection Priority:
---------------------------
1. PRAATFAN_BACKEND environment variable (if set)
2. Config file (~/.praatfan/config.toml or ./praatfan.toml)
3. Auto-detect in order: praatfan_rust, praatfan_gpl, praatfan_wasm, praatfan.
   parselmouth is never auto-selected; it runs only when requested by name.

Usage:
------
    from praatfan import Sound, set_backend, get_available_backends

    # Check available backends
    print(get_available_backends())  # ['praatfan', 'parselmouth', ...]

    # Load sound (uses auto-selected backend)
    sound = Sound("audio.wav")

    # Analyze
    pitch = sound.to_pitch_ac()
    formant = sound.to_formant_burg()

    # Access results (same API regardless of backend)
    f0_values = pitch.values()  # numpy array
    times = pitch.xs()          # numpy array

    # Switch backends at runtime
    set_backend("parselmouth")
"""

import os
import warnings
from pathlib import Path
from typing import Optional, List, Union
from abc import ABC, abstractmethod

import numpy as np

from ._rounding import rhalf


class BackendNotAvailableError(Exception):
    """Raised when the requested backend is not installed or available."""
    pass


class ReferencePeakIgnoredWarning(UserWarning):
    """The active backend cannot honor ``reference_peak`` — it is IGNORED.

    Raised (as a warning) by the ``*_referenced`` analysis methods when the
    active backend has no native support: parselmouth (always — the
    whole-file statistic lives inside real Praat) or an outdated
    praatfan_gpl / praatfan_rust wheel. The call falls back to the legacy
    whole-file amplitude statistic, which on long recordings is exactly the
    behavior the referenced variants exist to avoid — hence a warning on
    EVERY affected call, so the degradation stays visible per file in a
    corpus run (DECISIONS-speech-reference-normalization.md §3.3).
    """
    pass


# Fire on every call, not once per location: a corpus run that silently
# degrades to the whole-file statistic after the first file would hide
# the very bug the referenced variants fix.
warnings.filterwarnings("always", category=ReferencePeakIgnoredWarning)


def _warn_reference_ignored(backend: str, method: str, hint: str) -> None:
    warnings.warn(
        f"{method}: backend '{backend}' has no native reference_peak support; "
        f"the value is IGNORED and the legacy whole-file amplitude statistic "
        f"is used instead. {hint}",
        ReferencePeakIgnoredWarning,
        stacklevel=4,
    )


# =============================================================================
# Unified Result Types
# =============================================================================
#
# These classes wrap backend-specific result objects and provide a consistent
# API. Each backend may have different:
#   - Method names (xs() vs times(), values() vs selected_array)
#   - Return types (numpy array vs list, 1D vs 2D)
#   - Property names (n_frames vs num_frames)
#
# The Unified* classes normalize these differences so user code works the same
# regardless of which backend produced the result.
# =============================================================================

#: Backends whose result objects are the pure-Python classes (praatfan_wasm
#: builds them from the engine's arrays).
_PY_RESULT_BACKENDS = ("praatfan", "praatfan_wasm")


def _unvoiced_to_nan(values) -> np.ndarray:
    """F0 array with unvoiced frames (marked 0) as nan."""
    values = np.array(values, dtype=np.float64)
    values[values == 0] = np.nan
    return values


class UnifiedPitch:
    """Unified Pitch result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Time values for each frame."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.times()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.times())
        raise ValueError(f"Unknown backend: {self._backend}")

    def values(self) -> np.ndarray:
        """F0 values (Hz) for each frame. NaN for unvoiced, on every backend.

        parselmouth and the pure-Python result classes mark unvoiced frames
        with 0; they are converted here so that all backends agree.
        """
        if self._backend == "parselmouth":
            return _unvoiced_to_nan(self._inner.selected_array['frequency'])
        elif self._backend in _PY_RESULT_BACKENDS:
            return _unvoiced_to_nan(self._inner.values())
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.values())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.values())
        raise ValueError(f"Unknown backend: {self._backend}")

    def strengths(self) -> np.ndarray:
        """Voicing strength for each frame."""
        if self._backend == "parselmouth":
            return self._inner.selected_array['strength']
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.strengths()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.selected_array['strength'])
        elif self._backend == "praatfan_gpl":
            # Native per-frame strengths if the wheel exposes them; older
            # wheels fall back to a coarse voiced-vs-unvoiced mask.
            if hasattr(self._inner, "strengths"):
                return np.array(self._inner.strengths())
            vals = np.array(self._inner.values())
            return np.where(np.isnan(vals), 0.0, 1.0)
        raise ValueError(f"Unknown backend: {self._backend}")

    def raw_ac_strengths(self) -> np.ndarray:
        """Raw autocorrelation peak strengths (0-1, purely local, pre-threshold).

        Returns the maximum normalized autocorrelation value among all peaks
        in each frame, before octave cost or Viterbi
        selection. Higher = stronger periodicity. File-length independent.
        """
        if self._backend in _PY_RESULT_BACKENDS:
            return self._inner.raw_ac_strengths()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.raw_ac_strengths())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.raw_ac_strengths())
        elif self._backend == "parselmouth":
            import warnings
            warnings.warn(
                "parselmouth backend does not provide raw autocorrelation strength. "
                "Returning Praat's selected_array['strength'] as a proxy (not identical).",
                stacklevel=2
            )
            return self._inner.selected_array['strength']
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        if self._backend == "parselmouth":
            return self._inner.n_frames
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.n_frames
        elif self._backend == "praatfan_rust":
            return self._inner.n_frames
        elif self._backend == "praatfan_gpl":
            return self._inner.num_frames
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def time_step(self) -> float:
        """Time step between frames."""
        if self._backend == "parselmouth":
            return self._inner.time_step
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.time_step
        elif self._backend == "praatfan_rust":
            return self._inner.time_step
        elif self._backend == "praatfan_gpl":
            return self._inner.time_step
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        return f"Pitch<{self._backend}>({self.n_frames} frames)"


class UnifiedFormant:
    """Unified Formant result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Time values for each frame."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.times()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.times())
        raise ValueError(f"Unknown backend: {self._backend}")

    def formant_values(self, formant_number: int) -> np.ndarray:
        """Get F1, F2, F3, etc. values (formant_number is 1-indexed)."""
        if self._backend == "parselmouth":
            # parselmouth uses to_array() but it's different
            from parselmouth.praat import call
            n = self._inner.n_frames
            result = np.zeros(n)
            for i in range(n):
                t = call(self._inner, "Get time from frame number", i + 1)
                val = call(self._inner, "Get value at time", formant_number, t, "Hertz", "Linear")
                result[i] = val if val is not None else np.nan
            return result
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.formant_values(formant_number)
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.to_array(formant_number))
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.formant_values(formant_number))
        raise ValueError(f"Unknown backend: {self._backend}")

    def bandwidth_values(self, formant_number: int) -> np.ndarray:
        """Get bandwidth values for a formant (formant_number is 1-indexed)."""
        if self._backend == "parselmouth":
            from parselmouth.praat import call
            n = self._inner.n_frames
            result = np.zeros(n)
            for i in range(n):
                t = call(self._inner, "Get time from frame number", i + 1)
                val = call(self._inner, "Get bandwidth at time", formant_number, t, "Hertz", "Linear")
                result[i] = val if val is not None else np.nan
            return result
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.bandwidth_values(formant_number)
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.to_bandwidth_array(formant_number))
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.bandwidth_values(formant_number))
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_frames(self) -> int:
        if self._backend == "praatfan_gpl":
            return self._inner.num_frames
        return self._inner.n_frames

    @property
    def time_step(self) -> float:
        if self._backend == "parselmouth":
            return self._inner.time_step
        return self._inner.time_step

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        try:
            return f"Formant<{self._backend}>({self.n_frames} frames)"
        except AttributeError:
            return f"Formant<{self._backend}>"


class UnifiedIntensity:
    """Unified Intensity result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Time values for each frame."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.times
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.times())
        raise ValueError(f"Unknown backend: {self._backend}")

    def values(self) -> np.ndarray:
        """Intensity values in dB."""
        if self._backend == "parselmouth":
            return self._inner.values[0]  # parselmouth returns 2D
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.values
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.values())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.values())
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_frames(self) -> int:
        if self._backend == "praatfan_gpl":
            return self._inner.num_frames
        return self._inner.n_frames

    @property
    def time_step(self) -> float:
        if self._backend == "parselmouth":
            return self._inner.time_step
        return self._inner.time_step

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        return f"Intensity<{self._backend}>({self.n_frames} frames)"


class UnifiedHarmonicity:
    """Unified Harmonicity (HNR) result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Time values for each frame."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.times
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.times())
        raise ValueError(f"Unknown backend: {self._backend}")

    def values(self) -> np.ndarray:
        """
        HNR values in dB.

        Two entries are markers, not measurements: -200 where no periodicity
        was found, and nan where the correlation is not resolvable from 1.
        The praatfan and praatfan_rust backends produce both; parselmouth and
        praatfan_gpl follow their own conventions.
        """
        if self._backend == "parselmouth":
            return self._inner.values[0]  # parselmouth returns 2D
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.values
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.values())
        elif self._backend == "praatfan_gpl":
            return np.array(self._inner.values())
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_frames(self) -> int:
        if self._backend == "praatfan_gpl":
            return self._inner.num_frames
        return self._inner.n_frames

    @property
    def time_step(self) -> float:
        if self._backend == "parselmouth":
            return self._inner.time_step
        return self._inner.time_step

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        return f"Harmonicity<{self._backend}>({self.n_frames} frames)"


class UnifiedSpectrum:
    """Unified Spectrum result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Frequency values for each bin."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            # Compute frequencies from df and n_bins
            return np.arange(self._inner.n_bins) * self._inner.df
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            # praatfan_gpl has num_bins not n_bins, and no xs() method
            return np.arange(self._inner.num_bins) * self._inner.df
        raise ValueError(f"Unknown backend: {self._backend}")

    def values(self) -> np.ndarray:
        """Complex spectrum values."""
        if self._backend == "parselmouth":
            return self._inner.values[0]  # parselmouth returns 2D
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.real + 1j * self._inner.imag
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.real()) + 1j * np.array(self._inner.imag())
        elif self._backend == "praatfan_gpl":
            raise AttributeError(
                "praatfan_gpl Spectrum does not expose raw complex values. "
                "Use spectral moment methods (get_center_of_gravity, etc.) instead."
            )
        raise ValueError(f"Unknown backend: {self._backend}")

    def get_center_of_gravity(self, power: float = 2.0) -> float:
        """Spectral centroid."""
        if self._backend == "parselmouth":
            return self._inner.get_centre_of_gravity(power)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.get_center_of_gravity(power)
        elif self._backend == "praatfan_rust":
            return self._inner.get_center_of_gravity(power)
        elif self._backend == "praatfan_gpl":
            return self._inner.get_center_of_gravity(power)
        raise ValueError(f"Unknown backend: {self._backend}")

    def get_standard_deviation(self, power: float = 2.0) -> float:
        """Spectral standard deviation."""
        if self._backend == "parselmouth":
            return self._inner.get_standard_deviation(power)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.get_standard_deviation(power)
        elif self._backend == "praatfan_rust":
            return self._inner.get_standard_deviation(power)
        elif self._backend == "praatfan_gpl":
            return self._inner.get_standard_deviation(power)
        raise ValueError(f"Unknown backend: {self._backend}")

    def get_skewness(self, power: float = 2.0) -> float:
        """Spectral skewness."""
        if self._backend == "parselmouth":
            return self._inner.get_skewness(power)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.get_skewness(power)
        elif self._backend == "praatfan_rust":
            return self._inner.get_skewness(power)
        elif self._backend == "praatfan_gpl":
            return self._inner.get_skewness(power)
        raise ValueError(f"Unknown backend: {self._backend}")

    def get_kurtosis(self, power: float = 2.0) -> float:
        """Spectral kurtosis."""
        if self._backend == "parselmouth":
            return self._inner.get_kurtosis(power)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.get_kurtosis(power)
        elif self._backend == "praatfan_rust":
            return self._inner.get_kurtosis(power)
        elif self._backend == "praatfan_gpl":
            return self._inner.get_kurtosis(power)
        raise ValueError(f"Unknown backend: {self._backend}")

    def get_band_energy(self, f_min: float = 0.0, f_max: float = 0.0, compat=None) -> float:
        """Band energy between frequencies. ``compat``: None follows the
        session setting; "praat" counts partial bins as Praat does (open
        engines; parselmouth and the GPL engine always use their own rule)."""
        if self._backend == "parselmouth":
            return self._inner.get_band_energy(f_min, f_max)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.get_band_energy(f_min, f_max, compat=_want_compat(compat))
        elif self._backend == "praatfan_rust":
            if _want_compat(compat):
                return _call_new_option(self._backend, 'compat = "praat" for band energy',
                                        lambda: self._inner.get_band_energy(f_min, f_max, compat=True))
            return self._inner.get_band_energy(f_min, f_max)
        elif self._backend == "praatfan_gpl":
            return self._inner.get_band_energy(f_min, f_max)
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_bins(self) -> int:
        if self._backend == "praatfan_gpl":
            return self._inner.num_bins
        return self._inner.n_bins

    @property
    def df(self) -> float:
        """Frequency resolution."""
        return self._inner.df

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        return f"Spectrum<{self._backend}>({self.n_bins} bins)"


class UnifiedSpectrogram:
    """Unified Spectrogram result - same API regardless of backend."""

    def __init__(self, inner, backend: str):
        self._inner = inner
        self._backend = backend

    def xs(self) -> np.ndarray:
        """Time values."""
        if self._backend == "parselmouth":
            return np.array(self._inner.xs())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.times()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.xs())
        elif self._backend == "praatfan_gpl":
            # praatfan_gpl uses get_time_from_frame (0-indexed)
            n = self._inner.num_frames
            return np.array([self._inner.get_time_from_frame(i) for i in range(n)])
        raise ValueError(f"Unknown backend: {self._backend}")

    def ys(self) -> np.ndarray:
        """Frequency values."""
        if self._backend == "parselmouth":
            return np.array(self._inner.ys())
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.frequencies()
        elif self._backend == "praatfan_rust":
            return np.array(self._inner.ys())
        elif self._backend == "praatfan_gpl":
            # praatfan_gpl uses get_frequency_from_bin (0-indexed)
            n = self._inner.num_freq_bins
            return np.array([self._inner.get_frequency_from_bin(i) for i in range(n)])
        raise ValueError(f"Unknown backend: {self._backend}")

    def values(self) -> np.ndarray:
        """Power values as 2D array (frequency × time)."""
        if self._backend == "parselmouth":
            return np.array(self._inner.values)
        elif self._backend in _PY_RESULT_BACKENDS:
            return self._inner.values
        elif self._backend == "praatfan_rust":
            # Reshape from 1D to 2D
            vals = np.array(self._inner.values())
            return vals.reshape(self._inner.n_freqs, self._inner.n_times)
        elif self._backend == "praatfan_gpl":
            vals = np.array(self._inner.values())
            return vals.reshape(self._inner.num_freq_bins, self._inner.num_frames)
        raise ValueError(f"Unknown backend: {self._backend}")

    @property
    def n_times(self) -> int:
        if self._backend == "parselmouth":
            return self._inner.n_frames
        elif self._backend == "praatfan_gpl":
            return self._inner.num_frames
        return self._inner.n_times

    @property
    def n_freqs(self) -> int:
        if self._backend == "parselmouth":
            return self._inner.ny
        elif self._backend == "praatfan_gpl":
            return self._inner.num_freq_bins
        return self._inner.n_freqs

    @property
    def time_step(self) -> float:
        return self._inner.time_step

    @property
    def backend(self) -> str:
        return self._backend

    def __repr__(self):
        return f"Spectrogram<{self._backend}>({self.n_times} times × {self.n_freqs} freqs)"


# =============================================================================
# Backend Detection
# =============================================================================
#
# These functions detect which acoustic analysis backends are installed.
# The challenge is that both Python and Rust versions of praatfan use the
# same package name 'praatfan', so we need to distinguish them by checking
# for native extension files (.so/.pyd/.dylib).
#
# Available backends:
#   - parselmouth: Python bindings to Praat (GPL licensed)
#   - praatfan: Pure Python clean-room implementation (MIT licensed)
#   - praatfan_rust: Rust implementation with PyO3 bindings (MIT licensed)
#   - praatfan_gpl: Separate Rust implementation (MIT licensed)
#   - praatfan_wasm: praatfan_rust compiled to WebAssembly, run in an embedded
#     V8 (mini-racer); ships inside this package (MIT licensed)
# =============================================================================

def _try_import_parselmouth() -> bool:
    """
    Check if parselmouth (Praat Python bindings) is installed.

    Returns:
        True if parselmouth can be imported, False otherwise.
    """
    try:
        import parselmouth
        return True
    except ImportError:
        return False


def _try_import_praatfan_gpl() -> bool:
    """
    Check if praatfan_gpl (original Rust implementation) is installed.

    praatfan_gpl is a separate package from praatfan, with its own
    namespace (praatfan_gpl).

    Returns:
        True if praatfan_gpl can be imported, False otherwise.
    """
    try:
        import praatfan_gpl
        return True
    except ImportError:
        return False


def _try_import_praatfan() -> bool:
    """
    Check if praatfan (Python) is installed.

    This checks specifically for the Python version by looking for
    the sound submodule which only exists in the Python implementation.

    Returns:
        True if praatfan Python can be imported, False otherwise.
    """
    try:
        from praatfan import sound
        return True
    except ImportError:
        return False


def _try_import_praatfan_rust() -> bool:
    """
    Check if praatfan_rust (Rust/PyO3 bindings) is installed.

    Returns:
        True if praatfan_rust can be imported, False otherwise.
    """
    try:
        import praatfan_rust
        return True
    except ImportError:
        return False


def _try_import_praatfan_wasm() -> bool:
    """
    Check if the praatfan_wasm backend can run: mini-racer importable and the
    engine bundle (``praatfan/wasm/``) present. Does not start V8.
    """
    from . import _wasm
    return _wasm.unavailable_reason() is None


def get_available_backends() -> List[str]:
    """
    Return list of available backend names.

    Checks which acoustic analysis backends are installed and returns
    their names. The order in the returned list does not indicate
    preference - see _select_backend() for preference order.

    Returns:
        List of backend names, e.g., ['praatfan', 'parselmouth']
    """
    available = []

    # Check for praatfan_rust (separate package)
    if _try_import_praatfan_rust():
        available.append("praatfan_rust")

    # Check for praatfan (Python)
    if _try_import_praatfan():
        available.append("praatfan")

    if _try_import_parselmouth():
        available.append("parselmouth")

    if _try_import_praatfan_gpl():
        available.append("praatfan_gpl")

    if _try_import_praatfan_wasm():
        available.append("praatfan_wasm")

    return available


# =============================================================================
# Configuration
# =============================================================================
#
# Backend selection follows this priority:
#   1. Programmatic: set_backend() called by user code
#   2. Environment: PRAATFAN_BACKEND environment variable
#   3. Config file: ./praatfan.toml or ~/.praatfan/config.toml
#   4. Auto-detect: First available in preference order
#
# The preference order for auto-detection is:
#   praatfan_rust > praatfan_gpl > praatfan_wasm > praatfan
#
# Native Rust first, then the same Rust code as WebAssembly (slower, but needs
# no compiled wheel), then the pure-Python reference, which always works.
# parselmouth (GPL) is never auto-selected: only set_backend(), the
# environment variable or a config file can choose it.
# =============================================================================

#: Auto-detection order. parselmouth is deliberately absent.
AUTO_PREFERENCE = ("praatfan_rust", "praatfan_gpl", "praatfan_wasm", "praatfan")

# Global state: currently selected backend (None = not yet selected)
_current_backend: Optional[str] = None


def _read_config_file(key: str = "backend") -> Optional[str]:
    """
    Read backend preference from TOML config file.

    Checks for config files in this order:
      1. ./praatfan.toml (project-local config)
      2. ~/.praatfan/config.toml (user config)

    Config file format:
        backend = "parselmouth"

    A key the local file does not set is read from the user file.

    Returns:
        The value from config, or None if no config file sets the key.
    """
    # The local config wins, key by key: a key it does not set is taken
    # from the user config.
    for config in (Path("praatfan.toml"), Path.home() / ".praatfan" / "config.toml"):
        if config.exists():
            value = _parse_toml_backend(config, key)
            if value is not None:
                return value
    return None


def _parse_toml_backend(path: Path, key: str = "backend") -> Optional[str]:
    """
    Parse backend name from a TOML config file.

    Tries multiple TOML parsers in order of preference:
      1. tomllib (Python 3.11+ built-in)
      2. tomli (popular third-party library)
      3. Simple regex-based fallback parser

    Args:
        path: Path to the TOML config file.

    Returns:
        Backend name if found in config, None otherwise.
    """
    try:
        # Try tomllib (Python 3.11+) or tomli
        try:
            import tomllib
            with open(path, "rb") as f:
                config = tomllib.load(f)
        except ImportError:
            try:
                import tomli
                with open(path, "rb") as f:
                    config = tomli.load(f)
            except ImportError:
                # Fall back to simple parsing
                return _simple_toml_parse(path, key)

        return config.get(key)
    except Exception:
        return None


def _simple_toml_parse(path: Path, key: str = "backend") -> Optional[str]:
    """Simple TOML parser for one top-level string key (default: backend)."""
    import re
    pattern = re.compile(r"^" + re.escape(key) + r"\s*=")
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if pattern.match(line):
                    # key = "value" or key = 'value' (not a longer key)
                    if "=" in line:
                        value = line.split("=", 1)[1].strip()
                        # Remove quotes
                        if (value.startswith('"') and value.endswith('"')) or \
                           (value.startswith("'") and value.endswith("'")):
                            return value[1:-1]
                        return value
    except Exception:
        pass
    return None


def _select_backend() -> str:
    """Select backend based on configuration and availability."""
    global _current_backend

    if _current_backend is not None:
        return _current_backend

    # 1. Check environment variable
    env_backend = os.environ.get("PRAATFAN_BACKEND")
    if env_backend:
        available = get_available_backends()
        if env_backend in available:
            _current_backend = env_backend
            return _current_backend
        raise BackendNotAvailableError(
            f"Requested backend '{env_backend}' is not available. "
            f"Available: {available}"
        )

    # 2. Check config file
    config_backend = _read_config_file()
    if config_backend:
        available = get_available_backends()
        if config_backend in available:
            _current_backend = config_backend
            return _current_backend
        # Config specifies unavailable backend - warn but continue
        import warnings
        warnings.warn(
            f"Configured backend '{config_backend}' is not available. "
            f"Falling back to auto-detection."
        )

    # 3. Auto-detect: prefer in order
    available = get_available_backends()
    if not available:
        raise BackendNotAvailableError(
            "No acoustic analysis backend available. Install one of: "
            "praatfan, praat-parselmouth, praatfan_gpl"
        )

    for backend in AUTO_PREFERENCE:
        if backend in available:
            _current_backend = backend
            return _current_backend

    raise BackendNotAvailableError(
        f"No backend can be auto-selected (available: {available}); parselmouth "
        "runs only when requested by name: set_backend('parselmouth') or "
        "PRAATFAN_BACKEND=parselmouth."
    )


def get_backend() -> str:
    """Get the current backend name."""
    return _select_backend()


def set_backend(name: str, compat: Optional[str] = None) -> None:
    """
    Set the backend to use.

    Args:
        name: Backend name ("praatfan_rust", "praatfan_gpl", "praatfan_wasm",
            "praatfan", "parselmouth")
        compat: optionally also set the compatibility mode ("praat" or
            "default"); see set_compat()

    Raises:
        BackendNotAvailableError: If the backend is not installed
    """
    global _current_backend

    if compat is not None:
        _check_compat(compat)  # before anything changes
    available = get_available_backends()
    if name not in available:
        raise BackendNotAvailableError(
            f"Backend '{name}' is not available. Available: {available}"
        )

    _current_backend = name
    if compat is not None:
        set_compat(compat)


# =============================================================================
# Praat compatibility (compat = "praat")
# =============================================================================
#
# "default" keeps each engine's own values (never changed between releases);
# "praat" asks the open engines (praatfan, praatfan_rust, praatfan_wasm) to
# get as close to Praat's output as they can (docs/pipe-compat.md). The GPL
# engine and parselmouth are Praat-compatible already: there it changes
# nothing. Priority: a compat= argument, then set_compat() / set_backend(...,
# compat=), then PRAATFAN_COMPAT, then `compat = "praat"` in praatfan.toml or
# ~/.praatfan/config.toml.

COMPAT_VALUES = ("default", "praat")
_compat_setting: Optional[str] = None
# The config file's compat, read once per session (like the backend), so the
# mode does not follow the working directory mid-session.
_UNREAD = object()
_compat_config = _UNREAD


def _check_compat(value) -> str:
    if value not in COMPAT_VALUES:
        raise ValueError(f"compat must be one of {COMPAT_VALUES}, got {value!r}")
    return value


def set_compat(value: Optional[str]) -> None:
    """Set the session's compatibility mode: "praat", "default", or None to
    fall back to PRAATFAN_COMPAT and the config file again."""
    global _compat_setting
    _compat_setting = None if value is None else _check_compat(value)


def get_compat() -> str:
    """The compatibility mode in effect: "default" or "praat"."""
    if _compat_setting is not None:
        return _compat_setting
    env = os.environ.get("PRAATFAN_COMPAT")
    if env:
        return _check_compat(env)
    global _compat_config
    if _compat_config is _UNREAD:
        _compat_config = _read_config_file("compat")
    conf = _compat_config
    if conf:
        return _check_compat(conf)
    return "default"


_OPEN_BACKENDS = ("praatfan", "praatfan_rust", "praatfan_wasm")


def _is_mp3(path) -> bool:
    try:
        import soundfile as sf
        return sf.info(str(path)).format == "MP3"
    except Exception:                             # noqa: BLE001 - unreadable here
        return str(path).lower().endswith(".mp3")


def _check_gapless(gapless):
    if gapless is None or isinstance(gapless, bool) or gapless == "praat":
        return gapless
    raise ValueError(f'gapless must be None, True, False or "praat", not {gapless!r}')


def _decode_mp3(path, gapless):
    """Decode an MP3 as the open engine does -> (samples, sample_rate).
    ``gapless``: True, False or "praat". praatfan_rust first, then the wasm
    bundle; trimming also works with soundfile (libsndfile trims the same
    way)."""
    try:
        import praatfan_rust
        snd = praatfan_rust.Sound(str(path), gapless=gapless)
        return np.asarray(snd.values(), dtype=np.float64), float(snd.sampling_frequency)
    except (ImportError, TypeError):              # absent, or a wheel without this gapless
        pass
    from . import _wasm
    if _wasm.unavailable_reason() is None:
        return _wasm.decode_file(path, gapless=gapless)
    if gapless is True:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float64")
        if data.ndim != 1:
            raise ValueError("praatfan supports mono audio only")
        return data, float(sr)
    raise NotImplementedError(
        "keeping an MP3's encoder delay (gapless=False or \"praat\", or compat=\"praat\") "
        "needs praatfan_rust 0.1.18 or later, or the wasm bundle (pip install \"praatfan[wasm]\")")


class CompatIgnoredWarning(UserWarning):
    """compat = "praat" was asked for where it does not apply."""


def _referenced_ignores_compat(method: str, compat) -> None:
    """The *_referenced methods swap Praat's amplitude reference for a
    speech-scoped one by design; warn when compat = "praat" asks otherwise."""
    if _want_compat(compat):
        warnings.warn(
            f"{method}: compat = \"praat\" does not apply (the referenced "
            f"methods replace Praat's amplitude reference by design); "
            f"running the referenced analysis without it.",
            CompatIgnoredWarning, stacklevel=3)


def _want_compat(compat) -> bool:
    """A method's compat= argument (None = the session setting) as a switch."""
    return (get_compat() if compat is None else _check_compat(compat)) == "praat"


# =============================================================================
# Backend Adapters
# =============================================================================
#
# Each backend has its own Sound class with slightly different APIs:
#   - Different method signatures (time_step=0.0 vs time_step=None)
#   - Different property names (sample_rate vs sampling_frequency)
#   - Different return types (numpy array vs list)
#
# The adapter classes normalize these differences by:
#   1. Inheriting from BaseSound (defines the expected interface)
#   2. Translating unified API calls to backend-specific calls
#   3. Wrapping results in Unified* classes for consistent access
#
# Each adapter has two factory methods:
#   - from_file(path): Load audio from a file
#   - from_samples(samples, sr): Create from numpy array
# =============================================================================

def _formant_count_arg(n):
    """max_num_formants for a pipe request: an int when whole, else the
    half value (a multiple of 0.5, 0.1.18+ engines)."""
    n = float(n)
    if not np.isfinite(n) or n < 1 or n > 500 or 2 * n != int(2 * n):
        raise ValueError(f"max_number_of_formants must be a multiple of 0.5 "
                         f"between 1 and 500, got {n}")
    return int(n) if n == int(n) else n


def _call_new_option(backend, option, fn, used=True):
    """Run fn. When the caller used a new option (``used``), a TypeError from
    a native backend that predates it becomes a clear error; at the defaults
    fn is just called, so older wheels behave as before."""
    if not used:
        return fn()
    try:
        return fn()
    except TypeError as e:
        raise NotImplementedError(
            f"the {backend} backend installed here does not support {option}; "
            f"update it (praatfan 0.1.18 or later) or use another backend") from e


def _pitch_extra(max_candidates, very_accurate):
    """Keyword arguments for a native to_pitch_*: only the settings
    the caller changed, so older wheels keep working at the defaults."""
    extra = {}
    if max_candidates is not None:
        if int(max_candidates) != max_candidates or max_candidates < 2:
            raise ValueError("max_candidates must be a whole number of at least 2 "
                             f"(it counts the unvoiced candidate), got {max_candidates}")
        extra["max_candidates"] = int(max_candidates)
    if very_accurate:
        extra["very_accurate"] = True
    return extra


class BaseSound(ABC):
    """
    Abstract base class defining the Sound interface.

    All backend adapters must implement these methods. This ensures
    that the unified Sound class can delegate to any backend adapter
    without knowing which specific backend is being used.
    """

    @abstractmethod
    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        pass

    @abstractmethod
    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        pass

    @abstractmethod
    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        pass

    @abstractmethod
    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        pass

    @abstractmethod
    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        pass

    @abstractmethod
    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        pass

    @abstractmethod
    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        pass

    @abstractmethod
    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        pass

    @abstractmethod
    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        pass

    @abstractmethod
    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None) -> UnifiedHarmonicity:
        pass

    @abstractmethod
    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None) -> UnifiedHarmonicity:
        pass

    @abstractmethod
    def to_spectrum(self, fast=True) -> UnifiedSpectrum:
        pass

    @abstractmethod
    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0) -> UnifiedSpectrogram:
        pass

    @property
    @abstractmethod
    def n_samples(self) -> int:
        pass

    @property
    @abstractmethod
    def sampling_frequency(self) -> float:
        pass

    @property
    @abstractmethod
    def duration(self) -> float:
        pass

    @abstractmethod
    def extract_part(self, start_time: float, end_time: float) -> "BaseSound":
        """Return a same-backend adapter wrapping the extracted time window."""
        pass


class ParselmouthSound(BaseSound):
    """Adapter for parselmouth backend."""

    BACKEND = "parselmouth"

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "ParselmouthSound":
        import parselmouth
        return cls(parselmouth.Sound(str(path)))

    @classmethod
    def from_samples(cls, samples: np.ndarray, sampling_frequency: float) -> "ParselmouthSound":
        import parselmouth
        return cls(parselmouth.Sound(samples, sampling_frequency))

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        # parselmouth uses None for auto time_step, not 0.0
        ts = None if time_step == 0.0 else time_step
        result = self._inner.to_pitch_ac(
            time_step=ts, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling,
            silence_threshold=silence_threshold, voicing_threshold=voicing_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            max_number_of_candidates=15 if max_candidates is None else int(max_candidates),
            very_accurate=bool(very_accurate),
        )
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        ts = None if time_step == 0.0 else time_step
        result = self._inner.to_pitch_cc(
            time_step=ts, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling,
            silence_threshold=silence_threshold, voicing_threshold=voicing_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            max_number_of_candidates=15 if max_candidates is None else int(max_candidates),
            very_accurate=bool(very_accurate),
        )
        return UnifiedPitch(result, self.BACKEND)

    # parselmouth wraps real Praat: the whole-file statistic is computed
    # inside Praat's C++ and cannot be substituted. Per DECISIONS §3.3,
    # warn loudly on every call and run the legacy path.
    _REFERENCE_HINT = ("parselmouth can never honor it; use the praatfan, "
                       "praatfan_rust, or praatfan_gpl backend.")

    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        _warn_reference_ignored(self.BACKEND, "to_pitch_ac_referenced", self._REFERENCE_HINT)
        return self.to_pitch_ac(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        _warn_reference_ignored(self.BACKEND, "to_pitch_cc_referenced", self._REFERENCE_HINT)
        return self.to_pitch_cc(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None) -> UnifiedHarmonicity:
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_ac_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_ac(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None) -> UnifiedHarmonicity:
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_cc_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_cc(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        ts = None if time_step == 0.0 else time_step
        result = self._inner.to_formant_burg(time_step=ts, max_number_of_formants=max_number_of_formants,
                                             maximum_formant=maximum_formant, window_length=window_length,
                                             pre_emphasis_from=pre_emphasis_from)
        return UnifiedFormant(result, self.BACKEND)

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        return [
            self.to_formant_burg(
                time_step=time_step,
                max_number_of_formants=max_number_of_formants,
                maximum_formant=float(hz),
                window_length=window_length,
                pre_emphasis_from=pre_emphasis_from,
            )
            for hz in maximum_formants
        ]

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        ts = None if time_step == 0.0 else time_step
        result = self._inner.to_intensity(minimum_pitch=minimum_pitch, time_step=ts,
                                          subtract_mean=bool(subtract_mean))
        return UnifiedIntensity(result, self.BACKEND)

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity(time_step=time_step, minimum_pitch=minimum_pitch,
                                            silence_threshold=silence_threshold, periods_per_window=periods_per_window)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_cc(time_step=time_step, minimum_pitch=minimum_pitch,
                                               silence_threshold=silence_threshold, periods_per_window=periods_per_window)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_spectrum(self, fast=True) -> UnifiedSpectrum:
        result = self._inner.to_spectrum(fast=fast)
        return UnifiedSpectrum(result, self.BACKEND)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0) -> UnifiedSpectrogram:
        result = self._inner.to_spectrogram(window_length=window_length, maximum_frequency=maximum_frequency,
                                            time_step=time_step, frequency_step=frequency_step)
        return UnifiedSpectrogram(result, self.BACKEND)

    @property
    def n_samples(self) -> int:
        return self._inner.n_samples

    @property
    def sampling_frequency(self) -> float:
        return self._inner.sampling_frequency

    @property
    def duration(self) -> float:
        return self._inner.duration

    @property
    def values(self) -> np.ndarray:
        return self._inner.values[0]  # parselmouth returns 2D

    def resample(self, sample_rate: float) -> "ParselmouthSound":
        # parselmouth.Sound.resample: FFT-based, Praat-compatible
        return ParselmouthSound(self._inner.resample(sample_rate))

    def extract_part(self, start_time: float, end_time: float) -> "ParselmouthSound":
        # parselmouth's extract_part pads past the sound's bounds; clamp here
        # so the unified API matches the other backends' in-bounds slice.
        duration = self._inner.duration
        s = max(0.0, min(start_time, duration))
        e = max(s, min(end_time, duration))
        return ParselmouthSound(self._inner.extract_part(s, e))

    def __repr__(self):
        return f"Sound<parselmouth>({self.n_samples} samples, {self.sampling_frequency} Hz)"


class PraatfanPythonSound(BaseSound):
    """Adapter for praatfan Python backend."""

    BACKEND = "praatfan"

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "PraatfanPythonSound":
        from praatfan.sound import Sound as PfSound
        return cls(PfSound.from_file(path))

    @classmethod
    def from_samples(cls, samples: np.ndarray, sampling_frequency: float) -> "PraatfanPythonSound":
        from praatfan.sound import Sound as PfSound
        return cls(PfSound(samples, sampling_frequency))

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        result = self._inner.to_pitch(
            time_step=time_step, pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling, method="ac",
            voicing_threshold=voicing_threshold, silence_threshold=silence_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            max_candidates=max_candidates, very_accurate=very_accurate,
            compat=compat,
        )
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        result = self._inner.to_pitch(
            time_step=time_step, pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling, method="cc",
            voicing_threshold=voicing_threshold, silence_threshold=silence_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            max_candidates=max_candidates, very_accurate=very_accurate,
            compat=compat,
        )
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        result = self._inner.to_pitch_ac_referenced(
            time_step=time_step, pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            voicing_threshold=voicing_threshold, silence_threshold=silence_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            reference_peak=reference_peak,
        )
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        result = self._inner.to_pitch_cc_referenced(
            time_step=time_step, pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            voicing_threshold=voicing_threshold, silence_threshold=silence_threshold,
            octave_cost=octave_cost, octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            reference_peak=reference_peak,
        )
        return UnifiedPitch(result, self.BACKEND)

    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_ac_referenced(
            time_step=time_step, min_pitch=minimum_pitch,
            silence_threshold=silence_threshold,
            periods_per_window=periods_per_window,
            reference_peak=reference_peak,
        )
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_cc_referenced(
            time_step=time_step, min_pitch=minimum_pitch,
            silence_threshold=silence_threshold,
            periods_per_window=periods_per_window,
            reference_peak=reference_peak,
        )
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        result = self._inner.to_formant_burg(time_step=time_step,
                                             max_num_formants=max_number_of_formants,
                                             max_formant_hz=maximum_formant,
                                             window_length=window_length,
                                             pre_emphasis_from=pre_emphasis_from,
                                             compat=compat)
        return UnifiedFormant(result, self.BACKEND)

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        return [
            self.to_formant_burg(
                time_step=time_step,
                max_number_of_formants=max_number_of_formants,
                maximum_formant=float(hz),
                window_length=window_length,
                pre_emphasis_from=pre_emphasis_from,
                compat=compat,
            )
            for hz in maximum_formants
        ]

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        result = self._inner.to_intensity(min_pitch=minimum_pitch, time_step=time_step,
                                          subtract_mean=subtract_mean, compat=compat)
        return UnifiedIntensity(result, self.BACKEND)

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_ac(time_step=time_step, min_pitch=minimum_pitch,
                                               silence_threshold=silence_threshold,
                                               periods_per_window=periods_per_window,
                                               compat=compat)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_cc(time_step=time_step, min_pitch=minimum_pitch,
                                               silence_threshold=silence_threshold,
                                               periods_per_window=periods_per_window,
                                               compat=compat)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_spectrum(self, fast=True) -> UnifiedSpectrum:
        result = self._inner.to_spectrum(fast=fast)
        return UnifiedSpectrum(result, self.BACKEND)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0) -> UnifiedSpectrogram:
        result = self._inner.to_spectrogram(window_length=window_length,
                                            max_frequency=maximum_frequency,
                                            time_step=time_step,
                                            frequency_step=frequency_step)
        return UnifiedSpectrogram(result, self.BACKEND)

    @property
    def n_samples(self) -> int:
        return self._inner.n_samples

    @property
    def sampling_frequency(self) -> float:
        return self._inner.sample_rate

    @property
    def duration(self) -> float:
        return self._inner.duration

    @property
    def values(self) -> np.ndarray:
        return self._inner.samples

    def extract_part(self, start_time: float, end_time: float) -> "PraatfanPythonSound":
        result = self._inner.extract_part(start_time, end_time)
        return type(self)(result)

    def get_spectrum_at_time(self, time: float, window_length: float = 0.025) -> UnifiedSpectrum:
        result = self._inner.get_spectrum_at_time(time, window_length)
        return UnifiedSpectrum(result, self.BACKEND)

    def get_spectral_moments_at_times(self, times: np.ndarray, window_length: float = 0.025,
                                       power: float = 2.0) -> dict:
        return self._inner.get_spectral_moments_at_times(times, window_length, power)

    def get_band_energy_at_times(self, times: np.ndarray, f_min: float, f_max: float,
                                  window_length: float = 0.025, compat: bool = False) -> np.ndarray:
        return self._inner.get_band_energy_at_times(times, f_min, f_max, window_length, compat=compat)

    def resample(self, sample_rate: float) -> "PraatfanPythonSound":
        return type(self)(self._inner.resample(sample_rate))

    def __repr__(self):
        return f"Sound<praatfan>({self.n_samples} samples, {self.sampling_frequency} Hz)"


from .pitch import Pitch as _PyPitch  # noqa: E402 - beside its only user


class _EnginePitch(_PyPitch):
    """A Pitch built from the pipe's arrays. The pipe does not carry the raw
    autocorrelation strengths, so they are refused rather than faked."""

    def raw_ac_strengths(self) -> np.ndarray:
        raise NotImplementedError(
            "raw_ac_strengths() is not available on the praatfan_wasm backend (the "
            "engine's JSON interface does not carry it); use the praatfan_rust or "
            "praatfan backend for it.")


def _floats(values) -> np.ndarray:
    """A JSON array (``null`` = undefined) as float64, ``null`` -> nan."""
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


class PraatfanWasmSound(PraatfanPythonSound):
    """Adapter for the praatfan_wasm backend: praatfan_rust compiled to wasm32,
    run in an embedded V8 (``praatfan._wasm``).

    The engine is driven through the JSON pipe protocol, so the analyses the
    pipe carries run in WASM: pitch (AC/CC), formant (Burg), intensity,
    harmonicity (AC/CC), spectral moments and band energy at times. Everything
    else -- the ``*_referenced`` analyses, Spectrum, Spectrogram, extract_part,
    resample -- is the inherited pure-Python implementation. Results are the
    pure-Python result classes, built from the engine's arrays.
    """

    BACKEND = "praatfan_wasm"

    def _run(self, analyses, compat=False):
        from . import _wasm
        return _wasm.run(self._inner.samples, self._inner.sample_rate, analyses,
                         compat="praat" if compat else None)

    def _pitch(self, method, time_step, pitch_floor, pitch_ceiling, voicing_threshold,
               silence_threshold, octave_cost, octave_jump_cost, voiced_unvoiced_cost,
               max_candidates=None, very_accurate=False, compat=False):
        from .pitch import PitchCandidate, PitchFrame
        extra = _pitch_extra(max_candidates, very_accurate)
        (r,) = self._run([{
            "type": "pitch_" + method, "time_step": float(time_step),
            "pitch_floor": float(pitch_floor), "pitch_ceiling": float(pitch_ceiling),
            "voicing_threshold": float(voicing_threshold),
            "silence_threshold": float(silence_threshold),
            "octave_cost": float(octave_cost), "octave_jump_cost": float(octave_jump_cost),
            "voiced_unvoiced_cost": float(voiced_unvoiced_cost), **extra,
        }], compat)
        frames = []
        for t, f, st in zip(r["times"], _floats(r["frequencies"]), _floats(r["strengths"])):
            frames.append(PitchFrame(time=t, candidates=[PitchCandidate(f, st)],
                                     intensity=np.nan))
        if time_step <= 0:
            time_step = (0.25 if method == "cc" else 0.75) / pitch_floor
        return UnifiedPitch(_EnginePitch(frames, time_step, pitch_floor, pitch_ceiling),
                            self.BACKEND)

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        return self._pitch("ac", time_step, pitch_floor, pitch_ceiling, voicing_threshold,
                           silence_threshold, octave_cost, octave_jump_cost,
                           voiced_unvoiced_cost, max_candidates, very_accurate, compat)

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        return self._pitch("cc", time_step, pitch_floor, pitch_ceiling, voicing_threshold,
                           silence_threshold, octave_cost, octave_jump_cost,
                           voiced_unvoiced_cost, max_candidates, very_accurate, compat)

    @staticmethod
    def _formant_request(time_step, max_number_of_formants, maximum_formant,
                         window_length, pre_emphasis_from):
        return {"type": "formant_burg", "time_step": float(time_step),
                "max_num_formants": _formant_count_arg(max_number_of_formants),
                "max_formant_hz": float(maximum_formant),
                "window_length": float(window_length),
                "pre_emphasis_from": float(pre_emphasis_from)}

    def _formant(self, r, time_step, max_number_of_formants, maximum_formant,
                 window_length) -> UnifiedFormant:
        from .formant import Formant, FormantFrame, FormantPoint
        tracks = {k: _floats(v) for k, v in r.items() if k[:1] in "FB" and k[1:].isdigit()}
        frames = []
        for i, (t, n) in enumerate(zip(r["times"], r["n_formants"])):
            points = [FormantPoint(tracks[f"F{k}"][i], tracks[f"B{k}"][i])
                      for k in range(1, n + 1)]
            frames.append(FormantFrame(time=t, formants=points))
        if time_step <= 0:
            time_step = window_length / 4.0
        return UnifiedFormant(Formant(frames, time_step, maximum_formant,
                                      int(np.floor(max_number_of_formants))), self.BACKEND)

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        (r,) = self._run([self._formant_request(time_step, max_number_of_formants,
                                                maximum_formant, window_length,
                                                pre_emphasis_from)], compat)
        return self._formant(r, time_step, max_number_of_formants, maximum_formant,
                             window_length)

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        # one request: the samples cross into the engine once for every ceiling
        ceilings = [float(hz) for hz in maximum_formants]
        if not ceilings:
            return []
        results = self._run([self._formant_request(time_step, max_number_of_formants, hz,
                                                   window_length, pre_emphasis_from)
                             for hz in ceilings], compat)
        return [self._formant(r, time_step, max_number_of_formants, hz, window_length)
                for r, hz in zip(results, ceilings)]

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        from .intensity import Intensity
        req = {"type": "intensity", "min_pitch": float(minimum_pitch),
               "time_step": float(time_step)}
        if not subtract_mean:
            req["subtract_mean"] = False
        (r,) = self._run([req], compat)
        if time_step <= 0:
            time_step = 0.8 / minimum_pitch
        return UnifiedIntensity(Intensity(np.asarray(r["times"], dtype=np.float64),
                                          _floats(r["values"]), time_step, minimum_pitch),
                                self.BACKEND)

    def _harmonicity(self, method, time_step, minimum_pitch, silence_threshold,
                     periods_per_window, compat=False) -> UnifiedHarmonicity:
        from .harmonicity import Harmonicity
        (r,) = self._run([{"type": "harmonicity_" + method, "time_step": float(time_step),
                           "min_pitch": float(minimum_pitch),
                           "silence_threshold": float(silence_threshold),
                           "periods_per_window": float(periods_per_window)}], compat)
        return UnifiedHarmonicity(Harmonicity(np.asarray(r["times"], dtype=np.float64),
                                              _floats(r["values"]), time_step, minimum_pitch),
                                  self.BACKEND)

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        from .harmonicity import _warn_if_ill_conditioned
        _warn_if_ill_conditioned(periods_per_window)
        return self._harmonicity("ac", time_step, minimum_pitch, silence_threshold,
                                 periods_per_window, compat)

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        return self._harmonicity("cc", time_step, minimum_pitch, silence_threshold,
                                 periods_per_window, compat)

    def get_spectral_moments_at_times(self, times: np.ndarray, window_length: float = 0.025,
                                      power: float = 2.0) -> dict:
        times = np.asarray(times, dtype=np.float64)
        (r,) = self._run([{"type": "spectral_moments", "times": times.tolist(),
                           "window_length": float(window_length), "power": float(power)}])
        out = {"times": times}
        for k in ("center_of_gravity", "standard_deviation", "skewness", "kurtosis"):
            out[k] = _floats(r[k])
        return out

    def get_band_energy_at_times(self, times: np.ndarray, f_min: float, f_max: float,
                                 window_length: float = 0.025, compat: bool = False) -> np.ndarray:
        times = np.asarray(times, dtype=np.float64)
        (r,) = self._run([{"type": "band_energy", "times": times.tolist(),
                           "window_length": float(window_length),
                           "f_min": float(f_min), "f_max": float(f_max)}], compat)
        return _floats(r["values"])

    def __repr__(self):
        return f"Sound<praatfan_wasm>({self.n_samples} samples, {self.sampling_frequency} Hz)"


def _reattribute_native_ppw_warning(periods_per_window, call_native):
    """
    Run a native harmonicity call, moving its ill-conditioning warning onto the
    user's own frame.

    The PyO3 binding raises the FutureWarning with stacklevel 1, which is right
    for a direct ``praatfan_rust`` call but lands on this file when the call
    arrives through the selector. That matters beyond tidiness: the default
    warning filter dedupes on the attributed (module, lineno), so every
    ill-conditioned call in a process would collapse into one visible warning.
    Suppress the native one and re-raise it from here, where
    ``_warn_if_ill_conditioned`` walks the stack out to the caller.
    """
    from .harmonicity import _warn_if_ill_conditioned

    _warn_if_ill_conditioned(periods_per_window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return call_native()


class PraatfanRustSound(BaseSound):
    """Adapter for praatfan Rust/PyO3 backend."""

    BACKEND = "praatfan_rust"

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "PraatfanRustSound":
        import praatfan_rust
        return cls(praatfan_rust.Sound(str(path)))

    @classmethod
    def from_samples(cls, samples: np.ndarray, sampling_frequency: float) -> "PraatfanRustSound":
        import praatfan_rust
        return cls(praatfan_rust.Sound(samples, sampling_frequency=sampling_frequency))

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        extra = _pitch_extra(max_candidates, very_accurate)
        if compat:
            extra["compat"] = True
        result = _call_new_option(self.BACKEND, "max_candidates / very_accurate / compat",
                                  lambda: self._inner.to_pitch_ac(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost, **extra), extra)
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        extra = _pitch_extra(max_candidates, very_accurate)
        if compat:
            extra["compat"] = True
        result = _call_new_option(self.BACKEND, "max_candidates / very_accurate / compat",
                                  lambda: self._inner.to_pitch_cc(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost, **extra), extra)
        return UnifiedPitch(result, self.BACKEND)

    _REFERENCE_HINT = "Upgrade the praatfan_rust wheel to get native support."

    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        if hasattr(self._inner, "to_pitch_ac_referenced"):
            result = self._inner.to_pitch_ac_referenced(
                time_step, pitch_floor, pitch_ceiling,
                voicing_threshold, silence_threshold,
                octave_cost, octave_jump_cost, voiced_unvoiced_cost,
                reference_peak,
            )
            return UnifiedPitch(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_pitch_ac_referenced", self._REFERENCE_HINT)
        return self.to_pitch_ac(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        if hasattr(self._inner, "to_pitch_cc_referenced"):
            result = self._inner.to_pitch_cc_referenced(
                time_step, pitch_floor, pitch_ceiling,
                voicing_threshold, silence_threshold,
                octave_cost, octave_jump_cost, voiced_unvoiced_cost,
                reference_peak,
            )
            return UnifiedPitch(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_pitch_cc_referenced", self._REFERENCE_HINT)
        return self.to_pitch_cc(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None) -> UnifiedHarmonicity:
        if hasattr(self._inner, "to_harmonicity_ac_referenced"):
            result = _reattribute_native_ppw_warning(
                periods_per_window,
                lambda: self._inner.to_harmonicity_ac_referenced(
                    time_step, minimum_pitch, silence_threshold,
                    periods_per_window, reference_peak,
                ),
            )
            return UnifiedHarmonicity(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_ac_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_ac(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None) -> UnifiedHarmonicity:
        if hasattr(self._inner, "to_harmonicity_cc_referenced"):
            result = self._inner.to_harmonicity_cc_referenced(
                time_step, minimum_pitch, silence_threshold,
                periods_per_window, reference_peak,
            )
            return UnifiedHarmonicity(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_cc_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_cc(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        kw = {"compat": True} if compat else {}
        result = _call_new_option(self.BACKEND, "half values of max_number_of_formants / compat",
                                  lambda: self._inner.to_formant_burg(
            time_step, _formant_count_arg(max_number_of_formants),
            maximum_formant, window_length, pre_emphasis_from, **kw),
            compat or float(max_number_of_formants) != int(float(max_number_of_formants)))
        return UnifiedFormant(result, self.BACKEND)

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        ceilings = [float(hz) for hz in maximum_formants]
        kw = {"compat": True} if compat else {}
        n = _formant_count_arg(max_number_of_formants)
        results = _call_new_option(self.BACKEND, "half values of max_number_of_formants / compat",
                                   lambda: self._inner.to_formant_burg_multi(
            ceilings, time_step, n,
            window_length, pre_emphasis_from, **kw,
        ), compat or n != int(n))
        return [UnifiedFormant(r, self.BACKEND) for r in results]

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        if subtract_mean and not compat:
            result = self._inner.to_intensity(minimum_pitch, time_step)
        else:
            kw = {"compat": True} if compat else {}
            result = _call_new_option(self.BACKEND, "subtract_mean / compat", lambda: self._inner.to_intensity(
                minimum_pitch, time_step, subtract_mean=subtract_mean, **kw))
        return UnifiedIntensity(result, self.BACKEND)

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        result = _reattribute_native_ppw_warning(
            periods_per_window,
            lambda: _call_new_option(self.BACKEND, "compat", lambda: self._inner.to_harmonicity_ac(
                time_step, minimum_pitch, silence_threshold, periods_per_window,
                **({"compat": True} if compat else {})), compat),
        )
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        result = _call_new_option(self.BACKEND, "compat", lambda: self._inner.to_harmonicity_cc(
            time_step, minimum_pitch, silence_threshold, periods_per_window,
            **({"compat": True} if compat else {})), compat)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_spectrum(self, fast=True) -> UnifiedSpectrum:
        result = self._inner.to_spectrum(fast)
        return UnifiedSpectrum(result, self.BACKEND)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0) -> UnifiedSpectrogram:
        result = self._inner.to_spectrogram(window_length, maximum_frequency,
                                            time_step, frequency_step)
        return UnifiedSpectrogram(result, self.BACKEND)

    @property
    def n_samples(self) -> int:
        return self._inner.n_samples

    @property
    def sampling_frequency(self) -> float:
        return self._inner.sampling_frequency

    @property
    def duration(self) -> float:
        return self._inner.duration

    @property
    def values(self) -> np.ndarray:
        return self._inner.values()

    def resample(self, sample_rate: float) -> "PraatfanRustSound":
        return PraatfanRustSound(self._inner.resample(sample_rate))

    def extract_part(self, start_time: float, end_time: float) -> "PraatfanRustSound":
        return PraatfanRustSound(self._inner.extract_part(start_time, end_time))

    def __repr__(self):
        return f"Sound<praatfan_rust>({self.n_samples} samples, {self.sampling_frequency} Hz)"


class PraatfanCoreSound(BaseSound):
    """Adapter for praatfan_gpl backend."""

    BACKEND = "praatfan_gpl"

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "PraatfanCoreSound":
        import praatfan_gpl
        return cls(praatfan_gpl.Sound.from_file(str(path)))

    @classmethod
    def from_samples(cls, samples: np.ndarray, sampling_frequency: float) -> "PraatfanCoreSound":
        import praatfan_gpl
        return cls(praatfan_gpl.Sound(samples, sampling_frequency))

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        # praatfan_gpl's to_pitch is the AC method.
        extra = _pitch_extra(max_candidates, very_accurate)
        result = _call_new_option(self.BACKEND, "max_candidates / very_accurate",
                                  lambda: self._inner.to_pitch(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold=voicing_threshold,
            silence_threshold=silence_threshold,
            octave_cost=octave_cost,
            octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost, **extra), extra)
        return UnifiedPitch(result, self.BACKEND)

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14,
                    max_candidates=None, very_accurate=False, compat=False) -> UnifiedPitch:
        # Native FCC cross-correlation if the wheel exposes it; older wheels
        # (pre-native-CC) fall back to autocorrelation with a warning.
        extra = _pitch_extra(max_candidates, very_accurate)
        if hasattr(self._inner, "to_pitch_cc"):
            result = _call_new_option(self.BACKEND, "max_candidates / very_accurate",
                                      lambda: self._inner.to_pitch_cc(
                time_step, pitch_floor, pitch_ceiling,
                voicing_threshold=voicing_threshold,
                silence_threshold=silence_threshold,
                octave_cost=octave_cost,
                octave_jump_cost=octave_jump_cost,
                voiced_unvoiced_cost=voiced_unvoiced_cost, **extra), extra)
            return UnifiedPitch(result, self.BACKEND)
        if extra:
            raise NotImplementedError(
                "this praatfan_gpl wheel has no native CC pitch, so it cannot "
                "honour max_candidates / very_accurate; update it")
        import warnings
        warnings.warn(
            "praatfan_gpl wheel does not expose to_pitch_cc; falling back to "
            "autocorrelation. Upgrade praatfan_gpl to get native CC pitch.",
            UserWarning,
            stacklevel=2,
        )
        result = self._inner.to_pitch(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold=voicing_threshold,
            silence_threshold=silence_threshold,
            octave_cost=octave_cost,
            octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
        )
        return UnifiedPitch(result, self.BACKEND)

    _REFERENCE_HINT = ("Upgrade the praatfan_gpl wheel to a version that "
                       "implements the speech-reference contract.")

    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        if hasattr(self._inner, "to_pitch_ac_referenced"):
            result = self._inner.to_pitch_ac_referenced(
                time_step, pitch_floor, pitch_ceiling,
                voicing_threshold=voicing_threshold,
                silence_threshold=silence_threshold,
                octave_cost=octave_cost,
                octave_jump_cost=octave_jump_cost,
                voiced_unvoiced_cost=voiced_unvoiced_cost,
                reference_peak=reference_peak,
            )
            return UnifiedPitch(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_pitch_ac_referenced", self._REFERENCE_HINT)
        return self.to_pitch_ac(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None) -> UnifiedPitch:
        if hasattr(self._inner, "to_pitch_cc_referenced"):
            result = self._inner.to_pitch_cc_referenced(
                time_step, pitch_floor, pitch_ceiling,
                voicing_threshold=voicing_threshold,
                silence_threshold=silence_threshold,
                octave_cost=octave_cost,
                octave_jump_cost=octave_jump_cost,
                voiced_unvoiced_cost=voiced_unvoiced_cost,
                reference_peak=reference_peak,
            )
            return UnifiedPitch(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_pitch_cc_referenced", self._REFERENCE_HINT)
        return self.to_pitch_cc(time_step, pitch_floor, pitch_ceiling,
                                voicing_threshold, silence_threshold,
                                octave_cost, octave_jump_cost, voiced_unvoiced_cost)

    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None) -> UnifiedHarmonicity:
        if hasattr(self._inner, "to_harmonicity_ac_referenced"):
            result = self._inner.to_harmonicity_ac_referenced(
                time_step, minimum_pitch, silence_threshold,
                periods_per_window, reference_peak=reference_peak,
            )
            return UnifiedHarmonicity(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_ac_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_ac(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None) -> UnifiedHarmonicity:
        if hasattr(self._inner, "to_harmonicity_cc_referenced"):
            result = self._inner.to_harmonicity_cc_referenced(
                time_step, minimum_pitch, silence_threshold,
                periods_per_window, reference_peak=reference_peak,
            )
            return UnifiedHarmonicity(result, self.BACKEND)
        _warn_reference_ignored(self.BACKEND, "to_harmonicity_cc_referenced", self._REFERENCE_HINT)
        return self.to_harmonicity_cc(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window)

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=False) -> UnifiedFormant:
        result = _call_new_option(self.BACKEND, "half values of max_number_of_formants",
                                  lambda: self._inner.to_formant_burg(
            time_step, _formant_count_arg(max_number_of_formants),
            maximum_formant, window_length, pre_emphasis_from),
            float(max_number_of_formants) != int(float(max_number_of_formants)))
        return UnifiedFormant(result, self.BACKEND)

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=False) -> List[UnifiedFormant]:
        ceilings = [float(hz) for hz in maximum_formants]
        if hasattr(self._inner, "to_formant_burg_multi"):
            # praatfan_gpl signature: (time_step, max_num_formants,
            # max_formants_hz, window_length, pre_emphasis_from), all positional.
            n = _formant_count_arg(max_number_of_formants)
            results = _call_new_option(self.BACKEND, "half values of max_number_of_formants",
                                       lambda: self._inner.to_formant_burg_multi(
                time_step, n, ceilings,
                window_length, pre_emphasis_from,
            ), n != int(n))
            return [UnifiedFormant(r, self.BACKEND) for r in results]
        return [
            self.to_formant_burg(
                time_step=time_step,
                max_number_of_formants=max_number_of_formants,
                maximum_formant=hz,
                window_length=window_length,
                pre_emphasis_from=pre_emphasis_from,
            )
            for hz in ceilings
        ]

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0,
                     subtract_mean=True, compat=False) -> UnifiedIntensity:
        if subtract_mean:
            result = self._inner.to_intensity(minimum_pitch, time_step)
        else:
            result = _call_new_option(self.BACKEND, "subtract_mean", lambda: self._inner.to_intensity(
                minimum_pitch, time_step, subtract_mean=False))
        return UnifiedIntensity(result, self.BACKEND)

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_ac(time_step, minimum_pitch,
                                               silence_threshold, periods_per_window)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=False) -> UnifiedHarmonicity:
        result = self._inner.to_harmonicity_cc(time_step, minimum_pitch,
                                               silence_threshold, periods_per_window)
        return UnifiedHarmonicity(result, self.BACKEND)

    def to_spectrum(self, fast=True) -> UnifiedSpectrum:
        result = self._inner.to_spectrum(fast)
        return UnifiedSpectrum(result, self.BACKEND)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0) -> UnifiedSpectrogram:
        # praatfan_gpl requires window_shape argument
        result = self._inner.to_spectrogram(window_length, maximum_frequency,
                                            time_step, frequency_step, "Gaussian")
        return UnifiedSpectrogram(result, self.BACKEND)

    @property
    def n_samples(self) -> int:
        return self._inner.num_samples

    @property
    def sampling_frequency(self) -> float:
        return self._inner.sample_rate

    @property
    def duration(self) -> float:
        return self._inner.duration

    @property
    def values(self) -> np.ndarray:
        # praatfan_gpl samples is a method, not a property
        return np.array(self._inner.samples())

    def extract_part(self, start_time: float, end_time: float) -> "PraatfanCoreSound":
        # praatfan_gpl signature: extract_part(start_time, end_time,
        #   window_shape, relative_width, preserve_times), all positional.
        # Rectangular / relative_width=1.0 / preserve_times=False → plain slice.
        if hasattr(self._inner, "extract_part"):
            return PraatfanCoreSound(
                self._inner.extract_part(start_time, end_time, "Rectangular", 1.0, False)
            )
        # Older wheels: reconstruct from samples.
        import praatfan_gpl
        samples = np.asarray(self._inner.samples())
        sr = self._inner.sample_rate
        n = len(samples)
        a = max(0, min(n, rhalf(start_time * sr)))
        b = max(a, min(n, rhalf(end_time * sr)))
        return PraatfanCoreSound(praatfan_gpl.Sound(samples[a:b].copy(), sr))

    def resample(self, sample_rate: float) -> "PraatfanCoreSound":
        # praatfan_gpl's resample is Praat-FFT-based (bit-accurate vs parselmouth).
        # Older wheels lack it — fall back to scipy via _resample helper.
        if hasattr(self._inner, "resample"):
            return PraatfanCoreSound(self._inner.resample(sample_rate))
        import praatfan_gpl
        from .formant import _resample
        current_rate = self._inner.sample_rate
        if sample_rate == current_rate:
            return self
        new_samples = _resample(
            np.asarray(self._inner.samples()), current_rate, sample_rate
        )
        return PraatfanCoreSound(praatfan_gpl.Sound(new_samples, sample_rate))

    def __repr__(self):
        return f"Sound<praatfan_gpl>({self.n_samples} samples, {self.sampling_frequency} Hz)"


# =============================================================================
# Unified Sound Class
# =============================================================================
#
# This is the main public API. Users create Sound objects and call analysis
# methods on them. The Sound class:
#   1. Selects the appropriate backend (or uses the user-specified one)
#   2. Creates a backend-specific adapter
#   3. Delegates method calls to the adapter
#   4. Returns Unified* result objects for consistent access
#
# The Sound class also provides fallback implementations for methods that
# aren't available in all backends (e.g., per-window spectral extraction).
# =============================================================================

class Sound:
    """
    Unified Sound class that delegates to the selected backend.

    This class provides a consistent API regardless of which backend is used.
    Users should interact with this class rather than backend-specific classes.

    The backend is selected based on (in order of priority):
        1. set_backend() if called programmatically
        2. PRAATFAN_BACKEND environment variable
        3. Config file (~/.praatfan/config.toml or ./praatfan.toml)
        4. Auto-detect: praatfan_rust > praatfan_gpl > praatfan_wasm > praatfan
           (parselmouth only when requested by name)

    Example:
        # Load from file
        sound = Sound("audio.wav")

        # Or from numpy array
        sound = Sound(samples, sampling_frequency=16000)

        # Analyze
        pitch = sound.to_pitch_ac()
        formant = sound.to_formant_burg()

        # Results have consistent API
        f0 = pitch.values()  # numpy array of F0 values
    """

    def __init__(self, samples_or_path: Union[str, Path, np.ndarray],
                 sampling_frequency: Optional[float] = None,
                 gapless: Union[bool, str, None] = None):
        """
        Create a Sound from a file path or numpy array.

        Args:
            samples_or_path: Either a path to an audio file, or a numpy array of samples
            sampling_frequency: Sample rate in Hz (required if providing samples)
            gapless: how to decode an MP3 file. True trims the encoder delay
                and padding, so the samples line up with the original audio;
                False keeps every decoded sample (an ffmpeg/LAME MP3 then
                starts 1105 samples late); "praat" cuts the sound where Praat
                starts and ends it (docs/pipe-sound.md). None (default): the
                backend's own way, except that the open backends (praatfan,
                praatfan_rust, praatfan_wasm) use "praat" when the session's
                compat is "praat" at load time. Pass a value for the same
                samples on every backend. Other formats decode the same
                either way. False and "praat" need praatfan_rust 0.1.18+ or
                the wasm bundle (praatfan[wasm]).
        """
        backend = _select_backend()

        if isinstance(samples_or_path, (str, Path)):
            self._inner = self._load_from_file(backend, samples_or_path, gapless)
        else:
            if sampling_frequency is None:
                raise ValueError("sampling_frequency is required when providing samples")
            self._inner = self._load_from_samples(backend, samples_or_path, sampling_frequency)

        self._backend = backend

    @classmethod
    def _load_from_file(cls, backend: str, path: Union[str, Path],
                        gapless: Union[bool, str, None] = None) -> BaseSound:
        gapless = _check_gapless(gapless)
        if (gapless is None and backend in _OPEN_BACKENDS and _is_mp3(path)
                and get_compat() == "praat"):
            gapless = "praat"
        if gapless is not None and _is_mp3(path):
            # The open backends trim natively; elsewhere (and to keep the
            # delay) decode here so every backend gets the same samples.
            if not (gapless is True and backend in _OPEN_BACKENDS):
                samples, sr = _decode_mp3(path, gapless)
                return cls._load_from_samples(backend, samples, sr)
        if backend == "parselmouth":
            return ParselmouthSound.from_file(path)
        elif backend == "praatfan":
            return PraatfanPythonSound.from_file(path)
        elif backend == "praatfan_rust":
            return PraatfanRustSound.from_file(path)
        elif backend == "praatfan_gpl":
            return PraatfanCoreSound.from_file(path)
        elif backend == "praatfan_wasm":
            return PraatfanWasmSound.from_file(path)
        else:
            raise BackendNotAvailableError(f"Unknown backend: {backend}")

    @staticmethod
    def _load_from_samples(backend: str, samples: np.ndarray, sampling_frequency: float) -> BaseSound:
        # Backends that hand the buffer to native code need contiguous float64
        # (a column slice such as data[:, 0] is strided).
        samples = np.ascontiguousarray(samples, dtype=np.float64)
        if backend == "parselmouth":
            return ParselmouthSound.from_samples(samples, sampling_frequency)
        elif backend == "praatfan":
            return PraatfanPythonSound.from_samples(samples, sampling_frequency)
        elif backend == "praatfan_rust":
            return PraatfanRustSound.from_samples(samples, sampling_frequency)
        elif backend == "praatfan_gpl":
            return PraatfanCoreSound.from_samples(samples, sampling_frequency)
        elif backend == "praatfan_wasm":
            return PraatfanWasmSound.from_samples(samples, sampling_frequency)
        else:
            raise BackendNotAvailableError(f"Unknown backend: {backend}")

    @classmethod
    def from_file(cls, path: Union[str, Path], gapless: Union[bool, str, None] = None) -> "Sound":
        """Load audio from a file (``gapless``: see the constructor)."""
        return cls(path, gapless=gapless)

    # Delegate all methods to the inner backend

    def to_pitch_ac(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14, max_candidates=None, very_accurate=False,
                    compat=None):
        """Compute pitch using autocorrelation method.

        Accepts the full Boersma (1993) parameter set. Lower ``silence_threshold``
        on files where a single loud transient (click, cough) dominates the
        global peak and spuriously triggers silence detection on voiced frames.
        ``max_candidates`` / ``very_accurate`` are Praat's settings of the same
        name (``None`` / ``False`` keep praatfan's defaults).

        ``compat``: ``"praat"`` gets as close to Praat's own output as the
        backend can, ``"default"`` keeps praatfan's values; ``None`` (default)
        follows :func:`set_compat` / ``PRAATFAN_COMPAT`` / the config file.
        The same argument exists on the pitch, harmonicity, intensity and
        formant methods. Spectrum and spectrogram are not covered, and the
        ``*_referenced`` methods replace Praat's amplitude reference by
        design, so there it is ignored with a :class:`CompatIgnoredWarning`.
        """
        return self._inner.to_pitch_ac(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost,
            max_candidates=max_candidates, very_accurate=very_accurate,
            compat=_want_compat(compat),
        )

    def to_pitch_cc(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                    voicing_threshold=0.45, silence_threshold=0.03,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14, max_candidates=None, very_accurate=False,
                    compat=None):
        """Compute pitch using cross-correlation method. See :meth:`to_pitch_ac` for parameters."""
        return self._inner.to_pitch_cc(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost,
            max_candidates=max_candidates, very_accurate=very_accurate,
            compat=_want_compat(compat),
        )

    def to_pitch(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                 voicing_threshold=0.45, silence_threshold=0.03,
                 octave_cost=0.01, octave_jump_cost=0.35,
                 voiced_unvoiced_cost=0.14, max_candidates=None, very_accurate=False,
                 compat=None):
        """Compute pitch (alias for to_pitch_ac)."""
        return self.to_pitch_ac(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost,
            max_candidates=max_candidates, very_accurate=very_accurate, compat=compat,
        )

    def to_pitch_ac_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None, compat=None):
        """Compute pitch (AC) against a speech-scoped amplitude reference.

        Like :meth:`to_pitch_ac`, but the whole-file amplitude statistic
        (``global_peak``) is replaced by ``reference_peak``. With the default
        ``None``, the reference is estimated internally via
        :func:`estimate_speech_reference` — robust on long recordings where a
        single loud event (click, laugh, interviewer) would otherwise
        suppress voicing file-wide. :meth:`to_pitch_ac` itself is unchanged
        (exact legacy/Praat-parity behavior).

        Backends without native support (parselmouth always; outdated
        praatfan_gpl / praatfan_rust wheels) emit a loud
        :class:`ReferencePeakIgnoredWarning` on every call and run the
        legacy path.
        """
        _referenced_ignores_compat("to_pitch_ac_referenced", compat)
        return self._inner.to_pitch_ac_referenced(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost,
            reference_peak,
        )

    def to_pitch_cc_referenced(self, time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                               voicing_threshold=0.45, silence_threshold=0.03,
                               octave_cost=0.01, octave_jump_cost=0.35,
                               voiced_unvoiced_cost=0.14,
                               reference_peak=None, compat=None):
        """Compute pitch (CC) against a speech-scoped amplitude reference.

        See :meth:`to_pitch_ac_referenced` for semantics.
        """
        _referenced_ignores_compat("to_pitch_cc_referenced", compat)
        return self._inner.to_pitch_cc_referenced(
            time_step, pitch_floor, pitch_ceiling,
            voicing_threshold, silence_threshold,
            octave_cost, octave_jump_cost, voiced_unvoiced_cost,
            reference_peak,
        )

    def to_formant_burg(self, time_step=0.0, max_number_of_formants=5,
                        maximum_formant=5500.0, window_length=0.025,
                        pre_emphasis_from=50.0, compat=None):
        """Compute formants using Burg's LPC method."""
        return self._inner.to_formant_burg(time_step, max_number_of_formants,
                                           maximum_formant, window_length,
                                           pre_emphasis_from, compat=_want_compat(compat))

    def to_formant_burg_multi(self, maximum_formants, time_step=0.0,
                              max_number_of_formants=5, window_length=0.025,
                              pre_emphasis_from=50.0, compat=None):
        """Compute Burg-LPC formants for each ceiling in ``maximum_formants``.

        Equivalent to calling :meth:`to_formant_burg` once per ceiling with all
        other parameters fixed; returns a list of Formant objects in input
        order. The praatfan_rust backend runs ceilings in parallel (rayon) with
        the GIL released; other backends loop.
        """
        return self._inner.to_formant_burg_multi(
            maximum_formants, time_step, max_number_of_formants,
            window_length, pre_emphasis_from, compat=_want_compat(compat),
        )

    def to_intensity(self, minimum_pitch=100.0, time_step=0.0, subtract_mean=True,
                     compat=None):
        """Compute intensity contour (``subtract_mean``: Praat's "Subtract mean")."""
        return self._inner.to_intensity(minimum_pitch, time_step, subtract_mean=subtract_mean,
                                        compat=_want_compat(compat))

    def to_harmonicity_ac(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=4.5, compat=None):
        """Compute harmonicity using autocorrelation method."""
        return self._inner.to_harmonicity_ac(time_step, minimum_pitch,
                                             silence_threshold, periods_per_window,
                                             compat=_want_compat(compat))

    def to_harmonicity_cc(self, time_step=0.01, minimum_pitch=75.0,
                          silence_threshold=0.1, periods_per_window=1.0, compat=None):
        """Compute harmonicity using cross-correlation method."""
        return self._inner.to_harmonicity_cc(time_step, minimum_pitch,
                                             silence_threshold, periods_per_window,
                                             compat=_want_compat(compat))

    def to_harmonicity_ac_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=4.5,
                                     reference_peak=None, compat=None):
        """Compute HNR (AC) against a speech-scoped amplitude reference.

        See :meth:`to_pitch_ac_referenced` for semantics.
        """
        _referenced_ignores_compat("to_harmonicity_ac_referenced", compat)
        return self._inner.to_harmonicity_ac_referenced(
            time_step, minimum_pitch, silence_threshold,
            periods_per_window, reference_peak,
        )

    def to_harmonicity_cc_referenced(self, time_step=0.01, minimum_pitch=75.0,
                                     silence_threshold=0.1, periods_per_window=1.0,
                                     reference_peak=None, compat=None):
        """Compute HNR (CC) against a speech-scoped amplitude reference.

        See :meth:`to_pitch_ac_referenced` for semantics.
        """
        _referenced_ignores_compat("to_harmonicity_cc_referenced", compat)
        return self._inner.to_harmonicity_cc_referenced(
            time_step, minimum_pitch, silence_threshold,
            periods_per_window, reference_peak,
        )

    def to_harmonicity(self, time_step=0.01, minimum_pitch=75.0,
                       silence_threshold=0.1, periods_per_window=4.5, compat=None):
        """Compute harmonicity (alias for to_harmonicity_ac)."""
        return self.to_harmonicity_ac(time_step, minimum_pitch,
                                      silence_threshold, periods_per_window, compat=compat)

    def to_spectrum(self, fast=True):
        """Compute spectrum (single-frame FFT)."""
        return self._inner.to_spectrum(fast)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0,
                       time_step=0.002, frequency_step=20.0):
        """Compute spectrogram."""
        return self._inner.to_spectrogram(window_length, maximum_frequency,
                                          time_step, frequency_step)

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return self._inner.n_samples

    @property
    def sampling_frequency(self) -> float:
        """Sample rate in Hz."""
        return self._inner.sampling_frequency

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return self._inner.duration

    def get_total_duration(self) -> float:
        """Get total duration in seconds (parselmouth compatibility)."""
        return self.duration

    @property
    def values(self) -> np.ndarray:
        """Audio samples as numpy array."""
        return self._inner.values

    @property
    def backend(self) -> str:
        """The backend being used."""
        return self._backend

    # =========================================================================
    # Per-Window Spectral Feature Extraction
    # =========================================================================
    #
    # These methods extract spectral features at specific time points. They are
    # useful for analyzing spectral characteristics aligned with other measurements
    # like formants or pitch.
    #
    # Design principle: If the backend has a native implementation, use it.
    # Otherwise, compose from simpler methods that all backends support:
    #   extract_part() -> to_spectrum() -> spectral moment methods
    #
    # This ensures all backends work, even if some are more efficient than others.
    # =========================================================================

    def resample(self, sample_rate: float) -> "Sound":
        """
        Return a new Sound resampled to *sample_rate* (Hz).

        Uses the backend's own resample when it has one; otherwise the
        built-in two-stage resampler (FFT brick-wall low-pass when
        downsampling, then Hann-windowed sinc interpolation).

        Resamples in either direction; the same rate returns a copy. (Until
        0.1.14 a higher rate also returned a copy at the old rate.) If a
        backend's native resample does not reach the requested rate, the
        built-in resampler is used instead.
        Pre-resampling to exactly ``2 * maximum_formant`` before to_formant_burg
        makes its internal resample a no-op, enabling caching across repeated
        Burg calls at the same ceiling.
        """
        current_rate = self.sampling_frequency

        if sample_rate == current_rate:
            new_sound = Sound.__new__(Sound)
            new_sound._inner = self._load_from_samples(
                self._backend, np.asarray(self.values).copy(), current_rate
            )
            new_sound._backend = self._backend
            return new_sound

        # Native path: delegate to backend when available. A backend that
        # declines (returns its input rate) falls through to the built-in
        # resampler below.
        if hasattr(self._inner, "resample"):
            inner_resampled = self._inner.resample(sample_rate)
            inner_values = (
                inner_resampled.values
                if hasattr(inner_resampled, "values")
                else inner_resampled.samples
            )
            inner_sr = (
                inner_resampled.sampling_frequency
                if hasattr(inner_resampled, "sampling_frequency")
                else inner_resampled.sample_rate
            )
            if abs(inner_sr - sample_rate) <= 1e-6:
                new_sound = Sound.__new__(Sound)
                new_sound._inner = self._load_from_samples(
                    self._backend, np.asarray(inner_values), inner_sr
                )
                new_sound._backend = self._backend
                return new_sound

        # Fallback: resample samples here, rebuild via backend.
        from .formant import _resample
        new_samples = _resample(
            np.asarray(self.values), current_rate, sample_rate
        )
        new_sound = Sound.__new__(Sound)
        new_sound._inner = self._load_from_samples(
            self._backend, new_samples, sample_rate
        )
        new_sound._backend = self._backend
        return new_sound

    def extract_part(self, start_time: float, end_time: float) -> "Sound":
        """
        Extract a portion of the sound between two time points.

        All four backends expose a native ``extract_part`` (via their adapters),
        keeping the slice in the backend's native representation — no Python
        samples round-trip. ``start_time`` and ``end_time`` are clamped to the
        sound's duration; sample rate is preserved.
        """
        inner = self._inner.extract_part(start_time, end_time)
        new_sound = Sound.__new__(Sound)
        new_sound._inner = inner
        new_sound._backend = self._backend
        return new_sound

    def get_spectrum_at_time(self, time: float, window_length: float = 0.025) -> UnifiedSpectrum:
        """
        Extract spectrum for a window centered at a specific time.

        This extracts a short segment of audio around the specified time,
        applies a window, and computes the FFT.

        Args:
            time: Center time in seconds.
            window_length: Window length in seconds (default 25ms).

        Returns:
            UnifiedSpectrum object for the extracted window.

        Note:
            If time is near the start or end of the sound, the window
            will be truncated to fit within the sound duration.
        """
        if hasattr(self._inner, 'get_spectrum_at_time'):
            # Backend has native implementation
            return self._inner.get_spectrum_at_time(time, window_length)

        # Fallback: extract_part + to_spectrum
        half_window = window_length / 2.0
        start = max(0.0, time - half_window)
        end = min(self.duration, time + half_window)
        return self.extract_part(start, end).to_spectrum()

    def get_spectral_moments_at_times(self, times: np.ndarray, window_length: float = 0.025,
                                       power: float = 2.0) -> dict:
        """
        Compute spectral moments at multiple time points.

        This is useful for extracting spectral features (center of gravity,
        spread, skewness, kurtosis) at time points aligned with other
        measurements like formant tracks.

        Args:
            times: Array of time points in seconds.
            window_length: Window length in seconds (default 25ms).
            power: Power parameter for moment calculation (default 2.0).

        Returns:
            Dictionary with keys:
                - 'times': Input time array
                - 'center_of_gravity': Spectral centroid in Hz
                - 'standard_deviation': Spectral spread in Hz
                - 'skewness': Spectral asymmetry (dimensionless)
                - 'kurtosis': Spectral peakedness (dimensionless)

        Note:
            If the backend has a native batch implementation, it is used.
            Otherwise, falls back to calling get_spectrum_at_time() in a loop.
        """
        if hasattr(self._inner, 'get_spectral_moments_at_times'):
            # Backend has native batch implementation
            return self._inner.get_spectral_moments_at_times(times, window_length, power)

        # Fallback: loop and compute moments for each time point
        times = np.asarray(times)
        n = len(times)
        cog = np.zeros(n)
        std = np.zeros(n)
        skew = np.zeros(n)
        kurt = np.zeros(n)

        for i, t in enumerate(times):
            spectrum = self.get_spectrum_at_time(t, window_length)
            cog[i] = spectrum.get_center_of_gravity(power)
            std[i] = spectrum.get_standard_deviation(power)
            skew[i] = spectrum.get_skewness(power)
            kurt[i] = spectrum.get_kurtosis(power)

        return {
            'times': times,
            'center_of_gravity': cog,
            'standard_deviation': std,
            'skewness': skew,
            'kurtosis': kurt
        }

    def get_band_energy_at_times(self, times: np.ndarray, f_min: float, f_max: float,
                                  window_length: float = 0.025, compat=None) -> np.ndarray:
        """
        Compute band energy at multiple time points.

        This computes the energy in a frequency band at each time point,
        useful for features like spectral tilt or band-limited energy ratios.

        Args:
            times: Array of time points in seconds.
            f_min: Minimum frequency in Hz.
            f_max: Maximum frequency in Hz.
            window_length: Window length in seconds (default 25ms).
            compat: None follows the session setting; "praat" counts
                partial bins as Praat does (open engines).

        Returns:
            Numpy array of band energy values (one per time point).

        Note:
            If the backend has a native batch implementation, it is used.
            Otherwise, falls back to calling get_spectrum_at_time() in a loop.
        """
        want = _want_compat(compat)
        if hasattr(self._inner, 'get_band_energy_at_times') and not (want and self._backend == "praatfan_rust"):
            # Backend has native batch implementation
            if want and self._backend in _PY_RESULT_BACKENDS:
                return self._inner.get_band_energy_at_times(times, f_min, f_max, window_length, compat=True)
            return self._inner.get_band_energy_at_times(times, f_min, f_max, window_length)

        # Fallback: loop and compute band energy for each time point
        times = np.asarray(times)
        n = len(times)
        energy = np.zeros(n)

        for i, t in enumerate(times):
            spectrum = self.get_spectrum_at_time(t, window_length)
            energy[i] = spectrum.get_band_energy(f_min, f_max, compat=compat)

        return energy

    def get_variable_band_energy_at_times(self, times: np.ndarray, f_mins: np.ndarray,
                                           f_maxs: np.ndarray, window_length: float = 0.025,
                                           compat=None) -> np.ndarray:
        """
        Compute band energy at multiple time points with variable frequency bands.

        This is useful for A1-P0 nasal ratio where the band depends on F0 at each time.

        Args:
            times: Array of time points in seconds.
            f_mins: Array of minimum frequencies (one per time point).
            f_maxs: Array of maximum frequencies (one per time point).
            window_length: Window length in seconds (default 25ms).

        Returns:
            Numpy array of band energy values (one per time point).
            NaN for time points where f_min or f_max is NaN.

        Note:
            If the backend has a native batch implementation, it is used.
            Otherwise, falls back to calling get_spectrum_at_time() in a loop.
        """
        if hasattr(self._inner, 'get_variable_band_energy_at_times'):
            return self._inner.get_variable_band_energy_at_times(times, f_mins, f_maxs, window_length)

        # Fallback: loop (slow but correct)
        times = np.asarray(times)
        f_mins = np.asarray(f_mins)
        f_maxs = np.asarray(f_maxs)
        n = len(times)
        energy = np.full(n, np.nan)

        for i, (t, f_min, f_max) in enumerate(zip(times, f_mins, f_maxs)):
            if np.isnan(f_min) or np.isnan(f_max):
                continue
            spectrum = self.get_spectrum_at_time(t, window_length)
            energy[i] = spectrum.get_band_energy(f_min, f_max, compat=compat)

        return energy

    def __repr__(self):
        return f"Sound<{self._backend}>({self.n_samples} samples, {self.sampling_frequency} Hz, {self.duration:.3f}s)"


# =============================================================================
# Speech-referenced amplitude normalization (unified estimator)
# =============================================================================

def estimate_speech_reference(samples, sample_rate, *, frame_s=0.05, hop_s=0.01,
                              speech_floor_db=30.0, reference_percentile=75.0):
    """Estimate a speech-scoped amplitude reference for normalization.

    Unified entry point: dispatches to the active backend's native
    estimator when present (praatfan_rust / praatfan_gpl), falling back
    to the pure-Python implementation. All implementations follow the
    same normative definition (DECISIONS-speech-reference-normalization.md),
    so the result does not depend on which backend is installed.

    Run once per recording; pass the resulting ``reference_peak`` to the
    ``Sound.to_pitch_*_referenced`` / ``Sound.to_harmonicity_*_referenced``
    methods (and, downstream, to any other consumer of the shared
    speech-reference contract).

    Returns:
        SpeechReference(speech_mask, frame_times, mean, std, reference_peak,
        speech_fraction)
    """
    from .speech_reference import SpeechReference, estimate_speech_reference as _pure

    samples = np.asarray(samples, dtype=np.float64)
    backend = _select_backend()

    native = None
    if backend == "praatfan_rust":
        try:
            import praatfan_rust
            native = getattr(praatfan_rust, "estimate_speech_reference", None)
        except ImportError:
            pass
    elif backend == "praatfan_gpl":
        try:
            import praatfan_gpl
            native = getattr(praatfan_gpl, "estimate_speech_reference", None)
        except ImportError:
            pass

    if native is not None:
        result = native(
            samples, float(sample_rate),
            frame_s=frame_s, hop_s=hop_s,
            speech_floor_db=speech_floor_db,
            reference_percentile=reference_percentile,
        )
        # Normalize to the shared Python dataclass regardless of backend.
        return SpeechReference(
            np.asarray(result.speech_mask, dtype=bool),
            np.asarray(result.frame_times, dtype=np.float64),
            float(result.mean),
            float(result.std),
            float(result.reference_peak),
            float(result.speech_fraction),
        )

    return _pure(
        samples, sample_rate,
        frame_s=frame_s, hop_s=hop_s,
        speech_floor_db=speech_floor_db,
        reference_percentile=reference_percentile,
    )
