"""
Formant - LPC-based formant frequency tracks.

Implementation order: Phase 6 (complex, can be parallel with Pitch)
Dependencies: None (independent)

Documentation sources:
- Praat manual: Sound: To Formant (burg)...
- Childers (1978): "Modern Spectrum Analysis", pp. 252-255 (Burg's algorithm)
- Numerical Recipes Ch. 9.5 (root finding via companion matrix)
- Markel & Gray (1976): root-to-formant conversion

Key documented facts:
- Window length parameter: "actual length is twice this value"
- Resample to 2 × max_formant_hz before analysis
- Pre-emphasis: x'[i] = x[i] - α × x[i-1], α = exp(-2π × F × Δt)
- LPC order: 2 × max_formants
- Formant filtering: remove < 50 Hz and > (max_formant - 50) Hz

Decision points:
- DP1: Frame timing (t1)
- DP2: Gaussian window coefficient
- DP6: LPC polynomial sign convention
- DP7: Unstable root reflection formula
- DP8: Root polishing iterations
"""

import math

import numpy as np

from ._rounding import rhalf
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class FormantPoint:
    """A single formant at a point in time."""
    frequency: float   # Hz
    bandwidth: float   # Hz


@dataclass
class FormantFrame:
    """Formant analysis results for a single frame."""
    time: float                    # Time in seconds
    formants: List[FormantPoint]   # List of formants (F1, F2, ...)

    @property
    def n_formants(self) -> int:
        """Number of formants in this frame."""
        return len(self.formants)

    def get_formant(self, n: int) -> Optional[FormantPoint]:
        """Get formant n (1-based index)."""
        if 1 <= n <= len(self.formants):
            return self.formants[n - 1]
        return None


class Formant:
    """
    Formant tracks over time.

    Attributes:
        frames: List of FormantFrame objects
        time_step: Time step between frames
        max_formant_hz: Maximum formant frequency
    """

    def __init__(
        self,
        frames: List[FormantFrame],
        time_step: float,
        max_formant_hz: float,
        max_num_formants: int
    ):
        """
        Create a Formant object.

        Args:
            frames: List of FormantFrame objects
            time_step: Time step between frames
            max_formant_hz: Maximum formant frequency
            max_num_formants: Maximum number of formants per frame
        """
        self._frames = frames
        self._time_step = time_step
        self._max_formant_hz = max_formant_hz
        self._max_num_formants = max_num_formants

    @property
    def frames(self) -> List[FormantFrame]:
        """List of formant frames."""
        return self._frames

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return len(self._frames)

    @property
    def time_step(self) -> float:
        """Time step between frames."""
        return self._time_step

    def times(self) -> np.ndarray:
        """Get array of frame times."""
        return np.array([f.time for f in self._frames])

    def formant_values(self, formant_number: int) -> np.ndarray:
        """
        Get array of formant frequencies for a specific formant.

        Args:
            formant_number: Formant number (1 = F1, 2 = F2, etc.)

        Returns:
            Array of frequencies (NaN where formant not present)
        """
        values = []
        for frame in self._frames:
            fp = frame.get_formant(formant_number)
            values.append(fp.frequency if fp else np.nan)
        return np.array(values)

    def bandwidth_values(self, formant_number: int) -> np.ndarray:
        """
        Get array of bandwidths for a specific formant.

        Args:
            formant_number: Formant number (1 = B1, 2 = B2, etc.)

        Returns:
            Array of bandwidths (NaN where formant not present)
        """
        values = []
        for frame in self._frames:
            fp = frame.get_formant(formant_number)
            values.append(fp.bandwidth if fp else np.nan)
        return np.array(values)

    def get_value_at_time(
        self,
        formant_number: int,
        time: float,
        unit: str = "Hertz",
        interpolation: str = "linear"
    ) -> Optional[float]:
        """
        Get formant frequency at a specific time.

        Args:
            formant_number: Formant number (1-based)
            time: Time in seconds
            unit: Unit for result ("Hertz", "Bark")
            interpolation: Interpolation method ("linear", "nearest")

        Returns:
            Formant frequency, or None if not present
        """
        if unit.strip().lower() not in ("hertz", "bark"):
            raise ValueError(f"unknown formant unit {unit!r} (expected Hertz or Bark)")
        if self.n_frames == 0:
            return None

        # Find position in frame array
        t0 = self._frames[0].time
        idx_float = (time - t0) / self._time_step

        if idx_float < -0.5 or idx_float > self.n_frames - 0.5:
            return None

        if interpolation == "nearest":
            idx = rhalf(idx_float)
            idx = max(0, min(self.n_frames - 1, idx))
            fp = self._frames[idx].get_formant(formant_number)
            if fp is None:
                return None
            value = fp.frequency

        elif interpolation == "linear":
            idx = int(np.floor(idx_float))
            frac = idx_float - idx

            i1 = max(0, min(self.n_frames - 1, idx))
            i2 = max(0, min(self.n_frames - 1, idx + 1))

            fp1 = self._frames[i1].get_formant(formant_number)
            fp2 = self._frames[i2].get_formant(formant_number)

            # Handle missing formants
            if fp1 is None and fp2 is None:
                return None
            elif fp1 is None:
                value = fp2.frequency
            elif fp2 is None:
                value = fp1.frequency
            else:
                value = fp1.frequency * (1 - frac) + fp2.frequency * frac
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation}")

        # Convert units if needed
        if unit.lower() == "hertz":
            return float(value)
        elif unit.lower() == "bark":
            # Bark scale conversion
            return float(7.0 * np.log(value / 650.0 + np.sqrt(1 + (value / 650.0) ** 2)))
        else:
            raise ValueError(f"unknown formant unit {unit!r} (expected Hertz or Bark)")

    def get_bandwidth_at_time(
        self,
        formant_number: int,
        time: float,
        unit: str = "Hertz",
        interpolation: str = "linear"
    ) -> Optional[float]:
        """
        Get bandwidth at a specific time.

        Args:
            formant_number: Formant number (1-based)
            time: Time in seconds
            unit: Unit for result
            interpolation: Interpolation method ("linear", "nearest")

        Returns:
            Bandwidth, or None if not present
        """
        if unit.strip().lower() != "hertz":
            raise ValueError(f"bandwidths are given in Hertz only; got unit {unit!r}")
        if self.n_frames == 0:
            return None

        # Find position in frame array
        t0 = self._frames[0].time
        idx_float = (time - t0) / self._time_step

        if idx_float < -0.5 or idx_float > self.n_frames - 0.5:
            return None

        if interpolation == "nearest":
            idx = rhalf(idx_float)
            idx = max(0, min(self.n_frames - 1, idx))
            fp = self._frames[idx].get_formant(formant_number)
            if fp is None:
                return None
            return float(fp.bandwidth)

        elif interpolation == "linear":
            idx = int(np.floor(idx_float))
            frac = idx_float - idx

            i1 = max(0, min(self.n_frames - 1, idx))
            i2 = max(0, min(self.n_frames - 1, idx + 1))

            fp1 = self._frames[i1].get_formant(formant_number)
            fp2 = self._frames[i2].get_formant(formant_number)

            # Handle missing formants
            if fp1 is None and fp2 is None:
                return None
            elif fp1 is None:
                return float(fp2.bandwidth)
            elif fp2 is None:
                return float(fp1.bandwidth)
            else:
                return float(fp1.bandwidth * (1 - frac) + fp2.bandwidth * frac)
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation}")


def _gaussian_window(n: int) -> np.ndarray:
    """Generate Gaussian window for formant analysis.

    Subtracts edge value so window goes to zero at boundaries,
    matching standard Gaussian window practice.
    """
    if n <= 1:
        return np.array([1.0])

    alpha = 12.0
    mid = (n - 1) / 2.0
    i = np.arange(n)
    x = (i - mid) / mid
    w = np.exp(-alpha * x * x)
    edge = np.exp(-alpha)
    w = (w - edge) / (1.0 - edge)
    w = np.maximum(w, 0.0)
    return w


def _gaussian_window_compat(n: int) -> np.ndarray:
    """compat="praat": the Gaussian that reproduces Praat's formant output:
    exp(-12 x^2) with x = (i - mid) / (mid + 1), mid = (n - 1) / 2, less
    its value at x = 1, so the outermost samples keep a small weight
    (2026-12-17: F1 within 1e-12 Hz of Praat; subtracting the value at the
    outermost sample instead left 1e-5 Hz. scripts/cleanroom/pitch_cc_frames
    s85, docs/compat-findings.md)."""
    if n <= 1:
        return np.array([1.0])
    mid = (n - 1) / 2.0
    x = (np.arange(n) - mid) / (mid + 1.0)
    edge = np.exp(-12.0)
    return (np.exp(-12.0 * x * x) - edge) / (1.0 - edge)


def _burg_lpc(samples: np.ndarray, order: int) -> np.ndarray:
    """
    Compute LPC coefficients using Burg's algorithm.

    Reference: Childers (1978), "Modern Spectrum Analysis", pp. 252-255

    Args:
        samples: Windowed signal samples
        order: LPC order (2 × number of formants)

    Returns:
        LPC coefficients a[0..order] where a[0] = 1.0
    """
    n = len(samples)
    if n <= order:
        a = np.zeros(order + 1)
        a[0] = 1.0  # Identity filter (pass-through)
        return a

    # Initialize
    a = np.zeros(order + 1)
    a[0] = 1.0

    # Forward and backward prediction errors
    forward_error = samples.copy()
    backward_error = samples.copy()

    for k in range(1, order + 1):
        # Compute reflection coefficient
        num = 0.0
        den = 0.0
        for i in range(k, n):
            num += forward_error[i] * backward_error[i - 1]
            den += forward_error[i] ** 2 + backward_error[i - 1] ** 2

        if den < 1e-30:
            break

        reflection = -2.0 * num / den

        # Update prediction errors
        forward_error_new = np.zeros(n)
        backward_error_new = np.zeros(n)
        for i in range(k, n):
            forward_error_new[i] = forward_error[i] + reflection * backward_error[i - 1]
            backward_error_new[i] = backward_error[i - 1] + reflection * forward_error[i]
        forward_error = forward_error_new
        backward_error = backward_error_new

        # Update LPC coefficients (Levinson recursion)
        a_new = np.zeros(order + 1)
        a_new[0] = 1.0
        for i in range(1, k):
            a_new[i] = a[i] + reflection * a[k - i]
        a_new[k] = reflection
        a = a_new

    return a


def _eval_polynomial(a: np.ndarray, z: complex) -> tuple:
    """
    Evaluate LPC polynomial and its derivative at z.

    The polynomial is: P(z) = z^p + a[1]*z^{p-1} + ... + a[p]

    Args:
        a: LPC coefficients (a[0] = 1.0)
        z: Point to evaluate at

    Returns:
        (P(z), P'(z)) - polynomial value and derivative
    """
    order = len(a) - 1
    if order < 1:
        return (1.0, 0.0)

    # Horner's method for polynomial evaluation
    # P(z) = z^p + a[1]*z^{p-1} + ... + a[p]
    # Rewrite as: P(z) = (...((z + a[1])*z + a[2])*z + ...)*z + a[p]
    value = 1.0  # coefficient of z^p
    derivative = 0.0  # derivative

    for i in range(1, order + 1):
        # Update derivative: d/dz[P*z + c] = P + z*dP
        derivative = value + z * derivative
        # Update polynomial: P*z + c
        value = value * z + a[i]

    return (value, derivative)


def _polish_root(a: np.ndarray, z: complex, max_iter: int = 10, tol: float = 1e-10) -> complex:
    """
    Polish a root using Newton-Raphson iteration.

    Reference: Numerical Recipes Ch. 9.5

    Args:
        a: LPC coefficients (a[0] = 1.0)
        z: Initial root estimate
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Refined root
    """
    for _ in range(max_iter):
        value, derivative = _eval_polynomial(a, z)

        if abs(derivative) < 1e-30:
            break

        delta = value / derivative
        z = z - delta

        if abs(delta) < tol * abs(z):
            break

    return z


def _reflect_unstable_roots(roots: np.ndarray) -> np.ndarray:
    """
    Reflect unstable roots (|z| > 1) to inside the unit circle.

    For a root z with |z| > 1, the reflected root is 1/conj(z).
    This preserves the frequency (angle) while making the filter stable.

    Reference: Markel & Gray (1976)

    Args:
        roots: Complex roots of LPC polynomial

    Returns:
        Roots with unstable ones reflected inside unit circle
    """
    reflected = np.zeros_like(roots)

    for i, z in enumerate(roots):
        r = np.abs(z)
        if r > 1.0:
            # Reflect: z_new = 1 / conj(z) = conj(z) / |z|^2
            reflected[i] = np.conj(z) / (r * r)
        else:
            reflected[i] = z

    return reflected


def _lpc_roots(a: np.ndarray, polish: bool = True, reflect_unstable: bool = True) -> np.ndarray:
    """
    Find roots of LPC polynomial using companion matrix eigenvalues.

    Reference: Numerical Recipes Ch. 9.5

    The polynomial is: 1 + a[1]*z^{-1} + ... + a[p]*z^{-p}
    We find roots of: z^p + a[1]*z^{p-1} + ... + a[p]

    Args:
        a: LPC coefficients (a[0] = 1.0)
        polish: Whether to polish roots with Newton-Raphson
        reflect_unstable: Whether to reflect unstable roots inside unit circle

    Returns:
        Complex roots of the polynomial
    """
    order = len(a) - 1
    if order < 1:
        return np.array([])

    # Build companion matrix
    # For polynomial z^p + c1*z^{p-1} + ... + cp
    # Companion matrix has -coefficients in first row, 1s on subdiagonal
    companion = np.zeros((order, order))

    # First row: -a[1], -a[2], ..., -a[p]
    for i in range(order):
        companion[0, i] = -a[i + 1]

    # Subdiagonal: 1s
    for i in range(1, order):
        companion[i, i - 1] = 1.0

    # Compute eigenvalues
    roots = np.linalg.eigvals(companion)

    # Reflect unstable roots (|z| > 1) inside unit circle
    if reflect_unstable:
        roots = _reflect_unstable_roots(roots)

    # Polish roots with Newton-Raphson
    if polish:
        for i in range(len(roots)):
            roots[i] = _polish_root(a, roots[i])

    return roots


def _roots_to_formants(
    roots: np.ndarray,
    sample_rate: float,
    min_freq: float = 50.0,
    max_freq: float = 5450.0
) -> List[FormantPoint]:
    """
    Convert complex roots to formant frequencies and bandwidths.

    For a root z = r * exp(i*theta):
    - Frequency = theta * sample_rate / (2*pi)
    - Bandwidth = -ln(r) * sample_rate / pi

    Args:
        roots: Complex roots of LPC polynomial
        sample_rate: Sample rate in Hz (after resampling)
        min_freq: Minimum formant frequency
        max_freq: Maximum formant frequency

    Returns:
        List of FormantPoint objects, sorted by frequency
    """
    formants = []

    for root in roots:
        # Only consider roots in upper half-plane (positive frequency)
        if root.imag <= 0:
            continue

        r = np.abs(root)
        theta = np.angle(root)

        # Frequency from angle
        freq = theta * sample_rate / (2 * np.pi)

        # Bandwidth from radius
        if r > 0:
            bandwidth = -np.log(r) * sample_rate / np.pi
        else:
            bandwidth = float('inf')

        # Filter by frequency range
        if min_freq <= freq <= max_freq and bandwidth > 0:
            formants.append(FormantPoint(freq, bandwidth))

    # Sort by frequency
    formants.sort(key=lambda f: f.frequency)

    return formants


# Largest FFT the stage-1 lowpass runs over a whole signal; longer signals are
# resampled in overlapping chunks. Same constants as rust/src/formant.rs, where
# the choice of 2^25 is explained (only inputs that overflow wasm32 change).
_STAGE1_MAX_WHOLE_NFFT = 1 << 25
_STAGE1_CHUNK_CORE = 1 << 20
_STAGE1_CHUNK_OVERLAP = 1 << 16


# The low-pass stage below (_lowpass_fft_size, _lowpass_block) was written in
# a clean-room setting from a behavioral specification alone; the rule it
# implements was measured against Praat's output
# (docs/compat-findings.md, "Resampler"; scripts/cleanroom/resample_lowpass/).
_LOWPASS_LEADING_ZEROS = 1000
_LOWPASS_MINIMUM_EXTRA = 2 * _LOWPASS_LEADING_ZEROS


def _lowpass_fft_size(count: int) -> int:
    """Smallest power of two that is >= count + 2000."""
    needed = count + _LOWPASS_MINIMUM_EXTRA
    size = 1
    while size < needed:
        size *= 2
    return size


def _lowpass_block(samples: np.ndarray, rate_ratio: float, nfft: int, compat: bool = False) -> np.ndarray:
    """Remove the frequencies above the new Nyquist from one block of samples."""
    samples = np.asarray(samples, dtype=np.float64)
    count = samples.shape[0]

    padded = np.zeros(nfft, dtype=np.float64)
    padded[_LOWPASS_LEADING_ZEROS:_LOWPASS_LEADING_ZEROS + count] = samples

    spectrum = np.fft.rfft(padded)
    bin_count = spectrum.shape[0]  # nfft // 2 + 1

    if compat:
        # Positions in the real layout DC, Re 1, Im 1, Re 2, Im 2, ..., Re(nfft/2):
        # position 2k - 1 is Re k, position 2k is Im k.
        first_removed = max(1, math.floor(rate_ratio * nfft) - 2)
        half = first_removed // 2
        if first_removed % 2 == 0:
            # Bin `half` keeps its real part only; everything above goes.
            if half < bin_count:
                spectrum[half] = complex(spectrum[half].real, 0.0)
            spectrum[half + 1:] = 0.0
        else:
            # Bins 0..half stay whole.
            spectrum[half + 1:] = 0.0
    else:
        first_removed_bin = math.floor(rate_ratio * nfft / 2)
        spectrum[first_removed_bin:] = 0.0

    filtered = np.fft.irfft(spectrum, nfft)
    return np.array(filtered[_LOWPASS_LEADING_ZEROS:_LOWPASS_LEADING_ZEROS + count], dtype=np.float64)


def _is_doubling(old_rate: float, new_rate: float) -> bool:
    """Whether the new rate is twice the old one, to within 1e-6 of the
    ratio. Praat's output follows a different rule there (black-box:
    boundary located by bisection, scripts/cleanroom/resample_doubling/)."""
    return abs(new_rate / old_rate - 2.0) < 1e-6


def _double_compat(samples: np.ndarray) -> np.ndarray:
    """compat: Praat's output when upsampling by two (2 n samples).

    Measured from Praat's output alone (scripts/cleanroom/resample_doubling/;
    reproduces it to 3e-15): the sound goes into the same zero buffer as the
    low-pass stage; the top of its spectrum is tapered linearly to zero over
    ceil(nfft / 20) entries of the packed layout (DC, Re 1, Im 1, ...), ending
    two entries before the last; the spectrum is extended with zeros to
    twice the length and transformed back. The interpolation depth plays no
    part.
    """
    samples = np.asarray(samples, dtype=np.float64)
    count = samples.shape[0]
    nfft = _lowpass_fft_size(count)
    padded = np.zeros(nfft, dtype=np.float64)
    padded[_LOWPASS_LEADING_ZEROS:_LOWPASS_LEADING_ZEROS + count] = samples
    spectrum = np.fft.rfft(padded)
    ramp_length = math.ceil(nfft / 20)
    gain = np.clip((nfft - 2 - np.arange(nfft)) / ramp_length, 0.0, 1.0)
    half = nfft // 2
    real_gain = np.empty(half + 1, dtype=np.float64)
    imag_gain = np.zeros(half + 1, dtype=np.float64)
    real_gain[0] = gain[0]
    real_gain[1:half] = gain[1:nfft - 1:2]
    imag_gain[1:half] = gain[2:nfft - 1:2]
    real_gain[half] = gain[nfft - 1]
    extended_spectrum = np.zeros(nfft + 1, dtype=np.complex128)
    extended_spectrum[:half + 1] = real_gain * spectrum.real + 1j * (imag_gain * spectrum.imag)
    doubled = np.fft.irfft(extended_spectrum, 2 * nfft) * 2.0
    first = 2 * _LOWPASS_LEADING_ZEROS
    return np.array(doubled[first:first + 2 * count], dtype=np.float64)


def _out_pos(m: int, ratio: float, x0: Optional[float]) -> float:
    """Input-sample position of output sample m. x0 None: praatfan's axis,
    output m at (m + 0.5) / new_rate. Otherwise output 0 sits at input
    position x0 (compat: the centered axis that Praat's output has)."""
    if x0 is None:
        return (m + 0.5) * ratio - 0.5
    if isinstance(x0, tuple):
        # compat: (x1, dx) of the output and (x1, dx) of the input; this
        # arrangement reproduces Praat's samples to 2e-16
        # (scripts/compat/resample_axis_forms.py)
        x1, dx, x1_in, dx_in = x0
        return (x1 + m * dx - x1_in) / dx_in
    return x0 + m * ratio


def _interpolate(src: np.ndarray, src_off: int, n_in: int, m0: int, m1: int,
                 ratio: float, window_half_width: float, x0: Optional[float] = None) -> np.ndarray:
    """Stage 2 for outputs ``m0..m1``: pure-sinc Hann-windowed interpolation.
    ``src`` holds input samples ``src_off .. src_off + len(src)`` of a signal of
    ``n_in`` samples and must cover every tap of every requested output."""
    if x0 is not None:
        return _interpolate_eq22(src, src_off, n_in, m0, m1, ratio,
                                 int(round(window_half_width - 0.5)), x0)
    inv_window_half_width = 1.0 / window_half_width
    out = np.empty(m1 - m0, dtype=np.float64)
    for m in range(m0, m1):
        x = _out_pos(m, ratio, x0)
        low = max(0, int(math.ceil(x - window_half_width)))
        high = min(n_in - 1, int(math.floor(x + window_half_width)))
        if high < low:
            out[m - m0] = 0.0
            continue
        k = np.arange(low, high + 1, dtype=np.float64)
        phi = k - x
        s = np.sinc(phi)
        w = 0.5 + 0.5 * np.cos(np.pi * phi * inv_window_half_width)
        out[m - m0] = np.dot(src[low - src_off:high + 1 - src_off], s * w)
    return out


def _interpolate_eq22(src: np.ndarray, src_off: int, n_in: int, m0: int, m1: int,
                      ratio: float, depth: int, x0: float) -> np.ndarray:
    """compat="praat" stage 2: Boersma (1993) eq. 22 with depth N = precision
    (Praat manual, "Sound: Resample": sinc interpolation "with a depth equal
    to Precision"). For output position x with i0 = floor(x) and fraction_left = x - i0,
    taps i0-N+1 .. i0+N, weight sinc(d) * (0.5 + 0.5 cos(pi |d| / den)),
    d = x - i, den = fraction_left + N for taps at or left of x and (1 - fraction_left) + N to the
    right. Black-box (scripts/compat/resample_blackbox.py, E1): Praat's
    upsampled impulse responses match this to 3e-13 at precision 5/10/50."""
    out = np.empty(m1 - m0, dtype=np.float64)
    for m in range(m0, m1):
        x = _out_pos(m, ratio, x0)
        i0 = int(math.floor(x))
        fraction_left = x - i0
        # Near the ends the depth shrinks so that no tap falls outside the
        # signal; depth 2 is a Catmull-Rom cubic, 1 linear, 0 the end sample
        # (black-box: upsampled impulses next to both ends, E5).
        usable_depth = min(depth, i0 + 1, n_in - 1 - i0)
        if usable_depth <= 0:
            out[m - m0] = src[(0 if x < 0.5 * n_in else n_in - 1) - src_off]
            continue
        if usable_depth == 1:
            j = i0 - src_off
            out[m - m0] = src[j] * (1.0 - fraction_left) + src[j + 1] * fraction_left
            continue
        if usable_depth == 2:
            j = i0 - src_off
            t = fraction_left
            t2 = t * t
            t3 = t2 * t
            out[m - m0] = 0.5 * (src[j - 1] * (-t3 + 2.0 * t2 - t)
                                 + src[j] * (3.0 * t3 - 5.0 * t2 + 2.0)
                                 + src[j + 1] * (-3.0 * t3 + 4.0 * t2 + t)
                                 + src[j + 2] * (t3 - t2))
            continue
        low = i0 - usable_depth + 1
        high = i0 + usable_depth
        k = np.arange(low, high + 1, dtype=np.float64)
        d = x - k
        den = np.where(d >= 0.0, fraction_left + usable_depth, (1.0 - fraction_left) + usable_depth)
        w = np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * np.abs(d) / den))
        out[m - m0] = np.dot(src[low - src_off:high + 1 - src_off], w)
    return out


def _resample(samples: np.ndarray, old_rate: float, new_rate: float,
              precision: int = 50,
              max_whole_nfft: int = _STAGE1_MAX_WHOLE_NFFT,
              core: int = _STAGE1_CHUNK_CORE,
              overlap: int = _STAGE1_CHUNK_OVERLAP,
              compat: bool = False) -> np.ndarray:
    """
    Two-stage resampler: an FFT low-pass at the source rate, then
    windowed-sinc interpolation.

    The default mode is praatfan's own; its output is close to, but not
    equal to, that of Praat's ``Sound: Resample``. compat (compat="praat")
    reproduces Praat's output (see docs/compat-findings.md): the length
    round(n * new / old) and a time axis centered in the original duration,
    output m at
    x1 + m / new_rate with x1 = (n / old - (n_out - 1) / new) / 2
    (black-box, 2026-12-08: 120/120 noise sounds at 8-48 kHz for the axis,
    116/120 for the length; the rest are rounding ties).

    Long inputs (padded FFT above ``max_whole_nfft``) are processed in
    overlapping blocks without a full-length filtered copy; see
    ``resample_two_stage_with`` in rust/src/formant.rs for the error bound.

    Stage 1: FFT brick-wall lowpass at the source rate (cutoff at
    ``new_nyquist``). Its long ``1/d`` impulse-response tail leaves a small
    baseline near the new Nyquist in silent regions (~5e-5 RMS, also
    measured in Praat's output), which keeps the downstream Burg LPC stable
    on low-energy frames.

    Stage 2: Windowed-sinc interpolation of the bandlimited stage-1 output
    at fractional output positions. Since stage 1 already band-limited the
    signal to ``new_nyquist``, stage 2 uses a pure sinc kernel (zero-
    crossings at integer input-sample offsets) with a Hann window of
    half-width ``precision + 0.5`` input samples — no ``1/step``
    normalization needed and no kernel stretching.

    Sample-position formula in the default mode (sample m at (m + 0.5) / rate):
        ``x = (m + 0.5) × (old_rate/new_rate) − 0.5``

    Default mode measured against the output of
    ``parselmouth.praat.call(snd, "Resample", new, 50)`` on real audio: mean
    diff 2.7e-8, p99 1.3e-7, larger at the last 1-2 boundary samples.
    Silent-region RMS 5.235e-5 against 5.233e-5 in Praat's output.
    """
    if abs(old_rate - new_rate) < 1e-6:
        return samples.copy()

    n = len(samples)
    # (not for sounds whose doubled transform would pass the size limit:
    # those take the general path)
    if (compat and _is_doubling(old_rate, new_rate)
            and 2 * _lowpass_fft_size(n) <= max_whole_nfft):
        return _double_compat(samples)
    if compat:
        n_out = int(rhalf(n * new_rate / old_rate))
    else:
        n_out = int(math.floor(n * new_rate / old_rate))
    ratio = old_rate / new_rate
    window_half_width = precision + 0.5
    samples = np.asarray(samples, dtype=np.float64)
    x0 = None
    if compat:
        x1 = (n / old_rate - (n_out - 1) / new_rate) / 2.0
        x0 = (x1, 1.0 / new_rate, 0.5 / old_rate, 1.0 / old_rate)

    # Upsampling: no stage 1.
    if new_rate > old_rate:
        return _interpolate(samples, 0, n, 0, n_out, ratio, window_half_width, x0)

    # Stage 1: FFT brick-wall LPF at source rate, whole-signal when it fits.
    rate_ratio = new_rate / old_rate
    whole_nfft = _lowpass_fft_size(n)
    if whole_nfft <= max_whole_nfft:
        filtered = _lowpass_block(samples, rate_ratio, whole_nfft,
                                  compat=compat)
        return _interpolate(filtered, 0, n, 0, n_out, ratio, window_half_width, x0)

    # Chunked (long signals): each block lowpasses ``core`` samples plus
    # ``overlap`` of context per side and interpolates the outputs whose
    # positions fall in its core. Same blocks and arithmetic as
    # ``resample_two_stage_with`` in rust/src/formant.rs.
    if not overlap > window_half_width + 1.0:
        raise ValueError("resample overlap must exceed the kernel half-width")
    nfft = _lowpass_fft_size(core + 2 * overlap)
    out = np.empty(n_out, dtype=np.float64)
    start = 0
    m0 = 0
    while start < n:
        end = min(start + core, n)
        a = max(0, start - overlap)
        b = min(n, end + overlap)
        if end == n:
            m1 = n_out
        else:
            m1 = m0
            while m1 < n_out and _out_pos(m1, ratio, x0) < end:
                m1 += 1
        if m1 > m0:
            block = _lowpass_block(samples[a:b], rate_ratio, nfft,
                                   compat=compat)
            out[m0:m1] = _interpolate(block, a, n, m0, m1, ratio, window_half_width, x0)
        m0 = m1
        start = end
    return out


def _resample_wsinc(samples: np.ndarray, old_rate: float, new_rate: float,
                    precision: int = 50) -> np.ndarray:
    """
    Single-stage windowed-sinc resampler (kept for reference / comparison).

    Kernel: ``sinc(phi/step) × Hann(phi/N_half)`` with support
    ``|phi| ≤ N_half = (precision + 0.5) × step`` in input-sample units.
    Fits the main lobe of the impulse response measured in Praat's output
    (Hann fit, MSE 1.5e-6) but produces mathematically-zero output in silent
    regions because the kernel has finite support (±(precision+0.5)×step
    input samples), so it does NOT reproduce the long impulse-response tail
    seen in Praat's output. ``_resample`` is the resampler in use.
    """
    if abs(old_rate - new_rate) < 1e-6:
        return samples.copy()

    n_in = len(samples)
    n_out = int(math.floor(n_in * new_rate / old_rate))
    step = max(old_rate / new_rate, 1.0)
    window_half_width = (precision + 0.5) * step
    ratio = old_rate / new_rate
    inv_step = 1.0 / step
    inv_window_half_width = 1.0 / window_half_width

    out = np.empty(n_out, dtype=np.float64)
    for m in range(n_out):
        x = (m + 0.5) * ratio - 0.5
        low = max(0, int(math.ceil(x - window_half_width)))
        high = min(n_in - 1, int(math.floor(x + window_half_width)))
        if high < low:
            out[m] = 0.0
            continue
        k = np.arange(low, high + 1, dtype=np.float64)
        phi = k - x
        s = np.sinc(phi * inv_step)
        w = 0.5 + 0.5 * np.cos(np.pi * phi * inv_window_half_width)
        out[m] = np.dot(samples[low:high + 1], s * w) * inv_step
    return out


def sound_to_formant_burg(
    sound: "Sound",
    time_step: float = 0.0,
    max_num_formants: float = 5,
    max_formant_hz: float = 5500.0,
    window_length: float = 0.025,
    pre_emphasis_from: float = 50.0,
    compat: bool = False
) -> Formant:
    """
    Compute formants using Burg's LPC method.

    Algorithm steps:
    1. Resample to 2 × max_formant_hz
    2. Pre-emphasize
    3. For each frame:
       a. Extract windowed samples
       b. Apply Gaussian window
       c. Compute LPC coefficients using Burg's algorithm
       d. Find polynomial roots via companion matrix eigenvalues
       e. Convert roots to frequencies and bandwidths
       f. Filter and sort formants

    Args:
        sound: Sound object
        time_step: Time step in seconds (0 = auto: 25% of window)
        max_num_formants: Maximum number of formants (any multiple of 0.5;
            the LPC order is twice it, so 5.5 = 11 poles)
        max_formant_hz: Maximum formant frequency in Hz
        window_length: Window length in seconds (actual = 2× this value)
        pre_emphasis_from: Pre-emphasis from frequency in Hz
        compat: Praat compatibility (compat="praat"; default False keeps
            praatfan's output byte for byte). Reproduces Praat's output:
            the compat resample (length and centered axis, see _resample)
            and frames placed on the resampled
            sound: n_frames = floor((n_out / rate - 2 * window_length) /
            time_step) + 1, centered on the span of its samples (black-box,
            2026-12-08: count and first time on 120/120 noise sounds).

    Returns:
        Formant object
    """
    original_samples = sound.samples
    original_rate = sound.sample_rate
    duration = sound.duration

    # Step 1: Resample to 2 × max_formant_hz
    target_rate = 2.0 * max_formant_hz
    # Resample in either direction: Praat's output shows it resamples upward
    # too (black-box: on 8 kHz input with a 5500 Hz ceiling its result
    # equals analyzing at 11 kHz).
    if target_rate != original_rate:
        samples = _resample(original_samples, original_rate, target_rate, compat=compat)
        sample_rate = target_rate
    else:
        samples = original_samples.copy()
        sample_rate = original_rate
    # compat: time of sample 0 on the centered axis (see _resample)
    resampled_first_time = (len(original_samples) / original_rate - (len(samples) - 1) / sample_rate) / 2.0

    # Step 2: Pre-emphasis
    # x'[i] = x[i] - α × x[i-1]
    # α = exp(-2π × F × Δt)
    dt = 1.0 / sample_rate
    dx = dt  # sample period (compat frame arithmetic)
    alpha = np.exp(-2 * np.pi * pre_emphasis_from * dt)
    pre_emphasized = np.zeros(len(samples))
    pre_emphasized[0] = samples[0]
    for i in range(1, len(samples)):
        pre_emphasized[i] = samples[i] - alpha * samples[i - 1]

    # Window: actual length is 2× the parameter value
    physical_window_duration = 2.0 * window_length
    if compat:
        # The whole samples that fit, floor (black-box against Praat
        # 6.1.38, 2026-12-10: F1 median 1e-5 Hz at ten window/ceiling pairs;
        # a rounded length gave 0.3 Hz whenever it was one sample longer).
        # Divided by the sample period, not multiplied by the rate: the
        # two differ when the length is a whole number of samples
        # (0.0213 s at 10 kHz is 426 samples one way and 425 the other).
        window_samples = int(np.floor(physical_window_duration / dx))
    else:
        window_samples = rhalf(physical_window_duration * sample_rate)
        if window_samples % 2 == 0:
            window_samples += 1
    half_window = window_samples // 2

    # Time step: default is 25% of window length
    if time_step <= 0:
        time_step = window_length / 4.0

    # LPC order: 2 × number of formants
    # Any multiple of 0.5 (Praat manual): the number of poles is twice it,
    # e.g. 5.5 formants = 11 poles; a frame reports at most floor(n).
    poles = 2.0 * float(max_num_formants)
    if not (np.isfinite(poles) and poles >= 2 and poles == round(poles)):
        raise ValueError(
            f"max_num_formants must be >= 1 and a multiple of 0.5, got {max_num_formants}")
    lpc_order = int(round(poles))
    max_num_formants = lpc_order // 2

    # Generate Gaussian window
    window = _gaussian_window_compat(window_samples) if compat else _gaussian_window(window_samples)

    # Frame timing - centered
    if compat:
        span = len(samples) * (1.0 / sample_rate)  # n * dx: reproduces Praat's count at exact ties
        n_frames = int(np.floor((span - physical_window_duration) / time_step)) + 1
        if n_frames < 1:
            n_frames = 1
        # This arrangement reproduces Praat's frame times bit for bit (70/70
        # dev-set files; algebraically equal forms match 32-53/70).
        t1 = resampled_first_time + 0.5 * (len(samples) * dx - dx - (n_frames - 1) * time_step)
    else:
        n_frames = int(np.floor((duration - physical_window_duration) / time_step)) + 1
        if n_frames < 1:
            n_frames = 1
        t1 = (duration - (n_frames - 1) * time_step) / 2.0

    frames = []

    for i in range(n_frames):
        t = t1 + i * time_step

        # Extract frame in resampled signal
        if compat:
            # Black-box (2026-12-08, frames fed Praat's own resampled sound:
            # F1 median 1e-5 Hz): even window starting one sample after
            # floor(position) - n / 2
            # Index by division by dx = 1/sr, the form that reproduces
            # Praat's output: (t - x1) * sr differs from it by an ulp at exact
            # integer positions, which every fourth frame hits when the
            # step is 68.75 samples (2026-12-09: 409/409 tie frames).
            start_sample = int(np.floor((t - resampled_first_time) / dx)) - half_window + 1
        else:
            center_sample = rhalf(t * sample_rate)
            start_sample = center_sample - half_window
        end_sample = start_sample + window_samples

        # Handle boundaries
        if start_sample < 0 or end_sample > len(pre_emphasized):
            frame_samples = np.zeros(window_samples)
            src_start = max(0, start_sample)
            src_end = min(len(pre_emphasized), end_sample)
            dst_start = src_start - start_sample
            dst_end = dst_start + (src_end - src_start)
            frame_samples[dst_start:dst_end] = pre_emphasized[src_start:src_end]
        else:
            frame_samples = pre_emphasized[start_sample:end_sample].copy()

        # Apply window
        windowed = frame_samples * window

        # Compute LPC coefficients using Burg's algorithm
        lpc_coeffs = _burg_lpc(windowed, lpc_order)

        # Find roots of LPC polynomial
        roots = _lpc_roots(lpc_coeffs)

        # Convert roots to formant frequencies and bandwidths
        formant_points = _roots_to_formants(
            roots,
            sample_rate,
            min_freq=50.0,
            max_freq=max_formant_hz - 50.0
        )

        # Limit to max_num_formants
        formant_points = formant_points[:max_num_formants]

        frames.append(FormantFrame(t, formant_points))

    return Formant(frames, time_step, max_formant_hz, max_num_formants)
