"""
Pitch - Fundamental frequency (F0) contour.

Implementation order: Phase 4
Dependencies: None (foundation for Harmonicity)

Documentation sources:
- Boersma (1993): "Accurate short-term analysis of the fundamental frequency
  and the harmonics-to-noise ratio of a sampled sound"
- Praat manual: Sound: To Pitch...

Key documented facts (from Boersma 1993):
- Autocorrelation normalization: r_x(τ) ≈ r_a(τ) / r_w(τ) (Eq. 9)
- Sinc interpolation formula (Eq. 22)
- Candidate strength formulas (Eq. 23, 24)
- Viterbi transition costs (Eq. 27)
- Gaussian window formula (postscript)

Decision points:
- DP1: Frame timing (t1)
- DP2: Gaussian window coefficient
- DP4: Physical vs effective window ratio
- DP15: Sinc interpolation depth
"""

import numpy as np

from ._rounding import rhalf
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class PitchCandidate:
    """A pitch candidate for a frame."""
    frequency: float  # Hz (0 = unvoiced)
    strength: float   # Correlation strength (0-1)


@dataclass
class PitchFrame:
    """Pitch analysis results for a single frame."""
    time: float                      # Time in seconds
    candidates: List[PitchCandidate] # Candidates (first is selected)
    intensity: float                 # Local intensity (0-1)
    raw_autocorrelation_strength: float = 0.0  # Max raw r_norm (0-1, pre-adjustment)

    @property
    def frequency(self) -> float:
        """Selected pitch frequency (0 if unvoiced)."""
        if self.candidates:
            return self.candidates[0].frequency
        return 0.0

    @property
    def strength(self) -> float:
        """Selected pitch strength."""
        if self.candidates:
            return self.candidates[0].strength
        return 0.0

    @property
    def voiced(self) -> bool:
        """Whether this frame is voiced."""
        return self.frequency > 0.0


class Pitch:
    """
    Pitch (F0) contour.

    Attributes:
        frames: List of PitchFrame objects
        time_step: Time step between frames
        pitch_floor: Minimum pitch in Hz
        pitch_ceiling: Maximum pitch in Hz
    """

    def __init__(
        self,
        frames: List[PitchFrame],
        time_step: float,
        pitch_floor: float,
        pitch_ceiling: float
    ):
        """
        Create a Pitch object.

        Args:
            frames: List of PitchFrame objects
            time_step: Time step between frames
            pitch_floor: Minimum pitch in Hz
            pitch_ceiling: Maximum pitch in Hz
        """
        self._frames = frames
        self._time_step = time_step
        self._pitch_floor = pitch_floor
        self._pitch_ceiling = pitch_ceiling

    @property
    def frames(self) -> List[PitchFrame]:
        """List of pitch frames."""
        return self._frames

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return len(self._frames)

    @property
    def time_step(self) -> float:
        """Time step between frames."""
        return self._time_step

    @property
    def pitch_floor(self) -> float:
        """Minimum pitch in Hz."""
        return self._pitch_floor

    @property
    def pitch_ceiling(self) -> float:
        """Maximum pitch in Hz."""
        return self._pitch_ceiling

    def times(self) -> np.ndarray:
        """Get array of frame times."""
        return np.array([f.time for f in self._frames])

    def values(self) -> np.ndarray:
        """Get array of pitch values (0 for unvoiced)."""
        return np.array([f.frequency for f in self._frames])

    def strengths(self) -> np.ndarray:
        """Get array of pitch strengths."""
        return np.array([f.strength for f in self._frames])

    def raw_ac_strengths(self) -> np.ndarray:
        """Get array of raw autocorrelation peak strengths (0-1, purely local).

        Returns the maximum normalized autocorrelation value among all peaks
        in each frame, before octave cost or Viterbi
        selection. Higher = stronger periodicity. File-length independent.
        """
        return np.array([f.raw_autocorrelation_strength for f in self._frames])

    def get_value_at_time(
        self,
        time: float,
        unit: str = "Hertz",
        interpolation: str = "linear",
        compat: bool = False
    ) -> Optional[float]:
        """
        Get pitch value at a specific time.

        Args:
            time: Time in seconds
            unit: "Hertz", "semitones" (re 100 Hz) or "semitones re <n> Hz",
                "mel", "ERB", "logHertz". An unknown unit raises ValueError.
            interpolation: Interpolation method ("linear", "nearest")
            compat: True uses the mel and ERB scales Praat's output follows
                and interpolates in the unit, as Praat's query does
                (see praatfan/_units.py)

        Returns:
            Pitch value, or None if unvoiced or outside range
        """
        from ._units import convert_pitch_unit, interpolates_in_log
        convert_pitch_unit(100.0, unit, compat)  # an unknown unit fails here, voiced or not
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
            frame = self._frames[idx]
            if not frame.voiced:
                return None
            value = frame.frequency

        elif interpolation == "linear":
            idx = int(np.floor(idx_float))
            frac = idx_float - idx

            # Get surrounding frames
            i1 = max(0, min(self.n_frames - 1, idx))
            i2 = max(0, min(self.n_frames - 1, idx + 1))

            f1, f2 = self._frames[i1], self._frames[i2]

            # Both frames must be voiced for interpolation
            if compat and (not f1.voiced or not f2.voiced):
                # Praat's query: the nearer frame's value, undefined when
                # that frame is unvoiced (read from its output)
                nearer = f1 if frac < 0.5 else f2
                if not nearer.voiced:
                    return None
                value = nearer.frequency
            elif not f1.voiced or not f2.voiced:
                # Fall back to nearest voiced
                if frac < 0.5 and f1.voiced:
                    value = f1.frequency
                elif f2.voiced:
                    value = f2.frequency
                elif f1.voiced:
                    value = f1.frequency
                else:
                    return None
            elif interpolates_in_log(unit):
                return float(np.exp(np.log(f1.frequency) * (1 - frac) + np.log(f2.frequency) * frac))
            elif compat:
                # Praat's query interpolates the converted values
                return float(convert_pitch_unit(f1.frequency, unit, True) * (1 - frac)
                             + convert_pitch_unit(f2.frequency, unit, True) * frac)
            else:
                value = f1.frequency * (1 - frac) + f2.frequency * frac
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation}")

        return float(convert_pitch_unit(value, unit, compat))

    def get_strength_at_time(self, time: float, interpolation: str = "linear") -> Optional[float]:
        """
        Get pitch strength at a specific time.

        This is the correlation value used to compute HNR.

        Args:
            time: Time in seconds
            interpolation: Interpolation method ("linear", "nearest")

        Returns:
            Strength value (0-1), or None if outside range
        """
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
            return float(self._frames[idx].strength)

        elif interpolation == "linear":
            idx = int(np.floor(idx_float))
            frac = idx_float - idx

            i1 = max(0, min(self.n_frames - 1, idx))
            i2 = max(0, min(self.n_frames - 1, idx + 1))

            s1 = self._frames[i1].strength
            s2 = self._frames[i2].strength

            return float(s1 * (1 - frac) + s2 * frac)
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation}")


def _hanning_window(n: int) -> np.ndarray:
    """Generate Hanning window."""
    if n <= 1:
        return np.array([1.0])
    i = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * i / (n - 1))


def _gaussian_window(n: int, alpha: float = 12.0) -> np.ndarray:
    """
    Generate Gaussian window.

    From Boersma (1993) postscript: zero outside [-T/2, 3T/2] (physical
    length 2T for an effective length T), and inside
        w(t) = (exp(-12 (t/T - 1/2)²) - exp(-12)) / (1 - exp(-12)).
    With x = (t/T - 1/2) running over [-1, 1] across the n samples, this is
    (exp(-α x²) - exp(-α)) / (1 - exp(-α)), α = 12.
    """
    if n <= 1:
        return np.array([1.0])

    mid = (n - 1) / 2.0
    t = np.arange(n)
    x = (t - mid) / mid  # Range [-1, 1]

    exp_term = np.exp(-alpha * x * x)
    exp_edge = np.exp(-alpha)

    return (exp_term - exp_edge) / (1.0 - exp_edge)


def _compute_window_autocorrelation(window: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Compute autocorrelation of a window function using FFT.

    Uses the Wiener-Khinchin theorem: autocorrelation = IFFT(|FFT(x)|²).
    Zero-padding ensures linear (non-circular) autocorrelation.

    Args:
        window: Window function array
        max_lag: Maximum lag to compute

    Returns:
        Array of autocorrelation values from lag 0 to max_lag
    """
    return _compute_autocorrelation(window, max_lag)


def _compute_autocorrelation(samples: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Compute autocorrelation for lags 0 to max_lag using FFT.

    Uses the Wiener-Khinchin theorem: autocorrelation = IFFT(|FFT(x)|²).
    O(n log n) instead of naive O(n × max_lag).

    Args:
        samples: Windowed samples
        max_lag: Maximum lag to compute

    Returns:
        Array of autocorrelation values
    """
    n = len(samples)
    # Pad to >= 2n for linear (non-circular) autocorrelation
    fft_size = 1
    while fft_size < 2 * n:
        fft_size *= 2

    # FFT, power spectrum, IFFT
    spectrum = np.fft.rfft(samples, n=fft_size)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    r_full = np.fft.irfft(power, n=fft_size)

    # Extract lags 0..max_lag
    r = np.zeros(max_lag + 1)
    valid = min(max_lag + 1, n)
    r[:valid] = r_full[:valid]
    return r


def _compute_forward_cross_correlation(samples: np.ndarray, center_sample: int,
                                       half_window_samples: int, segment_samples: int,
                                       mean: float, max_lag: int) -> np.ndarray:
    """
    Forward cross-correlation for the CC pitch method.

    Praat's manual ("pitch analysis by raw cross-correlation"): the method is a
    *forward* cross-correlation whose window is one longest period long. For
    each lag τ a fixed segment u is compared with the same span shifted
    forward by τ:

        r(τ) = Σ u[i]·v_τ[i] / sqrt(Σ u[i]² · Σ v_τ[i]²),   v_τ[i] = x[a+τ+i]

    The segment's placement was measured black-box (2026-11-02) with pairs of
    unit impulses a fixed lag apart, swept across the frame center: Praat
    reports a candidate at that lag only when the first impulse lies in
    [center − half_window − 1, center − 5], at every floor and sample rate
    tried. So u starts half_window+1 samples before the center and is
    segment_samples long; the lag reach takes v up to the frame's far edge.

    Samples are mean-subtracted with the frame mean (Boersma 1993, step 3.2);
    positions outside the signal are zero.

    Returns:
        Array r of length max_lag + 2 (indices up to max_lag + 1, needed by
        the peak finder's right neighbor).
    """
    n_total = len(samples)
    a = center_sample - half_window_samples - 1
    span = segment_samples + max_lag + 1
    ext = np.zeros(span)
    src_start = max(0, a)
    src_end = min(n_total, a + span)
    if src_end > src_start:
        ext[src_start - a:src_end - a] = samples[src_start:src_end] - mean
    u = ext[:segment_samples]
    fixed_energy = float(np.dot(u, u))
    r = np.zeros(max_lag + 2)
    if fixed_energy <= 0.0 or segment_samples <= 0:
        return r
    # v_τ for τ = 0..max_lag+1 as rows of a strided view
    views = np.lib.stride_tricks.sliding_window_view(ext, segment_samples)
    num = views @ u
    sq = ext * ext
    cum = np.concatenate(([0.0], np.cumsum(sq)))
    shifted_energy = cum[segment_samples:segment_samples + max_lag + 2] - cum[:max_lag + 2]
    for lag in range(1, max_lag + 2):
        if shifted_energy[lag] > 0.0:
            r[lag] = num[lag] / np.sqrt(fixed_energy * shifted_energy[lag])
    return r


# ---------------------------------------------------------------------------
# compat="praat" helpers. Boersma (1993) eq. 22 and step 3.11 (Brent's
# maximization, Press et al.), plus black-box findings against Praat 6.1.38
# (2026-12-08, scripts/compat/). Its output is reproduced when candidates
# are taken from lag 2 up, kept only above VoicingThreshold / 2, ranked with
# the octave bonus, and those above the ceiling never reach the path finder.

COMPAT_SINC_DEPTH = 70


def _sinc_eq22(r: np.ndarray, x: float, depth: int = COMPAT_SINC_DEPTH,
               mirror: bool = True) -> float:
    """r at fractional lag x by Boersma (1993) eq. 22: a sinc over `depth`
    points on each side, Hanning-tapered with phi_l + N (left) and
    phi_r + N (right). mirror=True (AC, r even): negative lags mirrored.
    mirror=False (CC, a forward correlation): the depth shrinks to the
    distance from lag 0 and from the end of r, on both sides (black-box,
    2026-12-08: CC candidate |dF| p99 7.7 -> 1.0 Hz, median 1.7e-3 -> 7e-5)."""
    i0 = int(np.floor(x))
    if not mirror:
        depth = max(1, min(depth, i0, len(r) - 2 - i0))
    fraction_left = x - i0
    i = np.arange(i0 - depth + 1, i0 + depth + 1)
    # Past the end: r[last], which on AC is exactly 0 (the window ends at
    # zero), i.e. zero padding (black-box 2026-12-09: same as zeros vs
    # Praat; cutting at half the window is worse).
    v = r[np.minimum(np.abs(i), len(r) - 1)]
    phi = x - i
    den = np.where(i <= i0, fraction_left + depth, (1.0 - fraction_left) + depth)
    return float(np.sum(v * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))


def _brent_max(f, a: float, b: float, tol: float = 1e-10, max_iter: int = 100):
    """Maximize f on [a, b] by Brent's method (golden section plus parabolic
    steps; Press et al., Numerical Recipes, `brent`). Returns (x, f(x))."""
    golden = 0.3819660112501051
    x = w = v = a + golden * (b - a)
    fx = fw = fv = -f(x)
    d = e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-12
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a):
            break
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            etemp = e
            e = d
            if abs(p) >= abs(0.5 * q * etemp) or p <= q * (a - x) or p >= q * (b - x):
                e = (a - x) if x >= xm else (b - x)
                d = golden * e
            else:
                d = p / q
                u = x + d
                if u - a < tol2 or b - u < tol2:
                    d = tol1 if xm - x >= 0 else -tol1
        else:
            e = (a - x) if x >= xm else (b - x)
            d = golden * e
        u = x + d if abs(d) >= tol1 else x + (tol1 if d >= 0 else -tol1)
        fu = -f(u)
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, w = w, u
                fv, fw = fw, fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    return x, -fx


def _compat_cc_correlation(samples: np.ndarray, t: float, sample_rate: float,
                           pitch_floor: float, periods: float):
    """Forward cross-correlation of one frame in the form that reproduces
    Praat's output (compat="praat"; derived from Praat's output alone in
    scripts/cleanroom/pitch_cc_frames, docs/compat-findings.md).

    The fixed segment has M = 2 floor(periods * P / 2) - 2 samples and
    starts (periods + 1) / 2 periods before t; the second segment moves
    forward by the lag. The mean removed is the plain mean of the 2 floor(P)
    samples around t. r is returned for lags 0..M; it is 0 past
    min(M, floor(M / periods) + 2).
    """
    dx = 1.0 / sample_rate
    period = sample_rate / pitch_floor
    half_duration = 0.5 * (periods + 1.0) / pitch_floor
    center = int(np.floor((t - 0.5 * dx) / dx))
    start = max(0, int(np.floor((t - half_duration - 0.5 * dx) / dx)))
    segment = 2 * int(np.floor(periods * period / 2.0)) - 2
    r = np.zeros(max(segment, 0) + 1)
    if segment < 1:
        return r, segment
    last_lag = min(segment, int(np.floor(segment / periods)) + 2)
    whole_period = int(np.floor(period))
    around = samples[max(0, center - whole_period + 1):max(0, center + whole_period + 1)]
    mean = float(np.mean(around)) if len(around) else 0.0
    span = np.zeros(segment + last_lag)
    available = samples[start:start + segment + last_lag]
    span[:len(available)] = available - mean
    fixed = span[:segment]
    fixed_energy = float(np.dot(fixed, fixed))
    # The moving segment's energy as a running sum, one sample in and one
    # out per lag, in the same order as the Rust engine: for a segment that
    # is constant after the mean is removed every step is exactly zero, so r
    # stays exactly flat and no rounding "maximum" appears.
    squares = span * span
    shifted_energy = fixed_energy
    for lag in range(last_lag + 1):
        if lag > 0:
            shifted_energy += squares[lag + segment - 1] - squares[lag - 1]
        product = fixed_energy * shifted_energy
        if product > 0.0:
            r[lag] = float(np.dot(fixed, span[lag:lag + segment])) / np.sqrt(product)
    return r, segment


def _compat_cc_value(r: np.ndarray, lag: float, segment: int, depth: int) -> float:
    """r at a fractional lag: eq. 22 with depth min(depth, segment -
    floor(lag)), lags below 0 mirrored and lags past the segment left out;
    a cubic through the four neighbors at depth 2, a line at depth 1."""
    if lag >= segment:
        return float(r[segment])
    whole = int(np.floor(lag))
    fraction = lag - whole
    usable_depth = max(1, min(depth, segment - whole))
    if usable_depth >= 3:
        if fraction == 0.0:
            return float(r[whole])
        n = np.arange(1, usable_depth + 1)
        left_index = whole - n + 1
        right_index = whole + n
        left_phase = fraction + n - 1
        right_phase = (1.0 - fraction) + n - 1
        left_weight = np.sinc(left_phase) * (0.5 + 0.5 * np.cos(np.pi * left_phase / (fraction + usable_depth)))
        right_weight = np.sinc(right_phase) * (0.5 + 0.5 * np.cos(np.pi * right_phase / ((1.0 - fraction) + usable_depth)))
        keep = np.abs(left_index) < len(r)
        total = float(np.dot(r[np.abs(left_index[keep])], left_weight[keep]))
        keep = right_index < len(r)
        return total + float(np.dot(r[right_index[keep]], right_weight[keep]))
    if usable_depth == 2:
        y0, y1, y2, y3 = r[whole - 1], r[whole], r[whole + 1], r[whole + 2]
        return float(0.5 * (2.0 * y1 + (-y0 + y2) * fraction
                            + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * fraction ** 2
                            + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * fraction ** 3))
    return float(r[whole] * (1.0 - fraction) + r[whole + 1] * fraction)


def _compat_cc_candidates(r: np.ndarray, segment: int, sample_rate: float, n_keep: int,
                          voicing_threshold: float, octave_cost: float,
                          pitch_floor: float, pitch_ceiling: float, deep: bool):
    """Voiced candidates of a compat cross-correlation frame: sampled
    maxima from lag 2 to segment - 1 (and not past one period of the
    floor) above VoicingThreshold / 2, refined with eq. 22. The depth is
    700 when `deep` (Praat's "very accurate", and harmonicity) or when the
    parabola through the three samples peaks below lag 10/3, else 70. A
    refined height above 1 is reported as its inverse. Ranking as in
    _compat_candidates. Returns ([(frequency, height)], highest sampled r)."""
    candidates = []
    top = min(int(np.floor(sample_rate / pitch_floor)), segment - 1)
    for m in range(2, top + 1):
        if r[m] > r[m - 1] and r[m] >= r[m + 1] and r[m] > 0.5 * voicing_threshold:
            curvature = r[m - 1] - 2.0 * r[m] + r[m + 1]
            vertex = m + 0.5 * (r[m - 1] - r[m + 1]) / curvature if curvature != 0.0 else float(m)
            depth = 700 if (deep or vertex < 10.0 / 3.0) else COMPAT_SINC_DEPTH
            lag, h = _brent_max(lambda q: _compat_cc_value(r, q, segment, depth), m - 1.0, m + 1.0)
            if h > 1.0:
                h = 1.0 / h
            if lag > 0:
                candidates.append((sample_rate / lag, h))
    candidates.sort(key=lambda c: -(c[1] + octave_cost * np.log2(c[0] / pitch_floor)))
    candidates = [c for c in candidates[:n_keep] if c[0] <= pitch_ceiling]
    candidates.sort(key=lambda c: -c[1])
    return candidates


def _compat_candidates(normalized_correlation: np.ndarray, max_lag: int, sample_rate: float, n_keep: int,
                      voicing_threshold: float, octave_cost: float,
                      pitch_floor: float, pitch_ceiling: float, mirror: bool = True,
                      top_lag: Optional[int] = None):
    """Voiced candidates in the form that reproduces Praat's output
    (compat="praat", black-box): every sampled maximum from lag 2 to max_lag, refined by eq. 22, kept if its
    height exceeds VoicingThreshold / 2, ranked by height plus the octave
    bonus, the n_keep best kept, then those above the ceiling dropped.
    top_lag (CC): the last lag at which a sampled maximum counts.
    Returns [(frequency, height)] by decreasing height."""
    candidates = []
    top = min(max_lag if top_lag is None else top_lag, len(normalized_correlation) - 2)
    for m in range(2, top + 1):
        if (normalized_correlation[m] > normalized_correlation[m - 1]
                and normalized_correlation[m] > normalized_correlation[m + 1]):
            lag, h = _brent_max(lambda q: _sinc_eq22(normalized_correlation, q, mirror=mirror), m - 1.0, m + 1.0)
            if h > 0.5 * voicing_threshold and lag > 0:
                candidates.append((sample_rate / lag, h))
    candidates.sort(key=lambda c: -(c[1] + octave_cost * np.log2(c[0] / pitch_floor)))
    candidates = [c for c in candidates[:n_keep] if c[0] <= pitch_ceiling]
    candidates.sort(key=lambda c: -c[1])
    return candidates


def _find_cc_peaks(r: np.ndarray, min_lag: int, max_lag: int,
                   sample_rate: float, max_candidates: int = 15):
    """
    Find peaks in cross-correlation.

    Unlike AC, CC values are already normalized (0-1) via energy normalization,
    so no window autocorrelation normalization is needed.

    Args:
        r: Cross-correlation values from _compute_forward_cross_correlation
        min_lag: Minimum lag (1/ceiling in samples)
        max_lag: Maximum lag (1/floor in samples)
        sample_rate: Sample rate
        max_candidates: Maximum number of candidates

    Returns:
        (candidates, max_raw) where candidates is a list of (frequency, strength)
        tuples sorted by strength, and max_raw is the maximum raw cross-correlation
        peak value.
    """
    # Compute max raw cross-correlation over entire lag range, directly from the buffer.
    # Bypasses candidate selection for parameter independence.
    # Clamp to [0, 1].
    max_raw = min(1.0, float(np.max(r[min_lag:max_lag + 1]))) if min_lag <= max_lag and len(r) > min_lag else 0.0

    candidates = []

    # Find all peaks
    for lag in range(min_lag, min(max_lag + 1, len(r) - 1)):
        if r[lag] > r[lag-1] and r[lag] > r[lag+1]:
            r_curr = r[lag]

            # Parabolic interpolation for sub-sample precision
            r_prev = r[lag-1]
            r_next = r[lag+1]

            denom = r_prev - 2*r_curr + r_next
            if abs(denom) > 1e-10:
                delta = 0.5 * (r_prev - r_next) / denom
                if abs(delta) < 1:
                    refined_lag = lag + delta
                    # Use raw peak strength (not interpolated) to avoid overshoot
                    freq = sample_rate / refined_lag
                    candidates.append((freq, r_curr))
                else:
                    candidates.append((sample_rate / lag, r_curr))
            else:
                candidates.append((sample_rate / lag, r_curr))

    # Sort by strength and return top candidates
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:max_candidates], max_raw


def _find_autocorrelation_peaks(r: np.ndarray, window_autocorrelation: np.ndarray,
                                 min_lag: int, max_lag: int,
                                 sample_rate: float,
                                 max_candidates: int = 15,
                                 use_interpolation: bool = True,
                                 local_intensity: float = 1.0,
                                 apply_intensity_adjustment: bool = True):
    """
    Find all autocorrelation peaks in the given lag range.

    Args:
        r: Raw autocorrelation of windowed signal
        window_autocorrelation: Autocorrelation of window function
        min_lag: Minimum lag (1/ceiling in samples)
        max_lag: Maximum lag (1/floor in samples)
        sample_rate: Sample rate
        max_candidates: Maximum number of candidates
        use_interpolation: Use parabolic interpolation for frequency (default True)
            Note: For strength, we always use raw peak to avoid overshoot
        local_intensity: Unused (kept for call compatibility).
        apply_intensity_adjustment: Unused (kept for call compatibility).

    Returns (candidates, max_raw) where candidates is a list of (frequency,
    strength) tuples sorted by strength, strength being the normalized
    autocorrelation r at the peak, and max_raw is the maximum raw r_norm
    value over the lag range.
    """
    if max_lag >= len(r) or max_lag >= len(window_autocorrelation):
        return [], 0.0

    r_0 = r[0]
    if r_0 <= 0:
        return [], 0.0

    # Compute normalized autocorrelation array
    r_norm = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        if window_autocorrelation[lag] > 0 and window_autocorrelation[0] > 0:
            r_norm[lag] = (r[lag] / r_0) / (window_autocorrelation[lag] / window_autocorrelation[0])
        else:
            r_norm[lag] = 0

    # Compute max raw r_norm over entire lag range, directly from the buffer.
    # This bypasses candidate selection (peak detection, filtering, max_candidates cap)
    # so the result is truly parameter-independent.
    # Clamp to [0, 1] — normalized autocorrelation can slightly exceed 1.0
    # due to window normalization artifacts.
    max_raw = min(1.0, float(np.max(r_norm[min_lag:max_lag + 1]))) if min_lag <= max_lag else 0.0

    candidates = []

    # Find all peaks in normalized autocorrelation
    for lag in range(min_lag, min(max_lag + 1, len(r_norm) - 1)):
        if r_norm[lag] > r_norm[lag-1] and r_norm[lag] > r_norm[lag+1]:
            r_curr = r_norm[lag]

            # The strength is r itself (Boersma 1993, eq. 24 before octave
            # cost). An earlier empirical blend 0.5 * r + 0.5 * local_intensity
            # compensated for the missing local-average subtraction (step 3.2)
            # and voiced steady white noise; it was removed 2026-11-02.
            adjusted_strength = r_curr

            if use_interpolation:
                # Parabolic interpolation for sub-sample precision on frequency only
                r_prev = r_norm[lag-1]
                r_next = r_norm[lag+1]

                denom = r_prev - 2*r_curr + r_next
                if abs(denom) > 1e-10:
                    delta = 0.5 * (r_prev - r_next) / denom
                    if abs(delta) < 1:
                        refined_lag = lag + delta
                        freq = sample_rate / refined_lag
                        # Use adjusted strength (intensity-weighted)
                        candidates.append((freq, adjusted_strength))
                    else:
                        candidates.append((sample_rate / lag, adjusted_strength))
                else:
                    candidates.append((sample_rate / lag, adjusted_strength))
            else:
                candidates.append((sample_rate / lag, adjusted_strength))

    # Sort by strength and return top candidates
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:max_candidates], max_raw


def _viterbi_path(frames: List[PitchFrame], time_step: float,
                   octave_jump_cost: float = 0.35,
                   voiced_unvoiced_cost: float = 0.14) -> None:
    """
    Apply Viterbi algorithm to find optimal path through candidates.

    From Boersma (1993) Eq. 27, the transition cost is:
    - 0 if both unvoiced
    - voiced_unvoiced_cost if voicing changes
    - octave_jump_cost × |log₂(F1/F2)| if both voiced

    The costs are corrected for time step: multiply by 0.01 / time_step

    This modifies the frames in place, reordering candidates.

    Args:
        frames: List of PitchFrame objects
        time_step: Time step between frames
        octave_jump_cost: Cost per octave jump
        voiced_unvoiced_cost: Cost for voicing change
    """
    n_frames = len(frames)
    if n_frames <= 1:
        return

    # Time correction factor
    time_correction = 0.01 / time_step

    # Dynamic programming
    # best_cost[i][j] = best total cost to reach candidate j at frame i
    # best_prev[i][j] = previous candidate index that led to this best cost

    # Initialize first frame
    n_cands = [len(f.candidates) for f in frames]

    best_cost = [np.full(n_cands[i], np.inf) for i in range(n_frames)]
    best_prev = [np.zeros(n_cands[i], dtype=int) for i in range(n_frames)]

    # First frame: cost is negative of strength (we minimize cost, maximize strength)
    for j, cand in enumerate(frames[0].candidates):
        best_cost[0][j] = -cand.strength

    # Forward pass
    for i in range(1, n_frames):
        for j, cand_j in enumerate(frames[i].candidates):
            for k, cand_k in enumerate(frames[i-1].candidates):
                # Transition cost
                f_k = cand_k.frequency
                f_j = cand_j.frequency

                if f_k == 0 and f_j == 0:
                    # Both unvoiced
                    trans_cost = 0
                elif f_k == 0 or f_j == 0:
                    # Voicing change
                    trans_cost = voiced_unvoiced_cost
                else:
                    # Both voiced - octave jump cost
                    trans_cost = octave_jump_cost * abs(np.log2(f_j / f_k))

                trans_cost *= time_correction

                # Total cost to reach candidate j at frame i via candidate k at frame i-1
                total_cost = best_cost[i-1][k] + trans_cost - cand_j.strength

                if total_cost < best_cost[i][j]:
                    best_cost[i][j] = total_cost
                    best_prev[i][j] = k

    # Backward pass to find best path
    path = np.zeros(n_frames, dtype=int)
    path[-1] = np.argmin(best_cost[-1])

    for i in range(n_frames - 2, -1, -1):
        path[i] = best_prev[i+1][path[i+1]]

    # Reorder candidates in each frame so best path candidate is first
    for i in range(n_frames):
        best_idx = path[i]
        if best_idx > 0:
            cands = frames[i].candidates
            cands[0], cands[best_idx] = cands[best_idx], cands[0]


# Experiments only (scripts/compat/center_index_forms.py): when set, a
# function (frame time, sample rate, index) -> index that replaces the
# frame's center index.
_center_index_hook = None


def sound_to_pitch(
    sound: "Sound",
    time_step: float = 0.0,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 600.0,
    method: str = "ac",
    voicing_threshold: float = 0.45,
    silence_threshold: float = 0.03,
    octave_cost: float = 0.01,
    octave_jump_cost: float = 0.35,
    voiced_unvoiced_cost: float = 0.14,
    periods_per_window: float = None,
    frame_timing: str = "centered",
    apply_octave_cost: bool = True,
    apply_intensity_adjustment: bool = True,
    reference_peak: float = None,
    max_candidates: Optional[int] = None,
    very_accurate: bool = False,
    compat: bool = False
) -> Pitch:
    """
    Compute pitch from sound using autocorrelation or cross-correlation method.

    Based on Boersma (1993): "Accurate short-term analysis of the fundamental
    frequency and the harmonics-to-noise ratio of a sampled sound."

    Args:
        sound: Sound object
        time_step: Time step in seconds (0 = auto: 0.75/floor)
        pitch_floor: Minimum pitch in Hz
        pitch_ceiling: Maximum pitch in Hz
        method: "ac" for autocorrelation, "cc" for cross-correlation
        voicing_threshold: Threshold for voicing decision
        silence_threshold: Threshold for silence detection
        octave_cost: Cost for octave jumps
        octave_jump_cost: Cost for octave jumps between frames
        voiced_unvoiced_cost: Cost for voicing transitions
        periods_per_window: Number of pitch periods per analysis window
            (default 3.0 for AC, 2.0 for CC)
        frame_timing: Frame timing mode ("centered" for Pitch, "left" for Harmonicity)
        apply_octave_cost: Whether to apply octave cost to strength (default True).
            Set to False for Harmonicity to get raw correlation strength.
        apply_intensity_adjustment: Ignored since 2026-11-02 (the empirical
            intensity blend it switched was removed); kept for compatibility.
        reference_peak: Amplitude reference substituted for the internal
            whole-file statistic (global_peak) in the local_intensity
            computation. None (default) keeps the legacy whole-file
            statistic. Callers wanting the robust speech-referenced
            default should resolve via
            speech_reference.resolve_reference_peak() first (see the
            Sound.to_pitch_*_referenced methods).
        max_candidates: None (default) keeps praatfan's own candidate count
            (up to 15 voiced plus the unvoiced one; unchanged output). A
            number follows Praat's "Max. number of candidates", which counts
            the unvoiced candidate. Black-box (2026-12-08): a frame keeps up
            to max(max_candidates, floor(ceiling / floor)) candidates, so a
            small value has no effect at wide pitch ranges. Only peaks
            between floor and ceiling are candidates here; Praat's output
            shows that peaks above the ceiling are ranked too, which can
            crowd out usable ones when the value is small.
        very_accurate: Praat's "Very accurate" (default False). For AC the
            window becomes the Gaussian of Boersma (1993, postscript) with a
            physical length of twice the effective periods_per_window
            (6 / floor instead of a 3 / floor Hanning window); frames are
            placed for that longer window.
        compat: Praat compatibility (compat="praat" at the API level;
            default False keeps praatfan's own behavior, byte for byte).
            What reproduces the output of Praat 6.1.38 (black-box): an even
            window, the absolute maximum as the silence reference,
            candidates chosen and refined as in _compat_candidates, the
            octave bonus anchored at the ceiling
            (R = r - OctaveCost * log2(ceiling / F)), the documented default
            of 15 candidates, and the correlation itself reported as the
            strength.

    Returns:
        Pitch object
    """
    if method not in ("ac", "cc"):
        raise NotImplementedError(f"Method '{method}' not implemented, only 'ac' and 'cc' supported")

    # Set default periods_per_window based on method if not explicitly provided
    if periods_per_window is None:
        periods_per_window = 2.0 if method == "cc" else 3.0

    samples = sound.samples
    sample_rate = sound.sample_rate
    # Duration as n_samples * (1 / sample_rate): at exact frame boundaries
    # this is the form that reproduces Praat's frame count (black-box,
    # 2026-11-02), and the frame-count floors below take no epsilon.
    duration = len(samples) * (1.0 / sample_rate)

    # Default time step: AC uses 0.75/floor, CC uses 0.25/floor
    if time_step <= 0:
        time_step = 0.25 / pitch_floor if method == "cc" else 0.75 / pitch_floor

    if max_candidates is None and compat:
        max_candidates = 15
    if max_candidates is None:
        n_voiced = 15
    else:
        if int(max_candidates) != max_candidates or max_candidates < 2:
            raise ValueError(f"max_candidates must be a whole number >= 2, got {max_candidates}")
        # The setting counts the unvoiced candidate (Praat manual).
        n_voiced = max(int(max_candidates), int(np.floor(pitch_ceiling / pitch_floor))) - 1
    gaussian = bool(very_accurate) and method == "ac"

    # Window duration: periods_per_window periods of minimum pitch (the
    # Gaussian's physical length is twice its effective length)
    window_duration = periods_per_window / pitch_floor
    # "left" timing (Harmonicity) already places frames for a span of twice
    # the effective window, the Gaussian's physical length: keep it
    placement_duration = window_duration
    if gaussian:
        window_duration *= 2.0

    # Lag range for pitch search
    min_lag = int(np.ceil(sample_rate / pitch_ceiling))
    max_lag = int(np.floor(sample_rate / pitch_floor))

    # Number of samples in window
    window_samples = rhalf(window_duration * sample_rate)
    if compat:
        # An even length reproduces Praat's output (black-box against Praat
        # 6.1.38, 2026-12-10, 15 floors x 3 sample rates): 2 floor(x / 2)
        # for the windowed methods (AC and both harmonicity windows; F0
        # median ~1e-4 Hz at every floor, where a rounded length gave
        # ~5e-3 Hz whenever it differed), 2 round(x / 2) for CC.
        half = window_duration * sample_rate / 2.0
        if method == "cc":
            window_samples = 2 * rhalf(half)
        else:
            window_samples = 2 * int(np.floor(half))
    elif window_samples % 2 == 0:
        window_samples += 1
    half_window_samples = window_samples // 2

    # One period of the pitch floor, in samples (local-peak region, CC segment)
    period_samples = sample_rate / pitch_floor
    # CC: the correlated segment is (periods_per_window - 1) periods long (the
    # last period of the frame is lag reach), less 3 samples (black-box edge,
    # see _compute_forward_cross_correlation).
    cc_segment_samples = max(1, rhalf((periods_per_window - 1.0) * period_samples) - 3)
    if compat:
        # The run of samples read from Praat's local-peak ratio
        # (scripts/compat/local_peak_region.py): 2 floor(L / 2) - 2, exact on
        # 16/16 settings among 400 generated forms. The default keeps its own.
        cc_segment_samples = max(1, 2 * int(np.floor(0.5 * (periods_per_window - 1.0) * period_samples)) - 2)

    # For AC method: generate window and compute its autocorrelation
    # For CC method: no windowing needed
    if method == "ac":
        window = _gaussian_window(window_samples) if gaussian else _hanning_window(window_samples)
        # compat: every lag the window supports (eq. 22 reaches past max_lag)
        window_autocorrelation = _compute_window_autocorrelation(window, window_samples - 1 if compat else max_lag)
    else:
        window = None
        window_autocorrelation = None

    # Frame timing
    if frame_timing == "left":
        # Left-aligned with centering: used for Harmonicity
        # Frames are constrained to [window_duration, duration - window_duration]
        # and centered within that valid range
        n_frames = int(np.floor((duration - 2 * placement_duration) / time_step)) + 1
        if n_frames < 1:
            n_frames = 1
        remaining = duration - 2 * placement_duration - (n_frames - 1) * time_step
        t1 = placement_duration + remaining / 2.0
    else:
        # Centered: frames centered in signal, used for Pitch
        n_frames = int(np.floor((duration - window_duration) / time_step)) + 1
        if n_frames < 1:
            n_frames = 1
        t1 = (duration - (n_frames - 1) * time_step) / 2.0

    if compat:
        # The same centered grid, in the arrangement that matches Praat's
        # frame times bit for bit on 70/70 dev files for pitch and HNR (the
        # forms above: 0/70)
        t1 = duration / 2.0 - (n_frames * time_step) / 2.0 + time_step / 2.0

    # Compute global peak for silence detection.
    # 99.99th percentile rather than true max: robust to single-sample transients
    # (clicks, coughs) that would otherwise inflate the denominator and cause
    # Boersma's silence bonus to fire on normal-level voiced frames. This is
    # praatfan's own design and deliberately not Praat's: Praat's output
    # follows the absolute maximum, which compat mode uses. The percentile
    # keeps a single loud transient from silencing the rest of the file.
    # The value 99.99 was chosen in 2026-04 by least frame-level voicing
    # disagreement with the output of a GPL engine on a few files (outputs
    # only); scripts/compat/silence_reference_stability.py measures it
    # independently.
    # A caller-supplied reference_peak (speech-scoped, see speech_reference.py)
    # replaces the whole-file statistic entirely.
    if reference_peak is None and compat:
        global_peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    elif reference_peak is None:
        # The element at rank floor(0.9999 * (n - 1)), exactly as the Rust
        # port computes it (np.percentile would interpolate, which shifted the
        # silence term per file and made the backends disagree; fixed 0.1.16).
        abs_samples = np.abs(samples)
        if len(abs_samples) == 0:
            global_peak = 0.0
        else:
            k = int((len(abs_samples) - 1) * 0.9999)
            global_peak = float(np.partition(abs_samples, k)[k])
    else:
        global_peak = reference_peak

    # Process each frame
    frames = []

    for i in range(n_frames):
        t = t1 + i * time_step
        if compat:
            # Same sample as rhalf(t * sr), in the arithmetic that reproduces
            # Praat at exact half-sample positions (about 10% of frames on
            # the dev set; 2026-12-09, scripts/compat/frame_times.py)
            dx = 1.0 / sample_rate
            if method == "cc":
                # CC: the window is placed by its start time, t minus half
                # its duration (not rounded to samples); 3939 of 3939
                # frames read from Praat, the next arrangement 3923
                # (scripts/compat/center_index_forms.py)
                first = int(np.floor((t - window_duration / 2.0 - 0.5 * dx) / dx)) + 1
                center_sample = first + half_window_samples
            else:
                center_sample = int(np.floor((t - 0.5 * dx) / dx + 1.0))
        else:
            center_sample = rhalf(t * sample_rate)
        if _center_index_hook is not None:
            center_sample = _center_index_hook(t, sample_rate, center_sample)
        start_sample = center_sample - half_window_samples
        end_sample = start_sample + window_samples

        # Handle boundaries
        if start_sample < 0 or end_sample > len(samples):
            frame_samples = np.zeros(window_samples)
            src_start = max(0, start_sample)
            src_end = min(len(samples), end_sample)
            dst_start = src_start - start_sample
            dst_end = dst_start + (src_end - src_start)
            frame_samples[dst_start:dst_end] = samples[src_start:src_end]
        else:
            frame_samples = samples[start_sample:end_sample].copy()

        # Boersma (1993) step 3.2: subtract the local average. Without it a DC
        # offset or a slow drift correlates with itself at every lag.
        frame_mean = np.mean(frame_samples)
        frame_samples = frame_samples - frame_mean

        # Local peak for the silence term of Eq. 23. Boersma (1993) calls it
        # the "local absolute peak"; which samples it covers was measured
        # black-box (2026-11-02) by sweeping single unit impulses across the
        # frame and reading Praat's per-frame intensity: only the central
        # +-half period of the pitch floor counts, Hann-weighted for AC (the
        # analysis window) and unweighted for CC. Taking the whole window let
        # a loud sample near an edge mark a quiet frame as loud.
        central = np.abs(np.arange(window_samples) - half_window_samples) <= 0.5 * period_samples
        if method == "ac":
            local_peak = np.max(np.abs(frame_samples * window)[central])
        elif compat:
            # Black-box (2026-12-08, unit impulse in faint noise): Praat's CC
            # output is reproduced by a local peak over the segment length,
            # unweighted, centered on the frame position t * sr - 0.5
            segment_start = rhalf(t * sample_rate - 0.5 - 0.5 * (cc_segment_samples - 1)) - start_sample
            lo = max(0, segment_start)
            hi = min(window_samples, segment_start + cc_segment_samples)
            # With more than one period per window (harmonicity) the region
            # stops growing: floor(P / 2) + 1 samples on each side of the
            # frame position, read from Praat's silence decisions
            # (scripts/cleanroom/pitch_cc_frames/s96_hnr_local_peak.py)
            reach = int(np.floor(0.5 * period_samples)) + 1
            if 2 * reach <= cc_segment_samples:
                k = int(np.floor((t - 0.5 / sample_rate) * sample_rate)) - start_sample
                lo = max(0, k - reach + 1)
                hi = min(window_samples, k + reach + 1)
            local_peak = np.max(np.abs(frame_samples[lo:hi])) if hi > lo else 0.0
        else:
            local_peak = np.max(np.abs(frame_samples)[central])
        local_intensity = local_peak / (global_peak + 1e-30)

        # Compute correlation and find peaks based on method
        if method == "ac":
            # AC: Apply window and compute autocorrelation with normalization
            windowed = frame_samples * window
            if compat:
                r = _compute_autocorrelation(windowed, window_samples - 1)
                max_correlation = 0.0
                peaks = []
                if r[0] > 0:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        normalized_correlation = np.where(
                            window_autocorrelation > 0,
                            (r / r[0]) / (window_autocorrelation / window_autocorrelation[0]), 0.0)
                    if min_lag <= max_lag:
                        max_correlation = min(1.0, float(np.max(normalized_correlation[min_lag:max_lag + 1])))
                    peaks = _compat_candidates(normalized_correlation, max_lag, sample_rate, n_voiced,
                                              voicing_threshold, octave_cost,
                                              pitch_floor, pitch_ceiling)
            else:
                r = _compute_autocorrelation(windowed, max_lag)
                peaks, max_correlation = _find_autocorrelation_peaks(r, window_autocorrelation, min_lag, max_lag, sample_rate,
                                                     max_candidates=n_voiced,
                                                     local_intensity=local_intensity,
                                                     apply_intensity_adjustment=apply_intensity_adjustment)
        elif compat:
            # CC, compat: segment, mean, lag range and refinement as derived
            # from Praat's output (scripts/cleanroom/pitch_cc_frames)
            correlation, segment = _compat_cc_correlation(samples, t, sample_rate, pitch_floor,
                                                          periods_per_window - 1.0)
            top = min(max_lag, len(correlation) - 1)
            max_correlation = (min(1.0, float(np.max(correlation[min_lag:top + 1])))
                               if min_lag <= top else 0.0)
            peaks = _compat_cc_candidates(correlation, segment, sample_rate, n_voiced,
                                          voicing_threshold, octave_cost,
                                          pitch_floor, pitch_ceiling, deep=bool(very_accurate))
        else:
            # CC: Full-frame cross-correlation on raw samples
            r = _compute_forward_cross_correlation(samples, center_sample,
                                                   half_window_samples, cc_segment_samples,
                                                   frame_mean, max_lag)
            peaks, max_correlation = _find_cc_peaks(r, min_lag, max_lag, sample_rate, n_voiced)

        # Create candidates list
        candidates = []

        # Unvoiced candidate, Boersma (1993) Eq. 23:
        #   R = VT + max(0, 2 - (local/global) / (ST / (1 + VT)))
        # Black-box check (2026-11-02): on a decaying tone with the path finder
        # off, Praat's output stops being voiced exactly where local/global =
        # ST, for every VT, as this form predicts for r ~ 1.
        if silence_threshold > 0:
            unvoiced_strength = voicing_threshold + max(
                0.0, 2.0 - local_intensity * (1.0 + voicing_threshold) / silence_threshold)
        else:
            unvoiced_strength = voicing_threshold
        candidates.append(PitchCandidate(0.0, unvoiced_strength))

        # Voiced candidates
        for freq, strength in peaks:
            if freq > 0 and strength > 0:
                if apply_octave_cost and compat:
                    # Eq. 24 with the bonus anchored at the ceiling: this
                    # reproduces Praat's voicing decisions exactly (black-box,
                    # 2026-12-08; 0 of 323,100 frames differ given its candidates)
                    adjusted_strength = strength - octave_cost * np.log2(pitch_ceiling / freq)
                elif apply_octave_cost:
                    # Apply octave cost (Eq. 24) for pitch tracking
                    adjusted_strength = strength - octave_cost * np.log2(pitch_floor / freq + 1e-30)
                else:
                    # Use raw strength for harmonicity computation
                    adjusted_strength = strength
                candidates.append(PitchCandidate(freq, adjusted_strength))

        # Sort by strength (highest first)
        candidates.sort(key=lambda c: c.strength, reverse=True)

        frames.append(PitchFrame(t, candidates, local_intensity, max_correlation))

    # Apply Viterbi path finding to resolve octave errors
    _viterbi_path(frames, time_step, octave_jump_cost, voiced_unvoiced_cost)

    if compat and apply_octave_cost:
        # Report the correlation itself as the strength: that is the value
        # Praat reports
        for fr in frames:
            for c in fr.candidates:
                if c.frequency > 0:
                    c.strength += octave_cost * np.log2(pitch_ceiling / c.frequency)

    return Pitch(frames, time_step, pitch_floor, pitch_ceiling)
