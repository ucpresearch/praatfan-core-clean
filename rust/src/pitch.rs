//! Pitch - Fundamental frequency (F0) contour.
//!
//! This module computes the pitch (fundamental frequency) of voiced speech
//! using autocorrelation (AC) or cross-correlation (CC) methods.
//!
//! # Documentation Sources
//!
//! - **Primary**: Boersma (1993): "Accurate short-term analysis of the fundamental
//!   frequency and the harmonics-to-noise ratio of a sampled sound"
//!   (https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf)
//! - Praat manual: Sound: To Pitch...
//!
//! # Key Documented Facts (from Boersma 1993)
//!
//! - **Autocorrelation normalization**: r_x(τ) ≈ r_a(τ) / r_w(τ) (Eq. 9)
//!   The signal autocorrelation is normalized by the window autocorrelation
//!   to correct for the window's effect on the correlation values.
//!
//! - **Sinc interpolation**: For sub-sample precision (Eq. 22)
//!
//! - **Candidate strength formulas**:
//!   - Unvoiced strength (Eq. 23): VT + max(0, 2 - (local/global)·(1+VT)/ST)
//!   - Octave cost (Eq. 24): penalizes selection of subharmonics
//!
//! - **Viterbi transition costs** (Eq. 27):
//!   - 0 for unvoiced-to-unvoiced transitions
//!   - voiced_unvoiced_cost for voicing changes
//!   - octave_jump_cost × |log₂(F1/F2)| for pitch jumps
//!
//! - **Gaussian window formula**: Documented in the paper's postscript
//!
//! # Algorithm Overview
//!
//! 1. **Frame Analysis**: For each analysis frame:
//!    - Extract windowed samples
//!    - Compute autocorrelation or cross-correlation
//!    - Find peaks corresponding to pitch period candidates
//!    - Apply octave cost to penalize low-frequency candidates
//!
//! 2. **Viterbi Path Finding**: Find optimal path through candidates
//!    across all frames by minimizing transition costs + maximizing strength.

use ndarray::Array1;
use crate::fft::RealFft;

use crate::parallel::map_frames;
use crate::sound::Sound;

/// A pitch candidate for a frame.
///
/// Each frame typically has multiple candidates:
/// - One unvoiced candidate (frequency = 0)
/// - Multiple voiced candidates at different pitch periods
///
/// The Viterbi algorithm selects the optimal candidate for each frame
/// by considering both local strength and inter-frame transition costs.
#[derive(Debug, Clone)]
pub struct PitchCandidate {
    /// Frequency in Hz.
    ///
    /// 0 indicates the unvoiced candidate.
    /// For voiced candidates, this is computed from the autocorrelation lag:
    /// frequency = sample_rate / lag
    pub frequency: f64,

    /// Correlation strength (typically 0-1 for voiced, higher for unvoiced).
    ///
    /// For AC method: normalized autocorrelation r(τ) / (r_w(τ) × r_w(0))
    /// For CC method: normalized cross-correlation
    ///
    /// The unvoiced candidate's strength includes the voicing threshold
    /// plus a bonus for weak signals (Boersma 1993, Eq. 23).
    pub strength: f64,
}

impl PitchCandidate {
    /// Create a new pitch candidate.
    pub fn new(frequency: f64, strength: f64) -> Self {
        Self { frequency, strength }
    }
}

/// Pitch analysis results for a single frame.
///
/// Each frame contains:
/// - A time stamp
/// - A list of candidates (first is selected after Viterbi)
/// - Local intensity for silence detection
#[derive(Debug, Clone)]
pub struct PitchFrame {
    /// Time in seconds (center of analysis window).
    pub time: f64,

    /// Pitch candidates for this frame.
    ///
    /// After Viterbi path finding, candidates are reordered so the
    /// selected candidate is first. The selected candidate may be
    /// unvoiced (frequency = 0).
    pub candidates: Vec<PitchCandidate>,

    /// Local intensity (0-1).
    ///
    /// This is the ratio of local peak amplitude to global peak amplitude.
    /// Used for silence detection: weak frames get a bonus for the unvoiced
    /// candidate (Boersma 1993, Eq. 23).
    pub intensity: f64,

    /// Raw autocorrelation peak strength (0-1).
    ///
    /// Maximum of the normalized autocorrelation (AC) or cross-correlation (CC)
    /// across all peaks in the [pitch_floor, pitch_ceiling] lag range, computed
    /// before octave cost or Viterbi selection.
    ///
    /// Purely local (one analysis window), file-length independent, pre-threshold.
    /// Higher values indicate stronger periodicity.
    /// 0.0 when no peaks are found.
    pub raw_autocorrelation_strength: f64,
}

impl PitchFrame {
    /// Create a new pitch frame.
    pub fn new(
        time: f64,
        candidates: Vec<PitchCandidate>,
        intensity: f64,
        raw_autocorrelation_strength: f64,
    ) -> Self {
        Self {
            time,
            candidates,
            intensity,
            raw_autocorrelation_strength,
        }
    }

    /// Get the selected pitch frequency (0 if unvoiced).
    ///
    /// After Viterbi, the selected candidate is always first in the list.
    #[inline]
    pub fn frequency(&self) -> f64 {
        if !self.candidates.is_empty() {
            self.candidates[0].frequency
        } else {
            0.0
        }
    }

    /// Get the selected pitch strength.
    ///
    /// This is the correlation value used for computing HNR.
    #[inline]
    pub fn strength(&self) -> f64 {
        if !self.candidates.is_empty() {
            self.candidates[0].strength
        } else {
            0.0
        }
    }

    /// Check whether this frame is voiced.
    ///
    /// A frame is voiced if its selected candidate has non-zero frequency.
    #[inline]
    pub fn voiced(&self) -> bool {
        self.frequency() > 0.0
    }
}

/// Frame timing mode for pitch analysis.
///
/// Different timing modes are used for different analysis types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameTiming {
    /// Centered: Frames are centered in the signal.
    ///
    /// Used for Pitch analysis. The first frame time is chosen so that
    /// frames are symmetrically distributed around the signal center.
    Centered,

    /// Left: Left-aligned with centering constraint.
    ///
    /// Used for Harmonicity analysis. Frames start at the left edge
    /// of the valid analysis region but are centered within that region.
    Left,
}

/// Pitch (F0) contour.
///
/// Contains pitch frames with candidate information plus analysis parameters.
#[derive(Debug, Clone)]
pub struct Pitch {
    /// List of pitch frames.
    ///
    /// Each frame contains candidates; the first candidate in each frame
    /// is the selected one (after Viterbi path finding).
    frames: Vec<PitchFrame>,

    /// Time step between frames.
    ///
    /// Default: 0.75 / pitch_floor (about 10 ms for 75 Hz floor)
    time_step: f64,

    /// Minimum pitch in Hz.
    ///
    /// Determines the maximum lag to search in autocorrelation.
    pitch_floor: f64,

    /// Maximum pitch in Hz.
    ///
    /// Determines the minimum lag to search in autocorrelation.
    pitch_ceiling: f64,
}

impl Pitch {
    /// Create a new Pitch object.
    pub fn new(
        frames: Vec<PitchFrame>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
    ) -> Self {
        Self {
            frames,
            time_step,
            pitch_floor,
            pitch_ceiling,
        }
    }

    /// Get the pitch frames.
    #[inline]
    pub fn frames(&self) -> &[PitchFrame] {
        &self.frames
    }

    /// Get mutable reference to pitch frames (for Viterbi reordering).
    #[inline]
    pub fn frames_mut(&mut self) -> &mut [PitchFrame] {
        &mut self.frames
    }

    /// Get the number of frames.
    #[inline]
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }

    /// Get the time step between frames.
    #[inline]
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Get the minimum pitch in Hz.
    #[inline]
    pub fn pitch_floor(&self) -> f64 {
        self.pitch_floor
    }

    /// Get the maximum pitch in Hz.
    #[inline]
    pub fn pitch_ceiling(&self) -> f64 {
        self.pitch_ceiling
    }

    /// Get array of frame times.
    pub fn times(&self) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|f| f.time))
    }

    /// Get array of pitch values (0 for unvoiced).
    pub fn values(&self) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|f| f.frequency()))
    }

    /// Get array of pitch strengths.
    pub fn strengths(&self) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|f| f.strength()))
    }

    /// Get array of raw autocorrelation peak strengths (0-1, purely local).
    ///
    /// Returns the maximum normalized autocorrelation value among all peaks
    /// in each frame, before octave cost or Viterbi
    /// selection. Higher = stronger periodicity. File-length independent.
    pub fn raw_ac_strengths(&self) -> Array1<f64> {
        Array1::from_iter(
            self.frames
                .iter()
                .map(|f| f.raw_autocorrelation_strength),
        )
    }

    /// Get pitch value at a specific time.
    ///
    /// # Arguments
    ///
    /// * `time` - Time in seconds
    /// * `interpolation` - Interpolation method ("linear" or "nearest")
    ///
    /// # Returns
    ///
    /// Pitch value in Hz, or None if unvoiced or outside range.
    pub fn get_value_at_time(&self, time: f64, interpolation: &str) -> Option<f64> {
        if self.n_frames() == 0 {
            return None;
        }

        // Compute floating-point index
        let t0 = self.frames[0].time;
        let idx_float = (time - t0) / self.time_step;

        // Check bounds
        if idx_float < -0.5 || idx_float > self.n_frames() as f64 - 0.5 {
            return None;
        }

        match interpolation {
            "nearest" => {
                // Round to nearest frame
                let idx = idx_float.round() as usize;
                let idx = idx.min(self.n_frames() - 1);
                let frame = &self.frames[idx];

                // Return None for unvoiced frames
                if !frame.voiced() {
                    return None;
                }
                Some(frame.frequency())
            }
            "linear" => {
                // Linear interpolation between adjacent frames
                let idx = idx_float.floor() as isize;
                let frac = idx_float - idx as f64;

                // Get adjacent frame indices with clamping
                let i1 = 0.max(idx).min(self.n_frames() as isize - 1) as usize;
                let i2 = 0.max(idx + 1).min(self.n_frames() as isize - 1) as usize;

                let f1 = &self.frames[i1];
                let f2 = &self.frames[i2];

                // Both frames must be voiced for interpolation
                if !f1.voiced() || !f2.voiced() {
                    // Fall back to nearest voiced frame
                    if frac < 0.5 && f1.voiced() {
                        Some(f1.frequency())
                    } else if f2.voiced() {
                        Some(f2.frequency())
                    } else if f1.voiced() {
                        Some(f1.frequency())
                    } else {
                        None
                    }
                } else {
                    // Linear interpolation: f = f1 × (1-t) + f2 × t
                    Some(f1.frequency() * (1.0 - frac) + f2.frequency() * frac)
                }
            }
            _ => None,
        }
    }

    /// Get pitch strength at a specific time.
    ///
    /// This is the correlation value used to compute HNR.
    /// Unlike pitch values, strengths are returned even for unvoiced frames.
    ///
    /// # Arguments
    ///
    /// * `time` - Time in seconds
    /// * `interpolation` - Interpolation method ("linear" or "nearest")
    ///
    /// # Returns
    ///
    /// Strength value (typically 0-1), or None if outside range.
    pub fn get_strength_at_time(&self, time: f64, interpolation: &str) -> Option<f64> {
        if self.n_frames() == 0 {
            return None;
        }

        let t0 = self.frames[0].time;
        let idx_float = (time - t0) / self.time_step;

        if idx_float < -0.5 || idx_float > self.n_frames() as f64 - 0.5 {
            return None;
        }

        match interpolation {
            "nearest" => {
                let idx = idx_float.round() as usize;
                let idx = idx.min(self.n_frames() - 1);
                Some(self.frames[idx].strength())
            }
            "linear" => {
                let idx = idx_float.floor() as isize;
                let frac = idx_float - idx as f64;

                let i1 = 0.max(idx).min(self.n_frames() as isize - 1) as usize;
                let i2 = 0.max(idx + 1).min(self.n_frames() as isize - 1) as usize;

                let s1 = self.frames[i1].strength();
                let s2 = self.frames[i2].strength();

                Some(s1 * (1.0 - frac) + s2 * frac)
            }
            _ => None,
        }
    }
}

/// Generate Hanning window.
///
/// The Hanning (or Hann) window is defined as:
/// ```text
/// w(n) = 0.5 - 0.5 × cos(2π × n / (N-1))
/// ```
///
/// This window has good frequency resolution and moderate sidelobe levels,
/// making it suitable for pitch analysis where we want to resolve the
/// fundamental frequency accurately.
///
/// # Arguments
///
/// * `n` - Number of samples in the window
fn hanning_window(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0];
    }

    (0..n)
        .map(|i| {
            // Hanning formula: 0.5 - 0.5 × cos(2πi/(N-1))
            0.5 - 0.5 * libm::cos(2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64)
        })
        .collect()
}

/// Compute autocorrelation using FFT — O(n log n) instead of naive O(n²).
///
/// Uses the Wiener-Khinchin theorem: autocorrelation = IFFT(|FFT(x)|²).
/// Zero-padding to 2×n ensures linear (non-circular) autocorrelation.
///
/// This is used for both signal autocorrelation and window autocorrelation
/// (Boersma 1993, Eq. 9 normalization).
///
/// # Arguments
///
/// * `samples` - Input signal samples (or window coefficients)
/// * `max_lag` - Maximum lag to compute
/// * `buffer` - Pre-allocated real FFT buffer (length = fft.len())
/// * `fft` - Prepared real FFT; length >= 2 × samples.len(), power of 2
/// * `fft_work` - FFT work buffer (length >= fft.len())
///
/// # Returns
///
/// Vector of autocorrelation values r[0..max_lag]
fn compute_autocorrelation_fft(
    samples: &[f64],
    max_lag: usize,
    buffer: &mut [f64],
    fft: &RealFft,
    fft_work: &mut [f64],
) -> Vec<f64> {
    let n = samples.len();
    let fft_size = fft.len();

    // Fill buffer: samples followed by zeros
    buffer[..n].copy_from_slice(samples);
    buffer[n..fft_size].fill(0.0);

    // Forward FFT, power spectrum |X[k]|², inverse FFT
    fft.forward(buffer, fft_work);
    fft.packed_to_power(buffer);
    fft.backward(buffer, fft_work);

    // Extract and normalize by fft_size
    // (unnormalized transforms, so IFFT(|FFT(x)|²)[τ] = fft_size × r(τ))
    let scale = 1.0 / fft_size as f64;
    let mut r = vec![0.0; max_lag + 1];
    for lag in 0..=max_lag.min(n.saturating_sub(1)) {
        r[lag] = buffer[lag] * scale;
    }

    r
}

/// Forward cross-correlation for the CC pitch method.
///
/// Praat's manual ("pitch analysis by raw cross-correlation"): a *forward*
/// cross-correlation whose window is one longest period long. For each lag τ
/// a fixed segment `u` is compared with the same span shifted forward by τ:
///
/// ```text
/// r(τ) = Σ u[i]·v_τ[i] / sqrt(Σ u[i]² · Σ v_τ[i]²),   v_τ[i] = x[a+τ+i]
/// ```
///
/// The segment's placement was measured black-box (2026-11-02) with pairs of
/// unit impulses a fixed lag apart swept across the frame center: Praat
/// reports a candidate at that lag only when the first impulse lies in
/// `[center − half_window − 1, center − 5]`, at every floor and sample rate
/// tried. Samples are mean-subtracted with the frame mean (Boersma 1993, step
/// 3.2); positions outside the signal are zero. Same arithmetic as the
/// Python `_compute_forward_cross_correlation`.
///
/// Returns `r` with indices `0..=max_lag + 1`.
fn compute_forward_cross_correlation(
    samples: &[f64],
    center_sample: isize,
    half_window_samples: usize,
    segment_samples: usize,
    mean: f64,
    max_lag: usize,
    ext: &mut Vec<f64>,
) -> Vec<f64> {
    let n_total = samples.len() as isize;
    let a = center_sample - half_window_samples as isize - 1;
    let span = segment_samples + max_lag + 1;
    ext.clear();
    ext.resize(span, 0.0);
    for (j, e) in ext.iter_mut().enumerate() {
        let idx = a + j as isize;
        if idx >= 0 && idx < n_total {
            *e = samples[idx as usize] - mean;
        }
    }
    let mut r = vec![0.0; max_lag + 2];
    if segment_samples == 0 {
        return r;
    }
    let u = &ext[..segment_samples];
    let fixed_energy: f64 = u.iter().map(|&x| x * x).sum();
    if fixed_energy <= 0.0 {
        return r;
    }
    // Running energy of v_τ = ext[τ..τ+segment_samples]
    let mut cum = vec![0.0; span + 1];
    for j in 0..span {
        cum[j + 1] = cum[j] + ext[j] * ext[j];
    }
    for lag in 1..=max_lag + 1 {
        let shifted_energy = cum[lag + segment_samples] - cum[lag];
        if shifted_energy > 0.0 {
            let v = &ext[lag..lag + segment_samples];
            let num: f64 = u.iter().zip(v).map(|(&p, &q)| p * q).sum();
            r[lag] = num / (fixed_energy * shifted_energy).sqrt();
        }
    }
    r
}

/// Find peaks in cross-correlation.
///
/// Unlike AC, CC values are already normalized (0-1) via energy normalization,
/// so no window autocorrelation normalization is needed.
///
/// # Peak Detection
///
/// A peak is a local maximum where r[lag] > r[lag-1] and r[lag] > r[lag+1].
/// Parabolic interpolation is used for sub-sample lag precision:
///
/// ```text
/// δ = 0.5 × (r[lag-1] - r[lag+1]) / (r[lag-1] - 2×r[lag] + r[lag+1])
/// refined_lag = lag + δ
/// ```
///
/// # Arguments
///
/// * `r` - Cross-correlation values
/// * `min_lag` - Minimum lag to search
/// * `max_lag` - Maximum lag to search
/// * `sample_rate` - Sample rate for converting lag to frequency
/// * `max_candidates` - Maximum number of candidates to return
///
/// # Returns
///
/// Vector of (frequency, strength) tuples, sorted by strength
fn find_cc_peaks(
    r: &[f64],
    min_lag: usize,
    max_lag: usize,
    sample_rate: f64,
    max_candidates: usize,
) -> (Vec<(f64, f64)>, f64) {
    // Compute max raw cross-correlation over entire lag range, directly from the buffer.
    // Bypasses candidate selection for parameter independence.
    // Clamp to [0, 1].
    // A floor so high that the lag range is empty (min_lag comes from the
    // ceiling, r's length from the floor): no candidates, as in Python.
    if r.is_empty() || min_lag > max_lag.min(r.len() - 1) {
        return (Vec::new(), 0.0);
    }
    let max_raw = r[min_lag..=max_lag.min(r.len() - 1)]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .clamp(0.0, 1.0);

    let mut candidates = Vec::new();

    // Find all local maxima (inclusive of max_lag when within bounds)
    for lag in min_lag..=max_lag.min(r.len() - 2) {
        // Check for local maximum
        if r[lag] > r[lag - 1] && r[lag] > r[lag + 1] {
            let r_curr = r[lag];

            // Parabolic interpolation for sub-sample precision
            let r_prev = r[lag - 1];
            let r_next = r[lag + 1];

            let denom = r_prev - 2.0 * r_curr + r_next;
            if denom.abs() > 1e-10 {
                // Compute refined lag position
                let delta = 0.5 * (r_prev - r_next) / denom;
                if delta.abs() < 1.0 {
                    let refined_lag = lag as f64 + delta;
                    // Convert lag to frequency: f = sample_rate / lag
                    let freq = sample_rate / refined_lag;
                    // Use raw peak strength (not interpolated) to avoid overshoot
                    candidates.push((freq, r_curr));
                } else {
                    // Delta too large, use unrefined lag
                    candidates.push((sample_rate / lag as f64, r_curr));
                }
            } else {
                // Degenerate case, use unrefined lag
                candidates.push((sample_rate / lag as f64, r_curr));
            }
        }
    }

    // Sort by strength (highest first) and truncate
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(max_candidates);
    (candidates, max_raw)
}

/// Find all autocorrelation peaks in the given lag range.
///
/// For the AC method, the autocorrelation is normalized by the window
/// autocorrelation (Boersma 1993, Eq. 9):
///
/// ```text
/// r_normalized(τ) = (r(τ) / r(0)) / (r_w(τ) / r_w(0))
/// ```
///
/// This normalization corrects for the reduced overlap at larger lags.
///
/// # Arguments
///
/// * `r` - Signal autocorrelation
/// * `window_autocorrelation` - Window autocorrelation (for normalization)
/// * `min_lag` - Minimum lag to search
/// * `max_lag` - Maximum lag to search
/// * `sample_rate` - Sample rate for converting lag to frequency
/// * `max_candidates` - Maximum number of candidates to return
/// * `local_intensity` - Frame intensity relative to global peak (0-1)
///
/// The returned strength is the normalized autocorrelation r at the peak.
/// `local_intensity` and `apply_intensity_adjustment` are unused since
/// 2026-11-02: the empirical blend `0.5 * r + 0.5 * local_intensity` they
/// switched was removed (it compensated for the missing local-average
/// subtraction and voiced steady white noise).
fn find_autocorrelation_peaks(
    r: &[f64],
    window_autocorrelation: &[f64],
    min_lag: usize,
    max_lag: usize,
    sample_rate: f64,
    max_candidates: usize,
    local_intensity: f64,
    apply_intensity_adjustment: bool,
) -> (Vec<(f64, f64)>, f64) {
    // Validate inputs
    if max_lag >= r.len() || max_lag >= window_autocorrelation.len() {
        return (Vec::new(), 0.0);
    }

    // r(0) is the total energy - needed for normalization
    let r_0 = r[0];
    if r_0 <= 0.0 {
        return (Vec::new(), 0.0);
    }

    // Compute normalized autocorrelation array
    // r_norm[τ] = (r[τ]/r[0]) / (r_w[τ]/r_w[0])
    let mut r_norm = vec![0.0; max_lag + 1];
    for lag in 0..=max_lag {
        if window_autocorrelation[lag] > 0.0 && window_autocorrelation[0] > 0.0 {
            // Boersma 1993, Eq. 9
            r_norm[lag] = (r[lag] / r_0) / (window_autocorrelation[lag] / window_autocorrelation[0]);
        }
    }

    // Compute max raw r_norm over entire lag range, directly from the buffer.
    // This bypasses candidate selection (peak detection, filtering, max_candidates cap)
    // so the result is truly parameter-independent.
    // Clamp to [0, 1] — normalized autocorrelation can slightly exceed 1.0
    // due to window normalization artifacts.
    let max_raw = r_norm[min_lag..=max_lag.min(r_norm.len() - 1)]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .clamp(0.0, 1.0);

    let mut candidates = Vec::new();

    // Find all peaks in normalized autocorrelation (inclusive of max_lag)
    for lag in min_lag..=max_lag.min(r_norm.len() - 2) {
        // Check for local maximum
        if r_norm[lag] > r_norm[lag - 1] && r_norm[lag] > r_norm[lag + 1] {
            let r_curr = r_norm[lag];

            // Strength is r itself (Boersma 1993, eq. 24 before octave cost).
            let _ = (apply_intensity_adjustment, local_intensity);
            let adjusted_strength = r_curr;

            // Parabolic interpolation for sub-sample precision on frequency only
            let r_prev = r_norm[lag - 1];
            let r_next = r_norm[lag + 1];

            let denom = r_prev - 2.0 * r_curr + r_next;
            if denom.abs() > 1e-10 {
                let delta = 0.5 * (r_prev - r_next) / denom;
                if delta.abs() < 1.0 {
                    let refined_lag = lag as f64 + delta;
                    let freq = sample_rate / refined_lag;
                    // Use adjusted strength (intensity-weighted)
                    candidates.push((freq, adjusted_strength));
                } else {
                    candidates.push((sample_rate / lag as f64, adjusted_strength));
                }
            } else {
                candidates.push((sample_rate / lag as f64, adjusted_strength));
            }
        }
    }

    // Sort by strength and return top candidates
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(max_candidates);
    (candidates, max_raw)
}

// ---------------------------------------------------------------------------
// compat = "praat" helpers. Boersma (1993) eq. 22 and step 3.11 (Brent's
// maximization, Press et al.), plus black-box findings against Praat 6.1.38
// (2026-12-08, scripts/compat/). Its output is reproduced when candidates
// are taken from lag 2 up, kept only above VoicingThreshold / 2, ranked with
// the octave bonus, and those above the ceiling never reach the path
// finder. Same rules as the
// Python `_sinc_eq22`, `_brent_max` and `_compat_candidates`; the eq. 22 sum
// is evaluated faster here (`eq22_sum`), equal to ~1e-14.

/// Depth of the eq. 22 interpolation of the correlation in compat mode.
pub const COMPAT_SINC_DEPTH: usize = 70;

/// r at fractional lag `x` by Boersma (1993) eq. 22: a sinc over `depth`
/// points on each side, Hanning-tapered with phi_l + N (left) and
/// phi_r + N (right). `mirror` (AC, r even): negative lags mirrored.
/// Without it (CC, a forward correlation) the depth shrinks to the distance
/// from lag 0 and from the end of r, on both sides.
fn sinc_eq22(r: &[f64], x: f64, depth: usize, mirror: bool) -> f64 {
    let i0 = libm::floor(x) as isize;
    let mut depth = depth as isize;
    if !mirror {
        depth = depth.min(i0).min(r.len() as isize - 2 - i0).max(1);
    }
    let fraction_left = x - i0 as f64;
    let last = r.len() as isize - 1;
    // Past the end: r[last]. On AC r is the full window's normalized
    // correlation and r[last] is exactly 0 (the window ends at zero), so
    // this is zero padding (black-box 2026-12-09: same as zeros vs Praat;
    // cutting at half the window is worse).
    eq22_sum(|i| r[i.abs().min(last) as usize], i0, fraction_left, depth)
}

/// The eq. 22 sum at x = i0 + fraction_left over taps i0-depth+1 ..= i0+depth:
/// at(i) * sinc(x - i) * (0.5 + 0.5 cos(pi |x - i| / den)), den = fraction_left + depth
/// at or left of x and (1 - fraction_left) + depth to the right.
///
/// Six libm calls per sum instead of two per tap: sin(pi (x - i)) is
/// sin(pi fraction_left) with alternating sign, and each side's cosine advances by a
/// constant angle (angle-addition recurrence; the rounding it accumulates
/// over `depth` steps is ~1e-14, far below the 1e-10 the peak search
/// resolves).
pub(crate) fn eq22_sum<F: Fn(isize) -> f64>(at: F, i0: isize, fraction_left: f64, depth: isize) -> f64 {
    let pi = std::f64::consts::PI;
    if fraction_left == 0.0 {
        // every other tap's sinc is zero
        return at(i0);
    }
    // sin(pi fraction_left) = sin(pi (1 - fraction_left)); taking the smaller argument keeps the
    // sine accurate when x is just below a sample (fraction_left next to 1), where
    // sin(pi * fraction_left) would be the rounding error of pi itself.
    let s0 = libm::sin(pi * fraction_left.min(1.0 - fraction_left)) / pi;
    let mut sum = 0.0;
    // Left of x: tap i0 - k, x - i = fraction_left + k.
    let den = fraction_left + depth as f64;
    let (ds, dc) = (libm::sin(pi / den), libm::cos(pi / den));
    let (mut s, mut c) = (libm::sin(pi * fraction_left / den), libm::cos(pi * fraction_left / den));
    let mut sign = 1.0;
    for k in 0..depth {
        sum += at(i0 - k) * (sign * s0 / (fraction_left + k as f64)) * (0.5 + 0.5 * c);
        (s, c) = (s * dc + c * ds, c * dc - s * ds);
        sign = -sign;
    }
    // Right of x: tap i0 + 1 + k, i - x = (1 - fraction_left) + k.
    let fraction_right = 1.0 - fraction_left;
    let den = fraction_right + depth as f64;
    let (ds, dc) = (libm::sin(pi / den), libm::cos(pi / den));
    let (mut s, mut c) = (libm::sin(pi * fraction_right / den), libm::cos(pi * fraction_right / den));
    let mut sign = 1.0;
    for k in 0..depth {
        // sin(pi (x - i)) / (pi (x - i)) = sin(pi fraction_left) (-1)^k / (pi (fraction_right + k))
        sum += at(i0 + 1 + k) * (sign * s0 / (fraction_right + k as f64)) * (0.5 + 0.5 * c);
        (s, c) = (s * dc + c * ds, c * dc - s * ds);
        sign = -sign;
    }
    sum
}

/// Forward cross-correlation of one frame in the form that reproduces
/// Praat's output (compat; derived from Praat's output alone in
/// `scripts/cleanroom/pitch_cc_frames`, see `docs/compat-findings.md`).
///
/// The fixed segment has M = 2 floor(periods * P / 2) - 2 samples and starts
/// (periods + 1) / 2 periods before `t`; the second segment moves forward by
/// the lag. The mean removed is the plain mean of the 2 floor(P) samples
/// around `t`. Returns r for lags 0..=M (0 past min(M, floor(M / periods) + 2))
/// and M.
fn compat_cc_correlation(
    samples: &[f64],
    t: f64,
    sample_rate: f64,
    pitch_floor: f64,
    periods: f64,
    span: &mut Vec<f64>,
) -> (Vec<f64>, usize) {
    let dx = 1.0 / sample_rate;
    let period = sample_rate / pitch_floor;
    let half_duration = 0.5 * (periods + 1.0) / pitch_floor;
    let n = samples.len() as isize;
    let center = libm::floor((t - 0.5 * dx) / dx) as isize;
    let start = (libm::floor((t - half_duration - 0.5 * dx) / dx) as isize).max(0);
    let segment = 2 * libm::floor(periods * period / 2.0) as isize - 2;
    if segment < 1 {
        return (vec![0.0; 1], 0);
    }
    let segment = segment as usize;
    let mut r = vec![0.0; segment + 1];
    let last_lag = segment.min(libm::floor(segment as f64 / periods) as usize + 2);
    let whole_period = libm::floor(period) as isize;
    let lo = (center - whole_period + 1).clamp(0, n) as usize;
    let hi = (center + whole_period + 1).clamp(0, n) as usize;
    let mean = if hi > lo {
        samples[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
    } else {
        0.0
    };
    span.clear();
    span.resize(segment + last_lag, 0.0);
    for (j, v) in span.iter_mut().enumerate() {
        let k = start + j as isize;
        if k < n {
            *v = samples[k as usize] - mean;
        }
    }
    let fixed_energy: f64 = span[..segment].iter().map(|v| v * v).sum();
    let mut shifted_energy = fixed_energy;
    for lag in 0..=last_lag {
        if lag > 0 {
            // the moving segment drops its first sample and gains one
            shifted_energy += span[lag + segment - 1] * span[lag + segment - 1] - span[lag - 1] * span[lag - 1];
        }
        let product = fixed_energy * shifted_energy;
        if product > 0.0 {
            let mut dot = 0.0;
            for j in 0..segment {
                dot += span[j] * span[lag + j];
            }
            r[lag] = dot / product.sqrt();
        }
    }
    (r, segment)
}

/// r at a fractional lag for a compat cross-correlation frame: eq. 22 with
/// depth min(depth, segment - floor(lag)), lags below 0 mirrored and lags
/// past the segment left out; a cubic through the four neighbors at depth
/// 2, a line at depth 1.
fn compat_cc_value(r: &[f64], lag: f64, segment: usize, depth: usize) -> f64 {
    if lag >= segment as f64 {
        return r[segment];
    }
    let whole = libm::floor(lag) as isize;
    let fraction = lag - whole as f64;
    let usable_depth = (depth as isize).min(segment as isize - whole).max(1);
    let len = r.len() as isize;
    let at = |i: isize| if i.abs() < len { r[i.unsigned_abs()] } else { 0.0 };
    if usable_depth >= 3 {
        return eq22_sum(at, whole, fraction, usable_depth);
    }
    if usable_depth == 2 {
        let (y0, y1, y2, y3) = (at(whole - 1), at(whole), at(whole + 1), at(whole + 2));
        return 0.5
            * (2.0 * y1
                + (-y0 + y2) * fraction
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * fraction * fraction
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * fraction * fraction * fraction);
    }
    at(whole) * (1.0 - fraction) + at(whole + 1) * fraction
}

/// Voiced candidates of a compat cross-correlation frame: sampled maxima
/// from lag 2 to segment - 1 (and not past one period of the floor) above
/// VoicingThreshold / 2, refined with eq. 22. The depth is 700 when `deep`
/// (Praat's "very accurate", and harmonicity) or when the parabola through
/// the three samples peaks below lag 10/3, else 70. A refined height above
/// 1 is reported as its inverse. Ranking as in [`compat_candidates`].
#[allow(clippy::too_many_arguments)]
fn compat_cc_candidates(
    r: &[f64],
    segment: usize,
    sample_rate: f64,
    n_keep: usize,
    voicing_threshold: f64,
    octave_cost: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    deep: bool,
) -> Vec<(f64, f64)> {
    let mut candidates: Vec<(f64, f64)> = Vec::new();
    if segment < 3 {
        return candidates;
    }
    let top = (libm::floor(sample_rate / pitch_floor) as usize).min(segment - 1);
    for m in 2..=top {
        if r[m] > r[m - 1] && r[m] >= r[m + 1] && r[m] > 0.5 * voicing_threshold {
            let curvature = r[m - 1] - 2.0 * r[m] + r[m + 1];
            let vertex = if curvature != 0.0 {
                m as f64 + 0.5 * (r[m - 1] - r[m + 1]) / curvature
            } else {
                m as f64
            };
            let depth = if deep || vertex < 10.0 / 3.0 { 700 } else { COMPAT_SINC_DEPTH };
            let (lag, mut h) = brent_max(|q| compat_cc_value(r, q, segment, depth), m as f64 - 1.0, m as f64 + 1.0);
            if h > 1.0 {
                h = 1.0 / h;
            }
            if lag > 0.0 {
                candidates.push((sample_rate / lag, h));
            }
        }
    }
    let key = |c: &(f64, f64)| -(c.1 + octave_cost * libm::log2(c.0 / pitch_floor));
    candidates.sort_by(|a, b| key(a).total_cmp(&key(b)));
    candidates.truncate(n_keep);
    candidates.retain(|c| c.0 <= pitch_ceiling);
    candidates.sort_by(|a, b| (-a.1).total_cmp(&-b.1));
    candidates
}

/// Maximize `f` on [a, b] by Brent's method (golden section plus parabolic
/// steps; Press et al., Numerical Recipes, `brent`). Returns (x, f(x)).
fn brent_max<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64) -> (f64, f64) {
    const GOLDEN: f64 = 0.3819660112501051;
    const TOL: f64 = 1e-10;
    let mut x = a + GOLDEN * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = -f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    for _ in 0..100 {
        let xm = 0.5 * (a + b);
        let tol1 = TOL * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() >= (0.5 * q * etemp).abs() || p <= q * (a - x) || p >= q * (b - x) {
                e = if x >= xm { a - x } else { b - x };
                d = GOLDEN * e;
            } else {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
            }
        } else {
            e = if x >= xm { a - x } else { b - x };
            d = GOLDEN * e;
        }
        let u = if d.abs() >= tol1 { x + d } else if d >= 0.0 { x + tol1 } else { x - tol1 };
        let fu = -f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, -fx)
}

/// Voiced candidates in the form that reproduces Praat's output (compat,
/// black-box): every sampled maximum from lag 2 to `top_lag` (default `max_lag`), refined by eq. 22, kept if
/// its height exceeds VoicingThreshold / 2, ranked by height plus the octave
/// bonus, the `n_keep` best kept, then those above the ceiling dropped.
/// Returns (frequency, height) by decreasing height.
#[allow(clippy::too_many_arguments)]
fn compat_candidates(
    normalized_correlation: &[f64],
    max_lag: usize,
    sample_rate: f64,
    n_keep: usize,
    voicing_threshold: f64,
    octave_cost: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    mirror: bool,
    top_lag: Option<usize>,
) -> Vec<(f64, f64)> {
    let mut candidates: Vec<(f64, f64)> = Vec::new();
    if normalized_correlation.len() < 3 {
        return candidates;
    }
    let top = top_lag.unwrap_or(max_lag).min(normalized_correlation.len() - 2);
    for m in 2..=top {
        if normalized_correlation[m] > normalized_correlation[m - 1] && normalized_correlation[m] > normalized_correlation[m + 1] {
            let (lag, h) = brent_max(
                |q| sinc_eq22(normalized_correlation, q, COMPAT_SINC_DEPTH, mirror),
                m as f64 - 1.0,
                m as f64 + 1.0,
            );
            if h > 0.5 * voicing_threshold && lag > 0.0 {
                candidates.push((sample_rate / lag, h));
            }
        }
    }
    // Stable sorts, as Python's
    let key = |c: &(f64, f64)| -(c.1 + octave_cost * libm::log2(c.0 / pitch_floor));
    candidates.sort_by(|a, b| key(a).total_cmp(&key(b)));
    candidates.truncate(n_keep);
    candidates.retain(|c| c.0 <= pitch_ceiling);
    candidates.sort_by(|a, b| (-a.1).total_cmp(&-b.1));
    candidates
}

/// Apply Viterbi algorithm to find optimal path through candidates.
///
/// The Viterbi algorithm finds the globally optimal sequence of pitch
/// candidates by minimizing a cost function that combines:
/// - Local costs (negative of candidate strength)
/// - Transition costs (penalize pitch jumps and voicing changes)
///
/// # Cost Function (from Boersma 1993, Eq. 27)
///
/// Transition cost between frames i-1 and i:
/// - **Both unvoiced**: 0
/// - **Voicing change**: voiced_unvoiced_cost
/// - **Both voiced**: octave_jump_cost × |log₂(F₁/F₂)|
///
/// Costs are scaled by time_step to make them independent of frame rate:
/// ```text
/// scaled_cost = cost × (0.01 / time_step)
/// ```
///
/// # Dynamic Programming
///
/// 1. **Forward pass**: For each frame, compute minimum total cost to
///    reach each candidate, tracking the best predecessor.
///
/// 2. **Backward pass**: Starting from the best final candidate, trace
///    back through best predecessors to find optimal path.
///
/// 3. **Reordering**: Reorder candidates in each frame so the selected
///    candidate is first.
///
/// # Arguments
///
/// * `frames` - Mutable slice of pitch frames (candidates will be reordered)
/// * `time_step` - Time step between frames (for cost scaling)
/// * `octave_jump_cost` - Cost per octave of frequency change
/// * `voiced_unvoiced_cost` - Cost for voicing transitions
fn viterbi_path(
    frames: &mut [PitchFrame],
    time_step: f64,
    octave_jump_cost: f64,
    voiced_unvoiced_cost: f64,
) {
    let n_frames = frames.len();
    if n_frames <= 1 {
        return;
    }

    // Time correction factor (Boersma 1993)
    // Costs are defined per 10 ms; scale to actual time step
    let time_correction = 0.01 / time_step;

    // Get candidate counts per frame
    let n_cands: Vec<usize> = frames.iter().map(|f| f.candidates.len()).collect();

    // Dynamic programming tables:
    // best_cost[i][j] = minimum total cost to reach candidate j at frame i
    // best_prev[i][j] = predecessor candidate index that achieved this cost
    let mut best_cost: Vec<Vec<f64>> = n_cands
        .iter()
        .map(|&n| vec![f64::INFINITY; n])
        .collect();
    let mut best_prev: Vec<Vec<usize>> = n_cands.iter().map(|&n| vec![0; n]).collect();

    // Initialize first frame: cost = negative strength (we minimize cost)
    for (j, cand) in frames[0].candidates.iter().enumerate() {
        best_cost[0][j] = -cand.strength;
    }

    // Forward pass: compute minimum cost to reach each candidate
    for i in 1..n_frames {
        for j in 0..n_cands[i] {
            let cand_j = &frames[i].candidates[j];

            // Consider all possible predecessors
            for k in 0..n_cands[i - 1] {
                let cand_k = &frames[i - 1].candidates[k];

                // Compute transition cost based on voicing states
                let f_k = cand_k.frequency;
                let f_j = cand_j.frequency;

                let trans_cost = if f_k == 0.0 && f_j == 0.0 {
                    // Both unvoiced: no cost
                    0.0
                } else if f_k == 0.0 || f_j == 0.0 {
                    // Voicing change: fixed penalty
                    voiced_unvoiced_cost
                } else {
                    // Both voiced: penalize octave jumps
                    // Cost proportional to |log₂(F_j / F_k)|
                    octave_jump_cost * libm::log2(f_j / f_k).abs()
                };

                // Scale transition cost by time correction
                let trans_cost = trans_cost * time_correction;

                // Total cost = previous cost + transition + local (negative strength)
                let total_cost = best_cost[i - 1][k] + trans_cost - cand_j.strength;

                // Update if this is the best path to candidate j
                if total_cost < best_cost[i][j] {
                    best_cost[i][j] = total_cost;
                    best_prev[i][j] = k;
                }
            }
        }
    }

    // Backward pass: find best path
    // Start from the candidate with minimum cost at the last frame
    let mut path = vec![0usize; n_frames];
    path[n_frames - 1] = best_cost[n_frames - 1]
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Trace back through best predecessors
    for i in (0..n_frames - 1).rev() {
        path[i] = best_prev[i + 1][path[i + 1]];
    }

    // Reorder candidates so best path candidate is first
    for i in 0..n_frames {
        let best_idx = path[i];
        if best_idx > 0 {
            // Swap selected candidate to position 0
            frames[i].candidates.swap(0, best_idx);
        }
    }
}

/// Compute pitch from sound using autocorrelation method.
///
/// The AC method is the primary pitch detection algorithm described in
/// Boersma (1993). It provides accurate pitch tracking by:
/// 1. Windowing the signal with a Hanning window
/// 2. Computing autocorrelation with window normalization
/// 3. Finding peaks corresponding to pitch period candidates
/// 4. Using Viterbi to find the optimal path through candidates
///
/// # Arguments
///
/// * `sound` - Sound object
/// * `time_step` - Time step in seconds (0 = auto: 0.75/floor)
/// * `pitch_floor` - Minimum pitch in Hz
/// * `pitch_ceiling` - Maximum pitch in Hz
///
/// # Returns
///
/// Pitch object with frames containing selected pitch values
pub fn sound_to_pitch_ac(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
) -> Pitch {
    sound_to_pitch_internal(
        sound,
        time_step,
        pitch_floor,
        pitch_ceiling,
        PitchMethod::Ac,
        0.45,  // voicing_threshold (Boersma default)
        0.03,  // silence_threshold
        0.01,  // octave_cost (favors higher frequencies slightly)
        0.35,  // octave_jump_cost
        0.14,  // voiced_unvoiced_cost
        3.0,   // periods_per_window (3 for AC)
        FrameTiming::Centered,
        true,  // apply_octave_cost
        true,  // apply_intensity_adjustment
        None,  // reference_peak: legacy whole-file statistic
    )
}

/// Compute pitch (AC method) against a speech-scoped amplitude reference.
///
/// Like [`sound_to_pitch_ac`], but the whole-file amplitude statistic
/// (`global_peak`) is replaced by `reference_peak`. With `None`, the
/// reference is estimated internally via
/// [`crate::speech_reference::estimate_speech_reference`] — robust on
/// long recordings where a single loud event would otherwise suppress
/// voicing file-wide. The original entry point is unchanged.
///
/// # Errors
///
/// `Error::InvalidParameter` if an explicit `reference_peak` is not
/// finite and > 0.
pub fn sound_to_pitch_ac_referenced(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    reference_peak: Option<f64>,
) -> crate::error::Result<Pitch> {
    let resolved = crate::speech_reference::resolve_reference_peak(
        sound.samples().as_slice().unwrap(),
        sound.sample_rate(),
        reference_peak,
    )?;
    Ok(sound_to_pitch_internal(
        sound,
        time_step,
        pitch_floor,
        pitch_ceiling,
        PitchMethod::Ac,
        0.45,
        0.03,
        0.01,
        0.35,
        0.14,
        3.0,
        FrameTiming::Centered,
        true,
        true,
        resolved,
    ))
}

/// Compute pitch from sound using cross-correlation method.
///
/// The CC method is an alternative to AC that normalizes by energy,
/// making it more robust to amplitude variations within the analysis window.
///
/// # Arguments
///
/// * `sound` - Sound object
/// * `time_step` - Time step in seconds (0 = auto: 0.75/floor)
/// * `pitch_floor` - Minimum pitch in Hz
/// * `pitch_ceiling` - Maximum pitch in Hz
pub fn sound_to_pitch_cc(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
) -> Pitch {
    sound_to_pitch_internal(
        sound,
        time_step,
        pitch_floor,
        pitch_ceiling,
        PitchMethod::Cc,
        0.45,  // voicing_threshold
        0.03,  // silence_threshold
        0.01,  // octave_cost
        0.35,  // octave_jump_cost
        0.14,  // voiced_unvoiced_cost
        2.0,   // periods_per_window (2 for CC, shorter than AC)
        FrameTiming::Centered,
        true,  // apply_octave_cost
        true,  // apply_intensity_adjustment
        None,  // reference_peak: legacy whole-file statistic
    )
}

/// Compute pitch (CC method) against a speech-scoped amplitude reference.
///
/// See [`sound_to_pitch_ac_referenced`] for semantics.
pub fn sound_to_pitch_cc_referenced(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    reference_peak: Option<f64>,
) -> crate::error::Result<Pitch> {
    let resolved = crate::speech_reference::resolve_reference_peak(
        sound.samples().as_slice().unwrap(),
        sound.sample_rate(),
        reference_peak,
    )?;
    Ok(sound_to_pitch_internal(
        sound,
        time_step,
        pitch_floor,
        pitch_ceiling,
        PitchMethod::Cc,
        0.45,
        0.03,
        0.01,
        0.35,
        0.14,
        2.0,
        FrameTiming::Centered,
        true,
        true,
        resolved,
    ))
}

/// Internal pitch computation with full parameter control.
///
/// This function is also used by the harmonicity module to compute pitch
/// with specific settings (e.g., different periods_per_window, no octave cost).
///
/// # Algorithm
///
/// For each frame:
/// 1. Extract samples centered at frame time
/// 2. For AC: apply window and compute autocorrelation with normalization
///    For CC: compute full-frame cross-correlation
/// 3. Find peaks in correlation function
/// 4. Create candidate list:
///    - Unvoiced candidate (Boersma 1993, Eq. 23)
///    - Voiced candidates with optional octave cost (Eq. 24)
///
/// After all frames are processed:
/// 5. Apply Viterbi algorithm to find optimal candidate sequence
#[allow(clippy::too_many_arguments)]
pub fn sound_to_pitch_internal(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    method: PitchMethod,
    voicing_threshold: f64,
    silence_threshold: f64,
    octave_cost: f64,
    octave_jump_cost: f64,
    voiced_unvoiced_cost: f64,
    periods_per_window: f64,
    frame_timing: FrameTiming,
    apply_octave_cost: bool,
    apply_intensity_adjustment: bool,
    reference_peak: Option<f64>,
) -> Pitch {
    sound_to_pitch_internal_with(
        sound, time_step, pitch_floor, pitch_ceiling, method, voicing_threshold,
        silence_threshold, octave_cost, octave_jump_cost, voiced_unvoiced_cost,
        periods_per_window, frame_timing, apply_octave_cost, apply_intensity_adjustment,
        reference_peak, None, false,
    )
}

/// [`sound_to_pitch_internal`] with Praat's "Max. number of candidates" and
/// "Very accurate" settings.
///
/// * `max_candidates`: `None` keeps praatfan's own default (up to 15 voiced
///   candidates plus the unvoiced one; output unchanged since 0.1.x).
///   `Some(n)` follows Praat's setting, which counts the unvoiced candidate
///   (Praat manual). Black-box (Praat 6.1.38, 2026-12-08): a frame keeps up
///   to `max(n, floor(ceiling / floor))` candidates. Only peaks between the
///   pitch floor and ceiling are candidates here; Praat's output shows that
///   peaks above the ceiling are ranked too, which can crowd out usable
///   ones when `n` is small.
/// * `very_accurate` (AC only): the Gaussian window of Boersma (1993,
///   postscript), with a physical length of twice `periods_per_window`
///   periods of the floor, instead of a Hanning window; frames are placed
///   for that longer window. For CC it has no effect (in Praat it moves F0
///   by under 0.05 Hz).
#[allow(clippy::too_many_arguments)]
pub fn sound_to_pitch_internal_with(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    method: PitchMethod,
    voicing_threshold: f64,
    silence_threshold: f64,
    octave_cost: f64,
    octave_jump_cost: f64,
    voiced_unvoiced_cost: f64,
    periods_per_window: f64,
    frame_timing: FrameTiming,
    apply_octave_cost: bool,
    apply_intensity_adjustment: bool,
    reference_peak: Option<f64>,
    max_candidates: Option<usize>,
    very_accurate: bool,
) -> Pitch {
    sound_to_pitch_internal_compat(
        sound, time_step, pitch_floor, pitch_ceiling, method, voicing_threshold,
        silence_threshold, octave_cost, octave_jump_cost, voiced_unvoiced_cost,
        periods_per_window, frame_timing, apply_octave_cost, apply_intensity_adjustment,
        reference_peak, max_candidates, very_accurate, false,
    )
}

/// [`sound_to_pitch_internal_with`] with the `compat = "praat"` switch.
///
/// `compat = false` is byte-identical to [`sound_to_pitch_internal_with`].
/// `compat = true` reproduces Praat's output (black-box against Praat
/// 6.1.38; how each rule was found: `docs/compat-findings.md`): an even
/// window; the silence reference is the absolute maximum (when no
/// `reference_peak` is given); candidates taken from lag 2, refined by Boersma (1993) eq. 22 with
/// Brent maximization, kept above VoicingThreshold / 2, ranked with the octave
/// bonus, those above the ceiling dropped (CC: the frame rules of
/// `compat_cc_correlation` and `compat_cc_candidates`); the octave bonus anchored at the
/// ceiling; the documented default of 15 candidates; the correlation itself
/// reported as the strength; the arrangement of the frame times and center
/// index that matches Praat's bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn sound_to_pitch_internal_compat(
    sound: &Sound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    method: PitchMethod,
    voicing_threshold: f64,
    silence_threshold: f64,
    octave_cost: f64,
    octave_jump_cost: f64,
    voiced_unvoiced_cost: f64,
    periods_per_window: f64,
    frame_timing: FrameTiming,
    apply_octave_cost: bool,
    apply_intensity_adjustment: bool,
    reference_peak: Option<f64>,
    max_candidates: Option<usize>,
    very_accurate: bool,
    compat: bool,
) -> Pitch {
    let max_candidates = if compat && max_candidates.is_none() { Some(15) } else { max_candidates };
    // Voiced candidates kept per frame
    let n_voiced = match max_candidates {
        None => 15,
        Some(n) => n
            .max(libm::floor(pitch_ceiling / pitch_floor) as usize)
            .saturating_sub(1)
            .max(1),
    };
    let gaussian = very_accurate && matches!(method, PitchMethod::Ac);
    let samples = sound.samples();
    let sample_rate = sound.sample_rate();
    // Duration as n_samples * (1 / sample_rate): at exact frame boundaries
    // this is the form that reproduces Praat's frame count (black-box,
    // 2026-11-02), and the frame-count floors below take no epsilon.
    let duration = sound.samples().len() as f64 * (1.0 / sample_rate);

    // Default time step: AC uses 0.75/floor, CC uses 0.25/floor
    let time_step = if time_step <= 0.0 {
        match method {
            PitchMethod::Cc => 0.25 / pitch_floor,
            PitchMethod::Ac => 0.75 / pitch_floor,
        }
    } else {
        time_step
    };

    // "Left" timing (harmonicity) places frames for a span of twice the
    // effective window, the Gaussian's physical length: keep that span
    let placement_duration = periods_per_window / pitch_floor;
    // Window duration: periods_per_window periods of minimum pitch
    // AC uses 3 periods, CC uses 2 periods
    let window_duration = if gaussian {
        2.0 * periods_per_window / pitch_floor
    } else {
        periods_per_window / pitch_floor
    };

    // Lag range for pitch search
    // min_lag corresponds to pitch_ceiling (highest frequency = shortest period)
    // max_lag corresponds to pitch_floor (lowest frequency = longest period)
    let min_lag = (sample_rate / pitch_ceiling).ceil() as usize;
    let max_lag = (sample_rate / pitch_floor).floor() as usize;

    // Number of samples in window
    let mut window_samples = (window_duration * sample_rate).round() as usize;
    if compat {
        // An even length reproduces Praat's output (black-box against Praat
        // 6.1.38, 2026-12-10, 15 floors x 3 sample rates): 2 floor(x / 2)
        // for the windowed methods (AC and both harmonicity windows; F0
        // median ~1e-4 Hz at every floor, where a rounded length gave
        // ~5e-3 Hz whenever it differed), 2 round(x / 2) for CC.
        let half = window_duration * sample_rate / 2.0;
        window_samples = match method {
            PitchMethod::Cc => 2 * half.round() as usize,
            _ => 2 * half.floor() as usize,
        };
    } else if window_samples % 2 == 0 {
        window_samples += 1;  // Ensure odd for symmetric window
    }
    let half_window_samples = window_samples / 2;

    // One period of the pitch floor in samples (local-peak region, CC segment)
    let period_samples = sample_rate / pitch_floor;
    // CC: the correlated segment is (periods_per_window - 1) periods long (the
    // frame's last period is lag reach), less 3 samples (black-box edge, see
    // compute_forward_cross_correlation).
    // compat: the run of samples read from Praat's local-peak ratio
    // (scripts/compat/local_peak_region.py): 2 floor(L / 2) - 2, exact on
    // 16/16 settings among 400 generated forms. The default keeps its own.
    let cc_segment_samples = if compat {
        (2 * (0.5 * (periods_per_window - 1.0) * period_samples).floor() as isize - 2).max(1) as usize
    } else {
        (((periods_per_window - 1.0) * period_samples).round() as isize - 3).max(1) as usize
    };

    // Create FFT workspace — reused for all frames and window autocorrelation.
    // Pad to >= 2×window_samples (power of 2) to get linear autocorrelation.
    let fft_size = (2 * window_samples).next_power_of_two();
    let fft = RealFft::new(fft_size);
    let mut fft_buffer = vec![0.0; fft_size];
    let mut fft_work = vec![0.0; fft_size];

    // For AC method: generate window and compute its autocorrelation via FFT
    // The window autocorrelation is used for normalization (Eq. 9)
    let (window, window_autocorrelation) = match method {
        PitchMethod::Ac => {
            let w = if gaussian {
                crate::formant::gaussian_window(window_samples)
            } else {
                hanning_window(window_samples)
            };
            // compat: every lag the window supports (eq. 22 reaches past max_lag)
            let rw_lags = if compat { window_samples - 1 } else { max_lag };
            let window_autocorrelation = compute_autocorrelation_fft(
                &w, rw_lags, &mut fft_buffer, &fft, &mut fft_work,
            );
            (Some(w), Some(window_autocorrelation))
        }
        PitchMethod::Cc => (None, None),
    };

    // Frame timing calculation
    let (n_frames, t1) = match frame_timing {
        FrameTiming::Left => {
            // Left-aligned with centering: used for Harmonicity
            // Frames start window_duration into signal and end window_duration before end
            let n = ((duration - 2.0 * placement_duration) / time_step).floor() as usize + 1;
            let n = n.max(1);
            // Center frames in available region
            let remaining = duration - 2.0 * placement_duration - (n - 1) as f64 * time_step;
            let t1 = placement_duration + remaining / 2.0;
            (n, t1)
        }
        FrameTiming::Centered => {
            // Centered: frames centered in signal, used for Pitch
            // Need half window on each side, so valid region is [window_duration/2, duration - window_duration/2]
            let n = ((duration - window_duration) / time_step).floor() as usize + 1;
            let n = n.max(1);
            // Center frames symmetrically
            let t1 = (duration - (n - 1) as f64 * time_step) / 2.0;
            (n, t1)
        }
    };
    // compat: the same centered grid, in the arrangement that matches
    // Praat's frame times bit for bit on 70/70 dev files for pitch and HNR
    let t1 = if compat {
        duration / 2.0 - (n_frames as f64 * time_step) / 2.0 + time_step / 2.0
    } else {
        t1
    };

    // Compute global peak for silence detection.
    // 99.99th percentile rather than true max: robust to single-sample transients
    // (clicks, coughs) that would otherwise inflate the denominator and cause
    // Boersma's silence bonus to fire on normal-level voiced frames. This is
    // praatfan's own design and deliberately not Praat's: Praat's output
    // follows the absolute maximum, which compat mode uses. The percentile
    // keeps a single loud transient from silencing the rest of the file.
    // The value 99.99 was chosen in 2026-04 by least frame-level voicing
    // disagreement with the output of a GPL engine on a few files (outputs
    // only); scripts/compat/silence_reference_stability.py measures it
    // independently.
    // A caller-supplied reference_peak (speech-scoped, see speech_reference.rs)
    // replaces the whole-file statistic entirely.
    let global_peak = if let Some(reference) = reference_peak {
        reference
    } else if compat {
        // The absolute maximum, which Praat's output follows
        samples.iter().fold(0.0f64, |m, &x| m.max(x.abs()))
    } else {
        let mut abs_samples: Vec<f64> = samples.iter().map(|&s| s.abs()).collect();
        if abs_samples.is_empty() {
            0.0
        } else {
            // Element at rank floor(0.9999 * (n - 1)) is the p99.99 value.
            // select_nth_unstable_by partitions in linear time. total_cmp so a
            // NaN sample sorts last instead of panicking (frames covering it
            // come out undefined); same order as partial_cmp for non-NaN |x|.
            let n = abs_samples.len();
            let k = ((n - 1) as f64 * 0.9999) as usize;
            let (_, pivot, _) = abs_samples
                .select_nth_unstable_by(k, |a, b| a.total_cmp(b));
            *pivot
        }
    };

    // Process each frame. Frames are independent given the globals above, so
    // they run in parallel (order-preserving, bit-identical to a serial loop);
    // the Viterbi pass below stays serial.
    let n_samples = samples.len();
    let samples = samples.as_slice().unwrap();
    let window = window.as_deref();
    let window_autocorrelation = window_autocorrelation.as_deref();
    let fft = &fft;

    // Per-worker scratch buffers, fully overwritten for every frame
    let init_scratch = || {
        (
            vec![0.0; window_samples],
            vec![0.0; window_samples],
            vec![0.0; fft_size],
            vec![0.0; fft_size],
            Vec::new(),
        )
    };

    let mut frames = map_frames(n_frames, init_scratch, |scratch, i| {
        let (frame_samples, windowed, fft_buffer, fft_work, cc_ext) = scratch;
        let t = t1 + i as f64 * time_step;

        // Extract frame samples centered at time t
        let center_sample = if compat {
            // Same sample as round(t * sr), in the arithmetic that reproduces
            // Praat at exact half-sample positions
            let dx = 1.0 / sample_rate;
            match method {
                // CC: the window is placed by its start time, t minus half
                // its duration (scripts/compat/center_index_forms.py)
                PitchMethod::Cc => {
                    libm::floor((t - window_duration / 2.0 - 0.5 * dx) / dx) as isize
                        + 1
                        + half_window_samples as isize
                }
                PitchMethod::Ac => libm::floor((t - 0.5 * dx) / dx + 1.0) as isize,
            }
        } else {
            (t * sample_rate).round() as isize
        };
        let start_sample = center_sample - half_window_samples as isize;
        let end_sample = start_sample + window_samples as isize;

        // Handle boundary conditions (zero-pad outside signal)
        // Clear buffer first, then fill with available samples
        for x in frame_samples.iter_mut() {
            *x = 0.0;
        }
        if start_sample < 0 || end_sample > n_samples as isize {
            // Partial overlap with signal boundaries
            let src_start = 0.max(start_sample) as usize;
            let src_end = (n_samples as isize).min(end_sample) as usize;
            let dst_start = (src_start as isize - start_sample) as usize;
            let dst_end = dst_start + (src_end - src_start);
            frame_samples[dst_start..dst_end]
                .copy_from_slice(&samples[src_start..src_end]);
        } else {
            // Full overlap - copy all samples
            let start = start_sample as usize;
            let end = end_sample as usize;
            frame_samples.copy_from_slice(&samples[start..end]);
        }

        // Boersma (1993) step 3.2: subtract the local average. Without it a
        // DC offset or a slow drift correlates with itself at every lag.
        let frame_mean = frame_samples.iter().sum::<f64>() / frame_samples.len() as f64;
        for x in frame_samples.iter_mut() {
            *x -= frame_mean;
        }

        // Local peak for the silence term of Eq. 23 (Boersma's "local absolute
        // peak"). Measured black-box (2026-11-02) with unit impulses swept
        // across the frame: only the central +-half period of the pitch floor
        // counts, Hann-weighted for AC (the analysis window), unweighted for CC.
        let mut local_peak = 0.0f64;
        if compat && matches!(method, PitchMethod::Cc) {
            // Black-box (2026-12-08, unit impulse in faint noise): Praat's CC
            // output is reproduced by a local peak over the segment length,
            // unweighted, centered on the frame position t * sr - 0.5
            let segment_start = (t * sample_rate - 0.5 - 0.5 * (cc_segment_samples as f64 - 1.0)).round()
                as isize
                - start_sample;
            let mut lo = segment_start.max(0) as usize;
            let mut hi = (segment_start + cc_segment_samples as isize).min(window_samples as isize);
            // With more than one period per window (harmonicity) the region
            // stops growing: floor(P / 2) + 1 samples on each side of the
            // frame position, read from Praat's silence decisions
            // (scripts/cleanroom/pitch_cc_frames/s96_hnr_local_peak.py)
            let reach = libm::floor(0.5 * period_samples) as isize + 1;
            if 2 * reach <= cc_segment_samples as isize {
                let k = libm::floor((t - 0.5 / sample_rate) * sample_rate) as isize - start_sample;
                lo = (k - reach + 1).max(0) as usize;
                hi = (k + reach + 1).min(window_samples as isize);
            }
            for j in lo..hi.max(0) as usize {
                local_peak = local_peak.max(frame_samples[j].abs());
            }
        } else {
        for j in 0..window_samples {
            let off = (j as f64 - half_window_samples as f64).abs();
            if off <= 0.5 * period_samples {
                let v = match window {
                    Some(w) if matches!(method, PitchMethod::Ac) => (frame_samples[j] * w[j]).abs(),
                    _ => frame_samples[j].abs(),
                };
                local_peak = local_peak.max(v);
            }
        }
        }
        let local_intensity = local_peak / (global_peak + 1e-30);

        // Compute correlation and find peaks based on method
        let (peaks, max_correlation) = match method {
            PitchMethod::Ac => {
                // AC method: apply window and compute autocorrelation via FFT
                let window = window.unwrap();
                let window_autocorrelation = window_autocorrelation.unwrap();

                // Apply window to samples (in-place in pre-allocated buffer)
                for j in 0..window_samples {
                    windowed[j] = frame_samples[j] * window[j];
                }

                if compat {
                    let r = compute_autocorrelation_fft(
                        windowed, window_samples - 1, fft_buffer, fft, fft_work,
                    );
                    if r[0] > 0.0 {
                        let normalized_correlation: Vec<f64> = r
                            .iter()
                            .zip(window_autocorrelation)
                            .map(|(&a, &w)| if w > 0.0 { (a / r[0]) / (w / window_autocorrelation[0]) } else { 0.0 })
                            .collect();
                        let raw = if min_lag <= max_lag && normalized_correlation.len() > min_lag {
                            normalized_correlation[min_lag..=max_lag.min(normalized_correlation.len() - 1)]
                                .iter()
                                .fold(f64::NEG_INFINITY, |m, &x| m.max(x))
                                .min(1.0)
                        } else {
                            0.0
                        };
                        let peaks = compat_candidates(
                            &normalized_correlation, max_lag, sample_rate, n_voiced, voicing_threshold,
                            octave_cost, pitch_floor, pitch_ceiling, true, None,
                        );
                        (peaks, raw)
                    } else {
                        (Vec::new(), 0.0)
                    }
                } else {
                // Compute autocorrelation via FFT
                let r = compute_autocorrelation_fft(
                    windowed, max_lag, fft_buffer, fft, fft_work,
                );

                // Find peaks with window normalization
                find_autocorrelation_peaks(&r, window_autocorrelation, min_lag, max_lag, sample_rate, n_voiced, local_intensity, apply_intensity_adjustment)
                }
            }
            PitchMethod::Cc => {
                if compat {
                    // compat: segment, mean, lag range and refinement as
                    // derived from Praat's output
                    // (scripts/cleanroom/pitch_cc_frames)
                    let (r, segment) = compat_cc_correlation(
                        samples, t, sample_rate, pitch_floor, periods_per_window - 1.0, cc_ext,
                    );
                    let top = max_lag.min(r.len() - 1);
                    let raw = if min_lag <= top {
                        r[min_lag..=top].iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x)).min(1.0)
                    } else {
                        0.0
                    };
                    let peaks = compat_cc_candidates(
                        &r, segment, sample_rate, n_voiced, voicing_threshold,
                        octave_cost, pitch_floor, pitch_ceiling, very_accurate,
                    );
                    (peaks, raw)
                } else {
                    // CC method: forward cross-correlation (one-period segment)
                    let r = compute_forward_cross_correlation(
                        samples, center_sample, half_window_samples, cc_segment_samples,
                        frame_mean, max_lag, cc_ext,
                    );
                    find_cc_peaks(&r, min_lag, max_lag, sample_rate, n_voiced)
                }
            }
        };

        // Create candidates list
        let mut candidates = Vec::new();

        // Unvoiced candidate. Boersma (1993) Eq. 23: R = VT + max(0, 2 - (local/global)/(ST/(1+VT))).
        // Black-box check (2026-11-02): in Praat's output a decaying tone
        // stops being voiced at local/global = ST for every VT, as this form
        // predicts for r ~ 1.
        let unvoiced_strength = if silence_threshold > 0.0 {
            voicing_threshold
                + (2.0 - local_intensity * (1.0 + voicing_threshold) / silence_threshold).max(0.0)
        } else {
            voicing_threshold
        };
        candidates.push(PitchCandidate::new(0.0, unvoiced_strength));

        // Voiced candidates from correlation peaks
        for (freq, strength) in peaks {
            if freq > 0.0 && strength > 0.0 {
                // Optionally apply octave cost (Boersma 1993, Eq. 24)
                // This penalizes lower frequencies to prevent selection of subharmonics
                let adjusted_strength = if apply_octave_cost && compat {
                    // Eq. 24 with the bonus anchored at the ceiling (black-box,
                    // 2026-12-08: 0 of 323,100 voicing decisions differ)
                    strength - octave_cost * libm::log2(pitch_ceiling / freq)
                } else if apply_octave_cost {
                    // Cost increases logarithmically for lower frequencies
                    strength - octave_cost * libm::log2(pitch_floor / freq + 1e-30)
                } else {
                    // Raw strength for harmonicity computation
                    strength
                };
                candidates.push(PitchCandidate::new(freq, adjusted_strength));
            }
        }

        // Sort by strength (highest first) for initial ordering
        candidates.sort_by(|a, b| {
            b.strength
                .partial_cmp(&a.strength)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        PitchFrame::new(t, candidates, local_intensity, max_correlation)
    });

    // Apply Viterbi path finding to resolve octave errors and voicing decisions
    viterbi_path(&mut frames, time_step, octave_jump_cost, voiced_unvoiced_cost);

    if compat && apply_octave_cost {
        // Report the correlation itself as the strength: that is the value
        // Praat reports
        for fr in frames.iter_mut() {
            for c in fr.candidates.iter_mut() {
                if c.frequency > 0.0 {
                    c.strength += octave_cost * libm::log2(pitch_ceiling / c.frequency);
                }
            }
        }
    }

    Pitch::new(frames, time_step, pitch_floor, pitch_ceiling)
}

/// Pitch method (AC or CC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PitchMethod {
    /// Autocorrelation method.
    ///
    /// The primary method described in Boersma (1993). Uses windowed
    /// autocorrelation with normalization for accurate pitch detection.
    Ac,

    /// Cross-correlation method.
    ///
    /// Alternative method that normalizes by energy, making it more
    /// robust to amplitude variations within the analysis window.
    Cc,
}
