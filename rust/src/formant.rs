//! Formant analysis module - LPC-based formant frequency tracks.
//!
//! # Overview
//!
//! This module implements formant analysis using Burg's Linear Predictive Coding (LPC)
//! algorithm. Formants are resonant frequencies of the vocal tract, typically labeled
//! F1, F2, F3, etc. They are essential for vowel identification and speech analysis.
//!
//! # Algorithm
//!
//! The formant extraction algorithm consists of these steps:
//!
//! 1. **Resampling**: Resample to 2× max_formant_hz, up or down (Praat manual)
//! 2. **Pre-emphasis**: High-pass filter to compensate for lip radiation
//! 3. **Windowing**: Apply Gaussian window to each analysis frame
//! 4. **LPC analysis**: Compute LPC coefficients using Burg's algorithm
//! 5. **Root finding**: Find roots of LPC polynomial via companion matrix eigenvalues
//! 6. **Formant extraction**: Convert roots to frequencies and bandwidths
//!
//! # Documentation Sources
//!
//! - Praat manual: "Sound: To Formant (burg)..."
//! - Childers (1978): "Modern Spectrum Analysis", pp. 252-255 (Burg's algorithm)
//! - Numerical Recipes Ch. 9.5 (root finding via companion matrix)
//! - Markel & Gray (1976): root-to-formant conversion formulas
//!
//! # Key Parameters (from Praat documentation)
//!
//! - Window length parameter: "actual length is twice this value"
//! - Resample to 2 × max_formant_hz before analysis
//! - Pre-emphasis: x'[i] = x[i] - α × x[i-1], where α = exp(-2π × F × Δt)
//! - LPC order: 2 × max_formants (each formant needs 2 poles)
//! - Formant filtering: remove frequencies < 50 Hz and > (max_formant - 50) Hz

use std::sync::LazyLock;

use ndarray::Array1;
use num_complex::Complex64;
// rustfft no longer used in formant — smallft (vendored) drives the
// brick-wall LPF. Keep `Complex` alias for any future complex math.

use crate::sound::Sound;

// =============================================================================
// Resampler stage-2 kernel: shared, immutable, built once per process.
// =============================================================================
//
// `resample_two_stage_with` looks up `kernel[j] = sinc(phi_j) · Hann(phi_j/window_half_width)`
// on a fractional-phase grid. The table values depend only on the precision
// and oversampling factor, both compile-time constants in our pipeline. Build
// it lazily on first use and share read-only across threads — avoids the
// ~5 ms / 1.6 MB allocation that each `resample` call paid before, which
// dominated wall-clock for callers driving many resamples in tight loops
// (e.g. batched formant scoring across many ceilings, especially in rayon-parallel
// configurations where N workers each `mmap`'d their own table simultaneously).
//
// **Catmull-Rom cubic interpolation**: each tap reads four adjacent table
// entries `kernel[table_index-1, table_index, table_index+1, table_index+2]` and evaluates a cubic that passes
// through `kernel[table_index]` at frac=0 and `kernel[table_index+1]` at frac=1, with tangents
// derived from the outer two points. Linear interp between table entries
// gives sample-level error `O((1/OVERSAMPLE)² · max|k''|)` ≈ 2.5e-6 worst
// case at OVERSAMPLE=2048 — well above f64 noise. Cubic gives
// `O((1/OVERSAMPLE)⁴ · max|k''''|)` ≈ 1e-13, in the f64 rounding-noise
// floor. The cubic's coefficients are precomputed per table index and laid
// out so one output sample's taps are adjacent in memory (`ResampleTable`).
//
// Table padding: 1 prefix entry (zero) so `kernel[table_index-1]` is in-bounds when
// `table_index=1`; 2 suffix entries (zero) so `kernel[table_index+2]` is in-bounds at the
// rightmost table_index. Sinc·Hann is mathematically zero outside `±window_half_width` so
// zero-padding is the correct boundary continuation.
//
// `RESAMPLE_PRECISION` and `RESAMPLE_OVERSAMPLE` together determine the table
// length: `OVERSAMPLE * (2 * precision + 1) + 4` (1 prefix + real entries + 2
// suffix; real-entry index range is `[1, OVERSAMPLE*(2*precision+1)+1]`).
const RESAMPLE_PRECISION: usize = 50;
const RESAMPLE_OVERSAMPLE: usize = 2048;

/// Number of zero-padding entries before the real kernel values.
/// Catmull-Rom needs `kernel[table_index-1]`; the smallest in-range `table_index` is 1 (when
/// the input phase is exactly `-window_half_width`), so one prefix slot suffices.
const KERNEL_GUARD_ENTRIES: usize = 1;

fn build_resample_kernel(precision: usize, oversample: usize) -> Vec<f64> {
    let window_half_width = (precision as f64) + 0.5;
    let inv_window_half_width = 1.0 / window_half_width;
    // Number of real (nonzero) entries the table covers, indexed 0..real_count.
    // phi values run `j*inv_os - window_half_width` for j in 0..real_count, so phi covers
    // [-window_half_width, +window_half_width] inclusive (real_count = OVERSAMPLE*(2*precision+1)+1).
    let real_count = oversample * (2 * precision + 1) + 1;
    let table_len = KERNEL_GUARD_ENTRIES + real_count + 2; // 2 suffix entries for table_index+2
    let mut kernel = vec![0.0f64; table_len];
    let inv_os = 1.0 / oversample as f64;
    let pi = std::f64::consts::PI;
    for j in 0..real_count {
        let phi = (j as f64) * inv_os - window_half_width;
        let s = if phi.abs() < 1e-12 {
            1.0
        } else {
            let pi_phi = pi * phi;
            libm::sin(pi_phi) / pi_phi
        };
        let w = 0.5 + 0.5 * libm::cos(pi * phi * inv_window_half_width);
        kernel[KERNEL_GUARD_ENTRIES + j] = s * w;
    }
    kernel
}

/// The stage-2 kernel re-laid-out for the inner loop.
///
/// For each table index `table_index`, the inner loop needs the Catmull-Rom
/// coefficients built from `kernel[table_index-1..=table_index+2]`. The taps of one output
/// sample step `table_index` by `OVERSAMPLE`, so in the flat table they are 16 KB
/// apart and every tap is a cache miss (measured ~9 ns/tap on a 10-minute
/// file). Here the coefficients are precomputed once per `table_index`, with the same
/// arithmetic as before, and stored at row `table_index % OVERSAMPLE`, column
/// `table_index / OVERSAMPLE`: one output's taps are then adjacent in memory. The
/// values read and the per-tap arithmetic are unchanged, so the resampled
/// signal is bit-identical to the flat-table form.
struct ResampleTable {
    /// `[kernel_0, a, b, c]` per `table_index` (see the Horner form in `resample_two_stage_with`).
    coeffs: Vec<[f64; 4]>,
    n_cols: usize,
}

impl ResampleTable {
    fn new(precision: usize) -> Self {
        let kernel = build_resample_kernel(precision, RESAMPLE_OVERSAMPLE);
        let n_cols = kernel.len() / RESAMPLE_OVERSAMPLE + 1;
        let mut coeffs = vec![[0.0f64; 4]; RESAMPLE_OVERSAMPLE * n_cols];
        // Valid table_index: kernel_before = kernel[table_index-1] and kernel_2 = kernel[table_index+2] must be in range.
        for table_index in 1..kernel.len() - 2 {
            let kernel_before = kernel[table_index - 1];
            let kernel_0 = kernel[table_index];
            let kernel_1 = kernel[table_index + 1];
            let kernel_2 = kernel[table_index + 2];
            let a = kernel_1 - kernel_before;
            let b = 2.0 * kernel_before - 5.0 * kernel_0 + 4.0 * kernel_1 - kernel_2;
            let c = 3.0 * kernel_0 - 3.0 * kernel_1 + kernel_2 - kernel_before;
            coeffs[Self::slot(table_index, n_cols)] = [kernel_0, a, b, c];
        }
        Self { coeffs, n_cols }
    }

    #[inline(always)]
    fn slot(table_index: usize, n_cols: usize) -> usize {
        (table_index % RESAMPLE_OVERSAMPLE) * n_cols + table_index / RESAMPLE_OVERSAMPLE
    }

    #[inline(always)]
    fn at(&self, table_index: usize) -> &[f64; 4] {
        &self.coeffs[Self::slot(table_index, self.n_cols)]
    }
}

static RESAMPLE_TABLE: LazyLock<ResampleTable> =
    LazyLock::new(|| ResampleTable::new(RESAMPLE_PRECISION));

// =============================================================================
// Data Structures
// =============================================================================

/// A single formant measurement at a point in time.
///
/// Each formant is characterized by:
/// - **Frequency**: The center frequency of the resonance (Hz)
/// - **Bandwidth**: The width of the resonance at -3dB (Hz)
///
/// Narrower bandwidths indicate sharper, more defined resonances.
#[derive(Debug, Clone)]
pub struct FormantPoint {
    /// Formant frequency in Hz.
    pub frequency: f64,
    /// Formant bandwidth in Hz (3dB bandwidth of the resonance peak).
    pub bandwidth: f64,
}

impl FormantPoint {
    /// Create a new FormantPoint with the given frequency and bandwidth.
    pub fn new(frequency: f64, bandwidth: f64) -> Self {
        Self {
            frequency,
            bandwidth,
        }
    }
}

/// Formant analysis results for a single time frame.
///
/// Contains all detected formants (F1, F2, F3, ...) at a specific time point.
/// The number of formants may vary between frames (some frames may have fewer
/// formants detected than requested).
#[derive(Debug, Clone)]
pub struct FormantFrame {
    /// Time at the center of this frame (seconds).
    pub time: f64,
    /// List of formants, ordered by frequency (F1, F2, F3, ...).
    pub formants: Vec<FormantPoint>,
}

impl FormantFrame {
    /// Create a new FormantFrame at the given time with the specified formants.
    pub fn new(time: f64, formants: Vec<FormantPoint>) -> Self {
        Self { time, formants }
    }

    /// Get the number of formants detected in this frame.
    #[inline]
    pub fn n_formants(&self) -> usize {
        self.formants.len()
    }

    /// Get a specific formant by number (1-based index: 1=F1, 2=F2, etc.).
    ///
    /// Returns `None` if the formant number is out of range.
    pub fn get_formant(&self, n: usize) -> Option<&FormantPoint> {
        if n >= 1 && n <= self.formants.len() {
            Some(&self.formants[n - 1])
        } else {
            None
        }
    }
}

/// Complete formant analysis results over time.
///
/// Contains formant tracks for an entire sound, with one frame per time step.
/// Provides methods to extract formant contours and query values at specific times.
#[derive(Debug, Clone)]
pub struct Formant {
    /// All analysis frames, ordered by time.
    frames: Vec<FormantFrame>,
    /// Time step between consecutive frames (seconds).
    time_step: f64,
    /// Maximum formant frequency used in analysis (Hz).
    max_formant_hz: f64,
    /// Maximum number of formants per frame.
    max_num_formants: usize,
}

impl Formant {
    /// Create a new Formant object from pre-computed frames.
    pub fn new(
        frames: Vec<FormantFrame>,
        time_step: f64,
        max_formant_hz: f64,
        max_num_formants: usize,
    ) -> Self {
        Self {
            frames,
            time_step,
            max_formant_hz,
            max_num_formants,
        }
    }

    /// Get a slice of all formant frames.
    #[inline]
    pub fn frames(&self) -> &[FormantFrame] {
        &self.frames
    }

    /// Get the total number of analysis frames.
    #[inline]
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }

    /// Get the time step between consecutive frames (seconds).
    #[inline]
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Get the maximum formant frequency used in analysis (Hz).
    #[inline]
    pub fn max_formant_hz(&self) -> f64 {
        self.max_formant_hz
    }

    /// Get the maximum number of formants per frame.
    #[inline]
    pub fn max_num_formants(&self) -> usize {
        self.max_num_formants
    }

    /// Get an array of all frame center times.
    pub fn times(&self) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|f| f.time))
    }

    /// Extract the frequency contour for a specific formant.
    ///
    /// # Arguments
    ///
    /// * `formant_number` - Which formant to extract (1 = F1, 2 = F2, etc.)
    ///
    /// # Returns
    ///
    /// An array of frequencies for each frame. Frames where the formant
    /// was not detected contain NaN.
    pub fn formant_values(&self, formant_number: usize) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|frame| {
            frame
                .get_formant(formant_number)
                .map(|fp| fp.frequency)
                .unwrap_or(f64::NAN)
        }))
    }

    /// Extract the bandwidth contour for a specific formant.
    ///
    /// # Arguments
    ///
    /// * `formant_number` - Which formant to extract (1 = B1, 2 = B2, etc.)
    ///
    /// # Returns
    ///
    /// An array of bandwidths for each frame. Frames where the formant
    /// was not detected contain NaN.
    pub fn bandwidth_values(&self, formant_number: usize) -> Array1<f64> {
        Array1::from_iter(self.frames.iter().map(|frame| {
            frame
                .get_formant(formant_number)
                .map(|fp| fp.bandwidth)
                .unwrap_or(f64::NAN)
        }))
    }

    /// Get the formant frequency at a specific time with interpolation.
    ///
    /// # Arguments
    ///
    /// * `formant_number` - Which formant (1-based)
    /// * `time` - Query time in seconds
    /// * `interpolation` - "linear" for linear interpolation, "nearest" for nearest frame
    ///
    /// # Returns
    ///
    /// The formant frequency in Hz, or `None` if not available at that time.
    pub fn get_value_at_time(
        &self,
        formant_number: usize,
        time: f64,
        interpolation: &str,
    ) -> Option<f64> {
        if self.n_frames() == 0 {
            return None;
        }

        // Calculate fractional frame index
        let t0 = self.frames[0].time;
        let idx_float = (time - t0) / self.time_step;

        // Check if time is within valid range (allowing half a frame of extrapolation)
        if idx_float < -0.5 || idx_float > self.n_frames() as f64 - 0.5 {
            return None;
        }

        match interpolation {
            "nearest" => {
                // Round to nearest frame
                let idx = idx_float.round() as usize;
                let idx = idx.min(self.n_frames() - 1);
                self.frames[idx]
                    .get_formant(formant_number)
                    .map(|fp| fp.frequency)
            }
            "linear" => {
                // Linear interpolation between adjacent frames
                let idx = idx_float.floor() as isize;
                let frac = idx_float - idx as f64;

                // Clamp indices to valid range
                let i1 = 0.max(idx).min(self.n_frames() as isize - 1) as usize;
                let i2 = 0.max(idx + 1).min(self.n_frames() as isize - 1) as usize;

                let fp1 = self.frames[i1].get_formant(formant_number);
                let fp2 = self.frames[i2].get_formant(formant_number);

                // Handle cases where one or both formants are missing
                match (fp1, fp2) {
                    (None, None) => None,
                    (None, Some(f)) => Some(f.frequency),
                    (Some(f), None) => Some(f.frequency),
                    (Some(f1), Some(f2)) => {
                        Some(f1.frequency * (1.0 - frac) + f2.frequency * frac)
                    }
                }
            }
            _ => None,
        }
    }

    /// Get the formant bandwidth at a specific time with interpolation.
    ///
    /// # Arguments
    ///
    /// * `formant_number` - Which formant (1-based)
    /// * `time` - Query time in seconds
    /// * `interpolation` - "linear" for linear interpolation, "nearest" for nearest frame
    ///
    /// # Returns
    ///
    /// The bandwidth in Hz, or `None` if not available at that time.
    pub fn get_bandwidth_at_time(
        &self,
        formant_number: usize,
        time: f64,
        interpolation: &str,
    ) -> Option<f64> {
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
                self.frames[idx]
                    .get_formant(formant_number)
                    .map(|fp| fp.bandwidth)
            }
            "linear" => {
                let idx = idx_float.floor() as isize;
                let frac = idx_float - idx as f64;

                let i1 = 0.max(idx).min(self.n_frames() as isize - 1) as usize;
                let i2 = 0.max(idx + 1).min(self.n_frames() as isize - 1) as usize;

                let fp1 = self.frames[i1].get_formant(formant_number);
                let fp2 = self.frames[i2].get_formant(formant_number);

                match (fp1, fp2) {
                    (None, None) => None,
                    (None, Some(f)) => Some(f.bandwidth),
                    (Some(f), None) => Some(f.bandwidth),
                    (Some(f1), Some(f2)) => {
                        Some(f1.bandwidth * (1.0 - frac) + f2.bandwidth * frac)
                    }
                }
            }
            _ => None,
        }
    }
}

// =============================================================================
// Window Functions
// =============================================================================

/// Generate a Gaussian window for formant analysis.
///
/// The Gaussian window is defined as:
///   w[i] = exp(-α × x²)
/// where x = (i - mid) / mid ranges from -1 to 1.
///
/// We use α = 12.0 which gives approximately -120 dB sidelobes,
/// as specified in the Praat documentation for formant analysis. This is
/// also the Gaussian of Boersma (1993, postscript) for pitch: zero outside
/// [-T/2, 3T/2] and (exp(-12 (t/T - 1/2)^2) - e^-12) / (1 - e^-12) inside.
///
/// # Arguments
///
/// * `n` - Number of samples in the window
///
/// # Returns
///
/// Vector of window coefficients, symmetric around the center.
pub(crate) fn gaussian_window(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0];
    }

    // α = 12.0 gives Gaussian with sidelobes below -120 dB
    // This is the standard value for formant analysis
    let alpha = 12.0;

    // Center point of the window
    let mid = (n - 1) as f64 / 2.0;

    // Edge value to subtract so window goes to zero at boundaries
    let edge = libm::exp(-alpha as f64);
    let norm = 1.0 / (1.0 - edge);

    (0..n)
        .map(|i| {
            // Normalize position to range [-1, 1]
            let x = (i as f64 - mid) / mid;
            // Gaussian function with edge correction
            (libm::exp(-alpha * x * x) - edge) * norm
        })
        .map(|v| v.max(0.0))
        .collect()
}

// =============================================================================
// LPC Analysis (Burg's Algorithm)
// =============================================================================

/// Compute LPC coefficients using Burg's algorithm.
///
/// Burg's algorithm is a method for estimating the parameters of an
/// autoregressive (AR) model. It directly computes the reflection coefficients
/// by minimizing the forward and backward prediction errors simultaneously.
///
/// The AR model is: x[n] = -Σ(k=1 to p) a[k] × x[n-k] + e[n]
///
/// # Algorithm (Childers 1978, pp. 252-255)
///
/// 1. Initialize forward_error = backward_error = input signal
/// 2. For each order k from 1 to p:
///    a. Compute reflection coefficient:
///       r[k] = -2 × Σ(forward_error[i] × backward_error[i-1]) / Σ(forward_error[i]² + backward_error[i-1]²)
///    b. Update prediction errors:
///       forward_error'[i] = forward_error[i] + r[k] × backward_error[i-1]
///       backward_error'[i] = backward_error[i-1] + r[k] × forward_error[i]
///    c. Update LPC coefficients via Levinson recursion
///
/// # Arguments
///
/// * `samples` - Windowed signal samples
/// * `order` - LPC order (typically 2 × number of formants)
///
/// # Returns
///
/// LPC coefficients a[0..order] where a[0] = 1.0 (the AR polynomial).
fn burg_lpc(samples: &[f64], order: usize) -> Vec<f64> {
    let n = samples.len();

    // Need more samples than coefficients for valid estimation
    if n <= order {
        return vec![0.0; order + 1];
    }

    // Initialize LPC coefficients: a[0] = 1.0, rest = 0.0
    let mut a = vec![0.0; order + 1];
    a[0] = 1.0;

    // Initialize forward and backward prediction errors to the input signal
    // These will be updated iteratively as we compute higher-order coefficients
    let mut forward_error: Vec<f64> = samples.to_vec();
    let mut backward_error: Vec<f64> = samples.to_vec();

    // Iterate through each order
    for k in 1..=order {
        // =====================================================================
        // Step 1: Compute reflection coefficient r[k]
        // =====================================================================
        // The reflection coefficient minimizes the sum of forward and backward
        // prediction error energies. Formula from Burg (1968):
        //   r[k] = -2 × Σ(forward_error[i] × backward_error[i-1]) / Σ(forward_error[i]² + backward_error[i-1]²)
        let mut num = 0.0; // Numerator: cross-correlation
        let mut den = 0.0; // Denominator: sum of energies
        for i in k..n {
            num += forward_error[i] * backward_error[i - 1];
            den += forward_error[i] * forward_error[i] + backward_error[i - 1] * backward_error[i - 1];
        }

        // Avoid division by zero (can happen with silent input)
        if den < 1e-30 {
            break;
        }

        let reflection = -2.0 * num / den;

        // =====================================================================
        // Step 2: Update prediction errors using lattice filter structure
        // =====================================================================
        let mut forward_error_new = vec![0.0; n];
        let mut backward_error_new = vec![0.0; n];
        for i in k..n {
            // Forward error: current forward_error plus reflection × previous backward error
            forward_error_new[i] = forward_error[i] + reflection * backward_error[i - 1];
            // Backward error: previous backward error plus reflection × current forward_error
            backward_error_new[i] = backward_error[i - 1] + reflection * forward_error[i];
        }
        forward_error = forward_error_new;
        backward_error = backward_error_new;

        // =====================================================================
        // Step 3: Update LPC coefficients using Levinson-Durbin recursion
        // =====================================================================
        // a[i] = a[i] + reflection × a[k-i] for i = 1..k-1
        // a[k] = reflection
        let mut a_new = vec![0.0; order + 1];
        a_new[0] = 1.0;
        for i in 1..k {
            a_new[i] = a[i] + reflection * a[k - i];
        }
        a_new[k] = reflection;
        a = a_new;
    }

    a
}

// =============================================================================
// Polynomial Root Finding
// =============================================================================

/// Evaluate the LPC polynomial and its derivative at a complex point z.
///
/// The LPC polynomial is: P(z) = z^p + a[1]×z^(p-1) + ... + a[p]
///
/// Uses Horner's method for efficient and numerically stable evaluation:
///   P(z) = (...((1×z + a[1])×z + a[2])×z + ...)×z + a[p]
///
/// The derivative P'(z) is computed simultaneously using the chain rule.
///
/// # Arguments
///
/// * `a` - LPC coefficients where a[0] = 1.0
/// * `z` - Complex point to evaluate at
///
/// # Returns
///
/// Tuple (P(z), P'(z)) - polynomial value and its derivative.
fn eval_polynomial(a: &[f64], z: Complex64) -> (Complex64, Complex64) {
    let order = a.len() - 1;
    if order < 1 {
        return (Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0));
    }

    // Horner's method: evaluate polynomial and derivative simultaneously
    // value accumulates the polynomial value
    // derivative accumulates the derivative
    let mut value = Complex64::new(1.0, 0.0); // Start with leading coefficient (1)
    let mut derivative = Complex64::new(0.0, 0.0); // Derivative starts at 0

    for coeff in a.iter().skip(1) {
        // Update derivative first: d/dz[P×z + c] = P + z×dP
        derivative = value + z * derivative;
        // Update polynomial: P×z + c
        value = value * z + Complex64::new(*coeff, 0.0);
    }

    (value, derivative)
}

/// Polish a polynomial root using Newton-Raphson iteration.
///
/// Given an approximate root z₀, Newton-Raphson refines it:
///   z_{n+1} = z_n - P(z_n) / P'(z_n)
///
/// This converges quadratically for simple roots.
///
/// Reference: Numerical Recipes Ch. 9.5
///
/// # Arguments
///
/// * `a` - LPC coefficients
/// * `z` - Initial root estimate
/// * `max_iter` - Maximum number of iterations
/// * `tol` - Relative tolerance for convergence
///
/// # Returns
///
/// Refined root estimate.
fn polish_root(a: &[f64], mut z: Complex64, max_iter: usize, tol: f64) -> Complex64 {
    for _ in 0..max_iter {
        let (value, derivative) = eval_polynomial(a, z);

        // Avoid division by near-zero derivative
        if libm::hypot(derivative.re, derivative.im) < 1e-30 {
            break;
        }

        // Newton-Raphson step
        let delta = value / derivative;
        z = z - delta;

        // Check for convergence (relative change)
        if libm::hypot(delta.re, delta.im) < tol * libm::hypot(z.re, z.im) {
            break;
        }
    }

    z
}

/// Reflect unstable roots to inside the unit circle.
///
/// For a stable AR filter, all poles must be inside the unit circle (|z| < 1).
/// If we have an unstable root z with |z| > 1, we reflect it to 1/conj(z),
/// which preserves the frequency (angle) but makes the filter stable.
///
/// This is standard practice in LPC analysis to ensure stable synthesis filters.
///
/// Note: With Burg's algorithm, unstable roots rarely occur because the method
/// guarantees minimum-phase solutions. This function is included for robustness.
///
/// # Arguments
///
/// * `roots` - Mutable slice of complex roots to process in-place.
fn reflect_unstable_roots(roots: &mut [Complex64]) {
    for root in roots.iter_mut() {
        let r = libm::hypot(root.re, root.im);
        if r > 1.0 {
            // Reflect to inside unit circle: z_new = 1 / conj(z) = conj(z) / |z|²
            // This preserves the angle (frequency) while reducing the magnitude
            *root = root.conj() / (r * r);
        }
    }
}

/// Find roots of the LPC polynomial using companion matrix eigenvalues.
///
/// The polynomial z^p + a[1]×z^(p-1) + ... + a[p] can be converted to an
/// eigenvalue problem by constructing the companion matrix:
///
/// ```text
///     [ -a[1]  -a[2]  -a[3]  ...  -a[p] ]
///     [   1      0      0    ...    0   ]
/// C = [   0      1      0    ...    0   ]
///     [   ⋮      ⋮      ⋮    ⋱     ⋮   ]
///     [   0      0      0    ...    0   ]
/// ```
///
/// The eigenvalues of C are exactly the roots of the polynomial.
///
/// Reference: Numerical Recipes Ch. 9.5
///
/// # Arguments
///
/// * `a` - LPC coefficients where a[0] = 1.0
/// * `polish` - Whether to refine roots with Newton-Raphson
/// * `reflect_unstable` - Whether to reflect roots with |z| > 1
///
/// # Returns
///
/// Vector of complex roots.
/// Compute polynomial roots from the companion matrix's eigenvalues.
///
/// Two-tier strategy:
///
/// 1. **Default: nalgebra `Schur::try_new`** with iteration cap `100 × order`.
///    This was the original implementation (commit 6a8bb7f, "Fix Burg formant
///    hang: bound nalgebra Schur iterations") and is measurably faster than
///    faer on small (10×10) companion matrices in our workload.
///
/// 2. **Fallback: faer `evd_real`** when nalgebra fails to converge within
///    the cap. faer's QR routine handles the degenerate cases that hung
///    nalgebra's unbounded `Schur::new()` indefinitely (hardware-dependent;
///    triggered by specific audio + ceiling combinations). This restores the
///    convergence guarantee of commit 2e028cc ("swap nalgebra Schur for faer
///    eigenvalues") on the rare frames that need it, without paying faer's
///    per-call cost on the common path.
///
/// If both paths fail, returns an empty Vec so the caller emits NaN formants.
fn lpc_roots(a: &[f64], polish: bool, reflect_unstable: bool) -> Vec<Complex64> {
    let order = a.len() - 1;
    if order < 1 {
        return Vec::new();
    }

    // Silent-frame short-circuit: degenerate companion matrices give the
    // eigensolvers numerical trouble and the formants are meaningless anyway.
    let coeff_sum: f64 = a.iter().skip(1).map(|c| c.abs()).sum();
    if coeff_sum < 1e-10 {
        return Vec::new();
    }

    // Companion matrix layout (Numerical Recipes Ch. 9.5):
    //     [ -a[1]  -a[2]  -a[3]  ...  -a[p] ]
    //     [   1      0      0    ...    0   ]
    // C = [   0      1      0    ...    0   ]
    //     [   ⋮      ⋮      ⋮    ⋱     ⋮   ]
    //     [   0      0      0    ...    0   ]
    let mut roots = match try_nalgebra_schur(a, order) {
        Some(r) => r,
        None => match try_faer_evd(a, order) {
            Some(r) => r,
            None => return Vec::new(),
        },
    };

    if reflect_unstable {
        reflect_unstable_roots(&mut roots);
    }

    if polish {
        for root in roots.iter_mut() {
            *root = polish_root(a, *root, 10, 1e-10);
        }
    }

    roots
}

/// Fast path: nalgebra Schur with a bounded iteration count.
///
/// Returns `None` if the QR algorithm fails to converge within `100 × order`
/// iterations — caller should fall back to faer.
fn try_nalgebra_schur(a: &[f64], order: usize) -> Option<Vec<Complex64>> {
    let companion = nalgebra::DMatrix::<f64>::from_fn(order, order, |row, col| {
        if row == 0 {
            -a[col + 1]
        } else if row == col + 1 {
            1.0
        } else {
            0.0
        }
    });
    let schur = nalgebra::Schur::try_new(companion, f64::EPSILON, 100 * order)?;
    let eig = schur.complex_eigenvalues();
    Some(eig.iter().map(|c| Complex64::new(c.re, c.im)).collect())
}

/// Fallback path: faer `evd_real`. Used when nalgebra's bounded Schur fails
/// to converge. Returns `None` only if faer itself reports an error.
fn try_faer_evd(a: &[f64], order: usize) -> Option<Vec<Complex64>> {
    let mut companion: faer::Mat<f64> = faer::Mat::zeros(order, order);
    for i in 0..order {
        companion[(0, i)] = -a[i + 1];
    }
    for i in 1..order {
        companion[(i, i - 1)] = 1.0;
    }
    companion
        .eigenvalues()
        .ok()
        .map(|eig| eig.iter().map(|c| Complex64::new(c.re, c.im)).collect())
}

#[cfg(test)]
mod lpc_roots_tests {
    use super::*;

    /// Smoke test: roots of `(z - 0.5)(z - 0.8) = z^2 - 1.3 z + 0.4`
    /// are `0.5` and `0.8`. Hits the nalgebra fast path.
    #[test]
    fn known_real_roots() {
        let mut got: Vec<f64> = lpc_roots(&[1.0, -1.3, 0.4], false, false)
            .iter()
            .map(|c| c.re)
            .collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((got[0] - 0.5).abs() < 1e-12, "got {:?}", got);
        assert!((got[1] - 0.8).abs() < 1e-12, "got {:?}", got);
    }

    /// Silent frame (zero coefficients) must short-circuit.
    #[test]
    fn silent_frame_returns_empty() {
        let roots = lpc_roots(&[1.0, 0.0, 0.0, 0.0, 0.0], false, false);
        assert!(roots.is_empty());
    }

    /// Direct check that the faer fallback agrees with the nalgebra path
    /// on a well-conditioned input (we can't easily synthesize a matrix
    /// that hangs nalgebra's bounded Schur, so we just assert the two
    /// solvers return the same root set up to ordering).
    #[test]
    fn faer_fallback_matches_nalgebra() {
        // Same poly as known_real_roots.
        let a = [1.0, -1.3, 0.4];
        let mut na: Vec<f64> = try_nalgebra_schur(&a, 2).unwrap()
            .iter().map(|c| c.re).collect();
        let mut fa: Vec<f64> = try_faer_evd(&a, 2).unwrap()
            .iter().map(|c| c.re).collect();
        na.sort_by(|a, b| a.partial_cmp(b).unwrap());
        fa.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (n, f) in na.iter().zip(fa.iter()) {
            assert!((n - f).abs() < 1e-10, "nalgebra {:?} vs faer {:?}", na, fa);
        }
    }
}

// =============================================================================
// Root-to-Formant Conversion
// =============================================================================

/// Convert complex polynomial roots to formant frequencies and bandwidths.
///
/// For an LPC polynomial root z = r × e^(iθ):
/// - **Frequency** = θ × fs / (2π)   (angle determines frequency)
/// - **Bandwidth** = -ln(r) × fs / π  (distance from unit circle determines bandwidth)
///
/// Roots closer to the unit circle (r → 1) give narrower bandwidths (sharper resonances).
/// Roots inside the unit circle (r < 1) give positive bandwidths (stable formants).
///
/// We only consider roots in the upper half-plane (positive imaginary part)
/// since the lower half-plane gives negative frequencies (redundant for real signals).
///
/// Reference: Markel & Gray (1976)
///
/// # Arguments
///
/// * `roots` - Complex roots of the LPC polynomial
/// * `sample_rate` - Sample rate after resampling (Hz)
/// * `min_freq` - Minimum valid formant frequency (Hz)
/// * `max_freq` - Maximum valid formant frequency (Hz)
///
/// # Returns
///
/// Vector of FormantPoint objects, sorted by frequency.
fn roots_to_formants(
    roots: &[Complex64],
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
) -> Vec<FormantPoint> {
    let mut formants = Vec::new();

    for root in roots {
        // Only consider roots in upper half-plane (positive frequency)
        // Lower half-plane roots give negative frequencies
        if root.im <= 0.0 {
            continue;
        }

        // Magnitude and angle of the root
        let r = libm::hypot(root.re, root.im); // Distance from origin
        let theta = libm::atan2(root.im, root.re); // Angle in radians

        // Convert angle to frequency
        // θ radians corresponds to θ/(2π) cycles, at sample_rate samples/second
        let freq = theta * sample_rate / (2.0 * std::f64::consts::PI);

        // Convert magnitude to bandwidth
        // A root at z = r×e^(iθ) gives bandwidth B = -ln(r) × fs / π
        // Closer to unit circle (r→1) means narrower bandwidth (ln(1)=0)
        let bandwidth = if r > 0.0 {
            -libm::log(r) * sample_rate / std::f64::consts::PI
        } else {
            f64::INFINITY
        };

        // Filter by frequency range and validity
        // Formants too close to DC or Nyquist are typically artifacts
        if freq >= min_freq && freq <= max_freq && bandwidth > 0.0 {
            formants.push(FormantPoint::new(freq, bandwidth));
        }
    }

    // Sort formants by frequency (F1, F2, F3, ...)
    formants.sort_by(|a, b| {
        a.frequency
            .partial_cmp(&b.frequency)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    formants
}

// =============================================================================
// Resampling
// =============================================================================

/// Largest FFT the stage-1 lowpass runs over a whole signal. Longer signals
/// are resampled in overlapping chunks instead (see [`resample_two_stage_with`]).
/// 2^25 is the largest that wasm32 handles (~1 GB with the FFT tables); a
/// 2^26-point FFT (signals past 2^25 samples, ~12.7 min at 44.1 kHz, ~35 min
/// at 16 kHz) overflows it. Kept that high on purpose: every input that
/// worked before chunking existed keeps byte-identical output, on every
/// platform, and native and wasm32 still agree. Chunking moves samples by
/// ~2e-6 but flips formants in quiet frames, so it is only for inputs that
/// could not be processed otherwise (user decision, 2026-11-18).
const STAGE1_MAX_WHOLE_NFFT: usize = 1 << 25;
/// Samples each stage-1 chunk keeps (its "core").
const STAGE1_CHUNK_CORE: usize = 1 << 20;
/// Context filtered on each side of a chunk's core and then discarded.
const STAGE1_CHUNK_OVERLAP: usize = 1 << 16;

// The low-pass stage below (lowpass_fft_size, lowpass_block) was written in
// a clean-room setting from a behavioral specification alone; the rule it
// implements was measured against Praat's output
// (docs/compat-findings.md, "Resampler"; scripts/cleanroom/resample_lowpass/).
// FFT backend: vendored smallft (see `rust/src/smallft/`).

/// Zeros placed in front of the samples in the transform buffer.
const LOWPASS_LEADING_ZEROS: usize = 1000;
/// The transform must be at least this much longer than the input.
const LOWPASS_MINIMUM_EXTRA: usize = 2 * LOWPASS_LEADING_ZEROS;

/// Smallest power of two that is >= `count + 2000`.
fn lowpass_fft_size(count: usize) -> usize {
    let needed = count + LOWPASS_MINIMUM_EXTRA;
    let mut size = 1usize;
    while size < needed {
        size *= 2;
    }
    size
}

/// Remove the frequencies above the new Nyquist from one block of samples.
///
/// The spectrum is held in the order `DC, Re 1, Im 1, ..., Re(nfft/2)`:
/// position `2k - 1` is the real part of bin `k`, position `2k` its
/// imaginary part.
fn lowpass_block(
    samples: &[f64],
    rate_ratio: f64,
    nfft: usize,
    fft: &mut crate::smallft::DrftLookup,
    compat: bool,
) -> Vec<f64> {
    let count = samples.len();

    let mut buffer = vec![0.0f64; nfft];
    buffer[LOWPASS_LEADING_ZEROS..LOWPASS_LEADING_ZEROS + count].copy_from_slice(samples);

    fft.spx_drft_forward(&mut buffer);

    let first_removed_position = if compat {
        let scaled = (rate_ratio * nfft as f64).floor() as i64 - 2;
        scaled.max(1) as usize
    } else {
        let first_removed_bin = (rate_ratio * nfft as f64 / 2.0).floor() as usize;
        if first_removed_bin == 0 {
            0
        } else {
            2 * first_removed_bin - 1
        }
    };
    if first_removed_position < nfft {
        for entry in &mut buffer[first_removed_position..] {
            *entry = 0.0;
        }
    }

    fft.spx_drft_backward(&mut buffer);

    let scale = 1.0 / nfft as f64;
    buffer[LOWPASS_LEADING_ZEROS..LOWPASS_LEADING_ZEROS + count]
        .iter()
        .map(|value| value * scale)
        .collect()
}

/// Whether the new rate is twice the old one, to within 1e-6 of the ratio.
/// Praat's output follows a different rule there (black-box: boundary
/// located by bisection, scripts/cleanroom/resample_doubling/).
fn is_doubling(old_rate: f64, new_rate: f64) -> bool {
    (new_rate / old_rate - 2.0).abs() < 1e-6
}

/// compat: Praat's output when upsampling by two (2 n samples).
///
/// Measured from Praat's output alone (scripts/cleanroom/resample_doubling/;
/// reproduces it to 3e-15): the sound goes into the same zero buffer as the
/// low-pass stage; the top of its spectrum is tapered linearly to zero over
/// ceil(nfft / 20) entries of the packed layout (DC, Re 1, Im 1, ...),
/// ending two entries before the last; the spectrum is extended with zeros
/// to twice the length and transformed back. The interpolation depth plays
/// no part.
fn double_compat(samples: &[f64], nfft: usize) -> Vec<f64> {
    let count = samples.len();
    let mut buffer = vec![0.0f64; 2 * nfft];
    buffer[LOWPASS_LEADING_ZEROS..LOWPASS_LEADING_ZEROS + count].copy_from_slice(samples);
    crate::smallft::DrftLookup::new(nfft).spx_drft_forward(&mut buffer[..nfft]);

    let ramp_length = nfft.div_ceil(20);
    let ramp_start = (nfft - 2).saturating_sub(ramp_length);
    for position in ramp_start..nfft {
        let remaining = nfft as f64 - 2.0 - position as f64;
        buffer[position] *= (remaining / ramp_length as f64).clamp(0.0, 1.0);
    }

    crate::smallft::DrftLookup::new(2 * nfft).spx_drft_backward(&mut buffer);
    // 1 / (2 nfft) for the inverse, times 2 to keep the amplitude
    let scale = 1.0 / nfft as f64;
    let first = 2 * LOWPASS_LEADING_ZEROS;
    buffer[first..first + 2 * count].iter().map(|value| value * scale).collect()
}

/// The time axes of a compat resample: the output's first sample time and
/// period, and the input's.
#[derive(Clone, Copy)]
struct CompatAxis {
    x1: f64,
    dx: f64,
    x1_in: f64,
    dx_in: f64,
}

impl CompatAxis {
    /// Position of output sample `m`, in input samples.
    fn position(&self, m: usize) -> f64 {
        (self.x1 + m as f64 * self.dx - self.x1_in) / self.dx_in
    }
}

/// praatfan's own two-stage resampler (precision 50): an FFT low-pass at the
/// source rate, then windowed-sinc interpolation. Its output is close to,
/// but not equal to, that of Praat's `Sound: Resample`; [`resample_compat`]
/// with `compat = true` reproduces Praat's output (see
/// `docs/compat-findings.md`).
///
/// Stage 1: FFT brick-wall lowpass at the source rate (cutoff at the new
/// Nyquist). Provides the long ``1/d`` impulse-response tail and the
/// silent-region Nyquist baseline (~5e-5 RMS) that downstream Burg LPC
/// depends on for stability on low-energy frames.
///
/// Stage 2: Windowed-sinc interpolation of the bandlimited stage-1 output
/// at fractional output positions. Since stage 1 already band-limited the
/// signal to the new Nyquist, stage 2 uses a *pure* sinc kernel (zero-
/// crossings at integer input-sample offsets) with a Hann window of
/// half-width ``precision + 0.5`` input samples — no ``1/step``
/// normalization, no kernel stretching.
///
/// Sample-position formula (sample m at (m + 0.5) / rate):
///     ``x = (m + 0.5) × (old_rate/new_rate) − 0.5``
///
/// Measured against the output of
/// ``parselmouth.praat.call(snd, "Resample", new, 50)`` on real audio:
/// mean diff 2.7e-8, p99 1.3e-7. Mirrors the Python
/// implementation in ``src/praatfan/formant.py:_resample`` bit-for-bit
/// modulo FFT-library differences.
pub(crate) fn resample(samples: &[f64], old_rate: f64, new_rate: f64) -> Vec<f64> {
    resample_compat(samples, old_rate, new_rate, false)
}

/// [`resample`] with the `compat = "praat"` switch. `compat = true`
/// reproduces the output of Praat's `Sound: Resample` at precision 50
/// (black-box, to ~1e-11; scripts/compat/resample_blackbox.py): length
/// round(n * new / old), the output axis centered in the original duration,
/// the low-pass cut measured from Praat's output, and
/// stage 2 by Boersma (1993) eq. 22 with depth = precision, shrinking near
/// the ends.
pub(crate) fn resample_compat(samples: &[f64], old_rate: f64, new_rate: f64, compat: bool) -> Vec<f64> {
    resample_two_stage_with(
        samples,
        old_rate,
        new_rate,
        RESAMPLE_PRECISION,
        STAGE1_MAX_WHOLE_NFFT,
        STAGE1_CHUNK_CORE,
        STAGE1_CHUNK_OVERLAP,
        compat,
    )
}

/// [`resample_two_stage_with`] with the chunking parameters exposed (tests force
/// small chunks through it).
///
/// Downsampling whose padded stage-1 FFT fits in `max_whole_nfft` filters the
/// whole signal in one FFT and interpolates from it (output unchanged from
/// before chunking existed). Longer signals are processed in blocks: each
/// block lowpasses `core` samples plus `overlap` samples of real context per
/// side, then interpolates the outputs whose positions fall in its core,
/// straight from that block. No full-length filtered copy is ever held, so
/// peak memory is the input, the output and one block's FFT (2^21 points
/// with the default sizes), whatever the length. wasm32 could not hold a
/// 2^26-point whole-signal FFT (inputs past 2^25 samples).
///
/// The brick wall's impulse response decays as 1/d, and for content at the
/// cutoff frequency its tail sum diverges logarithmically, so every output
/// depends weakly on the whole file and no overlap reproduces the
/// whole-signal FFT exactly: on speech (623 s, 16 kHz -> 11 kHz) chunked
/// samples differ from it by ~2e-6, below one 16-bit LSB (3.05e-5).
#[allow(clippy::too_many_arguments)]
fn resample_two_stage_with(
    samples: &[f64],
    old_rate: f64,
    new_rate: f64,
    precision: usize,
    max_whole_nfft: usize,
    core: usize,
    overlap: usize,
    compat: bool,
) -> Vec<f64> {
    if (old_rate - new_rate).abs() < 1e-6 {
        return samples.to_vec();
    }
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    if compat && is_doubling(old_rate, new_rate) && 2 * lowpass_fft_size(n) <= max_whole_nfft {
        return double_compat(samples, lowpass_fft_size(n));
    }
    let n_out = if compat {
        // The length of Praat's output
        ((n as f64) * new_rate / old_rate).round() as usize
    } else {
        ((n as f64) * new_rate / old_rate).floor() as usize
    };
    let ratio = old_rate / new_rate;
    let window_half_width = (precision as f64) + 0.5;
    // compat: the centered output axis (first sample time, period) and
    // the input's (first sample time, period). Output m sits at input
    // position (x1 + m * dx - x1_in) / dx_in; this arrangement, with these
    // forms of x1 and dx, reproduces Praat's axis bit for bit and its samples
    // to 2e-16 (scripts/compat/resample_axis_forms.py).
    let axis = if compat {
        let x1 = (n as f64 / old_rate - (n_out as f64 - 1.0) / new_rate) / 2.0;
        Some(CompatAxis { x1, dx: 1.0 / new_rate, x1_in: 0.5 / old_rate, dx_in: 1.0 / old_rate })
    } else {
        None
    };
    let out_pos = |m: usize| match axis {
        None => (m as f64 + 0.5) * ratio - 0.5,
        Some(a) => a.position(m),
    };
    let interpolate = |src: &[f64], src_off: usize, n_in: usize, m0: usize, m1: usize,
                       table: &ResampleTable| match axis {
        None => interpolate(src, src_off, n_in, m0, m1, ratio, window_half_width, table),
        Some(a) => interpolate_eq22(src, src_off, n_in, m0, m1, precision, a),
    };

    // Use the process-wide kernel for the common (precision, oversample)
    // pair; build once per call only for nonstandard precisions (none of the
    // current callers hit this path, but keep it for API completeness).
    let owned_table: Option<ResampleTable>;
    let table: &ResampleTable = if precision == RESAMPLE_PRECISION {
        &RESAMPLE_TABLE
    } else {
        owned_table = Some(ResampleTable::new(precision));
        owned_table.as_ref().unwrap()
    };

    // Upsampling: no stage 1; interpolate the input directly.
    if new_rate > old_rate {
        return interpolate(samples, 0, n, 0, n_out, table);
    }

    // Stage 1: FFT brick-wall lowpass at source rate (cutoff at the new
    // Nyquist). Mirrors the Python implementation's `np.fft.rfft / irfft`.
    let rate_ratio = new_rate / old_rate;
    let whole_nfft = lowpass_fft_size(n);
    if whole_nfft <= max_whole_nfft {
        let mut lookup = crate::smallft::DrftLookup::new(whole_nfft);
        let filtered =
            lowpass_block(samples, rate_ratio, whole_nfft, &mut lookup, compat);
        return interpolate(&filtered, 0, n, 0, n_out, table);
    }

    // Chunked: one FFT size (and one set of tables) for every block; the
    // last block is just padded with more zeros. Every tap of an output whose
    // position lies in a block's core is inside that block, because the
    // overlap exceeds the kernel half-width.
    assert!(
        (overlap as f64) > window_half_width + 1.0,
        "resample overlap must exceed the kernel half-width"
    );
    let nfft = lowpass_fft_size(core + 2 * overlap);
    let mut lookup = crate::smallft::DrftLookup::new(nfft);
    let mut out = Vec::with_capacity(n_out);
    let mut start = 0;
    let mut m0 = 0;
    while start < n {
        let end = (start + core).min(n);
        let a = start.saturating_sub(overlap);
        let b = (end + overlap).min(n);
        // Outputs whose position x(m) = (m + 0.5)·ratio − 0.5 is < end.
        let mut m1 = m0;
        if end == n {
            m1 = n_out;
        } else {
            while m1 < n_out && out_pos(m1) < end as f64 {
                m1 += 1;
            }
        }
        if m1 > m0 {
            let block =
                lowpass_block(&samples[a..b], rate_ratio, nfft, &mut lookup, compat);
            out.extend(interpolate(&block, a, n, m0, m1, table));
        }
        m0 = m1;
        start = end;
    }
    out
}

/// Stage 2 of the resampler for outputs `m0..m1`: windowed-sinc
/// interpolation of the bandlimited signal. `src` holds input samples
/// `src_off .. src_off + src.len()` of a signal of `n_in` samples, and must
/// cover every tap of every requested output.
///
/// The kernel `k(phi) = sinc(phi) · Hann(phi/window_half_width)` depends only on
/// the fractional phase `phi = k − x ∈ [-window_half_width, +window_half_width]`. The
/// straightforward implementation evaluates `sin` and `cos` for every
/// (output × tap) pair — at precision=50 that's `(2·precision+1) =
/// 101` trig calls per output sample, ≈ 3.3 M per resample for our
/// fixture. Standard sigproc fix (e.g. Smith, Digital Audio Resampling
/// Home Page; Crochiere & Rabiner 1983 §3): precompute the kernel on a
/// fine fractional-phase grid once and look it up with linear
/// interpolation in the inner loop.
///
/// Table layout: `kernel[j]` for `j ∈ [0, table_len)` covers
/// `phi_j = j / OVERSAMPLE - window_half_width`, i.e. `OVERSAMPLE` table entries
/// per integer `phi` step. Linear-interp error is bounded by
/// `O((1/OVERSAMPLE)² · max|k''|)`. With OVERSAMPLE=2048 the spacing
/// is ~5e-4 input-samples and `max|k''| ≲ π² ≈ 10`, so worst-case
/// sample-level error is ~2.5e-6 — well below the Burg-LPC noise
/// floor and below the parselmouth-comparison tolerance the original
/// two-stage was verified against (mean diff 2.7e-8, p99 1.3e-7).
#[allow(clippy::too_many_arguments)]
fn interpolate(
    src: &[f64],
    src_off: usize,
    n_in: usize,
    m0: usize,
    m1: usize,
    ratio: f64,
    window_half_width: f64,
    table: &ResampleTable,
) -> Vec<f64> {
    let oversample = RESAMPLE_OVERSAMPLE as f64;
    // Each output sample depends only on `filtered` and the table, so outputs
    // are computed in parallel chunks (order-preserving; bit-identical).
    let sample_at = |m: usize| -> f64 {
        let x = (m as f64 + 0.5) * ratio - 0.5;
        let lo_f = (x - window_half_width).ceil();
        let hi_f = (x + window_half_width).floor();
        let mut lo = lo_f as isize;
        let mut hi = hi_f as isize;
        if lo < 0 {
            lo = 0;
        }
        if hi > (n_in as isize) - 1 {
            hi = (n_in as isize) - 1;
        }
        if hi < lo {
            return 0.0;
        }
        // Per-output: t(k) = (k - x + window_half_width) * OVERSAMPLE + KERNEL_GUARD_ENTRIES
        // = t0 + k * OVERSAMPLE. Precompute t0 and step the integer offset
        // by OVERSAMPLE per tap. The KERNEL_GUARD_ENTRIES shift accounts for the 1-entry
        // zero-pad at the start of `kernel` (so `kernel[table_index-1]` is in-bounds).
        let t0 = (window_half_width - x) * oversample + KERNEL_GUARD_ENTRIES as f64;
        let mut t = t0 + (lo as f64) * oversample;
        let mut acc = 0.0f64;
        for k in lo..=hi {
            let table_index = t as usize; // floor; t ≥ 1 by construction (KERNEL_GUARD_ENTRIES)
            let frac = t - (table_index as f64);
            // Catmull-Rom cubic interpolation between `kernel[table_index]` (frac=0)
            // and `kernel[table_index+1]` (frac=1), with tangents derived from the
            // outer two points. Coefficients form factored via Horner:
            //   p(frac) = 0.5 * (2·kernel_0 + frac·(a + frac·(b + frac·c)))
            // where  a = kernel_1 - kernel_before
            //        b = 2·kernel_before - 5·kernel_0 + 4·kernel_1 - kernel_2
            //        c = 3·kernel_0 - 3·kernel_1 + kernel_2 - kernel_before
            // (precomputed per table_index in `ResampleTable`)
            let &[kernel_0, a, b, c] = table.at(table_index);
            let kern_val = 0.5 * (2.0 * kernel_0 + frac * (a + frac * (b + frac * c)));
            acc += src[k as usize - src_off] * kern_val;
            t += oversample;
        }
        acc
    };
    const CHUNK: usize = 16384;
    let n_chunks = (m1 - m0).div_ceil(CHUNK);
    let chunks = crate::parallel::map_frames(n_chunks, || (), |_, c| {
        (m0 + c * CHUNK..(m0 + (c + 1) * CHUNK).min(m1)).map(sample_at).collect::<Vec<f64>>()
    });
    chunks.concat()
}

/// compat stage 2: Boersma (1993) eq. 22 with depth N = precision (Praat
/// manual, "Sound: Resample": sinc interpolation "with a depth equal to
/// Precision"). For output position x with i0 = floor(x) and fraction_left = x - i0,
/// taps i0-N+1 ..= i0+N, weight sinc(d) * (0.5 + 0.5 cos(pi |d| / den)),
/// d = x - i, den = fraction_left + N for taps at or left of x and (1 - fraction_left) + N to
/// the right. Near the ends the depth shrinks so that no tap falls outside
/// the signal: depth 2 is a Catmull-Rom cubic, 1 linear, 0 the end sample
/// (black-box, scripts/compat/resample_blackbox.py, E1 and E5). Same rule
/// as the Python `_interpolate_eq22`, summed by `pitch::eq22_sum`.
fn interpolate_eq22(
    src: &[f64],
    src_off: usize,
    n_in: usize,
    m0: usize,
    m1: usize,
    depth: usize,
    axis: CompatAxis,
) -> Vec<f64> {
    let off = src_off as isize;
    let at = |i: isize| src[(i - off) as usize];
    let sample_at = |m: usize| -> f64 {
        let x = axis.position(m);
        let i0 = libm::floor(x) as isize;
        let fraction_left = x - i0 as f64;
        let usable_depth = (depth as isize).min(i0 + 1).min(n_in as isize - 1 - i0);
        if usable_depth <= 0 {
            return if x < 0.5 * n_in as f64 { at(0) } else { at(n_in as isize - 1) };
        }
        if usable_depth == 1 {
            return at(i0) * (1.0 - fraction_left) + at(i0 + 1) * fraction_left;
        }
        if usable_depth == 2 {
            let t = fraction_left;
            let t2 = t * t;
            let t3 = t2 * t;
            return 0.5
                * (at(i0 - 1) * (-t3 + 2.0 * t2 - t)
                    + at(i0) * (3.0 * t3 - 5.0 * t2 + 2.0)
                    + at(i0 + 1) * (-3.0 * t3 + 4.0 * t2 + t)
                    + at(i0 + 2) * (t3 - t2));
        }
        crate::pitch::eq22_sum(at, i0, fraction_left, usable_depth)
    };
    const CHUNK: usize = 16384;
    let n_chunks = (m1 - m0).div_ceil(CHUNK);
    let chunks = crate::parallel::map_frames(n_chunks, || (), |_, c| {
        (m0 + c * CHUNK..(m0 + (c + 1) * CHUNK).min(m1)).map(sample_at).collect::<Vec<f64>>()
    });
    chunks.concat()
}

/// The Gaussian that reproduces Praat's formant output (compat):
/// exp(-12 x^2) with x = (i - mid) / (mid + 1), mid = (n - 1) / 2, less its
/// value at x = 1, so the outermost samples keep a small weight (2026-12-17:
/// F1 within 1e-12 Hz of Praat; subtracting the value at the outermost
/// sample instead left 1e-5 Hz. `scripts/cleanroom/pitch_cc_frames` s85).
fn gaussian_window_compat(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0];
    }
    let mid = (n as f64 - 1.0) / 2.0;
    let edge = libm::exp(-12.0);
    (0..n)
        .map(|i| {
            let x = (i as f64 - mid) / (mid + 1.0);
            (libm::exp(-12.0 * x * x) - edge) / (1.0 - edge)
        })
        .collect()
}

// =============================================================================
// Main Formant Analysis Function
// =============================================================================

/// Compute formant tracks using Burg's LPC method.
///
/// This is the main entry point for formant analysis. It processes a sound
/// file and returns formant frequency and bandwidth tracks over time.
///
/// # Algorithm Steps
///
/// 1. **Resample** to 2 × max_formant_hz (ensures adequate frequency resolution)
/// 2. **Pre-emphasize** to compensate for natural spectral tilt
/// 3. **For each frame:**
///    - Extract samples centered at frame time
///    - Apply Gaussian window
///    - Compute LPC coefficients using Burg's algorithm
///    - Find polynomial roots via companion matrix eigenvalues
///    - Convert roots to frequencies and bandwidths
///    - Filter and sort formants
///
/// # Arguments
///
/// * `sound` - Input Sound object (must be mono)
/// * `time_step` - Time step between frames in seconds (0 = auto: 25% of window)
/// * `max_num_formants` - Maximum number of formants to track (typically 5)
/// * `max_formant_hz` - Maximum formant frequency to consider (e.g., 5000 Hz for a male speaker, 5500 Hz for a female speaker)
/// * `window_length` - Effective window length in seconds (actual = 2× this value)
/// * `pre_emphasis_from` - Pre-emphasis starts at this frequency (typically 50 Hz)
///
/// # Returns
///
/// A `Formant` object containing all analysis frames.
///
/// # Example
///
/// ```ignore
/// let formant = sound_to_formant_burg(&sound, 0.0, 5, 5500.0, 0.025, 50.0);
/// let f1_values = formant.formant_values(1); // Get F1 contour
/// ```
pub fn sound_to_formant_burg(
    sound: &Sound,
    time_step: f64,
    max_num_formants: usize,
    max_formant_hz: f64,
    window_length: f64,
    pre_emphasis_from: f64,
) -> Formant {
    sound_to_formant_burg_poles(
        sound,
        time_step,
        2 * max_num_formants,
        max_formant_hz,
        window_length,
        pre_emphasis_from,
    )
}

/// [`sound_to_formant_burg`] with the LPC order (number of poles) given
/// directly: Praat's "Maximum number of formants" may be any multiple of
/// 0.5, and the number of poles is twice it (Praat manual, Sound: To
/// Formant (burg)), so 5.5 formants is 11 poles. A frame reports at most
/// `n_poles / 2` (rounded down) formants.
pub fn sound_to_formant_burg_poles(
    sound: &Sound,
    time_step: f64,
    n_poles: usize,
    max_formant_hz: f64,
    window_length: f64,
    pre_emphasis_from: f64,
) -> Formant {
    sound_to_formant_burg_compat(
        sound, time_step, n_poles, max_formant_hz, window_length, pre_emphasis_from, false,
    )
}

/// [`sound_to_formant_burg_poles`] with the `compat = "praat"` switch.
///
/// `compat = false` is byte-identical to [`sound_to_formant_burg_poles`].
/// `compat = true` reproduces Praat's output (black-box against Praat
/// 6.1.38, see `docs/compat-findings.md`): the compat resampler (see
/// [`resample_compat`]);
/// frames placed on the resampled sound and its centered time axis, in the
/// arithmetic that reproduces Praat's frame times bit for bit; an even
/// window starting one sample after floor(position) - n / 2; the Gaussian
/// scaled by (mid + 1).
pub fn sound_to_formant_burg_compat(
    sound: &Sound,
    time_step: f64,
    n_poles: usize,
    max_formant_hz: f64,
    window_length: f64,
    pre_emphasis_from: f64,
    compat: bool,
) -> Formant {
    let max_num_formants = n_poles / 2;
    let original_samples = sound.samples();
    let original_rate = sound.sample_rate();
    let duration = sound.duration();

    // =========================================================================
    // Step 1: Resample to 2 × max_formant_hz
    // =========================================================================
    // The Nyquist frequency of the resampled signal will be max_formant_hz,
    // ensuring we can accurately represent formants up to that frequency.
    // Resample in either direction: Praat's output shows it resamples upward
    // too (black-box: on 8 kHz input with a 5500 Hz ceiling its result
    // equals analyzing at 11 kHz).
    let target_rate = 2.0 * max_formant_hz;
    let (samples, sample_rate) = if target_rate != original_rate {
        let resampled =
            resample_compat(original_samples.as_slice().unwrap(), original_rate, target_rate, compat);
        (resampled, target_rate)
    } else {
        (original_samples.to_vec(), original_rate)
    };

    // =========================================================================
    // Step 2: Pre-emphasis filter
    // =========================================================================
    // Pre-emphasis boosts high frequencies to compensate for:
    // - Natural -6dB/octave spectral tilt from lip radiation
    // - Better numerical conditioning for LPC
    //
    // Filter: x'[i] = x[i] - α × x[i-1]
    // where α = exp(-2π × F × Δt), F = pre_emphasis_from frequency
    // compat: time of sample 0 on the centered axis (see resample_compat)
    let resampled_first_time = (original_samples.len() as f64 / original_rate
        - (samples.len() as f64 - 1.0) / sample_rate)
        / 2.0;
    let dt = 1.0 / sample_rate;
    let dx = dt; // sample period (compat frame arithmetic)
    let alpha = libm::exp(-2.0 * std::f64::consts::PI * pre_emphasis_from * dt);

    let mut pre_emphasized = vec![0.0; samples.len()];
    if !samples.is_empty() {
        pre_emphasized[0] = samples[0];
        for i in 1..samples.len() {
            pre_emphasized[i] = samples[i] - alpha * samples[i - 1];
        }
    }

    // =========================================================================
    // Step 3: Window and frame parameters
    // =========================================================================
    // Per Praat documentation: "actual length is twice this value"
    // This means if window_length = 0.025s, the actual window is 0.050s
    let physical_window_duration = 2.0 * window_length;

    // Convert to samples, ensuring odd number for symmetric window.
    // compat: the whole samples that fit, floor (black-box against Praat
    // 6.1.38, 2026-12-10: F1 median 1e-5 Hz at ten window/ceiling pairs; a
    // rounded length gave 0.3 Hz whenever it was one sample longer).
    // Divided by the sample period, not multiplied by the rate: the two
    // differ when the length is a whole number of samples.
    let mut window_samples = if compat {
        libm::floor(physical_window_duration / dx) as usize
    } else {
        (physical_window_duration * sample_rate).round() as usize
    };
    if window_samples % 2 == 0 && !compat {
        window_samples += 1;
    }
    let half_window = window_samples / 2;

    // Time step: default is 25% of window length (4× overlap)
    let time_step = if time_step <= 0.0 {
        window_length / 4.0
    } else {
        time_step
    };

    // LPC order: 2 coefficients per formant (each formant is a complex
    // conjugate pair); an odd order adds one real pole.
    let lpc_order = n_poles;

    // Generate the Gaussian analysis window (computed once, reused for all frames)
    let window = if compat { gaussian_window_compat(window_samples) } else { gaussian_window(window_samples) };

    // =========================================================================
    // Step 4: Frame timing calculation
    // =========================================================================
    // Frames are centered within the signal, with equal margins at start and end.
    // n_frames = floor((duration - window_duration) / time_step) + 1
    // t1 = (duration - (n_frames - 1) × time_step) / 2
    let (n_frames, t1) = if compat {
        // Frames over the resampled sound; this arrangement reproduces
        // Praat's frame times bit for bit (70/70 dev files)
        let span = samples.len() as f64 * (1.0 / sample_rate);
        let n = ((span - physical_window_duration) / time_step).floor();
        let n = if n >= 0.0 { n as usize + 1 } else { 1 };
        let t1 = resampled_first_time + 0.5 * (samples.len() as f64 * dx - dx - (n - 1) as f64 * time_step);
        (n, t1)
    } else {
        let n = ((duration - physical_window_duration) / time_step).floor() as usize + 1;
        let n = n.max(1);
        (n, (duration - (n - 1) as f64 * time_step) / 2.0)
    };

    // =========================================================================
    // Step 5: Process each frame
    // =========================================================================
    // Frames are independent given the pre-emphasized signal and window, so
    // they run in parallel (order-preserving; bit-identical to a serial loop).
    let frames = crate::parallel::map_frames(n_frames, || (), |_, i| {
        // Frame center time
        let t = t1 + i as f64 * time_step;

        // -----------------------------------------------------------------
        // Extract frame samples from pre-emphasized signal
        // -----------------------------------------------------------------
        let start_sample = if compat {
            // Even window starting one sample after floor(position) - n / 2,
            // the position by division by dx, the form that reproduces
            // Praat's output (exact integer positions: every fourth frame at 68.75 samples)
            libm::floor((t - resampled_first_time) / dx) as isize - half_window as isize + 1
        } else {
            let center_sample = (t * sample_rate).round() as isize;
            center_sample - half_window as isize
        };
        let end_sample = start_sample + window_samples as isize;

        // Handle boundary cases (frames near start/end of signal)
        let mut frame_samples = vec![0.0; window_samples];
        if start_sample < 0 || end_sample > pre_emphasized.len() as isize {
            // Partial overlap with signal - copy available samples, pad rest with zeros
            let src_start = 0.max(start_sample) as usize;
            let src_end = (pre_emphasized.len() as isize).min(end_sample) as usize;
            let dst_start = (src_start as isize - start_sample) as usize;
            let dst_end = dst_start + (src_end - src_start);
            frame_samples[dst_start..dst_end].copy_from_slice(&pre_emphasized[src_start..src_end]);
        } else {
            // Full frame within signal bounds
            let start = start_sample as usize;
            let end = end_sample as usize;
            frame_samples.copy_from_slice(&pre_emphasized[start..end]);
        }

        // -----------------------------------------------------------------
        // Apply Gaussian window
        // -----------------------------------------------------------------
        let windowed: Vec<f64> = frame_samples
            .iter()
            .zip(window.iter())
            .map(|(&s, &w)| s * w)
            .collect();

        // -----------------------------------------------------------------
        // Compute LPC coefficients using Burg's algorithm
        // -----------------------------------------------------------------
        let lpc_coeffs = burg_lpc(&windowed, lpc_order);

        // -----------------------------------------------------------------
        // Find roots of LPC polynomial
        // -----------------------------------------------------------------
        // polish=true: refine roots with Newton-Raphson
        // reflect_unstable=true: ensure all roots are inside unit circle
        let roots = lpc_roots(&lpc_coeffs, true, true);

        // -----------------------------------------------------------------
        // Convert roots to formant frequencies and bandwidths
        // -----------------------------------------------------------------
        let formant_points = if roots.is_empty() {
            // Schur decomposition failed to converge — emit NaN formants
            (0..max_num_formants)
                .map(|_| FormantPoint::new(f64::NAN, f64::NAN))
                .collect()
        } else {
            // Filter out formants outside valid range (50 Hz to max_formant - 50 Hz)
            let mut pts = roots_to_formants(&roots, sample_rate, 50.0, max_formant_hz - 50.0);
            // Keep only the requested number of formants
            pts.truncate(max_num_formants);
            pts
        };

        FormantFrame::new(t, formant_points)
    });

    Formant::new(frames, time_step, max_formant_hz, max_num_formants)
}

/// Compute Burg-LPC formants for each ceiling in `maximum_formants`.
///
/// Equivalent to calling [`sound_to_formant_burg`] once per ceiling with all
/// other parameters fixed. Results are returned in the same order as the input
/// slice. On native targets, ceilings are processed in parallel via rayon; on
/// `wasm32` (no threads) a sequential fallback is used.
pub fn sound_to_formant_burg_multi(
    sound: &Sound,
    time_step: f64,
    max_num_formants: usize,
    maximum_formants: &[f64],
    window_length: f64,
    pre_emphasis_from: f64,
) -> Vec<Formant> {
    crate::parallel::map_frames(maximum_formants.len(), || (), |_, k| {
        sound_to_formant_burg(
            sound,
            time_step,
            max_num_formants,
            maximum_formants[k],
            window_length,
            pre_emphasis_from,
        )
    })
}

#[cfg(test)]
mod stage1_chunk_tests {
    use super::*;

    /// Deterministic speech-like test signal: a few partials below and near
    /// the cutoff plus low-level LCG noise, with silent stretches.
    fn signal(n: usize, sr: f64) -> Vec<f64> {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        (0..n)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e-3;
                let t = i as f64 / sr;
                let gate = if (i / 7000) % 3 == 2 { 0.0 } else { 1.0 };
                let tone = 0.3 * libm::sin(2.0 * std::f64::consts::PI * 220.0 * t)
                    + 0.1 * libm::sin(2.0 * std::f64::consts::PI * 1700.0 * t)
                    + 0.02 * libm::sin(2.0 * std::f64::consts::PI * 5400.0 * t);
                gate * tone + noise
            })
            .collect()
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    fn rs(x: &[f64], max_whole: usize, core: usize, overlap: usize) -> Vec<f64> {
        resample_two_stage_with(x, 16_000.0, 11_000.0, 50, max_whole, core, overlap, false)
    }

    /// Forced chunking (small blocks, ragged last block) gives the same
    /// length and stays close to the whole-signal FFT; longer overlap gets
    /// closer.
    #[test]
    fn chunked_matches_whole() {
        let x = signal(100_003, 16_000.0);
        let whole = rs(&x, usize::MAX, 0, 0);
        assert_eq!(whole, resample(&x, 16_000.0, 11_000.0));
        let short = rs(&x, 1, 8192, 256);
        let long = rs(&x, 1, 8192, 4096);
        assert_eq!(short.len(), whole.len());
        assert_eq!(long.len(), whole.len());
        let d_short = max_diff(&short, &whole);
        let d_long = max_diff(&long, &whole);
        eprintln!("chunked vs whole: overlap 256 {d_short:.2e}, overlap 4096 {d_long:.2e}");
        assert!(d_long < d_short, "{d_long} !< {d_short}");
        assert!(d_long < 1e-4, "{d_long}");
    }

    /// Block boundaries land on every output-position phase without a
    /// missing or duplicated output.
    #[test]
    fn chunked_lengths() {
        for n in [8191usize, 8192, 8193, 20_000, 33_333] {
            let x = signal(n, 16_000.0);
            for (old, new) in [(16_000.0, 11_000.0), (44_100.0, 16_000.0), (48_000.0, 11_025.0)] {
                let a = resample_two_stage_with(&x, old, new, 50, usize::MAX, 0, 0, false);
                let b = resample_two_stage_with(&x, old, new, 50, 1, 4096, 256, false);
                assert_eq!(a.len(), b.len(), "n {n} {old}->{new}");
            }
        }
    }
}
