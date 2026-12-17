//! Python bindings for praatfan_rust using PyO3.
//!
//! This module provides Python bindings that are compatible with parselmouth's API,
//! allowing praatfan_rust to be used as a drop-in replacement in many cases.
//!
//! # Usage from Python
//!
//! ```python
//! import praatfan_rust
//!
//! # Load from file
//! sound = praatfan_rust.Sound("audio.wav")
//!
//! # Or create from numpy array
//! import numpy as np
//! samples = np.array([...], dtype=np.float64)
//! sound = praatfan_rust.Sound(samples, sampling_frequency=44100)
//!
//! # Analyze
//! pitch = sound.to_pitch_ac(time_step=0, pitch_floor=75, pitch_ceiling=600)
//! formant = sound.to_formant_burg(time_step=0, max_number_of_formants=5,
//!                                  maximum_formant=5500, window_length=0.025,
//!                                  pre_emphasis_from=50)
//!
//! # Access values (parselmouth-compatible)
//! times = pitch.xs()
//! frequencies = pitch.selected_array['frequency']
//! f1_values = formant.to_array(1)  # F1 frequencies
//! ```
//!
//! # Building
//!
//! ```bash
//! # Install maturin
//! pip install maturin
//!
//! # Build and install
//! maturin develop --features python
//!
//! # Build wheel
//! maturin build --features python --release
//! ```

use std::path::PathBuf;

use numpy::{PyArray1, PyArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::formant::Formant as RustFormant;
use crate::harmonicity::Harmonicity as RustHarmonicity;
use crate::intensity::Intensity as RustIntensity;
use crate::pitch::{
    sound_to_pitch_internal, sound_to_pitch_internal_compat, FrameTiming, Pitch as RustPitch,
    PitchMethod,
};
use crate::sound::{Mp3Window, Sound as RustSound};
use crate::spectrogram::Spectrogram as RustSpectrogram;
use crate::spectrum::Spectrum as RustSpectrum;
use crate::speech_reference::{
    estimate_speech_reference as rust_estimate_speech_reference, resolve_reference_peak,
    SpeechReference as RustSpeechReference,
};

// ============================================================================
// Sound - Main audio type
// ============================================================================

/// Audio samples with sample rate.
///
/// This is the main type for acoustic analysis. Can be created from a file
/// path or from a numpy array of samples.
///
/// Examples
/// --------
/// >>> sound = praatfan.Sound("audio.wav")
/// >>> sound = praatfan.Sound(samples, sampling_frequency=44100)
#[pyclass(name = "Sound")]
pub struct PySound {
    inner: RustSound,
}


/// Emit the same `FutureWarning` the pure-Python implementation raises when
/// the AC method is asked to run below `AC_MIN_PERIODS_PER_WINDOW`, so both
/// backends warn identically. See `harmonicity::AC_MIN_PERIODS_PER_WINDOW`.
fn warn_if_ill_conditioned(py: Python<'_>, periods_per_window: f64) -> PyResult<()> {
    if !crate::harmonicity::ac_periods_per_window_is_ill_conditioned(periods_per_window) {
        return Ok(());
    }
    let msg = format!(
        "periods_per_window={periods_per_window:?} is below {min:.1} and the \
         autocorrelation method is ill-conditioned there: the longest lag \
         searched falls where the window's own autocorrelation has decayed to \
         (near) zero, so the normalized correlation is dominated by division \
         by a vanishing denominator and routinely exceeds 1. Frames whose \
         correlation exceeds 1 are reported as nan. Use periods_per_window >= \
         {min:.1} (Praat's standard value for this method is 4.5), or the \
         cross-correlation method, whose standard value is 1.0. This will \
         raise an error in a future release.",
        periods_per_window = periods_per_window,
        min = crate::harmonicity::AC_MIN_PERIODS_PER_WINDOW,
    );
    PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyFutureWarning>(), &std::ffi::CString::new(msg)?, 1)
}

/// The `gapless` argument (None, a bool or "praat") as an [`Mp3Window`].
fn mp3_window(py: Python<'_>, gapless: Option<PyObject>) -> PyResult<Mp3Window> {
    let Some(g) = gapless else { return Ok(Mp3Window::Trim) };
    if g.is_none(py) {
        return Ok(Mp3Window::Trim);
    }
    if let Ok(b) = g.extract::<bool>(py) {
        return Ok(if b { Mp3Window::Trim } else { Mp3Window::Keep });
    }
    match g.extract::<String>(py) {
        Ok(s) if s == "praat" => Ok(Mp3Window::Praat),
        _ => Err(PyValueError::new_err("gapless must be None, True, False or \"praat\"")),
    }
}

#[pymethods]
impl PySound {
    /// Create a Sound from a file path or numpy array.
    ///
    /// Parameters
    /// ----------
    /// path_or_samples : str or numpy.ndarray
    ///     Either a path to a WAV file, or a numpy array of samples
    /// sampling_frequency : float, optional
    ///     Sample rate in Hz (required if providing samples array)
    /// gapless : bool or "praat", optional
    ///     MP3 only: False keeps the encoder delay and padding; "praat"
    ///     cuts the sound to Praat's start and end; True or None (default)
    ///     trims them.
    #[new]
    #[pyo3(signature = (path_or_samples, sampling_frequency=None, gapless=None))]
    fn new(
        py: Python<'_>,
        path_or_samples: PyObject,
        sampling_frequency: Option<f64>,
        gapless: Option<PyObject>,
    ) -> PyResult<Self> {
        // Try to interpret as a path string first
        if let Ok(path_str) = path_or_samples.extract::<String>(py) {
            let path = PathBuf::from(&path_str);
            let loaded = match mp3_window(py, gapless)? {
                Mp3Window::Trim => RustSound::from_file(&path),
                w => RustSound::from_file_mp3(&path, None, w),
            };
            let sound = loaded.map_err(|e| {
                PyValueError::new_err(format!("Failed to load audio file: {}", e))
            })?;
            return Ok(PySound { inner: sound });
        }

        // Try to interpret as a numpy array
        if let Ok(arr) = path_or_samples.extract::<Bound<'_, PyArray1<f64>>>(py) {
            let sample_rate = sampling_frequency.ok_or_else(|| {
                PyValueError::new_err("sampling_frequency is required when providing samples array")
            })?;
            let samples: Vec<f64> = arr.to_vec()?;
            let sound = RustSound::from_slice(&samples, sample_rate);
            return Ok(PySound { inner: sound });
        }

        Err(PyValueError::new_err(
            "path_or_samples must be a file path string or numpy array",
        ))
    }

    /// Load a specific channel from a multi-channel audio file.
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path to the WAV file
    /// channel : int
    ///     Channel index (0 = left, 1 = right, etc.)
    ///
    /// Returns
    /// -------
    /// Sound
    /// gapless : bool, optional
    ///     As for the constructor.
    #[staticmethod]
    #[pyo3(signature = (path, channel, gapless=None))]
    fn from_file_channel(
        py: Python<'_>,
        path: &str,
        channel: usize,
        gapless: Option<PyObject>,
    ) -> PyResult<Self> {
        let loaded = match mp3_window(py, gapless)? {
            Mp3Window::Trim => RustSound::from_file_channel(path, channel),
            w => RustSound::from_file_mp3(path, Some(channel), w),
        };
        let sound = loaded.map_err(|e| {
            PyValueError::new_err(format!("Failed to load audio file: {}", e))
        })?;
        Ok(PySound { inner: sound })
    }

    /// Get the number of samples.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }

    /// Get the sample rate in Hz.
    #[getter]
    fn sampling_frequency(&self) -> f64 {
        self.inner.sample_rate()
    }

    /// Get the duration in seconds.
    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration()
    }

    /// Get the audio samples as a numpy array.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.samples().to_vec().to_pyarray(py)
    }

    /// Get time values for each sample.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let dt = self.inner.dx();
        let times: Vec<f64> = (0..self.inner.n_samples())
            .map(|i| (i as f64 + 0.5) * dt)
            .collect();
        times.to_pyarray(py)
    }

    /// Return a new Sound resampled to `sample_rate` (Hz).
    ///
    /// Uses the two-stage resampler (FFT brick-wall low-pass when downsampling, then Hann-windowed sinc interpolation), the one formant analysis uses.
    /// Resamples in either direction; the same rate returns a copy (until
    /// 0.1.14 a higher rate also returned a copy at the old rate).
    fn resample(&self, py: Python<'_>, sample_rate: f64) -> PySound {
        PySound {
            inner: py.allow_threads(|| self.inner.resample(sample_rate)),
        }
    }

    /// Extract a contiguous time window as a new Sound.
    ///
    /// Indices are rounded to the nearest sample and clamped to the sound's
    /// duration. Slicing is done in Rust — no numpy round-trip.
    ///
    /// Parameters
    /// ----------
    /// start_time : float
    ///     Window start in seconds.
    /// end_time : float
    ///     Window end in seconds.
    ///
    /// Returns
    /// -------
    /// Sound
    fn extract_part(&self, start_time: f64, end_time: f64) -> PySound {
        PySound {
            inner: self.inner.extract_part(start_time, end_time),
        }
    }

    // ========================================================================
    // Analysis methods - parselmouth-compatible names
    // ========================================================================

    /// Compute pitch contour using autocorrelation method.
    ///
    /// Parameters
    /// ----------
    /// time_step : float, optional
    ///     Time step in seconds (0 = auto, default)
    /// pitch_floor : float, optional
    ///     Minimum pitch in Hz (default: 75)
    /// pitch_ceiling : float, optional
    ///     Maximum pitch in Hz (default: 600)
    /// voicing_threshold, silence_threshold, octave_cost, octave_jump_cost,
    /// voiced_unvoiced_cost : float, optional
    ///     Boersma (1993) settings, as in to_pitch_cc.
    /// max_candidates : int or None, optional
    ///     Praat's "Max. number of candidates" (counts the unvoiced one;
    ///     at least 2). None (default) keeps praatfan's default.
    /// very_accurate : bool, optional
    ///     Praat's "Very accurate": AC uses a Gaussian window twice as long;
    ///     CC accepts it and ignores it (default: False).
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// Pitch
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        voicing_threshold=0.45,
        silence_threshold=0.03,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        max_candidates=None,
        very_accurate=false,
        compat=false,
    ))]
    fn to_pitch_ac(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        max_candidates: Option<usize>,
        very_accurate: bool,
        compat: bool,
    ) -> PyResult<PyPitch> {
        check_max_candidates(max_candidates)?;
        Ok(PyPitch {
            inner: py.allow_threads(|| sound_to_pitch_internal_compat(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                PitchMethod::Ac,
                voicing_threshold,
                silence_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                3.0,
                FrameTiming::Centered,
                true,
                true,
                None,
                max_candidates,
                very_accurate,
                compat,
            )),
        })
    }

    /// Compute pitch contour using cross-correlation method.
    ///
    /// Parameters
    /// ----------
    /// time_step : float, optional
    ///     Time step in seconds (0 = auto, default)
    /// pitch_floor : float, optional
    ///     Minimum pitch in Hz (default: 75)
    /// pitch_ceiling : float, optional
    ///     Maximum pitch in Hz (default: 600)
    /// voicing_threshold : float, optional
    ///     Voicing threshold (default: 0.45).
    /// silence_threshold : float, optional
    ///     Silence threshold (default: 0.03). Lower on files whose global
    ///     peak is dominated by a loud transient.
    /// octave_cost : float, optional
    ///     Octave cost (default: 0.01).
    /// octave_jump_cost : float, optional
    ///     Cost for octave jumps across frames (default: 0.35).
    /// voiced_unvoiced_cost : float, optional
    ///     Cost for voicing transitions (default: 0.14).
    /// max_candidates : int or None, optional
    ///     Praat's "Max. number of candidates" (counts the unvoiced one;
    ///     at least 2). None (default) keeps praatfan's default.
    /// very_accurate : bool, optional
    ///     Praat's "Very accurate": AC uses a Gaussian window twice as long;
    ///     CC accepts it and ignores it (default: False).
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// Pitch
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        voicing_threshold=0.45,
        silence_threshold=0.03,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        max_candidates=None,
        very_accurate=false,
        compat=false,
    ))]
    fn to_pitch_cc(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        max_candidates: Option<usize>,
        very_accurate: bool,
        compat: bool,
    ) -> PyResult<PyPitch> {
        check_max_candidates(max_candidates)?;
        Ok(PyPitch {
            inner: py.allow_threads(|| sound_to_pitch_internal_compat(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                PitchMethod::Cc,
                voicing_threshold,
                silence_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                2.0,
                FrameTiming::Centered,
                true,
                true,
                None,
                max_candidates,
                very_accurate,
                compat,
            )),
        })
    }

    /// Compute pitch (AC method) against a speech-scoped amplitude reference.
    ///
    /// Like to_pitch_ac, but the whole-file amplitude statistic
    /// (global_peak) is replaced by ``reference_peak``. With the default
    /// None, the reference is estimated internally via
    /// ``estimate_speech_reference`` — robust on long recordings where a
    /// single loud event would otherwise suppress voicing file-wide.
    /// The original to_pitch_ac is unchanged (Praat-parity behavior).
    ///
    /// Parameters
    /// ----------
    /// reference_peak : float or None, optional
    ///     Explicit amplitude reference (finite, > 0), or None (default)
    ///     to estimate it from the signal.
    /// (remaining parameters as in to_pitch_ac)
    ///
    /// Returns
    /// -------
    /// Pitch
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        voicing_threshold=0.45,
        silence_threshold=0.03,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        reference_peak=None,
    ))]
    fn to_pitch_ac_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyPitch> {
        let resolved = resolve_reference_peak(
            self.inner.samples().as_slice().unwrap(),
            self.inner.sample_rate(),
            reference_peak,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyPitch {
            inner: py.allow_threads(|| sound_to_pitch_internal(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                PitchMethod::Ac,
                voicing_threshold,
                silence_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                3.0,
                FrameTiming::Centered,
                true,
                true,
                resolved,
            )),
        })
    }

    /// Compute pitch (CC method) against a speech-scoped amplitude reference.
    ///
    /// See to_pitch_ac_referenced for semantics.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        voicing_threshold=0.45,
        silence_threshold=0.03,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        reference_peak=None,
    ))]
    fn to_pitch_cc_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyPitch> {
        let resolved = resolve_reference_peak(
            self.inner.samples().as_slice().unwrap(),
            self.inner.sample_rate(),
            reference_peak,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyPitch {
            inner: py.allow_threads(|| sound_to_pitch_internal(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                PitchMethod::Cc,
                voicing_threshold,
                silence_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                2.0,
                FrameTiming::Centered,
                true,
                true,
                resolved,
            )),
        })
    }

    /// Alias for to_pitch_ac (parselmouth compatibility).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        voicing_threshold=0.45,
        silence_threshold=0.03,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        max_candidates=None,
        very_accurate=false,
        compat=false,
    ))]
    fn to_pitch(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        max_candidates: Option<usize>,
        very_accurate: bool,
        compat: bool,
    ) -> PyResult<PyPitch> {
        self.to_pitch_ac(
            py,
            time_step,
            pitch_floor,
            pitch_ceiling,
            voicing_threshold,
            silence_threshold,
            octave_cost,
            octave_jump_cost,
            voiced_unvoiced_cost,
            max_candidates,
            very_accurate,
            compat,
        )
    }

    /// Compute formants using Burg's LPC method.
    ///
    /// Parameters
    /// ----------
    /// time_step : float, optional
    ///     Time step in seconds (0 = auto, default)
    /// max_number_of_formants : int, optional
    ///     Maximum number of formants (default: 5)
    /// maximum_formant : float, optional
    ///     Maximum formant frequency in Hz (default: 5500)
    /// window_length : float, optional
    ///     Window length in seconds (default: 0.025)
    /// pre_emphasis_from : float, optional
    ///     Pre-emphasis frequency in Hz (default: 50)
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// Formant
    #[pyo3(signature = (time_step=0.0, max_number_of_formants=5.0, maximum_formant=5500.0, window_length=0.025, pre_emphasis_from=50.0, compat=false))]
    fn to_formant_burg(
        &self,
        py: Python<'_>,
        time_step: f64,
        max_number_of_formants: f64,
        maximum_formant: f64,
        window_length: f64,
        pre_emphasis_from: f64,
        compat: bool,
    ) -> PyResult<PyFormant> {
        let n_poles = formant_poles(max_number_of_formants)?;
        Ok(PyFormant {
            inner: py.allow_threads(|| crate::formant::sound_to_formant_burg_compat(
                &self.inner,
                time_step,
                n_poles,
                maximum_formant,
                window_length,
                pre_emphasis_from,
                compat,
            )),
        })
    }

    /// Compute formants using Burg's LPC method for each ceiling in
    /// ``maximum_formants``.
    ///
    /// Equivalent to calling :meth:`to_formant_burg` once per ceiling with all
    /// other parameters fixed. Ceilings are processed in parallel (rayon) with
    /// the GIL released for the duration of the call. Returns a list of
    /// Formant objects in the same order as the input.
    ///
    /// Parameters
    /// ----------
    /// maximum_formants : list[float]
    ///     Maximum formant frequencies in Hz, one per output Formant.
    /// time_step : float, optional
    ///     Time step in seconds (0 = auto, default).
    /// max_number_of_formants : int, optional
    ///     Maximum number of formants (default: 5).
    /// window_length : float, optional
    ///     Window length in seconds (default: 0.025).
    /// pre_emphasis_from : float, optional
    ///     Pre-emphasis frequency in Hz (default: 50).
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// list[Formant]
    #[pyo3(signature = (maximum_formants, time_step=0.0, max_number_of_formants=5.0, window_length=0.025, pre_emphasis_from=50.0, compat=false))]
    fn to_formant_burg_multi(
        &self,
        py: Python<'_>,
        maximum_formants: Vec<f64>,
        time_step: f64,
        max_number_of_formants: f64,
        window_length: f64,
        pre_emphasis_from: f64,
        compat: bool,
    ) -> PyResult<Vec<PyFormant>> {
        let n_poles = formant_poles(max_number_of_formants)?;
        let formants = py.allow_threads(|| {
            crate::parallel::map_frames(maximum_formants.len(), || (), |_, k| {
                crate::formant::sound_to_formant_burg_compat(
                    &self.inner,
                    time_step,
                    n_poles,
                    maximum_formants[k],
                    window_length,
                    pre_emphasis_from,
                    compat,
                )
            })
        });
        Ok(formants
            .into_iter()
            .map(|inner| PyFormant { inner })
            .collect())
    }

    /// Compute intensity contour.
    ///
    /// Parameters
    /// ----------
    /// minimum_pitch : float, optional
    ///     Minimum pitch in Hz (default: 100)
    /// time_step : float, optional
    ///     Time step in seconds (0 = auto, default)
    /// subtract_mean : bool, optional
    ///     Praat's "Subtract mean": remove each frame's mean (default: True)
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// Intensity
    #[pyo3(signature = (minimum_pitch=100.0, time_step=0.0, subtract_mean=true, compat=false))]
    fn to_intensity(
        &self,
        py: Python<'_>,
        minimum_pitch: f64,
        time_step: f64,
        subtract_mean: bool,
        compat: bool,
    ) -> PyIntensity {
        PyIntensity {
            inner: py.allow_threads(|| {
                crate::intensity::sound_to_intensity_compat(
                    &self.inner,
                    minimum_pitch,
                    time_step,
                    subtract_mean,
                    compat,
                )
            }),
        }
    }

    /// Compute harmonicity (HNR) using autocorrelation method.
    ///
    /// Parameters
    /// ----------
    /// time_step : float, optional
    ///     Time step in seconds (default: 0.01)
    /// minimum_pitch : float, optional
    ///     Minimum pitch in Hz (default: 75)
    /// silence_threshold : float, optional
    ///     Silence threshold (default: 0.1)
    /// periods_per_window : float, optional
    ///     Number of periods per window (default: 4.5)
    /// compat : bool, optional
    ///     Praat compatibility (compat = "praat"): get as close to Praat's
    ///     own output as this engine can (docs/pipe-compat.md). Default False
    ///     keeps praatfan's values byte for byte.
    ///
    /// Returns
    /// -------
    /// Harmonicity
    #[pyo3(signature = (time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1, periods_per_window=4.5, compat=false))]
    fn to_harmonicity_ac(
        &self,
        py: Python<'_>,
        time_step: f64,
        minimum_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        compat: bool,
    ) -> PyResult<PyHarmonicity> {
        warn_if_ill_conditioned(py, periods_per_window)?;
        Ok(PyHarmonicity {
            inner: py.allow_threads(|| crate::harmonicity::sound_to_harmonicity_compat(
                &self.inner,
                PitchMethod::Ac,
                time_step,
                minimum_pitch,
                silence_threshold,
                periods_per_window,
                None,
                compat,
            )),
        })
    }

    /// Compute harmonicity (HNR) using cross-correlation method.
    ///
    /// Parameters as in to_harmonicity_ac (periods_per_window default: 1.0).
    #[pyo3(signature = (time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1, periods_per_window=1.0, compat=false))]
    fn to_harmonicity_cc(
        &self,
        py: Python<'_>,
        time_step: f64,
        minimum_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        compat: bool,
    ) -> PyHarmonicity {
        PyHarmonicity {
            inner: py.allow_threads(|| crate::harmonicity::sound_to_harmonicity_compat(
                &self.inner,
                PitchMethod::Cc,
                time_step,
                minimum_pitch,
                silence_threshold,
                periods_per_window,
                None,
                compat,
            )),
        }
    }

    /// Compute HNR (AC method) against a speech-scoped amplitude reference.
    ///
    /// Like to_harmonicity_ac, but the whole-file amplitude statistic is
    /// replaced by ``reference_peak`` (None = estimate internally via
    /// ``estimate_speech_reference``). See to_pitch_ac_referenced.
    #[pyo3(signature = (time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1, periods_per_window=4.5, reference_peak=None))]
    fn to_harmonicity_ac_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        minimum_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyHarmonicity> {
        warn_if_ill_conditioned(py, periods_per_window)?;
        let inner = py.allow_threads(|| self
            .inner
            .to_harmonicity_ac_referenced(
                time_step,
                minimum_pitch,
                silence_threshold,
                periods_per_window,
                reference_peak,
            ))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyHarmonicity { inner })
    }

    /// Compute HNR (CC method) against a speech-scoped amplitude reference.
    ///
    /// See to_harmonicity_ac_referenced for semantics.
    #[pyo3(signature = (time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1, periods_per_window=1.0, reference_peak=None))]
    fn to_harmonicity_cc_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        minimum_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyHarmonicity> {
        let inner = py.allow_threads(|| self
            .inner
            .to_harmonicity_cc_referenced(
                time_step,
                minimum_pitch,
                silence_threshold,
                periods_per_window,
                reference_peak,
            ))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyHarmonicity { inner })
    }

    /// Alias for to_harmonicity_ac (parselmouth compatibility).
    #[pyo3(signature = (time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1, periods_per_window=4.5, compat=false))]
    fn to_harmonicity(
        &self,
        py: Python<'_>,
        time_step: f64,
        minimum_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        compat: bool,
    ) -> PyResult<PyHarmonicity> {
        self.to_harmonicity_ac(py, time_step, minimum_pitch, silence_threshold, periods_per_window, compat)
    }

    /// Compute spectrum (single-frame FFT).
    ///
    /// Parameters
    /// ----------
    /// fast : bool, optional
    ///     Use power-of-2 FFT size (default: True)
    ///
    /// Returns
    /// -------
    /// Spectrum
    #[pyo3(signature = (fast=true))]
    fn to_spectrum(&self, fast: bool) -> PySpectrum {
        PySpectrum {
            inner: self.inner.to_spectrum(fast),
        }
    }

    /// Compute spectrogram.
    ///
    /// Parameters
    /// ----------
    /// window_length : float, optional
    ///     Window length in seconds (default: 0.005)
    /// maximum_frequency : float, optional
    ///     Maximum frequency in Hz (default: 5000)
    /// time_step : float, optional
    ///     Time step in seconds (default: 0.002)
    /// frequency_step : float, optional
    ///     Frequency step in Hz (default: 20)
    ///
    /// Returns
    /// -------
    /// Spectrogram
    #[pyo3(signature = (window_length=0.005, maximum_frequency=5000.0, time_step=0.002, frequency_step=20.0))]
    fn to_spectrogram(
        &self,
        py: Python<'_>,
        window_length: f64,
        maximum_frequency: f64,
        time_step: f64,
        frequency_step: f64,
    ) -> PySpectrogram {
        PySpectrogram {
            inner: py.allow_threads(|| self.inner.to_spectrogram(
                window_length,
                maximum_frequency,
                time_step,
                frequency_step,
            )),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Sound({} samples, {} Hz, {:.3}s)",
            self.inner.n_samples(),
            self.inner.sample_rate(),
            self.inner.duration()
        )
    }
}

// ============================================================================
// Pitch - Pitch analysis result
// ============================================================================

/// Pitch (F0) analysis result.
///
/// Contains fundamental frequency estimates for each time frame.
#[pyclass(name = "Pitch")]
pub struct PyPitch {
    inner: RustPitch,
}

#[pymethods]
impl PyPitch {
    /// Get the number of frames.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get time values for all frames.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_vec().to_pyarray(py)
    }

    /// Get F0 values for all frames.
    ///
    /// Returns NaN for unvoiced frames.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|&v| if v > 0.0 { v } else { f64::NAN })
            .collect();
        values.to_pyarray(py)
    }

    /// Get selected array (parselmouth compatibility).
    ///
    /// Returns a dict with 'frequency' and 'strength' keys.
    #[getter]
    fn selected_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        let frequencies: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|&v| if v > 0.0 { v } else { f64::NAN })
            .collect();
        let strengths: Vec<f64> = self.inner.strengths().to_vec();

        dict.set_item("frequency", frequencies.to_pyarray(py))?;
        dict.set_item("strength", strengths.to_pyarray(py))?;
        Ok(dict)
    }

    /// Get per-frame raw autocorrelation peak strengths (range 0-1).
    ///
    /// Returns the maximum normalized autocorrelation value among all peaks
    /// in each frame, before octave cost or Viterbi
    /// selection. Higher = stronger periodicity. Purely local and file-length
    /// independent.
    fn raw_ac_strengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.raw_ac_strengths().to_vec().to_pyarray(py)
    }

    /// Get pitch value at a specific time.
    ///
    /// Parameters
    /// ----------
    /// time : float
    ///     Time in seconds
    ///
    /// Returns
    /// -------
    /// float or None
    fn get_value_at_time(&self, time: f64) -> Option<f64> {
        self.inner.get_value_at_time(time, "linear")
    }

    /// Get pitch strength at a specific time.
    fn get_strength_at_time(&self, time: f64) -> Option<f64> {
        self.inner.get_strength_at_time(time, "linear")
    }

    /// Get value at a specific frame (0-indexed).
    fn get_value_in_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            let freq = self.inner.frames()[frame].frequency();
            if freq > 0.0 {
                freq
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        }
    }

    /// Convert to numpy array of F0 values.
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.values(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "Pitch({} frames, {:.3}s step, {:.0}-{:.0} Hz)",
            self.inner.n_frames(),
            self.inner.time_step(),
            self.inner.pitch_floor(),
            self.inner.pitch_ceiling()
        )
    }
}

// ============================================================================
// Formant - Formant analysis result
// ============================================================================

/// Formant analysis result.
///
/// Contains formant frequencies and bandwidths for each time frame.
#[pyclass(name = "Formant")]
pub struct PyFormant {
    inner: RustFormant,
}

#[pymethods]
impl PyFormant {
    /// Get the number of frames.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get time values for all frames.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_vec().to_pyarray(py)
    }

    /// Get formant values for a specific formant number.
    ///
    /// Parameters
    /// ----------
    /// formant_number : int
    ///     Formant number (1 = F1, 2 = F2, etc.)
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    fn to_array<'py>(&self, py: Python<'py>, formant_number: usize) -> Bound<'py, PyArray1<f64>> {
        self.inner.formant_values(formant_number).to_vec().to_pyarray(py)
    }

    /// Get bandwidth values for a specific formant number.
    fn to_bandwidth_array<'py>(
        &self,
        py: Python<'py>,
        formant_number: usize,
    ) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .bandwidth_values(formant_number)
            .to_vec()
            .to_pyarray(py)
    }

    /// Get formant value at a specific time.
    ///
    /// Parameters
    /// ----------
    /// formant_number : int
    ///     Formant number (1 = F1, 2 = F2, etc.)
    /// time : float
    ///     Time in seconds
    ///
    /// Returns
    /// -------
    /// float or None
    fn get_value_at_time(&self, formant_number: usize, time: f64) -> Option<f64> {
        self.inner.get_value_at_time(formant_number, time, "linear")
    }

    /// Get bandwidth at a specific time.
    fn get_bandwidth_at_time(&self, formant_number: usize, time: f64) -> Option<f64> {
        self.inner
            .get_bandwidth_at_time(formant_number, time, "linear")
    }

    /// Get formant value at a specific frame (0-indexed).
    fn get_value_in_frame(&self, formant_number: usize, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame]
                .get_formant(formant_number)
                .map(|f| f.frequency)
                .unwrap_or(f64::NAN)
        } else {
            f64::NAN
        }
    }

    /// Get bandwidth at a specific frame.
    fn get_bandwidth_in_frame(&self, formant_number: usize, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame]
                .get_formant(formant_number)
                .map(|f| f.bandwidth)
                .unwrap_or(f64::NAN)
        } else {
            f64::NAN
        }
    }

    /// Get the number of formants in a specific frame.
    fn get_number_of_formants(&self, frame: usize) -> usize {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame].n_formants()
        } else {
            0
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Formant({} frames, {:.3}s step, max {} formants)",
            self.inner.n_frames(),
            self.inner.time_step(),
            self.inner.max_num_formants()
        )
    }
}

// ============================================================================
// Intensity - Intensity analysis result
// ============================================================================

/// Intensity analysis result.
///
/// Contains RMS energy values in dB for each time frame.
#[pyclass(name = "Intensity")]
pub struct PyIntensity {
    inner: RustIntensity,
}

#[pymethods]
impl PyIntensity {
    /// Get the number of frames.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get time values for all frames.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_vec().to_pyarray(py)
    }

    /// Get intensity values in dB.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.values().to_vec().to_pyarray(py)
    }

    /// Convert to numpy array of intensity values.
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.values(py)
    }

    /// Get intensity value at a specific time.
    fn get_value_at_time(&self, time: f64) -> Option<f64> {
        self.inner
            .get_value_at_time(time, crate::intensity::Interpolation::Linear)
    }

    /// Get minimum intensity.
    fn get_minimum(&self) -> f64 {
        self.inner
            .values()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Get maximum intensity.
    fn get_maximum(&self) -> f64 {
        self.inner
            .values()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Get mean intensity.
    fn get_mean(&self) -> f64 {
        let values = self.inner.values();
        if values.is_empty() {
            f64::NAN
        } else {
            values.sum() / values.len() as f64
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Intensity({} frames, {:.3}s step)",
            self.inner.n_frames(),
            self.inner.time_step()
        )
    }
}

// ============================================================================
// Harmonicity - Harmonicity analysis result
// ============================================================================

/// Harmonicity (HNR) analysis result.
///
/// Contains harmonics-to-noise ratio values in dB for each time frame.
#[pyclass(name = "Harmonicity")]
pub struct PyHarmonicity {
    inner: RustHarmonicity,
}

#[pymethods]
impl PyHarmonicity {
    /// Get the number of frames.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get time values for all frames.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_vec().to_pyarray(py)
    }

    /// Get HNR values in dB.
    ///
    /// Returns -200 for unvoiced/silent frames.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.values().to_vec().to_pyarray(py)
    }

    /// Convert to numpy array of HNR values.
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.values(py)
    }

    /// Get HNR value at a specific time.
    fn get_value_at_time(&self, time: f64) -> Option<f64> {
        self.inner
            .get_value_at_time(time, crate::harmonicity::HarmonicityInterpolation::Linear)
    }

    fn __repr__(&self) -> String {
        format!(
            "Harmonicity({} frames, {:.3}s step)",
            self.inner.n_frames(),
            self.inner.time_step()
        )
    }
}

// ============================================================================
// Spectrum - Spectrum analysis result
// ============================================================================

/// Spectrum (single-frame FFT) analysis result.
#[pyclass(name = "Spectrum")]
pub struct PySpectrum {
    inner: RustSpectrum,
}

#[pymethods]
impl PySpectrum {
    /// Get the number of frequency bins.
    #[getter]
    fn n_bins(&self) -> usize {
        self.inner.n_bins()
    }

    /// Get the frequency resolution in Hz.
    #[getter]
    fn df(&self) -> f64 {
        self.inner.df()
    }

    /// Get the maximum frequency in Hz.
    #[getter]
    fn maximum_frequency(&self) -> f64 {
        self.inner.f_max()
    }

    /// Get frequency values for all bins.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let freqs: Vec<f64> = (0..self.inner.n_bins())
            .map(|i| self.inner.get_frequency(i))
            .collect();
        freqs.to_pyarray(py)
    }

    /// Get real parts of the spectrum.
    fn real<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.real().to_vec().to_pyarray(py)
    }

    /// Get imaginary parts of the spectrum.
    fn imag<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.imag().to_vec().to_pyarray(py)
    }

    /// Get center of gravity (spectral centroid).
    #[pyo3(signature = (power=2.0))]
    fn get_centre_of_gravity(&self, power: f64) -> f64 {
        self.inner.get_center_of_gravity(power)
    }

    /// Alias for get_centre_of_gravity (American spelling).
    #[pyo3(signature = (power=2.0))]
    fn get_center_of_gravity(&self, power: f64) -> f64 {
        self.inner.get_center_of_gravity(power)
    }

    /// Get standard deviation.
    #[pyo3(signature = (power=2.0))]
    fn get_standard_deviation(&self, power: f64) -> f64 {
        self.inner.get_standard_deviation(power)
    }

    /// Get skewness.
    #[pyo3(signature = (power=2.0))]
    fn get_skewness(&self, power: f64) -> f64 {
        self.inner.get_skewness(power)
    }

    /// Get kurtosis.
    #[pyo3(signature = (power=2.0))]
    fn get_kurtosis(&self, power: f64) -> f64 {
        self.inner.get_kurtosis(power)
    }

    /// Get band energy.
    #[pyo3(signature = (band_floor=0.0, band_ceiling=0.0, compat=false))]
    fn get_band_energy(&self, band_floor: f64, band_ceiling: f64, compat: bool) -> f64 {
        self.inner.get_band_energy_compat(band_floor, band_ceiling, compat)
    }

    fn __repr__(&self) -> String {
        format!(
            "Spectrum({} bins, {:.1} Hz resolution, 0-{:.0} Hz)",
            self.inner.n_bins(),
            self.inner.df(),
            self.inner.f_max()
        )
    }
}

// ============================================================================
// Spectrogram - Spectrogram analysis result
// ============================================================================

/// Spectrogram (time-frequency) analysis result.
#[pyclass(name = "Spectrogram")]
pub struct PySpectrogram {
    inner: RustSpectrogram,
}

#[pymethods]
impl PySpectrogram {
    /// Get the number of time frames.
    #[getter]
    fn n_times(&self) -> usize {
        self.inner.n_times()
    }

    /// Get the number of frequency bins.
    #[getter]
    fn n_freqs(&self) -> usize {
        self.inner.n_freqs()
    }

    /// Get the time step.
    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get the frequency step.
    #[getter]
    fn frequency_step(&self) -> f64 {
        self.inner.freq_step()
    }

    /// Get time values for all frames.
    fn xs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_pyarray(py)
    }

    /// Get frequency values for all bins.
    fn ys<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.frequencies().to_pyarray(py)
    }

    /// Get all power values as a 1D array (row-major: freq × time).
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self.inner.values().iter().copied().collect();
        values.to_pyarray(py)
    }

    /// Get power value at a specific time and frequency using bilinear interpolation.
    fn get_power_at(&self, time: f64, frequency: f64) -> f64 {
        let first_frame_time = self.inner.get_time_from_frame(0);
        let n_times = self.inner.n_times();
        let n_freqs = self.inner.n_freqs();

        if n_times == 0 || n_freqs == 0 {
            return f64::NAN;
        }

        // Continuous indices
        let t_cont = (time - first_frame_time) / self.inner.time_step();
        let f_cont = (frequency - self.inner.freq_min()) / self.inner.freq_step();

        // Integer indices and fractions
        let t_lo = t_cont.floor() as isize;
        let f_lo = f_cont.floor() as isize;
        let t_frac = t_cont - t_lo as f64;
        let f_frac = f_cont - f_lo as f64;

        // Clamp to valid range
        let t_lo = t_lo.max(0).min(n_times as isize - 2) as usize;
        let t_hi = t_lo + 1;
        let f_lo = f_lo.max(0).min(n_freqs as isize - 2) as usize;
        let f_hi = f_lo + 1;

        let values = self.inner.values();
        let v00 = values[[f_lo, t_lo]];
        let v01 = values[[f_lo, t_hi]];
        let v10 = values[[f_hi, t_lo]];
        let v11 = values[[f_hi, t_hi]];

        // Bilinear interpolation
        let v0 = v00 * (1.0 - t_frac) + v01 * t_frac;
        let v1 = v10 * (1.0 - t_frac) + v11 * t_frac;
        v0 * (1.0 - f_frac) + v1 * f_frac
    }

    fn __repr__(&self) -> String {
        format!(
            "Spectrogram({} times × {} freqs, {:.3}s step, 0-{:.0} Hz)",
            self.inner.n_times(),
            self.inner.n_freqs(),
            self.inner.time_step(),
            self.inner.freq_max()
        )
    }
}

// ============================================================================
// SpeechReference - speech-scoped amplitude reference (estimator result)
// ============================================================================

/// Result of estimate_speech_reference().
///
/// Attributes
/// ----------
/// speech_mask : numpy.ndarray of bool
///     Per-frame "this looks like speech" flags (hop grid).
/// frame_times : numpy.ndarray of float
///     Per-frame center times in seconds.
/// mean : float
///     Median per-frame mean over speech frames (DC reference).
/// std : float
///     Median per-frame RMS over speech frames (the z-norm scale).
/// reference_peak : float
///     The norming standard (75th-percentile of per-frame peak |x| over
///     speech frames by default). 0.0 for an all-zero signal.
/// speech_fraction : float
///     Fraction of frames in the speech mask.
#[pyclass(name = "SpeechReference")]
pub struct PySpeechReference {
    inner: RustSpeechReference,
}

#[pymethods]
impl PySpeechReference {
    #[getter]
    fn speech_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.inner.speech_mask.clone().to_pyarray(py)
    }

    #[getter]
    fn frame_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.frame_times.clone().to_pyarray(py)
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[getter]
    fn std(&self) -> f64 {
        self.inner.std
    }

    #[getter]
    fn reference_peak(&self) -> f64 {
        self.inner.reference_peak
    }

    #[getter]
    fn speech_fraction(&self) -> f64 {
        self.inner.speech_fraction
    }

    fn __repr__(&self) -> String {
        format!(
            "SpeechReference({} frames, {} speech, reference_peak={:.6})",
            self.inner.speech_mask.len(),
            self.inner.speech_mask.iter().filter(|&&m| m).count(),
            self.inner.reference_peak
        )
    }
}

/// Estimate a speech-scoped amplitude reference for normalization.
///
/// Pure function, no analysis side effects. Run once per recording; the
/// result is shared across pitch, HNR, and downstream normalization.
/// See DECISIONS-speech-reference-normalization.md for the normative
/// algorithm (shared across the praatfan package family).
///
/// Parameters
/// ----------
/// samples : numpy.ndarray of float64
///     Mono audio samples.
/// sample_rate : float
///     Sample rate in Hz.
/// frame_s, hop_s, speech_floor_db, reference_percentile : float, optional
///     Estimator parameters (defaults 0.05, 0.01, 30.0, 75.0).
///
/// Returns
/// -------
/// SpeechReference
#[pyfunction]
#[pyo3(signature = (samples, sample_rate, *, frame_s=0.05, hop_s=0.01, speech_floor_db=30.0, reference_percentile=75.0))]
fn estimate_speech_reference(
    samples: &Bound<'_, PyArray1<f64>>,
    sample_rate: f64,
    frame_s: f64,
    hop_s: f64,
    speech_floor_db: f64,
    reference_percentile: f64,
) -> PyResult<PySpeechReference> {
    let s = samples.readonly();
    let inner = rust_estimate_speech_reference(
        s.as_slice()?,
        sample_rate,
        frame_s,
        hop_s,
        speech_floor_db,
        reference_percentile,
    );
    Ok(PySpeechReference { inner })
}

// ============================================================================
// Test-only smallft FFT bindings
// ============================================================================
//
// Exposed so the vendored real-FFT can be validated against numpy.fft.rfft
// before being wired into any production code path. Output layout matches
// FFTPACK's packed real format:
//   [DC, Re_1, Im_1, Re_2, Im_2, ..., Re_{N/2-1}, Im_{N/2-1}, Nyquist]   (N even)
//   [DC, Re_1, Im_1, ..., Re_{(N-1)/2}, Im_{(N-1)/2}]                    (N odd)

/// Forward real-to-packed FFT via vendored smallft. Returns N values.
#[pyfunction]
fn smallft_forward<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = samples.readonly();
    let mut buf: Vec<f64> = s.as_slice()?.to_vec();
    let n = buf.len();
    let mut lookup = crate::smallft::DrftLookup::new(n);
    lookup.spx_drft_forward(&mut buf);
    Ok(buf.to_pyarray(py))
}

/// Backward (unscaled) packed-to-real FFT via vendored smallft. Caller
/// divides by N to invert `smallft_forward`.
#[pyfunction]
fn smallft_backward<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = packed.readonly();
    let mut buf: Vec<f64> = s.as_slice()?.to_vec();
    let n = buf.len();
    let mut lookup = crate::smallft::DrftLookup::new(n);
    lookup.spx_drft_backward(&mut buf);
    Ok(buf.to_pyarray(py))
}

// ============================================================================
// Module definition
// ============================================================================

/// praatfan_rust - Clean-room reimplementation of Praat's acoustic analysis algorithms.
///
/// This module provides Python bindings compatible with parselmouth's API.
#[pymodule]
fn praatfan_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySound>()?;
    m.add_class::<PyPitch>()?;
    m.add_class::<PyFormant>()?;
    m.add_class::<PyIntensity>()?;
    m.add_class::<PyHarmonicity>()?;
    m.add_class::<PySpectrum>()?;
    m.add_class::<PySpectrogram>()?;
    m.add_class::<PySpeechReference>()?;

    // Speech-referenced normalization estimator
    m.add_function(wrap_pyfunction!(estimate_speech_reference, m)?)?;

    // Test-only smallft bindings
    m.add_function(wrap_pyfunction!(smallft_forward, m)?)?;
    m.add_function(wrap_pyfunction!(smallft_backward, m)?)?;

    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}

/// Poles for Praat's "Max. number of formants": any multiple of 0.5, as in
/// the pipe (`max_num_formants`).
fn formant_poles(max_number_of_formants: f64) -> PyResult<usize> {
    let poles = 2.0 * max_number_of_formants;
    if !poles.is_finite() || poles < 2.0 || poles != poles.trunc() || poles > 1000.0 {
        return Err(PyValueError::new_err(format!(
            "max_number_of_formants must be a multiple of 0.5 between 1 and 500, got {}",
            max_number_of_formants
        )));
    }
    Ok(poles as usize)
}

fn check_max_candidates(max_candidates: Option<usize>) -> PyResult<()> {
    match max_candidates {
        Some(n) if n < 2 => Err(PyValueError::new_err(format!(
            "max_candidates must be at least 2 (it counts the unvoiced candidate), got {}",
            n
        ))),
        _ => Ok(()),
    }
}
