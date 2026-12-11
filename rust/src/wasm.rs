//! WASM bindings for praatfan.
//!
//! This module provides JavaScript bindings for all acoustic analysis functions
//! using wasm-bindgen. It enables praatfan to run in web browsers and Node.js.
//!
//! # Usage from JavaScript
//!
//! ```javascript
//! import init, { Sound } from './pkg/praatfan_rust.js';
//!
//! await init();
//!
//! // Create from raw samples (Float64Array)
//! const samples = new Float64Array([...]);
//! const sound = new Sound(samples, 44100);
//!
//! // Analyze
//! const pitch = sound.to_pitch_ac(0, 75, 600);
//! const formant = sound.to_formant_burg(0, 5, 5500, 0.025, 50);
//!
//! // Get values as typed arrays
//! const f0Values = pitch.values();          // Float64Array
//! const f1Values = formant.formant_values(1); // Float64Array
//! ```
//!
//! # Building for WASM
//!
//! ```bash
//! # Install wasm-pack
//! cargo install wasm-pack
//!
//! # Build for web
//! wasm-pack build --target web --features wasm
//!
//! # Build for Node.js
//! wasm-pack build --target nodejs --features wasm
//! ```

use std::io::Cursor;
use wasm_bindgen::prelude::*;

use crate::sound::Sound as RustSound;
use crate::pitch::{FrameTiming, Pitch as RustPitch, PitchMethod};
use crate::formant::Formant as RustFormant;
use crate::intensity::Intensity as RustIntensity;
use crate::harmonicity::Harmonicity as RustHarmonicity;
use crate::spectrum::Spectrum as RustSpectrum;
use crate::spectrogram::Spectrogram as RustSpectrogram;

// ============================================================================
// Initialization
// ============================================================================

/// Initialize the WASM module.
///
/// This sets up panic hooks for better error messages in the browser console.
/// Call this once before using any other functions.
#[wasm_bindgen(start)]
pub fn init() {
    #[cfg(feature = "wasm")]
    console_error_panic_hook::set_once();
}

// ============================================================================
// Pipe protocol - one JSON request in, one JSON response out
// ============================================================================
//
// The JSON pipe protocol of `praatfan-open-pipe` (`crate::pipe`), for hosts
// that embed a bare JS engine (R's V8 package, Python's mini-racer) and talk
// to the engine in JSON rather than through the typed classes below. Only the
// audio transport differs from the binary's: the host hands over the file's
// bytes or decoded samples instead of a `wav_path` to open.

/// The crate version (the pipe response's `"version"`).
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// One pipe request against an audio file's bytes (Uint8Array).
///
/// Decoded exactly as the binary decodes the file from disk (every format it
/// reads, SPHERE included). `wav_path`, if present in the request, only names
/// the file: its extension is the format hint, its name appears in errors.
#[wasm_bindgen]
pub fn pipe_request_bytes(bytes: Vec<u8>, request_json: &str) -> String {
    crate::pipe::handle_request_bytes(bytes, request_json)
}

/// One pipe request against decoded mono samples (Float64Array) at
/// `sample_rate` Hz. The request must not carry `wav_path` or `channel`.
#[wasm_bindgen]
pub fn pipe_request_samples(samples: Vec<f64>, sample_rate: f64, request_json: &str) -> String {
    crate::pipe::handle_request_samples(samples, sample_rate, request_json)
}

// ============================================================================
// Sound - Main audio type for WASM
// ============================================================================

/// Parse WAV bytes into `(interleaved samples, sample_rate, n_channels)` using
/// hound, falling back to desphere for NIST SPHERE bytes hound can't read (e.g.
/// shorten-compressed SPHERE).
///
/// The fallback only fires on hound's error path, so ordinary WAV input is
/// unaffected. desphere is dependency-free and statically linked into the WASM
/// bundle, so this works fully client-side with nothing sent to a server. If
/// desphere also can't decode the bytes, the original hound error is surfaced.
fn read_audio_bytes(bytes: &[u8]) -> Result<(Vec<f64>, f64, usize), JsError> {
    match parse_wav(bytes) {
        Ok(decoded) => Ok(decoded),
        Err(primary_err) => match desphere::transcode(bytes) {
            Ok(wav) => parse_wav(&wav),
            Err(_) => Err(primary_err),
        },
    }
}

/// Decode WAV bytes to `(interleaved samples, sample_rate, n_channels)` via hound.
fn parse_wav(wav_bytes: &[u8]) -> Result<(Vec<f64>, f64, usize), JsError> {
    let reader = hound::WavReader::new(Cursor::new(wav_bytes))
        .map_err(|e| JsError::new(&format!("Failed to read WAV: {}", e)))?;

    let spec = reader.spec();
    let sample_rate = spec.sample_rate as f64;
    let n_channels = spec.channels as usize;

    let samples: Vec<f64> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .map(|s| s.map(|v| v as f64))
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|e| JsError::new(&format!("Failed to read samples: {}", e)))?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let max_val = (1i64 << (bits - 1)) as f64;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f64 / max_val))
                .collect::<Result<Vec<f64>, _>>()
                .map_err(|e| JsError::new(&format!("Failed to read samples: {}", e)))?
        }
    };

    Ok((samples, sample_rate, n_channels))
}

/// Audio samples with sample rate.
///
/// This is the main type for acoustic analysis in WASM. Create a Sound
/// from raw samples, then call analysis methods.
#[wasm_bindgen]
pub struct Sound {
    inner: RustSound,
}

#[wasm_bindgen]
impl Sound {
    /// Create a Sound from raw audio samples.
    ///
    /// # Arguments
    ///
    /// * `samples` - Audio samples as Float64Array, typically in range [-1, 1]
    /// * `sample_rate` - Sample rate in Hz (e.g., 44100, 48000)
    ///
    /// # Example (JavaScript)
    ///
    /// ```javascript
    /// const samples = new Float64Array(audioContext.length);
    /// const sound = new Sound(samples, 44100);
    /// ```
    #[wasm_bindgen(constructor)]
    pub fn new(samples: &[f64], sample_rate: f64) -> Sound {
        Sound {
            inner: RustSound::from_slice(samples, sample_rate),
        }
    }

    /// Create a Sound from WAV or NIST SPHERE file bytes.
    ///
    /// Reads mono WAV directly; NIST SPHERE (including shorten-compressed) is
    /// transcoded in-memory via the statically-linked desphere decoder. For
    /// multi-channel files, use `from_wav_channel()`.
    ///
    /// # Arguments
    ///
    /// * `wav_bytes` - WAV or `.sph` file contents as Uint8Array
    ///
    /// # Errors
    ///
    /// Throws if the file is not a supported audio file or has multiple channels.
    pub fn from_wav(wav_bytes: &[u8]) -> Result<Sound, JsError> {
        let (samples, sample_rate, n_channels) = read_audio_bytes(wav_bytes)?;

        if n_channels != 1 {
            return Err(JsError::new(&format!(
                "Audio must be mono. Got {} channels. Use from_wav_channel() for multi-channel files.",
                n_channels
            )));
        }

        Ok(Sound {
            inner: RustSound::from_slice(&samples, sample_rate),
        })
    }

    /// Create a Sound from a specific channel of a WAV or NIST SPHERE file.
    ///
    /// # Arguments
    ///
    /// * `wav_bytes` - WAV or `.sph` file contents as Uint8Array
    /// * `channel` - Channel index (0 = left, 1 = right, etc.)
    pub fn from_wav_channel(wav_bytes: &[u8], channel: usize) -> Result<Sound, JsError> {
        let (all_samples, sample_rate, n_channels) = read_audio_bytes(wav_bytes)?;

        if channel >= n_channels {
            return Err(JsError::new(&format!(
                "Channel {} does not exist. File has {} channels.",
                channel, n_channels
            )));
        }

        // Extract the specified channel
        let samples: Vec<f64> = all_samples
            .iter()
            .skip(channel)
            .step_by(n_channels)
            .copied()
            .collect();

        Ok(Sound {
            inner: RustSound::from_slice(&samples, sample_rate),
        })
    }

    /// Get the number of samples.
    pub fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }

    /// Get the sample rate in Hz.
    pub fn sample_rate(&self) -> f64 {
        self.inner.sample_rate()
    }

    /// Get the duration in seconds.
    pub fn duration(&self) -> f64 {
        self.inner.duration()
    }

    /// Get the audio samples as a Float64Array.
    pub fn samples(&self) -> Vec<f64> {
        self.inner.samples().to_vec()
    }

    // ========================================================================
    // Analysis methods - snake_case names to match Praat conventions
    // ========================================================================

    //
    // Every analysis below takes an optional trailing `compat` argument:
    // omitted, `undefined`, `null` or `"default"` gives this engine's own
    // values (unchanged from earlier versions); `"praat"` gets as close to
    // Praat's output as this engine can (docs/pipe-compat.md). Any other
    // string throws. It is the same switch as the pipe's top-level
    // `"compat"` key, so a typed call and a pipe request with the same
    // settings give the same numbers.

    /// Compute pitch (F0) contour using autocorrelation method.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds (0 = auto)
    /// * `pitch_floor` - Minimum pitch in Hz (e.g., 75)
    /// * `pitch_ceiling` - Maximum pitch in Hz (e.g., 600)
    /// * `compat` - Optional: `"praat"` or `"default"`
    pub fn to_pitch_ac(
        &self,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        compat: Option<String>,
    ) -> Result<Pitch, JsError> {
        let inner = if compat_flag(compat)? {
            pitch_compat(&self.inner, time_step, pitch_floor, pitch_ceiling, PitchMethod::Ac)
        } else {
            self.inner.to_pitch_ac(time_step, pitch_floor, pitch_ceiling)
        };
        Ok(Pitch { inner })
    }

    /// Compute pitch (F0) contour using cross-correlation method.
    ///
    /// Arguments as for `to_pitch_ac`.
    pub fn to_pitch_cc(
        &self,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        compat: Option<String>,
    ) -> Result<Pitch, JsError> {
        let inner = if compat_flag(compat)? {
            pitch_compat(&self.inner, time_step, pitch_floor, pitch_ceiling, PitchMethod::Cc)
        } else {
            self.inner.to_pitch_cc(time_step, pitch_floor, pitch_ceiling)
        };
        Ok(Pitch { inner })
    }

    /// Compute formants using Burg's LPC method.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds (0 = auto)
    /// * `max_num_formants` - Maximum number of formants (typically 5)
    /// * `max_formant_hz` - Maximum formant frequency (5000 for a male speaker, 5500 for a female speaker)
    /// * `window_length` - Window length in seconds (typically 0.025)
    /// * `pre_emphasis_from` - Pre-emphasis frequency in Hz (typically 50)
    /// * `compat` - Optional: `"praat"` or `"default"`
    pub fn to_formant_burg(
        &self,
        time_step: f64,
        max_num_formants: usize,
        max_formant_hz: f64,
        window_length: f64,
        pre_emphasis_from: f64,
        compat: Option<String>,
    ) -> Result<Formant, JsError> {
        let inner = if compat_flag(compat)? {
            crate::formant::sound_to_formant_burg_compat(
                &self.inner,
                time_step,
                2 * max_num_formants,
                max_formant_hz,
                window_length,
                pre_emphasis_from,
                true,
            )
        } else {
            self.inner.to_formant_burg(
                time_step,
                max_num_formants,
                max_formant_hz,
                window_length,
                pre_emphasis_from,
            )
        };
        Ok(Formant { inner })
    }

    /// Compute intensity contour.
    ///
    /// # Arguments
    ///
    /// * `min_pitch` - Minimum pitch in Hz (determines window size)
    /// * `time_step` - Time step in seconds (0 = auto)
    /// * `compat` - Optional: `"praat"` or `"default"`
    pub fn to_intensity(
        &self,
        min_pitch: f64,
        time_step: f64,
        compat: Option<String>,
    ) -> Result<Intensity, JsError> {
        let inner = if compat_flag(compat)? {
            crate::intensity::sound_to_intensity_compat(
                &self.inner, min_pitch, time_step, true, true,
            )
        } else {
            self.inner.to_intensity(min_pitch, time_step)
        };
        Ok(Intensity { inner })
    }

    /// Compute harmonicity (HNR) using autocorrelation method.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds
    /// * `min_pitch` - Minimum pitch in Hz
    /// * `silence_threshold` - Silence threshold (0-1)
    /// * `periods_per_window` - Number of periods per window (typically 4.5)
    /// * `compat` - Optional: `"praat"` or `"default"`
    pub fn to_harmonicity_ac(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        compat: Option<String>,
    ) -> Result<Harmonicity, JsError> {
        let inner = if compat_flag(compat)? {
            crate::harmonicity::sound_to_harmonicity_compat(
                &self.inner, PitchMethod::Ac, time_step, min_pitch,
                silence_threshold, periods_per_window, None, true,
            )
        } else {
            self.inner.to_harmonicity_ac(
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
            )
        };
        Ok(Harmonicity { inner })
    }

    /// Compute harmonicity (HNR) using cross-correlation method.
    ///
    /// Arguments as for `to_harmonicity_ac`.
    pub fn to_harmonicity_cc(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        compat: Option<String>,
    ) -> Result<Harmonicity, JsError> {
        let inner = if compat_flag(compat)? {
            crate::harmonicity::sound_to_harmonicity_compat(
                &self.inner, PitchMethod::Cc, time_step, min_pitch,
                silence_threshold, periods_per_window, None, true,
            )
        } else {
            self.inner.to_harmonicity_cc(
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
            )
        };
        Ok(Harmonicity { inner })
    }

    /// Return a new Sound resampled to `new_sample_rate` (Hz).
    ///
    /// Two-stage windowed-sinc resampler (the one formant analysis uses),
    /// in either direction; the same rate returns a copy.
    pub fn resample(&self, new_sample_rate: f64) -> Sound {
        Sound {
            inner: self.inner.resample(new_sample_rate),
        }
    }

    /// Compute spectrum (single-frame FFT).
    ///
    /// # Arguments
    ///
    /// * `fast` - If true, use power-of-2 FFT size for speed
    pub fn to_spectrum(&self, fast: bool) -> Spectrum {
        Spectrum {
            inner: self.inner.to_spectrum(fast),
        }
    }

    /// Compute spectrogram (time-frequency representation).
    ///
    /// # Arguments
    ///
    /// * `window_length` - Window length in seconds
    /// * `max_frequency` - Maximum frequency in Hz
    /// * `time_step` - Time step in seconds
    /// * `frequency_step` - Frequency step in Hz
    pub fn to_spectrogram(
        &self,
        window_length: f64,
        max_frequency: f64,
        time_step: f64,
        frequency_step: f64,
    ) -> Spectrogram {
        Spectrogram {
            inner: self.inner.to_spectrogram(
                window_length,
                max_frequency,
                time_step,
                frequency_step,
            ),
        }
    }
}

/// The optional `compat` argument of the typed analysis methods as a switch.
fn compat_flag(compat: Option<String>) -> Result<bool, JsError> {
    match compat.as_deref() {
        None | Some("default") => Ok(false),
        Some("praat") => Ok(true),
        Some(other) => Err(JsError::new(&format!(
            "unknown compat {:?} (expected \"default\" or \"praat\")",
            other
        ))),
    }
}

/// Pitch under `compat = "praat"`, with the settings the pipe uses when a
/// request names none (Praat's defaults).
fn pitch_compat(
    sound: &RustSound,
    time_step: f64,
    pitch_floor: f64,
    pitch_ceiling: f64,
    method: PitchMethod,
) -> RustPitch {
    let periods_per_window = match method {
        PitchMethod::Ac => 3.0,
        PitchMethod::Cc => 2.0,
    };
    crate::pitch::sound_to_pitch_internal_compat(
        sound, time_step, pitch_floor, pitch_ceiling, method,
        0.45, 0.03, 0.01, 0.35, 0.14,
        periods_per_window, FrameTiming::Centered, true, true,
        None, None, false, true,
    )
}


// ============================================================================
// Pitch - Pitch analysis result
// ============================================================================

/// Pitch (F0) analysis result.
#[wasm_bindgen]
pub struct Pitch {
    inner: RustPitch,
}

#[wasm_bindgen]
impl Pitch {
    /// Get the number of frames.
    pub fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    pub fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get the pitch floor in Hz.
    pub fn pitch_floor(&self) -> f64 {
        self.inner.pitch_floor()
    }

    /// Get the pitch ceiling in Hz.
    pub fn pitch_ceiling(&self) -> f64 {
        self.inner.pitch_ceiling()
    }

    /// Get F0 values for all frames.
    ///
    /// Returns Float64Array with F0 in Hz for voiced frames, NaN for unvoiced.
    pub fn values(&self) -> Vec<f64> {
        self.inner.values().iter().map(|&v| if v > 0.0 { v } else { f64::NAN }).collect()
    }

    /// Get time points for all frames.
    pub fn times(&self) -> Vec<f64> {
        self.inner.times().to_vec()
    }

    /// Get strength (correlation) values for all frames.
    pub fn strengths(&self) -> Vec<f64> {
        self.inner.strengths().to_vec()
    }

    /// Get per-frame raw autocorrelation peak strengths (range 0-1).
    ///
    /// Returns the maximum normalized autocorrelation value among all peaks
    /// in each frame, before any adjustments. Higher = stronger periodicity.
    /// Purely local and file-length independent.
    pub fn raw_ac_strengths(&self) -> Vec<f64> {
        self.inner.raw_ac_strengths().to_vec()
    }

    /// Get time at a specific frame index.
    pub fn get_time_from_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame].time
        } else {
            f64::NAN
        }
    }

    /// Get F0 at a specific frame index. Returns NaN for unvoiced frames.
    pub fn get_value_in_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            let freq = self.inner.frames()[frame].frequency();
            if freq > 0.0 { freq } else { f64::NAN }
        } else {
            f64::NAN
        }
    }
}

// ============================================================================
// Formant - Formant analysis result
// ============================================================================

/// Formant analysis result.
#[wasm_bindgen]
pub struct Formant {
    inner: RustFormant,
}

#[wasm_bindgen]
impl Formant {
    /// Get the number of frames.
    pub fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    pub fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get the maximum number of formants per frame.
    pub fn max_num_formants(&self) -> usize {
        self.inner.max_num_formants()
    }

    /// Get formant frequency values for a specific formant number (1=F1, 2=F2, etc.)
    pub fn formant_values(&self, formant_num: usize) -> Vec<f64> {
        self.inner.formant_values(formant_num).to_vec()
    }

    /// Get bandwidth values for a specific formant number.
    pub fn bandwidth_values(&self, formant_num: usize) -> Vec<f64> {
        self.inner.bandwidth_values(formant_num).to_vec()
    }

    /// Get time points for all frames.
    pub fn times(&self) -> Vec<f64> {
        self.inner.times().to_vec()
    }

    /// Get time at a specific frame index.
    pub fn get_time_from_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame].time
        } else {
            f64::NAN
        }
    }

    /// Get formant frequency at a specific frame and formant number.
    pub fn get_value_at_frame(&self, frame: usize, formant_num: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame]
                .get_formant(formant_num)
                .map(|f| f.frequency)
                .unwrap_or(f64::NAN)
        } else {
            f64::NAN
        }
    }

    /// Get bandwidth at a specific frame and formant number.
    pub fn get_bandwidth_at_frame(&self, frame: usize, formant_num: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.frames()[frame]
                .get_formant(formant_num)
                .map(|f| f.bandwidth)
                .unwrap_or(f64::NAN)
        } else {
            f64::NAN
        }
    }
}

// ============================================================================
// Intensity - Intensity analysis result
// ============================================================================

/// Intensity analysis result.
#[wasm_bindgen]
pub struct Intensity {
    inner: RustIntensity,
}

#[wasm_bindgen]
impl Intensity {
    /// Get the number of frames.
    pub fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    pub fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get intensity values for all frames in dB.
    pub fn values(&self) -> Vec<f64> {
        self.inner.values().to_vec()
    }

    /// Get time points for all frames.
    pub fn times(&self) -> Vec<f64> {
        self.inner.times().to_vec()
    }

    /// Get time at a specific frame index.
    pub fn get_time_from_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.times()[frame]
        } else {
            f64::NAN
        }
    }

    /// Get intensity at a specific frame index in dB.
    pub fn get_value_in_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.values()[frame]
        } else {
            f64::NAN
        }
    }

    /// Get the minimum intensity value in dB.
    pub fn get_minimum(&self) -> f64 {
        self.inner.values().iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Get the maximum intensity value in dB.
    pub fn get_maximum(&self) -> f64 {
        self.inner.values().iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Get the mean intensity value in dB.
    pub fn get_mean(&self) -> f64 {
        let values = self.inner.values();
        if values.is_empty() {
            f64::NAN
        } else {
            values.sum() / values.len() as f64
        }
    }
}

// ============================================================================
// Harmonicity - Harmonicity analysis result
// ============================================================================

/// Harmonicity (HNR) analysis result.
#[wasm_bindgen]
pub struct Harmonicity {
    inner: RustHarmonicity,
}

#[wasm_bindgen]
impl Harmonicity {
    /// Get the number of frames.
    pub fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    /// Get the time step between frames.
    pub fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get HNR values for all frames in dB.
    ///
    /// Two markers are not measurements: -200 for frames with no periodicity
    /// (silence, DC, unvoiced), and NaN where the correlation is not
    /// resolvable from 1. Filter with `Number.isFinite(v) && v > -200`.
    pub fn values(&self) -> Vec<f64> {
        self.inner.values().to_vec()
    }

    /// Get time points for all frames.
    pub fn times(&self) -> Vec<f64> {
        self.inner.times().to_vec()
    }

    /// Get time at a specific frame index.
    pub fn get_time_from_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.times()[frame]
        } else {
            f64::NAN
        }
    }

    /// Get HNR at a specific frame index in dB.
    pub fn get_value_in_frame(&self, frame: usize) -> f64 {
        if frame < self.inner.n_frames() {
            self.inner.values()[frame]
        } else {
            f64::NAN
        }
    }
}

// ============================================================================
// Spectrum - Spectrum analysis result
// ============================================================================

/// Spectrum (single-frame FFT) analysis result.
#[wasm_bindgen]
pub struct Spectrum {
    inner: RustSpectrum,
}

#[wasm_bindgen]
impl Spectrum {
    /// Get the number of frequency bins.
    pub fn n_bins(&self) -> usize {
        self.inner.n_bins()
    }

    /// Get the frequency resolution (bin width) in Hz.
    pub fn df(&self) -> f64 {
        self.inner.df()
    }

    /// Get the maximum frequency in Hz.
    pub fn max_frequency(&self) -> f64 {
        self.inner.f_max()
    }

    /// Get the real parts of the spectrum.
    pub fn real(&self) -> Vec<f64> {
        self.inner.real().to_vec()
    }

    /// Get the imaginary parts of the spectrum.
    pub fn imag(&self) -> Vec<f64> {
        self.inner.imag().to_vec()
    }

    /// Get frequency for a bin index.
    pub fn get_freq_from_bin(&self, bin: usize) -> f64 {
        self.inner.get_frequency(bin)
    }

    /// Get the center of gravity (spectral centroid) in Hz.
    pub fn get_center_of_gravity(&self, power: f64) -> f64 {
        self.inner.get_center_of_gravity(power)
    }

    /// Get the standard deviation (spectral spread) in Hz.
    pub fn get_standard_deviation(&self, power: f64) -> f64 {
        self.inner.get_standard_deviation(power)
    }

    /// Get the skewness of the spectrum.
    pub fn get_skewness(&self, power: f64) -> f64 {
        self.inner.get_skewness(power)
    }

    /// Get the kurtosis of the spectrum.
    pub fn get_kurtosis(&self, power: f64) -> f64 {
        self.inner.get_kurtosis(power)
    }

    /// Get the energy in a frequency band.
    pub fn get_band_energy(&self, f_min: f64, f_max: f64) -> f64 {
        self.inner.get_band_energy(f_min, f_max)
    }
}

// ============================================================================
// Spectrogram - Spectrogram analysis result
// ============================================================================

/// Spectrogram (time-frequency) analysis result.
#[wasm_bindgen]
pub struct Spectrogram {
    inner: RustSpectrogram,
}

#[wasm_bindgen]
impl Spectrogram {
    /// Get the number of time frames.
    pub fn n_times(&self) -> usize {
        self.inner.n_times()
    }

    /// Get the number of frequency bins.
    pub fn n_freqs(&self) -> usize {
        self.inner.n_freqs()
    }

    /// Get the time step between frames.
    pub fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    /// Get the frequency step between bins.
    pub fn freq_step(&self) -> f64 {
        self.inner.freq_step()
    }

    /// Get the minimum time in seconds.
    pub fn time_min(&self) -> f64 {
        self.inner.time_min()
    }

    /// Get the maximum time in seconds.
    pub fn time_max(&self) -> f64 {
        self.inner.time_max()
    }

    /// Get the minimum frequency in Hz.
    pub fn freq_min(&self) -> f64 {
        self.inner.freq_min()
    }

    /// Get the maximum frequency in Hz.
    pub fn freq_max(&self) -> f64 {
        self.inner.freq_max()
    }

    /// Get time points for all frames.
    pub fn times(&self) -> Vec<f64> {
        self.inner.times()
    }

    /// Get frequency points for all bins.
    pub fn frequencies(&self) -> Vec<f64> {
        self.inner.frequencies()
    }

    /// Get time at a specific frame index.
    pub fn get_time_from_frame(&self, frame: usize) -> f64 {
        self.inner.get_time_from_frame(frame)
    }

    /// Get frequency at a specific bin index.
    pub fn get_freq_from_bin(&self, bin: usize) -> f64 {
        self.inner.get_freq_from_bin(bin)
    }

    /// Get all power values as a flat array (row-major: freq × time).
    pub fn values(&self) -> Vec<f64> {
        self.inner.values().iter().copied().collect()
    }

    /// Get power value at a specific time frame and frequency bin.
    /// Returns NaN if indices are out of bounds.
    pub fn get_value_at(&self, time_frame: usize, freq_bin: usize) -> f64 {
        if time_frame >= self.inner.n_times() || freq_bin >= self.inner.n_freqs() {
            return f64::NAN;
        }
        self.inner.values()[[freq_bin, time_frame]]
    }
}
