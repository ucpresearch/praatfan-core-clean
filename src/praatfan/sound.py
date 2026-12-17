"""
Sound - Audio samples with sample rate.

This module provides the Sound class, which is the foundation type for all
acoustic analysis in praatfan. A Sound object holds audio samples and sample
rate, and provides methods to compute various acoustic analyses.

Design Principles:
------------------
1. Mono only: Multi-channel audio is not supported. Use from_file_channel()
   to select a specific channel from multi-channel files.

2. Float64 samples: Audio is stored as 64-bit floating point, normalized
   to the range [-1, 1] for PCM formats.

3. Lazy imports: Analysis modules (pitch, formant, etc.) are imported only
   when the corresponding method is called. This keeps the base Sound class
   lightweight.

4. Praat-compatible timing: The x1 property gives the time of the first
   sample center (0.5 * dx), matching Praat's convention.

Supported Audio Formats:
------------------------
Via soundfile/libsndfile:
  - WAV (PCM 8/16/24/32-bit, 32/64-bit float, u-law, a-law)
  - FLAC (Free Lossless Audio Codec)
  - MP3 (requires libsndfile 1.1.0+)
  - OGG Vorbis
  - AIFF, AU, CAF, and many others

Usage:
------
    from praatfan import Sound

    # Load from file
    sound = Sound.from_file("audio.wav")

    # Or from numpy array
    import numpy as np
    samples = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
    sound = Sound(samples, sample_rate=16000)

    # Analyze
    pitch = sound.to_pitch()
    formant = sound.to_formant_burg()
    intensity = sound.to_intensity()

    # Per-window spectral features
    spectrum = sound.get_spectrum_at_time(0.5)
    moments = sound.get_spectral_moments_at_times(times)
"""

import numpy as np

from ._rounding import rhalf
from pathlib import Path
from typing import Optional, Union


class Sound:
    """
    Represents audio samples with sample rate.

    Attributes:
        samples: 1D numpy array of audio samples (mono only)
        sample_rate: Sample rate in Hz

    Properties:
        duration: Total duration in seconds
        n_samples: Number of samples
        dx: Sample period (1 / sample_rate)
        x1: Time of first sample (0.5 * dx, centered on first sample)
    """

    def __init__(self, samples: np.ndarray, sample_rate: float):
        """
        Create a Sound from samples and sample rate.

        Args:
            samples: 1D numpy array of audio samples
            sample_rate: Sample rate in Hz

        Raises:
            ValueError: If samples is not 1D (mono only supported)
        """
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 1:
            raise ValueError("Only mono audio supported. Got shape: {}".format(samples.shape))

        self._samples = samples
        self._sample_rate = float(sample_rate)

    @staticmethod
    def _read_audio(path: Union[str, Path]):
        """
        Read an audio file to ``(data, sample_rate)`` via soundfile/libsndfile,
        falling back to the optional ``desphere`` package for NIST SPHERE files
        that libsndfile cannot decode.

        libsndfile already reads *some* SPHERE files natively (uncompressed PCM
        with a NIST header); those go through soundfile unchanged. Only when
        soundfile raises — e.g. shorten-compressed SPHERE, the main gap — do we
        transcode the file to in-memory WAV via ``desphere`` and re-read it.

        If ``desphere`` is not installed (it is an optional dependency, install
        with ``pip install praatfan[sphere]``) or the file is not a SPHERE file
        desphere can handle, the original soundfile error is re-raised.
        """
        import soundfile as sf

        try:
            return sf.read(path, dtype='float64')
        except Exception as primary_exc:
            wav_bytes = Sound._desphere_transcode(path, primary_exc)
            import io
            return sf.read(io.BytesIO(wav_bytes), dtype='float64')

    @staticmethod
    def _desphere_transcode(path: Union[str, Path], primary_exc: Exception) -> bytes:
        """
        Transcode a SPHERE file at ``path`` to WAV bytes using ``desphere``.

        Re-raises ``primary_exc`` (the original soundfile error) if desphere is
        unavailable or cannot decode the file, so non-SPHERE failures surface
        with their original, more informative message.
        """
        try:
            import desphere
        except ImportError:
            raise primary_exc

        try:
            return desphere.transcode_bytes(Path(path).read_bytes())
        except Exception:
            # Not a SPHERE file desphere can handle (or an unreadable path) —
            # surface the original soundfile error rather than desphere's.
            raise primary_exc

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Sound":
        """
        Load audio from a file.

        Supported formats (via soundfile/libsndfile):
            - WAV (PCM 8/16/24/32-bit, 32/64-bit float, u-law, a-law)
            - FLAC (Free Lossless Audio Codec)
            - MP3 (MPEG Audio Layer III) - requires libsndfile 1.1.0+
            - OGG Vorbis
            - AIFF, AU, CAF, and many others
            - NIST SPHERE: uncompressed via libsndfile; shorten-compressed and
              other codings via the optional `desphere` package (pip install
              praatfan[sphere]).

        Multi-channel files will raise an error - use from_file_channel() instead.

        Args:
            path: Path to audio file

        Returns:
            Sound object

        Raises:
            ValueError: If file has multiple channels
            RuntimeError: If file format is not supported
        """
        data, sample_rate = cls._read_audio(path)

        if data.ndim > 1:
            raise ValueError(
                f"Only mono audio supported. File has {data.shape[1]} channels. "
                "Use Sound.from_file_channel() to select a specific channel."
            )

        return cls(data, sample_rate)

    @classmethod
    def from_file_channel(cls, path: Union[str, Path], channel: int = 0) -> "Sound":
        """
        Load a specific channel from an audio file.

        Args:
            path: Path to audio file
            channel: Channel index (0-based)

        Returns:
            Sound object with the specified channel
        """
        data, sample_rate = cls._read_audio(path)

        if data.ndim == 1:
            if channel != 0:
                raise ValueError(f"File is mono, channel {channel} does not exist")
            return cls(data, sample_rate)

        if channel >= data.shape[1]:
            raise ValueError(f"Channel {channel} does not exist. File has {data.shape[1]} channels.")

        return cls(data[:, channel], sample_rate)

    @property
    def samples(self) -> np.ndarray:
        """Audio samples as 1D numpy array."""
        return self._samples

    @property
    def sample_rate(self) -> float:
        """Sample rate in Hz."""
        return self._sample_rate

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self._samples)

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return self.n_samples / self._sample_rate

    @property
    def dx(self) -> float:
        """Sample period (1 / sample_rate)."""
        return 1.0 / self._sample_rate

    @property
    def x1(self) -> float:
        """Time of first sample (centered on sample)."""
        return 0.5 * self.dx

    def __repr__(self) -> str:
        return f"Sound({self.n_samples} samples, {self.sample_rate} Hz, {self.duration:.3f}s)"

    # Analysis methods - to be implemented

    def to_spectrum(self, fast: bool = True) -> "Spectrum":
        """
        Compute the spectrum (single-frame FFT).

        Args:
            fast: If True, use power-of-2 FFT size for speed

        Returns:
            Spectrum object
        """
        from .spectrum import sound_to_spectrum
        return sound_to_spectrum(self, fast=fast)

    def to_intensity(self, min_pitch: float = 100.0, time_step: float = 0.0,
                     subtract_mean: bool = True, compat: bool = False) -> "Intensity":
        """
        Compute intensity contour.

        Args:
            min_pitch: Minimum pitch in Hz (determines window size)
            time_step: Time step in seconds (0 = auto)
            subtract_mean: Praat's "Subtract mean" (remove each frame's DC)
            compat: Praat compatibility (compat="praat"); False keeps
                praatfan's values byte for byte

        Returns:
            Intensity object
        """
        from .intensity import sound_to_intensity
        return sound_to_intensity(self, min_pitch=min_pitch, time_step=time_step,
                                  subtract_mean=subtract_mean, compat=compat)

    def to_pitch(
        self,
        time_step: float = 0.0,
        pitch_floor: float = 75.0,
        pitch_ceiling: float = 600.0,
        method: str = "ac",
        voicing_threshold: float = 0.45,
        silence_threshold: float = 0.03,
        octave_cost: float = 0.01,
        octave_jump_cost: float = 0.35,
        voiced_unvoiced_cost: float = 0.14,
        max_candidates: Optional[int] = None,
        very_accurate: bool = False,
        compat: bool = False,
    ) -> "Pitch":
        """
        Compute pitch (F0) contour.

        Args:
            time_step: Time step in seconds (0 = auto)
            pitch_floor: Minimum pitch in Hz
            pitch_ceiling: Maximum pitch in Hz
            method: Analysis method ("ac" for autocorrelation, "cc" for cross-correlation)
            voicing_threshold: Voicing threshold (Boersma 1993, default 0.45)
            silence_threshold: Silence threshold (Boersma 1993, default 0.03).
                Frames with local_peak/global_peak < 2*silence_threshold get
                an unvoiced bonus. Lower this on files with a loud transient
                that inflates the global peak (e.g., clicks, coughs).
            octave_cost: Octave cost (default 0.01)
            octave_jump_cost: Cost for octave jumps across frames (default 0.35)
            voiced_unvoiced_cost: Cost for voicing transitions (default 0.14)
            max_candidates: Praat's "Max. number of candidates" (counts the
                unvoiced one); None keeps praatfan's default
            very_accurate: Praat's "Very accurate" (AC: Gaussian window
                twice as long; CC: no effect by default, with
                compat the deeper interpolation of every candidate)
            compat: Praat compatibility (compat="praat"); False keeps
                praatfan's values byte for byte

        Returns:
            Pitch object
        """
        from .pitch import sound_to_pitch
        return sound_to_pitch(
            self,
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            method=method,
            voicing_threshold=voicing_threshold,
            silence_threshold=silence_threshold,
            octave_cost=octave_cost,
            octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            max_candidates=max_candidates,
            very_accurate=very_accurate,
            compat=compat,
        )

    def to_pitch_ac_referenced(
        self,
        time_step: float = 0.0,
        pitch_floor: float = 75.0,
        pitch_ceiling: float = 600.0,
        voicing_threshold: float = 0.45,
        silence_threshold: float = 0.03,
        octave_cost: float = 0.01,
        octave_jump_cost: float = 0.35,
        voiced_unvoiced_cost: float = 0.14,
        reference_peak: float = None,
    ) -> "Pitch":
        """
        Compute pitch (AC method) against a speech-scoped amplitude reference.

        Like to_pitch(method="ac"), but the whole-file amplitude statistic
        (global_peak) is replaced by *reference_peak*. With the default
        None, the reference is estimated internally via
        estimate_speech_reference() — robust on long recordings where a
        single loud event would otherwise suppress voicing file-wide.
        The original to_pitch() is unchanged.

        Args:
            reference_peak: Explicit amplitude reference (finite, > 0), or
                None to estimate it from the signal.
            (remaining args as in to_pitch)

        Returns:
            Pitch object
        """
        from .pitch import sound_to_pitch
        from .speech_reference import resolve_reference_peak
        ref = resolve_reference_peak(self._samples, self._sample_rate, reference_peak)
        return sound_to_pitch(
            self,
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            method="ac",
            voicing_threshold=voicing_threshold,
            silence_threshold=silence_threshold,
            octave_cost=octave_cost,
            octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            reference_peak=ref,
        )

    def to_pitch_cc_referenced(
        self,
        time_step: float = 0.0,
        pitch_floor: float = 75.0,
        pitch_ceiling: float = 600.0,
        voicing_threshold: float = 0.45,
        silence_threshold: float = 0.03,
        octave_cost: float = 0.01,
        octave_jump_cost: float = 0.35,
        voiced_unvoiced_cost: float = 0.14,
        reference_peak: float = None,
    ) -> "Pitch":
        """
        Compute pitch (CC method) against a speech-scoped amplitude reference.

        See to_pitch_ac_referenced for semantics.
        """
        from .pitch import sound_to_pitch
        from .speech_reference import resolve_reference_peak
        ref = resolve_reference_peak(self._samples, self._sample_rate, reference_peak)
        return sound_to_pitch(
            self,
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            method="cc",
            voicing_threshold=voicing_threshold,
            silence_threshold=silence_threshold,
            octave_cost=octave_cost,
            octave_jump_cost=octave_jump_cost,
            voiced_unvoiced_cost=voiced_unvoiced_cost,
            reference_peak=ref,
        )

    def to_harmonicity_ac(
        self,
        time_step: float = 0.01,
        min_pitch: float = 75.0,
        silence_threshold: float = 0.1,
        periods_per_window: float = 4.5,
        compat: bool = False,
    ) -> "Harmonicity":
        """
        Compute harmonicity (HNR) using autocorrelation method.

        Args:
            time_step: Time step in seconds
            min_pitch: Minimum pitch in Hz
            silence_threshold: Silence threshold (0-1)
            periods_per_window: Number of periods per window
            compat: Praat compatibility (compat="praat"); False keeps
                praatfan's values byte for byte

        Returns:
            Harmonicity object. Values are dB; -200 marks frames with no
            periodicity, nan marks frames whose correlation is not resolvable
            from 1. The AC methods warn (FutureWarning) below
            periods_per_window=3.0.
        """
        from .harmonicity import sound_to_harmonicity_ac
        return sound_to_harmonicity_ac(
            self, time_step=time_step, min_pitch=min_pitch,
            silence_threshold=silence_threshold, periods_per_window=periods_per_window,
            compat=compat,
        )

    def to_harmonicity_cc(
        self,
        time_step: float = 0.01,
        min_pitch: float = 75.0,
        silence_threshold: float = 0.1,
        periods_per_window: float = 1.0,
        compat: bool = False,
    ) -> "Harmonicity":
        """
        Compute harmonicity (HNR) using cross-correlation method.

        Args:
            time_step: Time step in seconds
            min_pitch: Minimum pitch in Hz
            silence_threshold: Silence threshold (0-1)
            periods_per_window: Number of periods per window
            compat: Praat compatibility (compat="praat"); False keeps
                praatfan's values byte for byte

        Returns:
            Harmonicity object. Values are dB; -200 marks frames with no
            periodicity, nan marks frames whose correlation is not resolvable
            from 1. The AC methods warn (FutureWarning) below
            periods_per_window=3.0.
        """
        from .harmonicity import sound_to_harmonicity_cc
        return sound_to_harmonicity_cc(
            self, time_step=time_step, min_pitch=min_pitch,
            silence_threshold=silence_threshold, periods_per_window=periods_per_window,
            compat=compat,
        )

    def to_harmonicity_ac_referenced(
        self,
        time_step: float = 0.01,
        min_pitch: float = 75.0,
        silence_threshold: float = 0.1,
        periods_per_window: float = 4.5,
        reference_peak: float = None,
    ) -> "Harmonicity":
        """
        Compute HNR (AC method) against a speech-scoped amplitude reference.

        Like to_harmonicity_ac, but the whole-file amplitude statistic is
        replaced by *reference_peak* (None = estimate internally via
        estimate_speech_reference()). See to_pitch_ac_referenced.
        """
        from .harmonicity import sound_to_harmonicity_ac
        from .speech_reference import resolve_reference_peak
        ref = resolve_reference_peak(self._samples, self._sample_rate, reference_peak)
        return sound_to_harmonicity_ac(
            self, time_step=time_step, min_pitch=min_pitch,
            silence_threshold=silence_threshold,
            periods_per_window=periods_per_window,
            reference_peak=ref,
        )

    def to_harmonicity_cc_referenced(
        self,
        time_step: float = 0.01,
        min_pitch: float = 75.0,
        silence_threshold: float = 0.1,
        periods_per_window: float = 1.0,
        reference_peak: float = None,
    ) -> "Harmonicity":
        """
        Compute HNR (CC method) against a speech-scoped amplitude reference.

        See to_harmonicity_ac_referenced for semantics.
        """
        from .harmonicity import sound_to_harmonicity_cc
        from .speech_reference import resolve_reference_peak
        ref = resolve_reference_peak(self._samples, self._sample_rate, reference_peak)
        return sound_to_harmonicity_cc(
            self, time_step=time_step, min_pitch=min_pitch,
            silence_threshold=silence_threshold,
            periods_per_window=periods_per_window,
            reference_peak=ref,
        )

    def to_formant_burg(
        self,
        time_step: float = 0.0,
        max_num_formants: float = 5,
        max_formant_hz: float = 5500.0,
        window_length: float = 0.025,
        pre_emphasis_from: float = 50.0,
        compat: bool = False,
    ) -> "Formant":
        """
        Compute formants using Burg's LPC method.

        Args:
            time_step: Time step in seconds (0 = auto: 25% of window)
            max_num_formants: Maximum number of formants (any multiple of 0.5;
                the LPC order is twice it)
            max_formant_hz: Maximum formant frequency in Hz
            window_length: Window length in seconds (actual = 2x this value)
            pre_emphasis_from: Pre-emphasis from frequency in Hz
            compat: Praat compatibility (compat="praat"); False keeps
                praatfan's values byte for byte

        Returns:
            Formant object
        """
        from .formant import sound_to_formant_burg
        return sound_to_formant_burg(
            self, time_step=time_step, max_num_formants=max_num_formants,
            max_formant_hz=max_formant_hz, window_length=window_length,
            pre_emphasis_from=pre_emphasis_from, compat=compat,
        )

    def to_spectrogram(
        self,
        window_length: float = 0.005,
        max_frequency: float = 5000.0,
        time_step: float = 0.002,
        frequency_step: float = 20.0
    ) -> "Spectrogram":
        """
        Compute spectrogram (time-frequency representation).

        Args:
            window_length: Window length in seconds
            max_frequency: Maximum frequency in Hz
            time_step: Time step in seconds
            frequency_step: Frequency step in Hz

        Returns:
            Spectrogram object
        """
        from .spectrogram import sound_to_spectrogram
        return sound_to_spectrogram(
            self, window_length=window_length, max_frequency=max_frequency,
            time_step=time_step, frequency_step=frequency_step
        )

    # =========================================================================
    # Per-Window Spectral Feature Extraction
    # =========================================================================
    #
    # These methods support extracting spectral features at specific time points.
    # This is useful for:
    #   - Analyzing spectral characteristics at formant measurement points
    #   - Computing spectral tilt or balance features aligned with F0 tracks
    #   - Extracting spectral moments at regular intervals for feature vectors
    #
    # The approach is:
    #   1. extract_part() - slice out a time window
    #   2. to_spectrum() - compute single-frame FFT
    #   3. Spectral moment methods - compute CoG, std, skewness, kurtosis
    #
    # This modular design reuses existing spectrum code rather than duplicating
    # the FFT and moment calculations.
    # =========================================================================

    def resample(self, sample_rate: float) -> "Sound":
        """
        Return a new Sound resampled to *sample_rate* (Hz).

        Uses the two-stage resampler (FFT brick-wall low-pass when
        downsampling, then Hann-windowed sinc interpolation), the same one
        to_formant_burg uses.

        Resamples in either direction; the same rate returns a copy. (Until
        0.1.14 a higher rate also returned a copy at the old rate.) Praat's
        output shows it resamples upward too; its output for upsampling by
        exactly two is inaccurate (black-box vs an analytic band-limited
        signal: max error 0.12 vs 8e-6 for ours), so we don't follow it
        there.
        """
        if sample_rate == self._sample_rate:
            return Sound(self._samples.copy(), self._sample_rate)
        from .formant import _resample
        new_samples = _resample(self._samples, self._sample_rate, sample_rate)
        return Sound(new_samples, sample_rate)

    def extract_part(self, start_time: float, end_time: float) -> "Sound":
        """
        Extract a portion of the sound.

        Args:
            start_time: Start time in seconds
            end_time: End time in seconds

        Returns:
            New Sound object containing the extracted portion
        """
        start_sample = rhalf(start_time * self._sample_rate)
        end_sample = rhalf(end_time * self._sample_rate)

        # Clamp to valid range
        start_sample = max(0, start_sample)
        end_sample = min(len(self._samples), end_sample)

        extracted = self._samples[start_sample:end_sample].copy()
        return Sound(extracted, self._sample_rate)

    def get_spectrum_at_time(
        self,
        time: float,
        window_length: float = 0.025
    ) -> "Spectrum":
        """
        Extract spectrum for a window centered at a specific time.

        Args:
            time: Center time in seconds
            window_length: Window length in seconds

        Returns:
            Spectrum object for that window
        """
        half_window = window_length / 2.0
        start_time = max(0.0, time - half_window)
        end_time = min(self.duration, time + half_window)

        window_sound = self.extract_part(start_time, end_time)
        return window_sound.to_spectrum()

    def get_spectral_moments_at_times(
        self,
        times: "np.ndarray",
        window_length: float = 0.025,
        power: float = 2.0
    ) -> dict:
        """
        Compute spectral moments at specified time points.

        Uses existing Spectrum methods for each window.

        Args:
            times: Array of time points in seconds
            window_length: Window length in seconds
            power: Power parameter for moment calculation

        Returns:
            Dictionary with keys:
                - 'times': Input time array
                - 'center_of_gravity': Array of CoG values (Hz)
                - 'standard_deviation': Array of std dev values (Hz)
                - 'skewness': Array of skewness values
                - 'kurtosis': Array of kurtosis values
        """
        import numpy as np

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
            'times': np.asarray(times),
            'center_of_gravity': cog,
            'standard_deviation': std,
            'skewness': skew,
            'kurtosis': kurt
        }

    def get_band_energy_at_times(
        self,
        times: "np.ndarray",
        f_min: float,
        f_max: float,
        window_length: float = 0.025,
        compat: bool = False
    ) -> "np.ndarray":
        """
        Compute band energy at specified time points.

        Args:
            times: Array of time points in seconds
            f_min: Minimum frequency in Hz
            f_max: Maximum frequency in Hz
            window_length: Window length in seconds

        Returns:
            Array of band energy values
        """
        import numpy as np

        n = len(times)
        energy = np.zeros(n)

        for i, t in enumerate(times):
            spectrum = self.get_spectrum_at_time(t, window_length)
            energy[i] = spectrum.get_band_energy(f_min, f_max, compat=compat)

        return energy
