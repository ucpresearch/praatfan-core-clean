//! Sound - Audio samples with sample rate.
//!
//! This is the foundation type for all acoustic analysis in praatfan.
//!
//! # Clean Room Implementation
//!
//! This module provides a standard audio container. The implementation follows
//! common audio processing conventions without any Praat-specific code.
//!
//! # Mono Audio Only
//!
//! This implementation supports **mono audio only** to simplify the codebase
//! and avoid undocumented multi-channel handling concerns. Multi-channel files
//! require explicit channel selection via `from_file_channel()`.
//!
//! # Sample Format
//!
//! Audio samples are stored as 64-bit floating point values, normalized to
//! the range [-1.0, 1.0] for integer formats. This provides maximum precision
//! for acoustic analysis algorithms.

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::path::Path;

use ndarray::Array1;
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{
    CodecType, DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_ADPCM_IMA_WAV, CODEC_TYPE_ADPCM_MS,
    CODEC_TYPE_ALAC, CODEC_TYPE_MP1, CODEC_TYPE_MP2, CODEC_TYPE_NULL, CODEC_TYPE_OPUS,
    CODEC_TYPE_SPEEX, CODEC_TYPE_VORBIS, CODEC_TYPE_WAVPACK,
};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{Error, Result};
use crate::spectrum::Spectrum;
use crate::intensity::Intensity;
use crate::pitch::Pitch;
use crate::harmonicity::Harmonicity;
use crate::formant::Formant;
use crate::spectrogram::Spectrogram;

/// Represents audio samples with sample rate.
///
/// This is the foundation type for all acoustic analysis in praatfan.
/// Only mono (single-channel) audio is supported.
///
/// # Example
///
/// ```no_run
/// use praatfan_rust::Sound;
///
/// let sound = Sound::from_file("audio.wav").unwrap();
/// println!("Duration: {:.3}s", sound.duration());
/// ```
#[derive(Debug, Clone)]
pub struct Sound {
    /// Audio samples as a 1D array.
    ///
    /// Values are typically in the range [-1.0, 1.0] when loaded from
    /// integer WAV files, but may exceed this range for floating-point
    /// files or after processing.
    samples: Array1<f64>,

    /// Sample rate in Hz.
    ///
    /// Common values: 8000, 16000, 22050, 44100, 48000.
    /// The sample rate determines the Nyquist frequency (sample_rate / 2),
    /// which is the maximum frequency that can be represented.
    sample_rate: f64,
}

/// Audio decoded by [`decode_bytes`] / [`decode_file`]: the decoder behind
/// [`Sound::from_file`] and [`Sound::from_bytes`], for callers that need the
/// raw samples (e.g. all channels) rather than a mono `Sound`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecodedAudio {
    /// Samples as f64, integer formats scaled to [-1, 1). Interleaved
    /// (frame-major) when every channel was decoded; one channel's samples
    /// when a channel was selected.
    pub samples: Vec<f64>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channels in the file (also when only one was selected).
    pub channels: usize,
    /// symphonia's short codec name, e.g. "pcm_s16le", "flac", "mp3".
    /// SPHERE files report the codec of the PCM WAV desphere converts them to.
    pub codec: &'static str,
    /// False only for linear/companded PCM, FLAC, ALAC and WavPack; every
    /// other codec (MP3, Vorbis, AAC, ADPCM, ...) counts as lossy.
    pub lossy: bool,
    /// True when the bytes were NIST SPHERE (decoded via desphere).
    pub sphere: bool,
    /// Packets the codec could not decode and that were skipped. Non-zero
    /// means the stream is damaged: samples are missing where they were.
    pub skipped_packets: usize,
}

/// Options for [`decode_bytes_with`] / [`decode_file_with`].
///
/// Build with `DecodeOptions::default()` and the setter methods; new
/// options may be added.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecodeOptions {
    /// Trim the encoder delay and padding that lossy formats add (MP3 with
    /// a LAME/Xing header, Ogg Vorbis), so the samples line up with the
    /// original audio as libsndfile returns them. Default: true. Has no
    /// effect on PCM, FLAC or SPHERE.
    pub gapless: bool,
    /// Give an MP3 the start and end Praat gives it (see
    /// [`Mp3Window::Praat`]). Implies no trimming; no effect on other
    /// formats. Default: false.
    pub praat_mp3: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { gapless: true, praat_mp3: false }
    }
}

impl DecodeOptions {
    /// Set [`DecodeOptions::gapless`].
    pub fn gapless(mut self, on: bool) -> Self {
        self.gapless = on;
        self
    }

    /// Set [`DecodeOptions::praat_mp3`].
    pub fn praat_mp3(mut self, on: bool) -> Self {
        self.praat_mp3 = on;
        self
    }
}

/// Which samples of an MP3 to return. Every window holds the same decoded
/// samples; they differ only in where the sound starts and ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp3Window {
    /// Trim the encoder delay and padding a LAME/Xing header states, so the
    /// samples line up with the original audio (the default; libsndfile
    /// returns the same). A file without that header is not trimmed.
    Trim,
    /// Keep every decoded sample of every audio frame.
    Keep,
    /// Praat's window, found black-box (docs/compat-findings.md): every
    /// complete frame of the file followed by at least 8 more bytes, a
    /// LAME/Xing header frame included (it decodes to silence), less the
    /// first 625 samples (see [`Mp3Frames`]). Against
    /// [`Mp3Window::Keep`] it starts 49 samples later on a LAME-tagged
    /// MPEG-2 file, 527 samples earlier (as zeros) on a tagged MPEG-1 file
    /// and 625 samples later on an untagged one. When the frames cannot be
    /// counted (a stream that changes version or sample rate, or the
    /// free-format bitrate) it falls back to [`Mp3Window::Keep`].
    Praat,
}

/// Decode with an [`Mp3Window`] choice that is about MP3 only.
///
/// The decoder's gapless switch also leaves Ogg Vorbis padding in, so with
/// [`Mp3Window::Keep`] or [`Mp3Window::Praat`] a lossy file that turns out
/// not to be MP3 is decoded again with trimming; lossless files never are.
/// `decode` runs the decoder with the options it is given (file or bytes).
pub fn decode_mp3_with(
    decode: impl Fn(&DecodeOptions) -> Result<DecodedAudio>,
    window: Mp3Window,
) -> Result<DecodedAudio> {
    let opts = match window {
        Mp3Window::Trim => DecodeOptions::default(),
        Mp3Window::Keep => DecodeOptions::default().gapless(false),
        Mp3Window::Praat => DecodeOptions::default().gapless(false).praat_mp3(true),
    };
    let d = decode(&opts)?;
    if window != Mp3Window::Trim && d.lossy && d.codec != "mp3" {
        return decode(&DecodeOptions::default());
    }
    Ok(d)
}

/// The frames of an MP3 file, as [`mp3_frames`] counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp3Frames {
    /// Complete frames in the file (a LAME/Xing header frame included).
    pub complete: usize,
    /// Of those, the ones Praat decodes: each followed by at least 8 more
    /// bytes of the file (found black-box; a file that ends exactly at a
    /// frame loses that frame in Praat).
    pub praat: usize,
    /// Samples per frame: 1152 (MPEG-1) or 576 (MPEG-2 and 2.5).
    pub samples_per_frame: usize,
}

/// Count the MPEG audio layer III frames in `bytes` by walking their
/// headers (ISO/IEC 11172-3 and 13818-3 frame lengths; an ID3v2 tag at the
/// start is skipped, and the walk resynchronises past junk). `None` when no
/// frame is found or the stream changes version or sample rate, or uses the
/// free-format bitrate.
pub fn mp3_frames(bytes: &[u8]) -> Option<Mp3Frames> {
    const BR1: [u32; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
    const BR2: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
    const SR: [[u32; 3]; 4] = [[11025, 12000, 8000], [0, 0, 0], [22050, 24000, 16000], [44100, 48000, 32000]];
    // (frame length, version, sample-rate index) of a header at i.
    let header = |i: usize| -> Option<(usize, u32, u32)> {
        let h = u32::from_be_bytes(bytes.get(i..i + 4)?.try_into().ok()?);
        let ver = (h >> 19) & 3;
        let layer = (h >> 17) & 3;
        let br = ((h >> 12) & 15) as usize;
        let sri = ((h >> 10) & 3) as usize;
        if (h >> 21) & 0x7FF != 0x7FF || layer != 1 || ver == 1 || br == 0 || br == 15 || sri == 3 {
            return None;
        }
        let mpeg1 = ver == 3;
        let sr = SR[ver as usize][sri];
        let kbps = if mpeg1 { BR1[br] } else { BR2[br] };
        let len = (if mpeg1 { 144 } else { 72 }) * kbps * 1000 / sr + ((h >> 9) & 1);
        Some((len as usize, ver, sri as u32))
    };
    let mut i = 0usize;
    if bytes.len() >= 10 && &bytes[..3] == b"ID3" {
        let size = bytes[6..10].iter().fold(0usize, |a, &b| (a << 7) | (b & 0x7F) as usize);
        let footer = if bytes[5] & 0x10 != 0 { 10 } else { 0 };
        i = 10 + size + footer;
    }
    let (mut complete, mut praat) = (0usize, 0usize);
    let mut next = usize::MAX; // where the frame after the last one starts
    let mut kind: Option<(u32, u32)> = None;
    while i + 4 <= bytes.len() {
        match header(i) {
            // A header right after a frame counts; one found by searching
            // (the first, or after junk) only when the next header follows.
            Some((len, ver, sri)) if i == next || header(i + len).is_some() => {
                if i + len > bytes.len() {
                    break; // a cut-off last frame
                }
                match kind {
                    None => kind = Some((ver, sri)),
                    Some(k) if k != (ver, sri) => return None,
                    _ => {}
                }
                complete += 1;
                if i + len + 8 <= bytes.len() {
                    praat += 1;
                }
                i += len;
                next = i;
            }
            _ => i += 1,
        }
    }
    let (ver, _) = kind?;
    Some(Mp3Frames { complete, praat, samples_per_frame: if ver == 3 { 1152 } else { 576 } })
}

/// Cut kept MP3 samples (every decoded frame, `channels` interleaved) to
/// Praat's window: the first `f.praat` frames of the file, less their first
/// 625 samples. Our decode is lined up with the file's frames from the end
/// (frames we do not output, such as a LAME/Xing header frame, come first;
/// Praat decodes those to zeros).
fn praat_mp3_window(kept: &[f64], channels: usize, f: Mp3Frames) -> Vec<f64> {
    let channels = channels.max(1);
    let have = (kept.len() / channels) as i64;
    let spf = f.samples_per_frame as i64;
    // Where the file's first frame starts, in our samples (<= 0 normally).
    let origin = have - f.complete as i64 * spf;
    let start = origin + 625;
    let end = (origin + f.praat as i64 * spf).min(have);
    if end <= start {
        return Vec::new();
    }
    // Zeros for the part before our stream (all of it when our decode is
    // shorter than the frames counted, e.g. frames that failed to decode).
    let lead = ((-start).max(0)).min(end - start) as usize;
    let mut out = vec![0.0; lead * channels];
    let from = start.max(0);
    if end > from {
        out.extend_from_slice(&kept[from as usize * channels..end as usize * channels]);
    }
    out
}

#[cfg(test)]
pub(crate) fn praat_mp3_window_for_test(kept: &[f64], channels: usize, frames: usize, spf: usize) -> Vec<f64> {
    // A file that ends exactly at its last frame.
    praat_mp3_window(kept, channels, Mp3Frames { complete: frames, praat: frames - 1, samples_per_frame: spf })
}

/// Apply [`DecodeOptions::praat_mp3`] to a decode of `bytes` (`channel` as
/// the decode was given it: `None` means interleaved channels).
fn apply_praat_mp3(
    mut d: DecodedAudio,
    bytes: &[u8],
    channel: Option<usize>,
    opts: &DecodeOptions,
) -> DecodedAudio {
    if opts.praat_mp3 && d.codec == "mp3" {
        if let Some(f) = mp3_frames(bytes) {
            let per = if channel.is_some() { 1 } else { d.channels.max(1) };
            d.samples = praat_mp3_window(&d.samples, per, f);
        }
    }
    d
}

impl DecodedAudio {
    fn into_tuple(self) -> (Vec<f64>, f64, usize) {
        (self.samples, self.sample_rate as f64, self.channels)
    }
}

/// Decode in-memory audio file bytes: any format [`Sound::from_file`] reads
/// (WAV, FLAC, MP3, OGG/Vorbis, NIST SPHERE incl. shorten). Works on
/// wasm32.
///
/// `ext` is a format hint as a path's extension would give it (e.g.
/// `Some("flac")`); `None` lets the bytes be probed. `channel` `Some(c)`
/// keeps only channel `c` (an error if the file has no such channel); `None`
/// keeps every channel, interleaved. Pass a `Vec<u8>` or `Arc<[u8]>` to
/// avoid holding two copies of the file bytes during decoding.
///
/// The sample buffer is allocated once at the length the container states;
/// running out of memory is an error, not a panic.
pub fn decode_bytes(
    bytes: impl Into<std::sync::Arc<[u8]>>,
    ext: Option<&str>,
    channel: Option<usize>,
) -> Result<DecodedAudio> {
    decode_bytes_with(bytes, ext, channel, &DecodeOptions::default())
}

/// [`decode_bytes`] with explicit [`DecodeOptions`].
pub fn decode_bytes_with(
    bytes: impl Into<std::sync::Arc<[u8]>>,
    ext: Option<&str>,
    channel: Option<usize>,
    opts: &DecodeOptions,
) -> Result<DecodedAudio> {
    let bytes: std::sync::Arc<[u8]> = bytes.into();
    let mut hint = Hint::new();
    if let Some(ext) = ext {
        hint.with_extension(ext);
    }
    let mss = MediaSourceStream::new(
        Box::new(std::io::Cursor::new(bytes.clone())),
        Default::default(),
    );
    match decode_audio_source(mss, hint, channel, opts) {
        Ok(result) => Ok(apply_praat_mp3(result, &bytes, channel, opts)),
        Err(primary_err) => decode_via_desphere(&bytes, channel, opts).unwrap_or(Err(primary_err)),
    }
}

/// Decode an audio file from disk, as [`decode_bytes`] decodes its bytes
/// (the extension is the format hint). Not available on wasm32, which has no
/// filesystem: use [`decode_bytes`].
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_file<P: AsRef<Path>>(path: P, channel: Option<usize>) -> Result<DecodedAudio> {
    decode_file_with(path, channel, &DecodeOptions::default())
}

/// [`decode_file`] with explicit [`DecodeOptions`].
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_file_with<P: AsRef<Path>>(
    path: P,
    channel: Option<usize>,
    opts: &DecodeOptions,
) -> Result<DecodedAudio> {
    let path = path.as_ref();
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let file = File::open(path).map_err(|e| {
        Error::AudioDecodeError(format!("Failed to open file: {}", e))
    })?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    match decode_audio_source(mss, hint, channel, opts) {
        Ok(result) if opts.praat_mp3 && result.codec == "mp3" => {
            let bytes = std::fs::read(path).map_err(|e| {
                Error::AudioDecodeError(format!("Failed to read file: {}", e))
            })?;
            Ok(apply_praat_mp3(result, &bytes, channel, opts))
        }
        Ok(result) => Ok(result),
        Err(primary_err) => match std::fs::read(path) {
            Ok(bytes) => decode_via_desphere(&bytes, channel, opts).unwrap_or(Err(primary_err)),
            Err(_) => Err(primary_err),
        },
    }
}

/// Decode an audio file using symphonia.
///
/// Returns (samples, sample_rate, n_channels).
/// If `channel` is Some, extracts only that channel; otherwise returns interleaved samples.
///
/// If symphonia cannot decode the file (e.g. NIST SPHERE, which it does not
/// support), this falls back to transcoding the file to in-memory WAV via the
/// `desphere` crate and decoding that instead. The fallback only fires on the
/// primary error path, so ordinary WAV/FLAC/MP3/… files are unaffected. If the
/// fallback also fails, the *original* symphonia error is surfaced (a SPHERE
/// decode error only reaches the caller when the bytes actually were SPHERE).
#[cfg(not(target_arch = "wasm32"))]
fn decode_audio_file(path: &Path, channel: Option<usize>) -> Result<(Vec<f64>, f64, usize)> {
    decode_file(path, channel).map(DecodedAudio::into_tuple)
}

/// wasm32 has no filesystem: `Sound::from_bytes` is the way in there.
#[cfg(target_arch = "wasm32")]
fn decode_audio_file(_path: &Path, _channel: Option<usize>) -> Result<(Vec<f64>, f64, usize)> {
    Err(Error::AudioDecodeError(
        "no filesystem on wasm32; load audio with Sound::from_bytes".to_string(),
    ))
}

/// Decode in-memory audio file bytes, exactly as `decode_audio_file` decodes
/// the same bytes from disk: symphonia first (`ext` is the format hint a path's
/// extension would give), then the desphere fallback.
fn decode_audio_bytes(
    bytes: Vec<u8>,
    ext: Option<&str>,
    channel: Option<usize>,
) -> Result<(Vec<f64>, f64, usize)> {
    decode_bytes(bytes, ext, channel).map(DecodedAudio::into_tuple)
}

/// Fallback decode for formats symphonia rejects: transcode SPHERE → WAV with
/// `desphere`, then decode the resulting WAV bytes with symphonia.
///
/// Returns `None` when the bytes are not a SPHERE file desphere can handle, so
/// the caller can surface the original error.
fn decode_via_desphere(
    bytes: &[u8],
    channel: Option<usize>,
    opts: &DecodeOptions,
) -> Option<Result<DecodedAudio>> {
    let wav = desphere::transcode(bytes).ok()?;

    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(wav)), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("wav");
    Some(decode_audio_source(mss, hint, channel, opts).map(|mut d| {
        d.sphere = true;
        d
    }))
}

/// Decode audio from a prepared media source stream using symphonia.
///
/// Shared by the primary file path and the desphere WAV fallback.
/// Returns (samples, sample_rate, n_channels).
fn decode_audio_source(
    mss: MediaSourceStream,
    hint: Hint,
    channel: Option<usize>,
    opts: &DecodeOptions,
) -> Result<DecodedAudio> {
    // Probe the file to detect format
    let format_opts = FormatOptions {
        enable_gapless: opts.gapless && !opts.praat_mp3,
        ..Default::default()
    };
    let metadata_opts = MetadataOptions::default();

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &format_opts, &metadata_opts)
        .map_err(|e| Error::UnsupportedFormat(format!("not a recognised audio file ({})", e)))?;

    let mut format = probed.format;

    // Find the first audio track
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::AudioDecodeError("No audio track found".to_string()))?;

    let track_id = track.id;

    // Get audio parameters
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| Error::AudioDecodeError("Unknown sample rate".to_string()))?;
    let codec_type = track.codec_params.codec;
    let mut skipped_packets = 0usize;

    let n_channels = track
        .codec_params
        .channels
        .map(|c| c.count())
        .unwrap_or(1);

    // Validate channel index if specified
    if let Some(ch) = channel {
        if ch >= n_channels {
            return Err(Error::InvalidParameter(format!(
                "Channel {} does not exist. File has {} channels.",
                ch, n_channels
            )));
        }
    }

    // Create a decoder
    let decoder_opts = DecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &decoder_opts)
        .map_err(|e| match e {
            symphonia::core::errors::Error::Unsupported(_) => {
                Error::UnsupportedCodec(codec_name(track.codec_params.codec).to_string())
            }
            e => Error::AudioDecodeError(format!("Failed to create decoder: {}", e)),
        })?;

    // Decode all packets. When the container states its length (WAV, FLAC,
    // ...), allocate the buffer once at that size: growing by doubling holds
    // up to twice the samples and, on wasm32, fails outright once the next
    // doubling passes the 2 GiB allocation limit (> 2^27 samples).
    let per_frame = if channel.is_some() { 1 } else { n_channels };
    let mut all_samples: Vec<f64> = Vec::new();
    if let Some(n_frames) = track.codec_params.n_frames {
        let n = usize::try_from(n_frames)
            .ok()
            .and_then(|n| n.checked_mul(per_frame));
        // A header can lie; a failed reservation here just falls back to
        // growing as packets arrive.
        if let Some(n) = n {
            let _ = all_samples.try_reserve_exact(n);
        }
    }

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break; // End of file
            }
            Err(e) => {
                return Err(Error::AudioDecodeError(format!("Failed to read packet: {}", e)));
            }
        };

        // Skip packets from other tracks
        if packet.track_id() != track_id {
            continue;
        }

        // Decode the packet
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::DecodeError(_)) => {
                skipped_packets += 1; // reported in DecodedAudio
                continue;
            }
            Err(e) => {
                return Err(Error::AudioDecodeError(format!("Decode error: {}", e)));
            }
        };

        // Make room first so running out of memory is an error, not a panic.
        // A no-op while the up-front reservation lasts.
        let needed = decoded.frames().saturating_mul(per_frame);
        all_samples.try_reserve(needed).map_err(|_| {
            Error::AudioDecodeError(format!(
                "Out of memory: cannot hold {} decoded samples ({} MB as f64)",
                all_samples.len().saturating_add(needed),
                all_samples.len().saturating_add(needed) / (1 << 17)
            ))
        })?;

        // Convert samples to f64
        append_samples(&decoded, &mut all_samples, channel, n_channels);
    }

    // Unknown or overstated length: drop the unused capacity.
    all_samples.shrink_to_fit();

    let codec = codec_name(codec_type);
    let lossy = !(codec.starts_with("pcm_") || matches!(codec, "flac" | "alac" | "wavpack"));

    Ok(DecodedAudio {
        samples: all_samples,
        sample_rate,
        channels: n_channels,
        codec,
        lossy,
        sphere: false,
        skipped_packets,
    })
}

/// Short name of a codec: symphonia's for the codecs it decodes, otherwise
/// a common name for ones it can identify but not decode.
fn codec_name(codec: CodecType) -> &'static str {
    if let Some(d) = symphonia::default::get_codecs().get_codec(codec) {
        return d.short_name;
    }
    match codec {
        c if c == CODEC_TYPE_OPUS => "opus",
        c if c == CODEC_TYPE_AAC => "aac",
        c if c == CODEC_TYPE_ALAC => "alac",
        c if c == CODEC_TYPE_WAVPACK => "wavpack",
        c if c == CODEC_TYPE_MP1 => "mp1",
        c if c == CODEC_TYPE_MP2 => "mp2",
        c if c == CODEC_TYPE_VORBIS => "vorbis",
        c if c == CODEC_TYPE_SPEEX => "speex",
        c if c == CODEC_TYPE_ADPCM_IMA_WAV => "adpcm_ima_wav",
        c if c == CODEC_TYPE_ADPCM_MS => "adpcm_ms",
        _ => "unknown",
    }
}

/// Append samples from an audio buffer to the output vector.
/// If `channel` is Some, extracts only that channel; otherwise extracts all channels interleaved.
fn append_samples(
    buffer: &AudioBufferRef,
    output: &mut Vec<f64>,
    channel: Option<usize>,
    _n_channels: usize,
) {
    macro_rules! process_buffer {
        ($buf:expr, $convert:expr) => {{
            let buf = $buf;
            let n_frames = buf.frames();
            let actual_channels = buf.spec().channels.count();
            let convert = $convert;

            match channel {
                Some(ch) if ch < actual_channels => {
                    // Extract single channel
                    for frame in 0..n_frames {
                        let sample = buf.chan(ch)[frame];
                        output.push(convert(sample));
                    }
                }
                Some(_) => {
                    // Channel out of range - should have been caught earlier
                }
                None => {
                    // For mono, just copy; otherwise interleave
                    if actual_channels == 1 {
                        for frame in 0..n_frames {
                            output.push(convert(buf.chan(0)[frame]));
                        }
                    } else {
                        for frame in 0..n_frames {
                            for ch in 0..actual_channels {
                                output.push(convert(buf.chan(ch)[frame]));
                            }
                        }
                    }
                }
            }
        }};
    }

    match buffer {
        AudioBufferRef::U8(buf) => {
            process_buffer!(&**buf, |s: u8| (s as f64 - 128.0) / 128.0);
        }
        AudioBufferRef::U16(buf) => {
            process_buffer!(&**buf, |s: u16| (s as f64 - 32768.0) / 32768.0);
        }
        AudioBufferRef::U24(buf) => {
            let buf = &**buf;
            let n_frames = buf.frames();
            let actual_channels = buf.spec().channels.count();

            match channel {
                Some(ch) if ch < actual_channels => {
                    for frame in 0..n_frames {
                        let sample = buf.chan(ch)[frame];
                        output.push((sample.inner() as f64 - 8388608.0) / 8388608.0);
                    }
                }
                Some(_) => {}
                None => {
                    if actual_channels == 1 {
                        for frame in 0..n_frames {
                            output.push((buf.chan(0)[frame].inner() as f64 - 8388608.0) / 8388608.0);
                        }
                    } else {
                        for frame in 0..n_frames {
                            for ch in 0..actual_channels {
                                output.push((buf.chan(ch)[frame].inner() as f64 - 8388608.0) / 8388608.0);
                            }
                        }
                    }
                }
            }
        }
        AudioBufferRef::U32(buf) => {
            process_buffer!(&**buf, |s: u32| (s as f64 - 2147483648.0) / 2147483648.0);
        }
        AudioBufferRef::S8(buf) => {
            process_buffer!(&**buf, |s: i8| s as f64 / 128.0);
        }
        AudioBufferRef::S16(buf) => {
            process_buffer!(&**buf, |s: i16| s as f64 / 32768.0);
        }
        AudioBufferRef::S24(buf) => {
            let buf = &**buf;
            let n_frames = buf.frames();
            let actual_channels = buf.spec().channels.count();

            match channel {
                Some(ch) if ch < actual_channels => {
                    for frame in 0..n_frames {
                        let sample = buf.chan(ch)[frame];
                        output.push(sample.inner() as f64 / 8388608.0);
                    }
                }
                Some(_) => {}
                None => {
                    if actual_channels == 1 {
                        for frame in 0..n_frames {
                            output.push(buf.chan(0)[frame].inner() as f64 / 8388608.0);
                        }
                    } else {
                        for frame in 0..n_frames {
                            for ch in 0..actual_channels {
                                output.push(buf.chan(ch)[frame].inner() as f64 / 8388608.0);
                            }
                        }
                    }
                }
            }
        }
        AudioBufferRef::S32(buf) => {
            process_buffer!(&**buf, |s: i32| s as f64 / 2147483648.0);
        }
        AudioBufferRef::F32(buf) => {
            process_buffer!(&**buf, |s: f32| s as f64);
        }
        AudioBufferRef::F64(buf) => {
            process_buffer!(&**buf, |s: f64| s);
        }
    }
}

impl Sound {
    /// Create a Sound from samples and sample rate.
    ///
    /// This is the primary constructor for creating Sound objects from
    /// existing sample data (e.g., from synthesis or processing).
    ///
    /// # Arguments
    ///
    /// * `samples` - Audio samples as a 1D array
    /// * `sample_rate` - Sample rate in Hz
    ///
    /// # Returns
    ///
    /// A new Sound object.
    pub fn new(samples: Array1<f64>, sample_rate: f64) -> Self {
        assert!(sample_rate > 0.0, "sample_rate must be positive");
        Self {
            samples,
            sample_rate,
        }
    }

    /// Extract a contiguous time window as a new `Sound`.
    ///
    /// `start_time` and `end_time` are in seconds; indices are rounded to the
    /// nearest sample and clamped to `[0, n_samples]`. If the clamped range is
    /// empty, the returned `Sound` has zero samples. The sample rate is
    /// preserved. Performs a single in-Rust copy of the slice — no round-trip
    /// through Python / numpy.
    pub fn extract_part(&self, start_time: f64, end_time: f64) -> Self {
        let n = self.samples.len();
        let sr = self.sample_rate;
        let a = (start_time * sr).round().max(0.0) as usize;
        let a = a.min(n);
        let b = (end_time * sr).round().max(0.0) as usize;
        let b = b.min(n).max(a);
        let slice: Array1<f64> = self.samples.slice(ndarray::s![a..b]).to_owned();
        Sound::new(slice, sr)
    }

    /// Create a Sound from a slice of samples.
    ///
    /// Convenience constructor that copies data from a slice.
    /// Use `new()` with an Array1 to avoid copying if you already have one.
    ///
    /// # Arguments
    ///
    /// * `samples` - Audio samples as a slice
    /// * `sample_rate` - Sample rate in Hz
    pub fn from_slice(samples: &[f64], sample_rate: f64) -> Self {
        Self {
            samples: Array1::from_vec(samples.to_vec()),
            sample_rate,
        }
    }

    /// Load audio from a file.
    ///
    /// Supports multiple formats via symphonia: WAV, MP3, OGG Vorbis, FLAC, AAC.
    ///
    /// Only mono files are supported. Multi-channel files will return an error.
    /// For multi-channel files, use `from_file_channel()` to select a specific channel.
    ///
    /// # Sample Format Handling
    ///
    /// All samples are normalized to the range [-1.0, 1.0].
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the audio file
    ///
    /// # Returns
    ///
    /// A Result containing the Sound or an error.
    ///
    /// # Errors
    ///
    /// - `Error::NotMono` if the file has more than one channel
    /// - `Error::AudioDecodeError` if the file cannot be read or decoded
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let (samples, sample_rate, n_channels) = decode_audio_file(path.as_ref(), None)?;

        // Enforce mono audio requirement
        if n_channels != 1 {
            return Err(Error::NotMono(n_channels as u16));
        }

        Ok(Self {
            samples: Array1::from_vec(samples),
            sample_rate,
        })
    }

    /// Load a specific channel from an audio file.
    ///
    /// Supports multiple formats via symphonia: WAV, MP3, OGG Vorbis, FLAC, AAC.
    ///
    /// Use this method for multi-channel files when you want to analyze
    /// a specific channel (e.g., left channel = 0, right channel = 1).
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the audio file
    /// * `channel` - Channel index (0-based)
    ///
    /// # Returns
    ///
    /// A Result containing the Sound or an error.
    ///
    /// # Errors
    ///
    /// - `Error::InvalidParameter` if the channel index is out of range
    /// - `Error::AudioDecodeError` if the file cannot be read or decoded
    pub fn from_file_channel<P: AsRef<Path>>(path: P, channel: usize) -> Result<Self> {
        let (samples, sample_rate, n_channels) = decode_audio_file(path.as_ref(), Some(channel))?;

        // Validate channel index (also checked in decode_audio_file, but be explicit)
        if channel >= n_channels {
            return Err(Error::InvalidParameter(format!(
                "Channel {} does not exist. File has {} channels.",
                channel, n_channels
            )));
        }

        Ok(Self {
            samples: Array1::from_vec(samples),
            sample_rate,
        })
    }

    /// [`Sound::from_file`] / [`Sound::from_file_channel`] with an
    /// [`Mp3Window`] choice (see [`decode_mp3_with`]; [`Mp3Window::Trim`]
    /// decodes exactly as `from_file` does). `channel` `None` requires a
    /// mono file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file_mp3<P: AsRef<Path>>(
        path: P,
        channel: Option<usize>,
        window: Mp3Window,
    ) -> Result<Self> {
        let path = path.as_ref();
        let d = decode_mp3_with(|o| decode_file_with(path, channel, o), window)?;
        if channel.is_none() && d.channels != 1 {
            return Err(Error::NotMono(d.channels as u16));
        }
        Ok(Self {
            samples: Array1::from_vec(d.samples),
            sample_rate: d.sample_rate as f64,
        })
    }

    /// Load audio from in-memory file bytes (any format `from_file` reads).
    ///
    /// Decodes exactly as `from_file` / `from_file_channel` decode the same
    /// bytes from disk. `ext` is the format hint a path's extension would give
    /// (e.g. `Some("wav")`); `None` lets symphonia probe the bytes. `channel`
    /// `None` requires a mono file, as `from_file` does. This is the loader on
    /// wasm32, which has no filesystem.
    pub fn from_bytes(bytes: Vec<u8>, ext: Option<&str>, channel: Option<usize>) -> Result<Self> {
        let (samples, sample_rate, n_channels) = decode_audio_bytes(bytes, ext, channel)?;
        match channel {
            None if n_channels != 1 => return Err(Error::NotMono(n_channels as u16)),
            Some(ch) if ch >= n_channels => {
                return Err(Error::InvalidParameter(format!(
                    "Channel {} does not exist. File has {} channels.",
                    ch, n_channels
                )))
            }
            _ => {}
        }
        Ok(Self {
            samples: Array1::from_vec(samples),
            sample_rate,
        })
    }

    /// Get the audio samples.
    ///
    /// Returns a reference to the internal sample array. Use this for
    /// direct access to sample values or for implementing custom analysis.
    #[inline]
    pub fn samples(&self) -> &Array1<f64> {
        &self.samples
    }

    /// Get the sample rate in Hz.
    ///
    /// The sample rate determines how many samples represent one second
    /// of audio. Higher sample rates can represent higher frequencies
    /// (up to sample_rate / 2, the Nyquist frequency).
    #[inline]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Get the number of samples.
    ///
    /// This is the total length of the audio in samples.
    /// Duration = n_samples / sample_rate.
    #[inline]
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    /// Get the total duration in seconds.
    ///
    /// Calculated as: n_samples / sample_rate
    #[inline]
    pub fn duration(&self) -> f64 {
        self.n_samples() as f64 / self.sample_rate
    }

    /// Get the sample period (1 / sample_rate).
    ///
    /// This is the time between consecutive samples in seconds.
    /// Also known as dt or Δt in signal processing literature.
    #[inline]
    pub fn dx(&self) -> f64 {
        1.0 / self.sample_rate
    }

    /// Get the time of the first sample (centered on sample).
    ///
    /// In the Praat time domain convention, samples are considered to be
    /// centered at their time points, so the first sample is at t = dt/2
    /// rather than t = 0. This ensures that the signal is symmetric around
    /// its center for even-length signals.
    #[inline]
    pub fn x1(&self) -> f64 {
        0.5 * self.dx()
    }

    // ========== Analysis Methods ==========
    //
    // These methods provide the primary API for acoustic analysis.
    // Each method delegates to a specialized module that implements
    // the algorithm. Parameters match Praat's defaults where applicable.

    /// Compute the spectrum (single-frame FFT).
    ///
    /// The spectrum represents the frequency content of the entire sound
    /// as a single FFT frame. For time-varying analysis, use `to_spectrogram()`.
    ///
    /// # Arguments
    ///
    /// * `fast` - If true, use power-of-2 FFT size for speed.
    ///   If false, use the exact number of samples (may be slower but
    ///   provides exact frequency resolution).
    pub fn to_spectrum(&self, fast: bool) -> Spectrum {
        crate::spectrum::sound_to_spectrum(self, fast)
    }

    /// Return a new Sound resampled to `new_rate` (Hz) with the two-stage
    /// resampler (FFT brick-wall low-pass when downsampling, then
    /// Hann-windowed sinc interpolation), the one formant analysis uses.
    ///
    /// Resamples in either direction; the same rate returns a clone. (Until
    /// 0.1.14 a higher rate also returned a clone at the old rate.) Praat
    /// upsamples too; its integer-factor-2 upsampling is inaccurate, so we
    /// don't follow it there (see `src/praatfan/sound.py`).
    pub fn resample(&self, new_rate: f64) -> Sound {
        if new_rate == self.sample_rate {
            return self.clone();
        }
        let resampled = crate::formant::resample(
            self.samples.as_slice().unwrap(),
            self.sample_rate,
            new_rate,
        );
        Sound {
            samples: Array1::from_vec(resampled),
            sample_rate: new_rate,
        }
    }

    /// Compute intensity contour.
    ///
    /// Intensity represents the loudness (energy) of the signal over time,
    /// measured in decibels (dB) relative to a reference pressure.
    ///
    /// # Arguments
    ///
    /// * `min_pitch` - Minimum pitch in Hz. This determines the window size
    ///   used for analysis. Lower values = longer windows = smoother contour.
    ///   Typical value: 75 Hz for male voice, 100 Hz for female voice.
    /// * `time_step` - Time step in seconds. Use 0 for auto (0.8/min_pitch).
    pub fn to_intensity(&self, min_pitch: f64, time_step: f64) -> Intensity {
        crate::intensity::sound_to_intensity(self, min_pitch, time_step)
    }

    /// Compute pitch (F0) contour using autocorrelation method.
    ///
    /// The AC method from Boersma (1993) provides robust pitch tracking
    /// by computing the normalized autocorrelation of windowed frames
    /// and finding peaks corresponding to periodic components.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds. Use 0 for auto (0.75/floor).
    /// * `pitch_floor` - Minimum pitch in Hz. Typical: 75 Hz (male), 100 Hz (female).
    /// * `pitch_ceiling` - Maximum pitch in Hz. Typical: 300-600 Hz.
    ///
    /// # Algorithm
    ///
    /// 1. Window the signal with a Hanning window
    /// 2. Compute autocorrelation
    /// 3. Normalize by window autocorrelation (Boersma Eq. 9)
    /// 4. Find peaks in the normalized autocorrelation
    /// 5. Use Viterbi algorithm to find optimal path through candidates
    pub fn to_pitch_ac(&self, time_step: f64, pitch_floor: f64, pitch_ceiling: f64) -> Pitch {
        crate::pitch::sound_to_pitch_ac(self, time_step, pitch_floor, pitch_ceiling)
    }

    /// Compute pitch (F0) contour using cross-correlation method.
    ///
    /// The CC method computes normalized cross-correlation between
    /// the signal and itself at various lags. It's more robust to
    /// amplitude variations but may be less accurate for some signals.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds. Use 0 for auto (0.75/floor).
    /// * `pitch_floor` - Minimum pitch in Hz.
    /// * `pitch_ceiling` - Maximum pitch in Hz.
    pub fn to_pitch_cc(&self, time_step: f64, pitch_floor: f64, pitch_ceiling: f64) -> Pitch {
        crate::pitch::sound_to_pitch_cc(self, time_step, pitch_floor, pitch_ceiling)
    }

    /// Compute pitch (AC method) against a speech-scoped amplitude reference.
    ///
    /// Like [`Self::to_pitch_ac`], but the whole-file amplitude statistic is
    /// replaced by `reference_peak` (`None` = estimate internally via
    /// [`crate::speech_reference::estimate_speech_reference`]). Robust on
    /// long recordings where a single loud event would otherwise suppress
    /// voicing file-wide.
    pub fn to_pitch_ac_referenced(
        &self,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        reference_peak: Option<f64>,
    ) -> crate::error::Result<Pitch> {
        crate::pitch::sound_to_pitch_ac_referenced(
            self, time_step, pitch_floor, pitch_ceiling, reference_peak,
        )
    }

    /// Compute pitch (CC method) against a speech-scoped amplitude reference.
    ///
    /// See [`Self::to_pitch_ac_referenced`] for semantics.
    pub fn to_pitch_cc_referenced(
        &self,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        reference_peak: Option<f64>,
    ) -> crate::error::Result<Pitch> {
        crate::pitch::sound_to_pitch_cc_referenced(
            self, time_step, pitch_floor, pitch_ceiling, reference_peak,
        )
    }

    /// Compute harmonicity (HNR) using autocorrelation method.
    ///
    /// Harmonicity measures the ratio of harmonic (periodic) energy to
    /// noise energy, expressed in decibels. Higher values indicate more
    /// periodic (voiced) signals.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds
    /// * `min_pitch` - Minimum pitch in Hz (determines analysis window)
    /// * `silence_threshold` - Frames below this amplitude ratio are marked silent (0-1)
    /// * `periods_per_window` - Number of pitch periods per analysis window.
    ///   Typical value: 4.5 for AC method.
    ///
    /// # Formula
    ///
    /// HNR = 10 × log₁₀(r / (1-r))
    ///
    /// where r is the normalized autocorrelation at the pitch period
    /// (from Praat manual, Harmonicity.html).
    pub fn to_harmonicity_ac(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
    ) -> Harmonicity {
        crate::harmonicity::sound_to_harmonicity_ac(
            self,
            time_step,
            min_pitch,
            silence_threshold,
            periods_per_window,
        )
    }

    /// Compute harmonicity (HNR) using cross-correlation method.
    ///
    /// Uses the CC pitch method internally, which may give different
    /// results than the AC method for some signals.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds
    /// * `min_pitch` - Minimum pitch in Hz
    /// * `silence_threshold` - Silence threshold (0-1)
    /// * `periods_per_window` - Number of periods per window.
    ///   Typical value: 1.0 for CC method.
    pub fn to_harmonicity_cc(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
    ) -> Harmonicity {
        crate::harmonicity::sound_to_harmonicity_cc(
            self,
            time_step,
            min_pitch,
            silence_threshold,
            periods_per_window,
        )
    }

    /// Compute HNR (AC method) against a speech-scoped amplitude reference.
    ///
    /// See [`Self::to_pitch_ac_referenced`] for semantics.
    pub fn to_harmonicity_ac_referenced(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> crate::error::Result<Harmonicity> {
        crate::harmonicity::sound_to_harmonicity_ac_referenced(
            self,
            time_step,
            min_pitch,
            silence_threshold,
            periods_per_window,
            reference_peak,
        )
    }

    /// Compute HNR (CC method) against a speech-scoped amplitude reference.
    ///
    /// See [`Self::to_pitch_ac_referenced`] for semantics.
    pub fn to_harmonicity_cc_referenced(
        &self,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> crate::error::Result<Harmonicity> {
        crate::harmonicity::sound_to_harmonicity_cc_referenced(
            self,
            time_step,
            min_pitch,
            silence_threshold,
            periods_per_window,
            reference_peak,
        )
    }

    /// Compute formants using Burg's LPC method.
    ///
    /// Formants are resonance frequencies of the vocal tract, typically
    /// denoted F1, F2, F3, etc. They are crucial for vowel identification
    /// and speech analysis.
    ///
    /// # Arguments
    ///
    /// * `time_step` - Time step in seconds. Use 0 for auto (25% of window).
    /// * `max_num_formants` - Maximum number of formants to find. Typical: 5.
    /// * `max_formant_hz` - Maximum formant frequency in Hz. This determines
    ///   the resampling rate: signal is resampled to 2× this frequency.
    ///   Typical: 5000 Hz for a male speaker, 5500 Hz for a female speaker.
    /// * `window_length` - Window length parameter in seconds. The actual
    ///   window used is 2× this value (Praat convention). Typical: 0.025s.
    /// * `pre_emphasis_from` - Apply pre-emphasis starting from this frequency.
    ///   This boosts high frequencies to compensate for the -6 dB/octave
    ///   roll-off of the glottal source. Typical: 50 Hz.
    ///
    /// # Algorithm
    ///
    /// 1. Resample to 2× max_formant_hz (two-stage resampler, either direction)
    /// 2. Apply pre-emphasis filter
    /// 3. For each frame:
    ///    a. Apply Gaussian window
    ///    b. Compute LPC coefficients using Burg's algorithm
    ///    c. Find roots of the LPC polynomial via companion matrix eigenvalues
    ///    d. Convert roots to formant frequencies and bandwidths
    pub fn to_formant_burg(
        &self,
        time_step: f64,
        max_num_formants: usize,
        max_formant_hz: f64,
        window_length: f64,
        pre_emphasis_from: f64,
    ) -> Formant {
        crate::formant::sound_to_formant_burg(
            self,
            time_step,
            max_num_formants,
            max_formant_hz,
            window_length,
            pre_emphasis_from,
        )
    }

    /// Compute Burg-LPC formants for each ceiling in `maximum_formants`.
    ///
    /// Equivalent to calling [`Sound::to_formant_burg`] once per ceiling with
    /// all other parameters fixed. Parallelized with rayon on native targets;
    /// sequential fallback on `wasm32`.
    pub fn to_formant_burg_multi(
        &self,
        time_step: f64,
        max_num_formants: usize,
        maximum_formants: &[f64],
        window_length: f64,
        pre_emphasis_from: f64,
    ) -> Vec<Formant> {
        crate::formant::sound_to_formant_burg_multi(
            self,
            time_step,
            max_num_formants,
            maximum_formants,
            window_length,
            pre_emphasis_from,
        )
    }

    /// Compute spectrogram (time-frequency representation).
    ///
    /// The spectrogram shows how spectral energy varies over time,
    /// providing a visual representation of the sound's frequency content.
    ///
    /// # Arguments
    ///
    /// * `window_length` - Window length in seconds. Determines the
    ///   trade-off between time and frequency resolution. Shorter windows
    ///   give better time resolution, longer windows give better frequency
    ///   resolution.
    /// * `max_frequency` - Maximum frequency to include in Hz.
    /// * `time_step` - Time step between frames in seconds.
    /// * `frequency_step` - Frequency resolution in Hz.
    pub fn to_spectrogram(
        &self,
        window_length: f64,
        max_frequency: f64,
        time_step: f64,
        frequency_step: f64,
    ) -> Spectrogram {
        crate::spectrogram::sound_to_spectrogram(
            self,
            window_length,
            max_frequency,
            time_step,
            frequency_step,
        )
    }
}

impl std::fmt::Display for Sound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Sound({} samples, {} Hz, {:.3}s)",
            self.n_samples(),
            self.sample_rate,
            self.duration()
        )
    }
}
