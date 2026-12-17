# Pipe spec: `sound` analysis (the decoded samples)

Status: implemented in `praatfan-open-pipe` (MIT) on 2026-12-03 for 0.1.18
(`sound`, then the top-level `gapless` key the same day);
proposed to `praatfan-gpl-pipe` (GPL). Both engines implement this text
independently. It describes requests and responses only; no implementation
is shared.

Purpose: hand the decoded audio back to the caller, so that hosts (the R
package's `pf_read_sound()`) can read every format the engine decodes
(MP3, Vorbis, FLAC, SPHERE incl. shorten, multichannel with `channel`)
without a decoder of their own.

## 1. Request

```json
{"type": "sound", "dtype": "f64le", "start_time": null, "end_time": null}
```

| key | default | meaning |
|---|---|---|
| `dtype` | `"f64le"` | `"f64le"` or `"f32le"`: encoding of `samples_b64`; anything else is an error |
| `start_time`, `end_time` | absent | return only the samples whose center time `(i + 0.5) / sample_rate` lies in `[start_time, end_time]`, both ends inclusive (either may be absent; `null` = absent). Non-finite values and `start_time > end_time` are errors |

Every key is optional; unknown keys are errors, as for every analysis. The
sound is the request's single channel (`channel` for multichannel files), the
same samples every other analysis in the request sees.

## 1a. Top-level `gapless` (decoding; affects every analysis)

```json
{"wav_path": "x.mp3", "channel": null, "gapless": false, "analyses": [...]}
```

| value | meaning |
|---|---|
| `true` | trim the MP3 encoder delay and padding (LAME/Xing header): the samples line up with the original audio, as libsndfile returns them |
| `false` | keep every decoded sample: an ffmpeg/LAME MP3 comes out 1105 samples late and 1152 samples longer than with `true` |
| `"praat"` | (open engine, 0.1.18 or later) Praat's start and end: every complete frame of the file followed by at least 8 more bytes, a LAME/Xing header frame included as silence, less the first 625 samples (found black-box, `docs/compat-findings.md`). On a LAME-tagged MP3 this starts 49 samples (MPEG-2) after `false`, or 527 samples of silence before it (MPEG-1); on an untagged one 625 samples after |
| absent | the engine's default: `true` on the open engine (`"praat"` under `compat: "praat"`), `false` on the GPL engine up to 0.1.18 (each engine's pre-existing behavior); the GPL engine's next release is reported to answer as `"praat"` when the field is absent |

- It concerns MP3 only. Every other format decodes to the same samples
  either way: Ogg Vorbis is always trimmed by its granule positions; WAV,
  FLAC and SPHERE have nothing to trim.
- It is a top-level request field, next to `channel`, because a request
  decodes its file once and every analysis sees that audio. Inside an
  analysis object it is an unknown key (an error).
- The samples transport (already-decoded samples) refuses it, as it refuses
  `wav_path` and `channel`.
- `null` means absent; any other value but `"praat"` is an error. An engine
  that predates `"praat"` refuses it as a non-boolean.
- `"praat"` needs the file's frames to be countable. If the stream
  changes MPEG version or sample rate, or uses the free-format bitrate, it
  falls back to `false`. Frames that are counted but fail to decode come
  out as zeros.
- None of the values matches Praat on MPEG-2 stereo files that use
  intensity stereo: Praat decodes those frames differently from ffmpeg and
  lame, and we keep the standard decode (lengths still match).

## 2. Result

```json
{"type": "sound",
 "sample_rate": 44100.0, "n_samples": 132300,
 "first_sample": 0, "x1": 1.1337868480725624e-05,
 "dtype": "f64le", "samples_b64": "..."}
```

- `samples_b64`: base64 (standard alphabet, padded, no line breaks) of
  `n_samples` values in `dtype`, little-endian.
- Values are the engine's decoded samples as used for analysis: float,
  nominally in [-1, 1]; no rescaling, dithering or resampling. `f64le` is
  bit-exact; `f32le` is the same values rounded to single precision
  (lossless for PCM of 24 bits or fewer).
- `first_sample` is the 0-based index of the first returned sample in the
  whole sound; `x1` its center time, `(first_sample + 0.5) / sample_rate`.
- A range that selects nothing gives `n_samples: 0`, `samples_b64: ""`,
  response `ok: true` (`first_sample` is then where the range would start,
  clamped to the sound's length).
