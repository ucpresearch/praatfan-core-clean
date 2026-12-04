# Pipe spec: `sound` analysis (the decoded samples)

Status: implemented in `praatfan-open-pipe` (MIT) on 2026-12-03 for 0.1.18;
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
| `start_time`, `end_time` | absent | return only the samples whose centre time `(i + 0.5) / sample_rate` lies in `[start_time, end_time]`, both ends inclusive (either may be absent; `null` = absent). Non-finite values and `start_time > end_time` are errors |

Every key is optional; unknown keys are errors, as for every analysis. The
sound is the request's single channel (`channel` for multichannel files), the
same samples every other analysis in the request sees.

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
  whole sound; `x1` its centre time, `(first_sample + 0.5) / sample_rate`.
- A range that selects nothing gives `n_samples: 0`, `samples_b64: ""`,
  response `ok: true` (`first_sample` is then where the range would start,
  clamped to the sound's length).
