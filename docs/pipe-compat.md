# Pipe key `compat` (since 0.1.18)

Open engine only (praatfan-open-pipe and the `"wasm"` bundle). The GPL
engines (`"gpl"`, `"gpl_wasm"`) are always Praat-compatible: hosts never
send them this key, and a `compat` setting is simply satisfied there.

## The key

Top level of a request, next to `gapless`:

```json
{"wav_path": "a.wav", "compat": "praat", "analyses": [ ... ]}
```

| Value | Meaning |
|---|---|
| absent, `"default"` | The engine's own defaults. On the open engine these never change between releases. |
| `"praat"` | Get as close to Praat's own output as the engine can, for every analysis in the request. |

Any other value is an error. An open engine that predates the key refuses
it as an unknown field, so hosts send it only when it is set, and only to
the open engines.

`compat` changes defaults, never explicit settings: a parameter written in
the request wins over the mode. With `"praat"`, `gapless` defaults to
`"praat"` (Praat's own MP3 start and end; see `docs/pipe-sound.md`).

When the request carries the key, the response echoes it as
`"compat": "<value>"` next to `"version"`, so a caller can tell that the
engine applied it. Without the key there is no echo, and the response is
byte-identical to that of earlier releases.

## What `"praat"` changes on the open engine

Filled in as each item lands, with the measured effect.
How each rule was found, with the experiments and scripts:
`docs/compat-findings.md`.

Black-box against Praat 6.1.38 (parselmouth 0.4.x), 70 dev files (60 TIMIT
test utterances, ten one-minute Buckeye chunks), per frame. Medians of
|ours - Praat| on frames both call voiced/defined. The Rust engine (binary,
wasm, praatfan_rust) and the Python engine score the same
(`scripts/compat/score.py rust_compat` / `compat`, 2026-12-09; Rust engine
rescored 2026-12-10).

| Analysis | Default behaviour | With `compat: "praat"` | Default → compat |
|---|---|---|---|
| pitch AC | odd window; parabolic refinement; octave bonus anchored at the floor; strength reported with the bonus; candidates only between floor and ceiling | even window of 2·floor(n/2) samples, n = 3/floor·sr; sinc refinement (Boersma 1993, eq. 22, depth 70, Brent maximisation); bonus anchored at the ceiling, R = r − OctaveCost·log2(ceiling/F); bare r reported; candidates from lag 2 kept above VoicingThreshold/2, ranked with the bonus, those above the ceiling dropped | F0 median 0.02 → 1e-5 Hz, p99 0.008 Hz; voicing disagreements 1754 → 108 of 80,724 frames |
| pitch CC | as AC | as AC, with a window of 2·round(n/2) samples and eq. 22 depth limited symmetrically by the distance to lag 0 (a forward correlation is not even); sampled maxima only up to the largest odd lag ≤ floor(sr/floor) − 3; local peak over the correlated segment centred on the frame; the window placed by its start time, t − half its duration | F0 median 1e-5 Hz, p99 1.13 → 0.016 Hz; voicing disagreements 8 of 242,376 frames |
| pitch | `max_candidates` absent = 15 voiced + the unvoiced | Praat's 15, unvoiced included | (in the above) |
| pitch, HNR | silence reference = 99.99th percentile of abs(x) | the absolute maximum | (in the above; frame times as Praat's, bit-exact) |
| harmonicity AC | Hanning window | Gaussian window of twice the length (Praat's "very accurate"), 2·floor(n/2) samples, on the usual frame grid | median 0.18 → 0.002 dB, p99 0.10 dB; state disagreements 3278 → 297 of 80,164 |
| harmonicity CC | ceiling 600 Hz | Nyquist ceiling (Boersma 1993, sec. 4), which matches once Praat's candidate rules are used | median 0.16 → 0.0001 dB, p99 2.6 dB; state disagreements 197 of 80,817 |
| intensity | Kaiser β = 20; silence = -inf (JSON null) | Kaiser β = 20.2392090 (measured from unit-impulse responses) over the window's exact duration: half width 3.2/min_pitch·sr samples, fraction included, the shape taken at offset / half width; Praat's frame-centre arithmetic; -300 dB | 0.0033 → under 0.0005 dB on every frame; median 7e-10 dB at 45 other settings |
| formant | resample to floor(n·to/fs) samples, axis at (k + 0.5)/to; frames over the original duration; odd Gaussian window | Praat's resampler (length round(n·to/fs), centred axis, its low-pass cut, eq. 22 interpolation, and Praat's separate spectrum-widening method when the rate exactly doubles; exact to ~1e-14); frames over the resampled sound with Praat's frame times (bit-exact); window of floor(2·window_length·2·ceiling) samples starting at floor(position) − n/2 + 1, Gaussian scaled by (mid + 1) | F1 0.45 → median 1e-5 Hz, p99 0.0011 Hz, max 0.66 Hz; formant-count mismatches 0 of 129,012 frames |
| band energy | every whole bin from floor(f_min/df) to ceil(f_max/df) | each bin as a rectangle one bin wide around its centre, cut at 0 Hz, the Nyquist frequency and the band's ends | equal to Praat's *Spectrum: Get band energy* to 1e-13 relative on 301 random bands of one spectrum; the default counts up to about one bin too much at each end |
| spectrogram | plain STFT grid | not implemented: unchanged under compat. Findings so far (grid fits 9/9 settings, values within ~2 %) in docs/compat-findings.md | — |
| decoding | `gapless` true | `gapless` `"praat"`: Praat's MP3 start and end (frames counted in the file, header frame as silence, first 625 samples and frames without 8 bytes after them dropped) | MP3 length and samples equal Praat's on 244 of 246 test channels (9 rates, 4 encoders; the other 2 are a file damaged mid-stream); not on MPEG-2 intensity stereo, where Praat departs from ffmpeg and lame |

### Settings other than the defaults

The table's numbers are at Praat's default settings, where every window is
a whole number of samples at the dev set's 16 kHz. At other settings the
window is a fraction of a sample long, and how Praat turns that into
samples matters as much as any other rule above. Measured on three test
files (16, 24 and 48 kHz) at 15 pitch floors from 55 to 120 Hz and ten
formant ceiling / window pairs (`scripts/compat/window_lengths.py`,
2026-12-10; medians of |ours − Praat| per setting, then the median and the
worst setting):

| Analysis | Median setting | Worst setting |
|---|---|---|
| formant F1 | 2e-5 Hz | 6e-5 Hz |
| pitch AC | 7e-5 Hz | 2e-4 Hz |
| pitch CC | 1e-3 Hz | 1e-2 Hz |
| harmonicity AC | 7e-4 dB | 4e-3 dB |
| harmonicity CC | 3e-4 dB | 9e-3 dB |
| intensity | 7e-10 dB | 1e-9 dB |

Cross-correlation is the least settled: its remaining error does not depend
on the window length (it is the same at whole-sample windows).

Up to 0.1.18-rc4 compat rounded these lengths to the nearest sample. That
was right only when the length was whole; otherwise formants were off by
0.3 Hz at the median, pitch AC by 5e-3 Hz and intensity by 3e-4 dB.

## In the hosts

The setting applies to whichever engine runs; on a GPL engine it is a no-op.

- R: `pf_compat("praat")` or `pf_engine(compat = "praat")` for the session
  (stored in `options(praatfan.compat)`), then `PRAATFAN_COMPAT`; `compat =`
  on `pf_analyze`, `pf_pitch`, `pf_formants`, `pf_intensity`,
  `pf_harmonicity` and `pf_band_energy` wins. Only `"praat"` is sent, and
  only to `"open"` and
  `"wasm"`, and only in a request with an analysis it changes. For the
  others (spectral moments, spectrogram, sound) its one effect,
  on an MP3, is sent as `gapless: "praat"`.
- Python: `compat=` on every analysis method of `praatfan.Sound` wins, then
  `praatfan.set_compat()` / `set_backend(name, compat="praat")`, then
  `PRAATFAN_COMPAT`, then `compat = "praat"` in `praatfan.toml` or
  `~/.praatfan/config.toml`. `call()` follows the session setting.
  praatfan, praatfan_rust (`compat=True` on its methods) and praatfan_wasm
  apply it; parselmouth and praatfan_gpl ignore it. The `*_referenced`
  methods replace Praat's amplitude reference by design: there it is ignored
  with a `CompatIgnoredWarning`.
  Decoding happens when the file is loaded, so it follows the session
  setting at that moment (or `Sound(path, gapless=...)`), not a method's
  `compat=`: with the session at `"praat"` the open backends decode an MP3
  with `gapless="praat"`. That (and `gapless=False`) needs praatfan_rust
  0.1.18+ or the wasm bundle.
- JavaScript (the typed classes of the WASM package): an optional last
  argument on `Sound.to_pitch_ac`, `to_pitch_cc`, `to_formant_burg`,
  `to_intensity`, `to_harmonicity_ac` and `to_harmonicity_cc`: `"praat"`,
  or `"default"` / omitted. A typed call gives the same numbers as a pipe
  request with the same settings (`rust/wasm-v8/smoke.mjs` checks this).
  There is no session-wide switch. `Sound.from_wav` reads WAV and SPHERE
  only, so the MP3 window does not arise there.
- Rust: `sound_to_pitch_internal_compat`, `sound_to_harmonicity_compat`,
  `sound_to_intensity_compat` and `sound_to_formant_burg_compat` take a
  `compat: bool`; the older entry points are unchanged.
