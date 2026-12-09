# Pipe key `compat` (draft, not frozen)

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
`false` (Praat keeps an MP3's encoder delay).

The response gains `"compat": "<value>"` next to `"version"`, so a caller
can tell what the engine applied.

## What `"praat"` changes on the open engine

Filled in as each item lands, with the measured effect.
How each rule was found, with the experiments and scripts:
`docs/compat-findings.md`.

Black-box against Praat 6.1.38 (parselmouth 0.4.x), 70 dev files (60 TIMIT
test utterances, ten one-minute Buckeye chunks), per frame. Medians of
|ours - Praat| on frames both call voiced/defined; Python engine so far.

| Analysis | Default behaviour | With `compat: "praat"` | Default → compat |
|---|---|---|---|
| pitch AC | odd window; parabolic refinement; octave bonus anchored at the floor; strength reported with the bonus; candidates only between floor and ceiling | even window; sinc refinement (Boersma 1993, eq. 22, depth 70, Brent maximisation); bonus anchored at the ceiling, R = r − OctaveCost·log2(ceiling/F); bare r reported; candidates from lag 2 kept above VoicingThreshold/2, ranked with the bonus, those above the ceiling dropped | F0 0.02 → 1e-5 Hz; voicing disagreements 1754 → 111 of 80,724 frames |
| pitch CC | as AC | as AC, with eq. 22 depth limited symmetrically by the distance to lag 0 (a forward correlation is not even); local peak over the correlated segment centred on the frame | F0 p99 1.13 → 0.25 Hz, median 1e-4 Hz; 613 frames we voice and Praat does not (open) |
| pitch | `max_candidates` absent = 15 voiced + the unvoiced | Praat's 15, unvoiced included | (in the above) |
| pitch, HNR | silence reference = 99.99th percentile of abs(x) | the absolute maximum | (in the above) |
| harmonicity AC | Hanning window | Gaussian window of twice the length (Praat's "very accurate"), on the usual frame grid | 0.18 → 0.002 dB; state disagreements 3278 → 295 of 80,164 |
| harmonicity CC | ceiling 600 Hz | Nyquist ceiling (Boersma 1993, sec. 4), which matches once Praat's candidate rules are used | 0.16 → 0.001 dB; p99 7.5 → 1.2 dB on 32 TIMIT files |
| intensity | Kaiser β = 20; silence = -inf (JSON null) | Kaiser β = 20.2392090 (measured from unit-impulse responses); Praat's frame-centre arithmetic; -300 dB | 0.0033 → 0.00005 dB |
| formant | resample to floor(n·to/fs) samples, axis at (k + 0.5)/to; frames over the original duration; odd Gaussian window | Praat's length round(n·to/fs) and centred axis; frames over the resampled sound; even window starting at floor(position) − n/2 + 1, Gaussian scaled by (mid + 1) | grid mismatches 10 → 0 files; F1 0.45 → 0.04 Hz. With Praat's own resampled sound the frames match to F1 1e-5 Hz: the rest is the resampler's stage-1 low-pass near the new Nyquist (open) |
| spectrogram | plain STFT grid | Praat's grid: steps raised to the documented minima; nfft = power of two ≥ max(window samples, sr/step); bands of floor(step/(sr/nfft)) FFT bins; values = band mean of the even-length Gaussian-windowed power / Σw² (grid fits 9/9 settings; values within ~2 % at 5 ms, not yet exact) | pending |
| decoding | `gapless` true | `gapless` false | |

## In the hosts

The setting applies to whichever engine runs; on a GPL engine it is a no-op.

- R: `pf_engine(compat = "praat")` for the session (or
  `options(praatfan.compat = "praat")` / `PRAATFAN_COMPAT`), and `compat =`
  on each `pf_*` call, which wins.
- Python: `set_backend(name, compat="praat")` / `praatfan.set_compat()`,
  `PRAATFAN_COMPAT`, or `compat = "praat"` in `praatfan.toml`.
