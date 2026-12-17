# Where each rule of the default mode comes from

This table lists the constants and conventions of the default mode
(`compat` absent), one row each, with what backs it. It exists to show
what is still missing: rows marked **open** have no document and no
recorded experiment behind them yet.

The rules that only `compat = "praat"` uses are in `docs/pipe-compat.md`
and `docs/compat-findings.md`; every one of them is read from Praat's
output by a script in `scripts/compat/` or `scripts/cleanroom/`.

## Kinds of backing

| Mark | Meaning |
|---|---|
| **doc** | Stated in a published paper or in Praat's manual. |
| **read** | Read from Praat's output by a script that `scripts/compat/run_all.py` re-runs, with saved output. The default mode does what Praat does here. |
| **own** | praatfan's own choice. It was not taken from Praat and is not meant to equal Praat. |
| **differs** | Started as an approximation of Praat, and a recorded script now shows that Praat does something else. The default keeps its value because defaults never change. |
| **old script** | An experiment exists in `scripts/` but it is not part of `run_all.py` and has no saved output. |
| **open** | Claimed in a comment or in the history, with no document and no script. |

Scripts are named without their directory: `x.py` is
`scripts/compat/x.py`, and `sNN` is a script in
`scripts/cleanroom/pitch_cc_frames/`.

## Pitch

| Rule | Backing | Source |
|---|---|---|
| Default settings (75 Hz, 600 Hz, 0.45, 0.03, 0.01, 0.35, 0.14) | doc | Praat manual, Boersma (1993) |
| AC time step 0.75/floor; CC 0.25/floor | doc (AC), read | `frame_grid_forms.py` |
| AC window of 3 periods, CC of 2 | doc (AC), read | `frame_grid_forms.py` (margins), s45 |
| Frame count floor((duration − window)/step) + 1, frames centered | read | `frame_grid_forms.py`, 160 of 160 per analysis |
| Duration written n·(1/rate), no epsilon in the floor | read | `frame_grid_forms.py` (tie lengths) |
| Hanning window for AC | doc | Boersma (1993) |
| Gaussian window for "very accurate" | doc | Boersma (1993), postscript |
| Frame placement with "very accurate": 6 periods left free | read | `default_checks.py`, 120 of 120 |
| r divided by the window's autocorrelation | doc | Boersma (1993), eq. 9 |
| Local mean subtracted | doc | Boersma (1993), step 3.2 |
| Unvoiced strength | doc | Boersma (1993), eq. 23 as printed |
| Octave cost anchored at the floor | doc | Boersma (1993), eq. 24. Praat's output follows the ceiling: `viterbi_praat_cands.py` |
| Path finder costs, scaled by 0.01/step | doc | Boersma (1993), eq. 27; Praat manual |
| Path finder tie rules | own | |
| Parabolic refinement of the peak | doc | Boersma (1993), eq. 21. Praat's output follows eq. 22: `sinc_depth.py` |
| Strength = the sampled peak; guards 1e-10 and \|δ\| < 1 | own | |
| Candidates from ceil(rate/ceiling) to floor(rate/floor) | doc (range), read (upper end) | Boersma (1993); `longest_lag.py`. Praat also keeps candidates above the ceiling: `candidate_rules.py` |
| Without `max_candidates`: 15 voiced plus the unvoiced | own | Praat's 15 include the unvoiced: `candidate_rules.py` |
| With `max_candidates`: max(n, floor(ceiling/floor)) candidates | read | `candidate_rules.py`, 42 of 42 |
| Silence reference = 99.99th percentile of \|x\| | own | deliberately not Praat's (the absolute maximum). Chosen in 2026-04 by least voicing disagreement with the GPL sibling engine's output (no script saved); what the choice buys is measured independently by `silence_reference_stability.py` |
| Window length rounded, made odd | own | Praat's is even: `window_support.py` |
| Window centered on round(t·rate) | own | Praat's placement: `center_index_forms.py` |
| Rounding half away from zero | own | chosen so Python and Rust agree |
| Samples outside the sound count as zero | own | |
| Local peak over the central 2·floor(P/2) + 1 samples, Hann-weighted for AC | differs | `local_peak_region.py`: Praat uses 2·floor(P/2) + 2 (AC) and 2·floor(P/2) − 2 (CC) |
| CC segment of round(P) − 3 samples starting half a window + 1 before the center | differs | s11, s47: Praat uses 2·floor(P/2) − 2 from floor((t − 1/floor)·rate − 0.5) |
| CC mean over the whole window | differs | s14, s15: Praat uses the 2·floor(P) samples around t |
| Query in semitones: 12·log2(f/100) | read | `default_checks.py` |
| Query in mel: 1127·ln(1 + f/700); in ERB: 21.4·log10(0.00437·f + 1) | own | published scales (O'Shaughnessy 1987; Glasberg & Moore 1990). Praat's output follows 550·ln(1 + f/550) and 11.17·ln((f + 312)/(f + 14680)) + 43 (`default_checks.py`); `compat = "praat"` uses those |
| An unknown query unit is an error | own | a query never answers in Hertz without saying so |
| Nearest-voiced rule in queries | own | |

## Harmonicity

| Rule | Backing | Source |
|---|---|---|
| 10·log10(r/(1 − r)) | doc | Praat manual; Boersma (1993), eq. 4 |
| Default settings (0.01 s, 75 Hz, 0.1, 4.5 or 1.0 periods) | doc | Praat manual |
| AC: Nyquist ceiling, voicing threshold 0, no path finder | doc | Boersma (1993), sec. 4 |
| AC frames leave twice the periods per window free; CC the periods plus one | read | `frame_grid_forms.py`; s30 |
| −200 dB where there is no periodicity | read | `markers_and_references.py` |
| At least 3 periods per window for AC | read | `edge_cases.py` |
| nan where 1 − r is below f64 epsilon | own | |
| CC ceiling of 600 Hz | own | Praat searches to the Nyquist frequency: `hnr_ceiling.py` |
| Queries skip the −200 and nan markers | own | |

## Intensity

| Rule | Backing | Source |
|---|---|---|
| Time step 0.8/floor | doc, read | Praat manual; `frame_grid_forms.py` |
| Window of 6.4/floor | read | `frame_grid_forms.py` (margin), `int_impulse.py` (support) |
| Frame count and centered grid | read | `frame_grid_forms.py` |
| Kaiser window, β = 20 | doc | the manual's "Kaiser-20". Praat's weights fit β = 20.239: `int_impulse.py` |
| Mean subtracted: the plain mean of the frame | doc, read | Praat manual; `intensity_mean.py` |
| Weighted mean square, Σx²w / Σw | read | `int_impulse.py` |
| Reference 4·10⁻¹⁰ Pa² | doc, read | Praat manual; `markers_and_references.py` |
| Silence = −inf | own | Praat reports −300 dB: `markers_and_references.py` |
| Window length rounded, made odd; shape taken at offset/mid; center round(t·rate − 0.5) | own | Praat's: `window_support.py`, `int_impulse.py` |
| Bessel series stops below 1e-17 of the total | own | |
| Cubic interpolation as the query default | read | `default_checks.py` |

## Formant

| Rule | Backing | Source |
|---|---|---|
| Default settings (5, 5500 Hz, 0.025 s, 50 Hz), step = window/4 | doc | Praat manual |
| Resample to twice the ceiling, upward too | doc, read | Praat manual; `markers_and_references.py` |
| Resampling depth 50 | read | `markers_and_references.py` (depths 1 to 100) |
| Two stages: low-pass in the frequency domain, then sinc interpolation | doc, read | Praat manual "Sound: Resample"; `resample_blackbox.py` |
| 1000 zeros before the sound; FFT of the next power of two ≥ n + 2000 | read | `resample_pad.py`; `cleanroom/resample_lowpass` s14 |
| Low-pass cut at bin floor(ratio·nfft/2) | differs | `cleanroom/resample_lowpass` s13: Praat's cut |
| Output length floor(n·new/old); output m at (m + 0.5)·ratio − 0.5 | differs | `resample_axis_forms.py`: Praat rounds the length and centers the axis |
| Interpolation under a symmetric Hann of half-width depth + 0.5 | differs | `resample_blackbox.py` E1: Praat's taper is eq. 22's |
| Whole-signal FFT up to 2²⁵ points, blocks beyond | own | |
| Same-rate test \|old − new\| < 1e-6 | own | |
| Pre-emphasis α = exp(−2πF·dt), first sample unfiltered | doc, read | Praat manual; `edge_cases.py` |
| Window = twice the window length | doc, read | Praat manual; `frame_grid_forms.py` |
| Gaussian, α = 12, edge value subtracted | read | s82, s85 (other α and the plain Gaussian are 1 Hz or more off); older: `scripts/tune_window.py` |
| Gaussian scaled by mid, zero at the outermost sample; window rounded and made odd; center round(t·rate) | differs | s85, `window_support.py`: Praat scales by mid + 1 and uses floor(2·window/dx) samples |
| Frames over the original duration | differs | `fmt_t1_forms.py`: Praat places them over the resampled sound |
| Poles = 2 × formants, halves allowed | doc | Praat manual |
| Burg's recursion | doc | Childers (1978), pp. 252–255 |
| Burg guards (stop below 1e-30; short frames) | own | |
| Roots as eigenvalues of the companion matrix; polishing | doc | Press et al., ch. 9.5 |
| Polishing: 10 iterations, 1e-10 | own | |
| Roots outside the unit circle reflected | doc | Markel & Gray (1976) |
| F = θ·rate/2π, B = −ln r·rate/π | read | `default_checks.py` (ratio to Praat's bandwidth 1.000000000000 on 726 formants) |
| Formants kept between 50 Hz and ceiling − 50 Hz; bandwidth above 0 | doc, read | Praat manual; `edge_cases.py` |
| No formants in silent frames | read | `edge_cases.py` |
| Bark query: 7·asinh(f/650) | read | `default_checks.py` |

## Spectrum and band energy

| Rule | Backing | Source |
|---|---|---|
| FFT × dt | doc | Praat manual |
| N/2 + 1 bins of rate/N, N = n or ("fast") the next power of two, zeros added at the end | read | `default_checks.py`, 14 of 14, values to 7e-11 |
| Moments with power 2 | doc | Praat manual |
| Zero spectrum gives 0 | own | |
| Interior bins counted twice | read | `edge_cases.py` (whole-spectrum energy equals Σx²/rate) |
| Band = whole bins from floor(f1/df) to ceil(f2/df) | differs | `edge_cases.py`: Praat cuts bins at the band's ends |

## Spectrogram

Declared not Praat-exact (`docs/HISTORY.md`): a plain short-time Fourier
transform. Its window, grid and scaling are our own. What Praat does
instead is described, not implemented, in `docs/compat-findings.md`
("Spectrogram").

## Sound

| Rule | Backing | Source |
|---|---|---|
| `extract_part` rounds both ends to samples | read | `default_checks.py`, 300 of 300 |
| Per-window spectrum: 0.025 s, rectangular, clamped to the sound | own | our own API |
| Duration n/rate, first sample at half a period | doc | Praat manual (sampled signals) |

## Rust engine only

These differ from the Python engine in form, not in intent, and are our
own: the interpolation table of the resampler (2048 entries per sample,
cubic between them), the eigenvalue solver and its fallback, the
sinc guard near 0, clamps on strengths and on the Gaussian, and Bluestein's
method for FFT lengths with a prime factor above 13.

## Open rows, in one place

None on 2026-12-17.

Closed that day by `default_checks.py`: frame placement with "very
accurate", the query units, the intensity query default, spectrum size,
`extract_part`, and the bandwidth formula. Closed by
`silence_reference_stability.py`: the 99.99th percentile. It is our own
choice; the script records how stable voicing is under it and under five
other statistics when a tenth of a recording is left out (it is more
stable than Praat's maximum, and the 99.9th percentile is more stable
still). The original choice (2026-04-22) minimized frame-level voicing
disagreement with the output of the GPL sibling engine on one long
recording and the fixtures; that comparison used outputs only and no
script of it was saved.

## Rows marked "differs", in one place

These are the places where the default mode is known not to do what Praat
does. `compat = "praat"` covers items 1 to 6; item 7 has no compat
counterpart.

1. Pitch: local peak region; CC segment, start and mean; refinement by
   parabola; odd window and its center; octave anchor; candidates above
   the ceiling.
2. Harmonicity CC: the 600 Hz ceiling.
3. Intensity: β, window length and center; silence value.
4. Formant: resampler length, axis, cut and taper; window length, scale
   and center; frames over the original duration.
5. Band energy: whole bins.
6. Pitch queries in mel and ERB.
7. Spectrogram (not covered by compat).
