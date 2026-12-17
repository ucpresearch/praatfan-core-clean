# How praatfan's analyses were worked out

This is a summary of how each analysis reached its current form: what was
tested, what was kept, and what was tried and dropped. It covers January
2026 to the 0.1.17 release. The compatibility mode added in December 2026
has its own, more detailed record in `docs/compat-findings.md`. The working
log behind this summary is not published. It is long, partly superseded, and
mentions private infrastructure.

## Method

praatfan is a clean-room implementation. Its sources are:
- published papers, mainly Boersma (1993) for pitch and harmonicity and
  Childers (1978) for Burg's method;
- Praat's public manual;
- standard numerical methods (Press et al., *Numerical Recipes*);
- black-box tests: run Praat (through parselmouth) on a signal, compare its
  output with ours frame by frame, and keep the convention that matches.

Praat's source code and code derived from it were not consulted by anyone
writing this implementation. One other input must be named: in 2026-04 a
sibling project, a GPL implementation whose authors had read Praat's source,
passed on design notes. They contained no Praat code and described
hypotheses to test; the two-stage form of the resampler came from them (see
"Resampler" below). The notes were later removed from this repository, and
everything that had rested on them was derived again from the manual and
measurements, with the searches recorded in `docs/compat-findings.md`.

Most of this implementation was written with AI assistance. An assistant's
training data may include GPL code, so "the source was not consulted"
describes what the authors and the assistant were given, not what a model
may have absorbed. Before 0.1.19 the GPL sibling project reviewed this code
for parts whose origin was not documented by a recorded experiment. The
review said which parts could be tainted by prior knowledge, not how to fix
them. Those parts were derived
again from Praat's manual and output, and reimplemented in a clean-room
setting from that derivation alone (`scripts/cleanroom/`,
`docs/compat-findings.md`).

Every algorithm was validated in the same order:
1. frame count and frame times;
2. intermediate values Praat exposes, such as pitch strengths, number of
   formants and per-frame intensity;
3. final values, frame by frame, with attention to outliers rather than
   averages.

Python came first and Rust was ported from it. Both engines produce the same
values; since 0.1.11 the Rust results are bit-identical across thread counts,
and since 0.1.14 across machines.

**Goal (since 2026-11-03).** Correctness rather than exact Praat parity.
Where praatfan's answer is demonstrably more correct (shown on signals with
known truth), it stays. Arbitrary convention differences are documented, not
changed, because downstream users depend on stable values. Praat parity is
offered as an opt-in mode instead (`docs/pipe-compat.md`).

## Spectrum and spectral moments

The spectrum is an FFT scaled by the sampling period, zero-padded to a power
of two, positive frequencies only. The band-energy factor of 2 for interior
bins was confirmed by comparing full-band energy (Parseval). Bin count,
frequency step and all four moments matched parselmouth to 1e-14 on the
first try. Nothing about this analysis has changed since.

## Intensity

| When | Tested | Outcome |
|---|---|---|
| 2026-01 | Gaussian vs Kaiser windows, window length vs the documented 2× ratio, frame alignment | Gaussian (α 13.2) over 7.2/floor with left-aligned frames fitted best: median 0.006 dB, but up to 2 dB off in transitions |
| 2026-11 | Frame grid against random-length noise sounds (300 cases plus 130 boundary cases) | The grid is centered, n = floor((duration − 6.4/floor)/step) + 1. The 2026-01 window had been fitted against a grid 4 ms off |
| 2026-11 | Kaiser-20 (as the manual names it) over 6.4/floor on the corrected grid | Median 0.002 dB, max 0.3 dB (was 2–7 dB). Adopted |
| 2026-12 | Impulse sweep in compatibility mode | Praat's exact window and centering; see `compat-findings.md` |

Silence gives −∞ dB in praatfan; Praat reports −300 dB. This was kept by
decision, because callers rely on it.

## Pitch

**Core (2026-01).** Boersma (1993) was implemented as published:
- a Hanning window over 3/floor;
- the autocorrelation divided by the window's autocorrelation (eq. 9);
- several candidates per frame;
- the path finder (eqs. 23–27).

Frame timing was matched black-box: centered, n = floor((duration − window)/
step) + 1. Without the path finder there were octave errors; with it there
were none on the test file. A Gaussian window was tried and gave octave
errors, so Hanning stayed. Median F0 error was 0.014 Hz.

**Cross-correlation.** The first CC version correlated the shrinking overlap
of a two-period frame. In 2026-11, pairs of unit impulses a fixed lag apart
showed which samples Praat compares: a fixed segment before the frame center
against the same span shifted forward. This is the manual's "forward
cross-correlation". Switching to it (0.1.16) removed weak candidates near the
ceiling.

**Voicing.** This took several rounds.
- **2026-01:** silent frames with a DC offset were voiced. An empirical
  blend, strength = ½ r + ½ local intensity, fixed the test file. It had no
  basis in the paper.
- **2026-04:** a file with one loud click was almost entirely unvoiced. The
  silence reference was the single largest sample, so one click silenced
  everything else. Ten reference statistics were compared by voicing
  agreement on four files. The 99.99th percentile of |x| had the fewest
  disagreements and was balanced between false silence and false voicing.
  It was adopted and remains the default.
- **2026-11:** white noise was voiced in every frame (Praat: none). The cause
  was a missing step of Boersma's algorithm, subtracting the local mean
  (step 3.2), for which the 2026-01 blend had been standing in. The step was
  added and the blend removed: noise is now unvoiced.
- **2026-11:** eq. 23 had been misread. The printed form was confirmed
  black-box: with the path finder off, Praat stops voicing a slowly decaying
  tone exactly where local/global peak equals the silence threshold, for
  every voicing threshold.
- **2026-11:** which samples count as the frame's "local peak" was measured
  by sweeping unit impulses across frames and reading Praat's per-frame
  intensity. It is the central ±half floor period, Hann-weighted for AC.
- **2026-11:** the 99.99th-percentile reference was checked against phone
  labels on conversational speech. The single maximum left 24–60 % of vowel
  frames unvoiced on files with loud transients. The percentile voiced 82–91 %
  of vowel frames and almost nothing in silence. It was kept on purpose,
  although Praat uses the maximum.

**Robustness.** A NaN sample used to crash the Rust pitch path; since 0.1.17
it no longer does. For reference, Praat leaves every frame unvoiced
(checked black-box).

## Harmonicity

HNR is 10·log10(r/(1 − r)) from the pitch correlation (Boersma 1993 eq. 4;
the manual).

- **Raw correlation (2026-01).** HNR must use the raw correlation, without
  the octave bonus. The bonus pushed strengths above 1 and clipped HNR at
  100 dB.
- **CC window (2026-01).** The CC window is (periods + 1)/floor. Frame counts
  only match with the extra period, which the forward correlation needs.
- **Boundaries (2026-08).** About 3 % of frames reported a constant
  99.99999964 dB. With fewer than 3 periods per window the window's
  autocorrelation at the longest lag approaches zero, and dividing by it
  amplifies noise without bound. The table:

  | periods per window | window AC at the longest lag | worst r |
  |---|---|---|
  | 1.0 | ≈ 0 | 36 |
  | 3.0 | 0.47 | 1.13 |
  | 4.5 | 0.72 | 1.002 |

  Praat's command layer refuses fewer than 3 periods for AC, which fits. The
  boundary values were set from black-box runs:
  - r ≤ 0 gives −200 dB, as Praat does for silence and DC;
  - a correlation indistinguishable from 1 gives NaN rather than an invented
    number. Praat has no fixed ceiling: a pure sine gives 123 dB, a masking
    tone 129 dB.

  On sine plus noise at known HNR (30/20/10 dB) both engines are within
  0.5 dB of the truth.
- **48 kHz (2026-08).** A 48 kHz test file agreed poorly with Praat. Low-pass
  experiments traced this to 12–14 kHz speech energy. Harmonic stacks with
  noise at known power showed praatfan closer to the truth in every case.
  Near Nyquist, Praat barely responds to added noise, so its HNR is
  effectively band-limited and ours broadband. This was closed as a
  difference in definition, not a defect.
- **Settings (2026-11).** Harmonicity runs pitch with the settings of
  Boersma (1993, sec. 4): voicing threshold 0, no path finder, AC ceiling at
  Nyquist. Noise then gives values near Praat's (about −7 dB) instead of
  −200.

## Formant

**Core (2026-01).** The pipeline:
- resample to twice the ceiling;
- pre-emphasis (documented);
- a Gaussian window;
- Burg's method (Childers 1978);
- roots from the companion matrix (Numerical Recipes 9.5).

Root polishing and reflecting unstable roots were implemented and measured.
Polishing changed nothing in Python, since numpy's roots are already
accurate to 1e-14. Burg never produced an unstable root in 2540 roots. Large
errors were concentrated in low-energy frames: high-energy frames 0.84 Hz
mean, low-energy frames 14 Hz.

**The resampler is most of the error (2026-02).** An exhaustive sweep of 936
combinations of window, α, pre-emphasis, frequency limits and root handling
found nothing better than the baseline. Then Praat's own resampled sound was
fed into our Burg stage, and the 95th-percentile error sum dropped from 234 to
13 Hz. Resampling was therefore about 94 % of the formant error. Zero-padding
the FFT resampler helped (234 → 140). Plain windowed sinc, edge tapering,
polyphase and mirror padding did not.

**Two stages (2026-04).** Praat's manual ("Sound: Resample") describes two
steps when downsampling: an anti-aliasing low-pass, then sinc interpolation
"with a depth equal to Precision". The tested form was
- an FFT low-pass at the source rate,
- followed by windowed-sinc interpolation at the output positions.

The idea for this form first came from the sibling project's design notes
(see the top of this document). In
2026-12 it was derived again from the manual and impulse measurements alone,
and each stage was confirmed separately; see "Resampler" in
`docs/compat-findings.md`.

Against Praat's Resample on real audio the samples then agreed to a mean
of 2.7e-8. Formant error against Praat fell sharply: F1 mean 6.1 → 3.4 Hz,
F2 14.1 → 4.1 Hz, F2 p99 280 → 25 Hz. Each stage alone misses one property
Burg depends on. The FFT stage gives the long filter tail and the low-level
baseline in silent stretches; the sinc stage gives the precise phase. Later
changes kept the values while speeding it up:
- a precomputed kernel table with cubic interpolation, within 1e-14 of
  evaluating the kernel directly;
- chunked processing for very long files (0.1.17).

**Upsampling (2026-11).** Sounds below twice the ceiling were analyzed
without resampling. Praat's result on an 8 kHz file equals an explicit
resample to 11 kHz, exactly, so praatfan now resamples up too. Median error
on 8 kHz input fell from 48/165/216 Hz to 0.2/0.5/0.5 Hz (F1/F2/F3).

**Eigenvalues (Rust).** One frame made the QR iteration run forever on some
CPUs. It is now bounded, with a second solver as a fallback.

**Known differences, kept by decision (2026-11):**
- resample length (floor vs Praat's rounding);
- the output time axis at non-integer ratios;
- one extra frame at exact frame-count ties at 44.1/48 kHz.

**Conventions of the default mode that are praatfan's own** (measured
against Praat in `compat-findings.md`, kept because defaults do not move):
- the silence reference is the 99.99th percentile of |x| (Praat: the
  maximum);
- analysis windows have an odd number of samples around a center sample
  round(t·rate) (Praat: an even number, placed as described in
  "Where the window sits");
- the local peak covers 2·floor(P/2) + 1 samples (Praat: one more for
  autocorrelation, three fewer for cross-correlation);
- cross-correlation harmonicity searches up to 600 Hz (Praat: Nyquist);
- the default resampler's length, positions and low-pass cut.

At exact ×2 upsampling, praatfan's output is more accurate than Praat's,
measured against analytic signals. The compatibility mode reproduces Praat's
conventions where wanted.

## Spectrogram

A standard Gaussian STFT with the manual's 2× physical window. The time grid
matches Praat; the frequency grid and values do not. In 2026-10 it was
decided not to pursue exact parity. The 2026-12 black-box work found Praat's
frequency-band rule; see `compat-findings.md`.

## Numerical reproducibility

- **0.1.11:** parallel frame loops, bit-identical to serial at any thread
  count.
- **0.1.14:** every transcendental function goes through a pure-Rust math
  library, and every FFT through a vendored FFTPACK port. Results no longer
  depend on the CPU's math code path. The WASM build is byte-identical to
  native x86-64.
