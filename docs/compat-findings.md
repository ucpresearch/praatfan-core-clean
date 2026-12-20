# How the `compat = "praat"` rules were found

This is the record of the black-box work behind praatfan's Praat-compatibility
mode (`compat`, spec draft in `docs/pipe-compat.md`). For each difference it
gives the observation that raised the question, the experiment that settled
it, the numbers, and what is still open. Every rule here was found by
looking at Praat's *outputs*. Praat's source code was not consulted. The
other sources are Boersma (1993) and Praat's public manual, cited where
used, with two exceptions that `docs/HISTORY.md` discloses: design notes
passed on in 2026-04 by a GPL sibling project, from which the two-stage form
of the resampler came (re-derived here in "Resampler", E1 to E6), and the
choice of the default mode's silence reference, which was made by comparing
voicing with that project's output (see "The silence reference").

Started 2026-12-08. Python engine first; the Rust engine follows the same rules.

## Ground rules

- **Oracle:** Praat 6.1.38 through parselmouth 0.4.7. Besides the usual
  queries, parselmouth exposes the inside of a Pitch object:
  `Pitch.get_frame(i).candidates` gives every candidate (frequency, strength;
  the unvoiced candidate is stored as (0, 0)), and `.intensity` gives the
  frame's local intensity used by the silence term. Most pitch findings come
  from comparing candidate lists, not just final F0.
- **Probes:**
  - Unit impulses, alone or in faint noise, show which samples an analysis
    reads and with what weight.
  - Random noise sounds of random length and sample rate test grid rules.
  - Real speech is used for everything else.
- **Defaults never move.** `compat` is off by default. With it off, every
  analysis is bit-identical to the release before it: a SHA-256 over all
  outputs on the test fixtures is compared before and after each change.

## The dev set and the scorer

`scripts/compat/devset.py` builds 70 files:
- 60 TIMIT TEST sentences, one per speaker;
- 10 one-minute Buckeye chunks.

Both corpora are licensed. The copies and Praat's cached outputs stay in a
scratch directory outside the repository, and no audio is ever committed.

`scripts/compat/score.py ARM [analysis]` compares an *arm* (a function in
`scripts/compat/arms.py`) frame by frame with Praat's cached output:

| Analysis | Metrics |
|---|---|
| pitch | `ref_only` / `arm_only`: frames only Praat / only we call voiced; `octave`: F0 ratio off by more than 20 %; `dF0`: \|F0 difference\| on frames both voice; `dS`: strength difference |
| HNR | `state_disagree`: −200 dB on one side, a value on the other; `dH`: \|difference\| where both are finite |
| intensity | `dI` per frame |
| formant | `grid_mismatch` (different frame count); `n_mismatch` (number of formants); `dF1..3` |

`base` is praatfan with defaults and `compat` is the `compat=True` path.
Medians and 99th percentiles are over frames, not over files.

## Summary

| Analysis | Default → compat | State |
|---|---|---|
| Pitch AC | F0 median 0.0145 → 0.00001 Hz, p99 0.49 → 0.008 Hz; voicing disagreements 1754 → 108 of 80,724 | solved |
| Pitch CC | F0 p99 1.13 → 0.23 Hz, median 0.0001 Hz; voicing 613 → 35 + 44 frames | p99 tail: 15 Hz errors at 500–600 Hz |
| HNR AC | median 0.18 → 0.0019 dB, p99 6.4 → 0.10 dB; state disagreements 3278 → 295 | solved |
| HNR CC | median 0.16 → 0.0008 dB; full dev set p99 2.6 dB, state disagreements 204 (were 634) | tail follows pitch CC |
| Intensity | median 0.0033 → < 0.00005 dB, max 1.83 → < 0.0005 dB | solved |
| Formant | grid mismatches 10 → 0 files; F1 median 0.45 → 0.00001 Hz, p99 → 0.001 Hz, max 0.66 Hz | solved |
| Spectrogram | grid rule found, values within ~2 % | not implemented |

## Pitch (AC)

Baseline on the dev set: F0 median 0.0145 Hz, p99 0.49 Hz. We voiced 1695
frames that Praat leaves unvoiced and missed 59. Our reported strength was
0.0077 above Praat's on every voiced frame.

The work went in arms: each letter is one hypothesis, switched on in
`arms.py`, and arms combine (`SMKAOR` = all six).

### R: the reported strength is the bare correlation

The constant +0.0077 matched the octave bonus that we add to the strength
before reporting it. Arm R reports the correlation without the bonus: strength
median difference 0.0077 → 0.0013. Voicing and F0 don't change, since the
bonus still enters the path finder.

### S: sinc refinement (Boersma 1993, eq. 22)

Boersma (1993, eqs. 21–22) gives two ways to refine a peak between lags: a
parabola, which we used, and a windowed sinc. Arm S evaluates r at fractional
lags with eq. 22 and maximizes it with Brent's method (Press et al.).
- **Effect:** F0 median 0.0145 → 0.0052 Hz.
- **Depth:** 70. The value was not found by the sweep: it had been the
  default of our sinc helper since 2026-01, and it is documented. Praat's
  manual page "vector value interpolation" describes "sinc70" as sinc
  interpolation with a depth of 70 samples on each side under a Hanning
  window, with the depth reduced near the edges, and "vector peak
  interpolation" says the sinc70 maximum is found with Brent's method. The
  manual describes these for queries on sampled signals; that pitch analysis
  refines its peaks this way is the black-box finding. A standalone frame
  comparison (`ac_frame_search.py`, and the depth sweep in
  `ac_taper_depth_search.py`) tried depths 3, 5, 10, 20, 70 and 200: 70 was
  best by an order of magnitude. Shallower depths under-fit, and 200 reached
  past the window. A recorded sweep of 20 depths is in "The sinc depth,
  swept" below.
- **Taper:** eq. 22's denominators are φ_l + N on the left and φ_r + N on the
  right, not a symmetric N or N + ½.
- **Negative lags:** taps at negative lags are mirrored, since the AC is even.
- **Sampling grid:** the paper also suggests evaluating on a half-sample grid
  with N up to 500. That variant was worse than integer-grid depth 70 and was
  dropped.

**Is sinc better, or just closer to Praat?** `synthetic_truth.py` runs
signals with a known F0 through both paths:
- **Band-limited pulse trains** (eq. 32, closest to speech): sinc is 5–200×
  closer to the truth at 100–470 Hz and 40 dB SNR, and 2–24× at 10 dB.
- **Pure sines in noise:** no gain, and at 10 dB SNR sinc is slightly worse
  (0.4–0.9×). A sine's correlation is itself a cosine, which a parabola fits
  well.
- **The 311 Hz pulse train:** the default path is 156 Hz off because it picks
  the wrong octave. That comes from the octave-bonus anchor (O below), not
  from refinement.

### M: the silence reference is the absolute maximum

Our default silence reference is the 99.99th percentile of |x|, chosen in
2026-04 for robustness to clicks; that choice stays the default. Arm M uses
max|x|. Voicing disagreements fell from 1754 to 569, with no F0 change.
This was the largest single voicing change before O.

### K and A: which peaks become candidates

Comparing candidate lists frame by frame (`pitch_stages.py`) showed Praat
keeps far fewer candidates than we did: 55,179 of ours had no Praat
counterpart. Three measurements settled the recruitment rule:

- **The cut is VoicingThreshold/2 on the bare correlation.** The smallest
  candidate strength Praat keeps, across VT 0.2 / 0.45 / 0.7 and octave cost
  0 / 0.05, for AC and CC:

  | method | VT | min kept strength (bare r) |
  |---|---|---|
  | AC | 0.20 / 0.45 / 0.70 | 0.10018 / 0.22542 / 0.35042 |
  | CC | 0.20 / 0.45 / 0.70 | 0.10005 / 0.22504 / 0.35021 |

  The cut doesn't move with octave cost, so it applies before the bonus.
- **Recruitment starts at lag 2 and ignores the ceiling.** The highest
  candidate frequencies sit near sr/2 (7.5–8.2 kHz at 16 kHz, lags of about
  2 samples). The lowest are at the floor (AC 74.95 Hz; CC 76.56 Hz, i.e. lag
  209 at 16 kHz).
- **Candidates above the ceiling never win.** The highest selected F0 on the
  whole dev set is 599.78 Hz with a 600 Hz ceiling.

Rule (arms K and A): keep sampled maxima from lag 2 whose refined height
exceeds VT/2; rank them by height plus octave bonus; keep the best
max(n, floor(ceiling/floor)) − 1, where n is Max. number of candidates; drop
those above the ceiling.

### O: the octave bonus is anchored at the ceiling

`viterbi_praat_cands.py` feeds Praat's own candidates and intensities through
our path finder (eqs. 23, 24, 27). If the outcome matches Praat, the path
finder is right and remaining differences are upstream. With path finding
off, the local decision was scored against Praat on 31,117 frames under
several forms of the eq. 24 octave term:

| octave term in R | candidates above ceiling | disagreements / 31,117 |
|---|---|---|
| r + OC·log2(F/floor) (ours) | dropped | 218 |
| r (none) | dropped | 263 |
| r − OC·log2(ceiling/F) | dropped | **0** |
| r − OC·log2(ceiling/F) | kept | 531 |

The two forms differ by a constant per frame, OC·log2(ceiling/floor). That
constant shifts every voiced candidate against the unvoiced one, which is
why it moves voicing and not F0. With the ceiling anchor, our path finder
fed Praat's candidates reproduces Praat's selection on all 323,100 AC and CC
frames.

Arm MOR took voicing disagreements from 1754 to 194.

### The even window

After S, M, K, A and O the pipeline reached an F0 median of 0.0041 Hz, but
the standalone frame matched Praat to about 7e-6 Hz. Instrumenting one frame
showed a different r: the pipeline used 641 samples where the standalone
used 640. Our default rounds the window to an odd length. Praat's is
round(3/floor·sr), even here, starting at round(t·sr) − n/2, with the
Hanning denominator n − 1. (Later, 2026-12-10: when 3/floor·sr is not
whole the length is 2·floor of half of it, not the rounded value; see
"Window lengths that are not whole samples".)

With the even window, compat pitch AC on the dev set:
- F0 median 0.00001 Hz, p99 0.018 Hz;
- strength p99 0.008;
- voicing disagreements 46 + 65 = 111 of 80,724.

Arm history (all 70 files):

| arm | voiced only by Praat / only by us | F0 median | F0 p99 |
|---|---|---|---|
| base | 59 / 1695 | 0.0145 | 0.49 |
| SR | 50 / 1738 | 0.0052 | 0.65 |
| MR | 71 / 498 | 0.0145 | 0.49 |
| MOR | 125 / 69 | 0.0145 | 0.48 |
| SMKAOR | 112 / 81 | 0.0052 | 0.57 |
| + eq. 22 taper fixes | 104 / 68 | 0.0041 | 0.073 |
| compat (+ even window) | 46 / 65 | 0.00001 | 0.018 |

## Pitch (CC)

The AC rules carried over: compat CC first scored F0 median 0.00027 Hz but
p99 1.13 Hz, and 660 frames voiced only by us.

**Refinement near lag 0.** The worst candidate errors (`cc_frame_search.py`)
were 15–16 Hz at 560–600 Hz, at lags of about 27 samples, where a depth-70
kernel reaches below lag 0. Mirroring negative lags is right for the even AC
but not for a forward cross-correlation. Variants scored on Praat's
candidates (F ≤ 600 Hz, 14,322 candidates, 3 files):

| refinement | \|dF\| median | p99 |
|---|---|---|
| eq. 22, mirrored (as AC) | 1.7e-3 | 7.7 |
| eq. 22, taps below lag 0 dropped | 1.7e-3 | 5.1 |
| eq. 22, depth limited symmetrically by the distance to lag 0 | **8.3e-4** | **0.99** |
| same, depth 40 / 20 / 10 / 5 | 2.0e-3 / 4.2e-3 / 1.1e-2 / 3.7e-2 | ~1 |
| parabola | 5.0e-2 | 3.0 |

**Frame conventions.** `cc_conv_search.py` grids:
- the segment start relative to the center;
- the segment length;
- the mean (frame, span, none);
- the center rounding.

The best combination: start c − n/2 − 1, length round(sr/floor) − 3, frame
mean. Those are the conventions our default already uses, found black-box in
2026-11. With them, the best-candidate median |dF| is 7.2e-5 Hz.

**The local peak.** A unit impulse swept through faint noise past a CC frame
lights Praat's per-frame intensity only for offsets −104.5 … +104.5 around
t·sr − 0.5. That's 210 samples, the segment length, unweighted and centered on
the frame. We had used ±half a floor period (213 samples). Voiced-only-by-us
frames went from 639 to 613.

Result: F0 median 0.00011 Hz, p99 0.25 Hz. Open: the 613 frames, 533 of them
in Buckeye.

**The lag limit (2026-12-09).** Counting the 613 frames per file put 420 in
one Buckeye file (s3601a). There Praat's frames hold no voiced candidate at
all, while ours hold one at about 75 Hz with r ≈ 0.99: low hum makes the
correlation climb to the end of the lag range, and our compat search, which
computes r past max_lag for the eq. 22 interpolation, took the end of that
climb for a peak. `cc_lag_limit.py` finds Praat's last lag. A pure tone of
integer period m gets a candidate only while m ≤ M. Over 42 settings (8,
11.025, 16, 22.05 and 44.1 kHz; floors 60–100 Hz), M is the largest odd
number ≤ floor(sr/floor) − 3; at 16 kHz and 75 Hz that is 209. The odd step
is unexplained, but it held at every setting.

Result: voiced only by us 613 → 35, only by Praat 49; F0 median 0.00011 Hz,
p99 0.25 Hz. HNR CC: state disagreements 634 → 204, p99 8 → 2.6 dB.

**Measured: compat with praatfan's silence reference.** A possible setting
would copy Praat everywhere except the global silence reference, keeping
praatfan's 99.99th percentile of |x| (robust to single loud transients)
instead of Praat's max |x|. Arm `compat_robust` in `arms.py`, full dev set:

| | Praat's max \|x\| | 99.99th percentile |
|---|---|---|
| pitch AC, frames voiced only by us | 111 | 1,219 |
| pitch CC, frames voiced only by us | 35 | 3,434 |
| HNR AC, state disagreements | 295 | 3,414 |
| HNR CC, state disagreements | 204 | 3,243 |

F0 and HNR where both sides voice are unchanged. Nearly all the extra frames
are in Buckeye, whose loud transients are what the percentile is for.

### Where the window sits (2026-12-16)

`center_index_forms.py` reads Praat's placement of every frame from its
output (the analysis is run with each of the two possible samples, and a
frame counts when exactly one reproduces Praat's strength to 1e-6), then
scores 2400 generated rules. AC: the rule in use, a center sample
`floor((t − x1)/dx) + 1` with half the window's samples on each side, wins
at floors 75, 77 and 110 Hz (306/306, 318/323, 392/396). CC is different:
the window is placed by its start time, first sample
`floor((t − wd/2 − x1)/dx) + 1` with wd the window duration in seconds,
3939 of 3939 frames at 75 Hz and 3907 of 3908 at 110 Hz (the center-sample
rules reach at most 3900). With it, on the dev set: voicing disagreements
72 → 8 of 242,376 frames, F0 p99 0.23 → 0.016 Hz, strength p99 0.008 →
below 5e-4.

Floors other than 75 Hz were worse (77, 80, 90, 100, 125 Hz: strength
median 5e-5, against 1e-8 at 75). The cause was the length of the
correlated segment, found on 2026-12-17 by reading the local-peak region
(below, "The local peak, read from Praat"): the run is 2·floor(P/2) − 2
samples for a floor period of P samples, where compat had round(P) − 3.
The two agree at 75 and 110 Hz at 16 kHz and differ by one sample at the
others. With the read value, on a 16 kHz file: strength median 4e-5 → 2e-14
at 80 Hz, 5e-5 → 2e-8 at 100 Hz, 5e-5 → 4e-7 at 125 Hz; F0 median 7e-3 →
2e-6 Hz at 80 Hz. Dev-set scores (75 Hz) are unchanged. Floors 77, 90 and
110 Hz stay at 1e-6 in strength, so one more edge differs there. The
default mode keeps its own segment length.

## Harmonicity

**AC: the silence reference again.** At baseline, 3229 frames were −200 dB
in Praat and finite in ours. The compat pitch rules, chiefly the max|x|
reference, took state disagreements from 3278 to 272. The median stayed at
0.15 dB.

**AC: the window is Gaussian.** `hnr_frame_search.py` turns Praat's HNR back
into a correlation (r = q / (1 + q), q = 10^(HNR/10)) and asks which frame
convention reproduces it:

| window | median \|dr\| |
|---|---|
| Gaussian (Boersma 1993 postscript), twice the length, even, centered at round(t·sr) | **1.2e-5** |
| Hanning, any length / center tried | 1.4e-3 |

That is Praat's "very accurate" option, used silently for HNR. The first
integration also moved the frames: "very accurate" places frames for the
longer window. Praat keeps the usual HNR grid, so the frame placement keeps
its own duration. Result: median 0.0019 dB, p99 0.10 dB, 295 state
disagreements.

**CC: the ceiling.** Compat CC HNR reached a median of 0.0008 dB but a p99
of 8.3 dB. 462 frames were finite in Praat and −200 in ours. Boersma (1993,
sec. 4) puts the HNR ceiling at the Nyquist frequency. In 2026-11 a Nyquist
ceiling matched Praat *worse* for CC, so the default kept 600 Hz. Under
Praat's candidate rules the result reverses: on 32 TIMIT files, p99 fell from
7.5 to 1.2 dB and state disagreements from 117 to 40.

A later check (2026-12, 0.2.0, pure Python, 350 recorded words at 44.1, 48
and 96 kHz against Praat 6.1.38) found that the Nyquist ceiling also matches
Praat better in *default* mode: 95% of the HNR differences were within
4.9 dB at 600 Hz, 1.5 dB at 4800 Hz and 0.33 dB at Nyquist, and frames more
than 1 dB apart fell from 13% to 1.4%. The 2026-11 result was not reproduced
or explained. The default ceiling stays at 600 Hz, because default values
do not change; `compat = "praat"` uses Nyquist.

### AC eq. 22 past the end of r (review, 2026-12-09)

With a high floor (window 3/floor, max lag 1/floor), eq. 22's 70 taps run
past the last lag of r. The implementation repeats r[last], which on AC is
exactly 0: the window ends at zero, so its own autocorrelation, and with it
the normalized r, is 0 at the last lag (13,023 such refinements checked on a
fixture at a 500 Hz floor). Against Praat (12 TIMIT files,
`scripts/compat/ac_tail_lags.py`): repeating r[last] and zero padding are
identical (8 kHz, floor 250: 55 voicing mismatches of 13,390, |dF| median
0.015 Hz; 16 kHz, floor 150: 28 of 8,019, median 4.7e-5 Hz). Cutting r at
half the window is worse (8 kHz: 67 mismatches, median 0.25 Hz).

## Intensity

Baseline: median 0.0033 dB, p99 0.097 dB, max 1.83 dB.

**What did not explain it.** `int_frame_search.py` scored 1613 frames under:
- odd / even / exact-time window grids;
- two center conventions;
- three mean conventions;
- Kaiser β 10–40, squared windows, durations 6.4–9.6/floor.

Nothing beat our default; its median was 3.6e-3 dB. The residual correlated
with the local intensity slope (r = +0.27). A sub-sample time shift was tried
and didn't help: the best shift, +0.03 ms, gained 10 %.

**The impulse sweep** (`int_impulse.py`). Within one frame, a unit impulse at
sample k gives 10·log10(w_k / Σw / 4e-10), so sweeping k reads Praat's
weights directly. At 16 kHz with a 100 Hz floor:
- the weights have 1025 nonzero values, symmetric, peaking at sample 8000;
- a Kaiser-20 window at those positions is off by 0.6 %;
- a fitted Kaiser gives β = 20.2392091, with an rms log error of 2e-8.

The fit is in `int_impulse.py` and starts from nothing: the center (every
whole and half sample near the largest weight), the half width (continuous)
and the shape parameter are all free, for a Kaiser and for a Gaussian
shape, from starting values 3, 10, 20, 40 and 60. At four settings (16 kHz
/ 100 Hz, 8 kHz / 200 Hz, 16 kHz / 75 Hz, 22.05 kHz / 133 Hz) every start
ends at β = 20.239209 and a half width of exactly 3.2/floor·sr samples
(512.0000, 128.0000, 682.6667, 530.5263); the best Gaussian is at 0.6, and
a center half a sample off at 2e-2 or worse. The manual names the window
"Kaiser-20 … sidelobes below −190 dB"; the measured β is the constant. It
equals 2π² + 0.5 to the eight digits the fit resolves. `docs/RECIPE.md`
(2026-01) already listed "β = 2π² + 0.5" among its untested options without
a source; the value in the code is the one this fit returns, not that
entry.

**Exact ties.** At 8 kHz the frame at 0.5 s centers on sample 3999; at 16
kHz on 8000. Both positions are x.5 ties. Praat's index arithmetic,
(t − x1)/dx with x1 = 0.5/sr and dx = 1/sr, rounds 3999.4999… down and
7999.5 up and reproduces both.

**The mean.** On the frames that still differed, a plain (unweighted) mean
over the window matched Praat exactly. A window-weighted mean was off by
4.5 dB on a quiet frame.

Result: median under 5e-5 dB, p99 0.031 dB. **Open:** max 0.54 dB on frames
that land exactly on half-sample ties where our t1 differs from Praat's in
the last bits. t1 = dur/2 − ((m−1)·dt)/2 bit-matches Praat on 58 of 70 files.
No closed form found for the rest, which differ by 16–192 ulps.

**Closed (2026-12-09): t1 and the center index.** Praat's t1 here is
0.032 − 1.3e-15 on the Buckeye chunks: off by about one ulp of a number near
30, which suggests it is formed from large intermediates such as the
sound's midpoint and the total span of the frames. Searching that family
(`frame_times.py`) gave t1 = mid − (nf·dt)/2 + dt/2 with mid = (n·dx)/2,
bit-exact on 70/70 files, and the same for pitch AC/CC and HNR AC/CC. That
left 26 frames on exact half-sample ties. The center index floor((t −
x1)/dx + 1.5) − 1 takes the same sample as round((t − x1)/dx) in exact
arithmetic but rounds the sum as Praat does, and removes all 26.

Result: every frame of the dev set within 0.0005 dB of Praat (the scorer's
display precision), no finite/−300 mismatches.

**The same in pitch and HNR.** Pitch and HNR frame times were bit-equal to
Praat's on 0/70 files before; with this t1 on 70/70. About 10 % of pitch
frames sit on exact half-sample positions, so the center index matters too:
- AC: round half up in the form floor((t − x1)/dx + 1). Pitch AC F0 p99
  0.018 → 0.008 Hz; voicing mismatches 111 → 108.
- CC: round half down, ceil((t − x1)/dx). Voicing mismatches 84 → 79; the
  AC rule gives 95.
- HNR state disagreements: AC 295 (unchanged), CC 204 → 201.

## Formant

Baseline: the frame grid differed on all 10 Buckeye files; on TIMIT, F1
median 0.45 Hz and p99 72 Hz.

**The grid.** 120 random noise sounds (8–48 kHz, 0.2–2 s, ceilings
4500–5500 Hz) settle the rule:
- **Length:** Praat's resample produces round(n·to/fs) samples (116/120; the
  rest are rounding ties).
- **Time axis:** centered in the original duration,
  x1 = (n/fs − (n_out − 1)/to)/2 (120/120).
- **Frame count:** frames go over the resampled sound, n_frames =
  floor((n_out·dx − 2·window)/dt) + 1, centered on its samples (120/120).

The Buckeye chunks were exact ties: 59.95/0.00625 = 9592 exactly. Praat gives
9592 frames. Computing the duration as n·(1/sr), the form pitch and intensity
already use, rounds to 9591.999… and reproduces it.

**The frame.** `fmt_frame_search.py` feeds Praat's own resampled sound into
our frame code, so only the frame step is tested. Over 1101 frames the best
convention gives F1 median 1.0e-5 Hz, p90 1.3e-4 Hz:
- even window length;
- start floor((t − x1)·sr) − n/2 + 1;
- Gaussian exp(−12x²) with x = (i − mid)/(mid + 1) and the edge subtracted on
  the same scale;
- pre-emphasis placement makes no difference.

The next best convention (rounded center) was 100× worse.

Result: no grid mismatches; F1 median 0.044 Hz (TIMIT 0.099), p99 27 Hz.

With the resampler of E4–E6 (2026-12-09), over 129,012 frames: F1 median
1e-5 Hz, p99 0.0023 Hz (F2, F3 alike). Buckeye: 0 formant-count mismatches,
max |dF1| 0.15 Hz. TIMIT: 3 formant-count mismatches and a tail (p99 0.44 Hz,
max 92 Hz).

**Frame times and ties (2026-12-09).** The TIMIT tail (430 frames above
1 Hz in 28 files) sat in one class of frame index mod 4 per file. At
11 kHz the step is 68.75 samples, so every fourth frame has the same
fractional position, and in that class the position is an exact integer.
There the frame start depends on the last bit of the computed position, and
Praat took the lower sample in some of those frames and the upper in
others. Two things reproduce it:
- **The index** (`fmt_tie_index.py`): Praat's exact frame times and x1, with
  the start between the two candidates settled by Praat's own resampled
  sound. floor((t − x1)/dx) with dx = 1/sr matches every tie (67/67,
  176/176, 166/166 in three files); floor((t − x1)·sr), which we used,
  matches 58–145 of them.
- **The times** (`fmt_t1_forms.py`): t1 = x1 + 0.5·(n·dx − dx − (nf − 1)·dt)
  reproduces Praat's frame times bit for bit in 70/70 files. Algebraically
  equal arrangements match 32–53/70.

Result: no formant-count mismatches; |dF1| median 1e-5 Hz, p99 0.0011 Hz,
max 0.66 Hz over all 129,012 frames (F2, F3 max 0.14 and 0.37 Hz).

**Formerly open: the resampler (closed 2026-12-09, see "Resampler" E4–E6
below).** Substituting Praat's resample inside our compat
pipeline gives F1 median 9.4e-6 Hz and p99 0.64 Hz on 8 TIMIT files, against
0.077 / 52 Hz with ours. So the resampler is the whole remaining gap.
- **Axis:** the best time shift is 5e-6 samples, so the axis is exact.
- **Where the difference is:** it lies entirely in the last 50 Hz below the
  new Nyquist (5450–5500 Hz for 16 → 11 kHz). Everything below agrees to
  1e-11 in relative power.
- **Not stage 2:** the kernel half-width changes nothing (35–80 samples).
- **Not the cutoff:** moving the brick-wall bin by ±2, half-weighting it, and
  changing the padding or FFT size all leave a floor of 5e-4 relative rms.
- **A lead:** Praat's impulse response depends on where the impulse sits in
  the file. 200 samples from the peak, the tail is 5.7e-4 near the start of
  the sound and 6.2e-4 in the middle; ours is the same everywhere. Praat's
  first stage is therefore not one whole-signal filter.

## Resampler, derived from the manual and measurements (2026-12-08)

praatfan has used a two-stage resampler since 2026-04: a low-pass at the
source rate, then windowed-sinc interpolation. The idea for that structure
came from notes made outside this project. To make every step of it
traceable to documentation or measurement, it was derived again without
them. Script: `scripts/compat/resample_blackbox.py`.

**The manual documents the structure.** "Sound: Resample" says that with
Precision above 1 "the method is sin(x)/x ('sinc') interpolation, with a
depth equal to Precision", and that when the new rate is lower "an
anti-aliasing low-pass filtering is performed prior to resampling". So the
manual names the two stages and their order. What it leaves open is the
interpolation window and the type of the low-pass.

**E1: the interpolation stage is Boersma (1993) eq. 22.** When upsampling,
the manual mentions no low-pass, so an impulse read through an upsample
gives the interpolation kernel directly (11 → 16 kHz, impulses at three
positions):
- A symmetric Hann taper fits only to 1.6e-2 at Precision 50.
- Eq. 22 fits to 3e-13 at Precision 5, 10 and 50. Its taper denominators
  depend on the phase: φ_l + N on the left, φ_r + N on the right. Taps run
  from i0 − N + 1 to i0 + N, and input sample i sits at (i + ½)/fs.
- Precision 2 is off by 2e-2, an unexplained special case.

**E2: the low-pass is a brick wall at the new Nyquist.** At 16 → 8 kHz
with an odd input length, every output position falls exactly on an input
sample. There eq. 22 returns the sample itself, so the output is the
low-passed signal and an impulse reads the low-pass directly.
- The response matches an ideal half-band sinc to 3e-4.
- Its 1/d tail continues across the whole file at the ideal sinc's level
  (rms beyond 200 samples 2.6e-4, ideal 2.6e-4). A finite FIR filter would
  have no such tail.
- The transfer function is flat to 1 % up to 3,990 Hz and falls to 0.13–0.27
  at 4,000 Hz. Measured by a sine sweep, the stopband is about 0.001.
- The filter is identical at Precision 5, 50 and 200 (difference 1e-16),
  which confirms the manual's split: Precision belongs to the sinc stage
  only.
- The residual has a recognisable form: a constant-amplitude tone at exactly
  the cutoff, the edge bin of a discrete Fourier grid.

**E3: the two together.** On white noise (16 → 11 kHz), a brick-wall FFT
low-pass followed by eq. 22 matches Praat to 4e-3 to 6e-3 relative rms. All
of the difference is in the band edge. No single FFT size or cutoff-bin rule
fits on its own; E4 and E5 below close the gap.

**E4: where the low-pass cuts (2026-12-09).** E2's residual was a tone at
the cutoff whose amplitude changed with the impulse's position. A filter
that keeps only the real part of one frequency bin does exactly that: for an
impulse at j, the bin's real part is cos(2πbj/N), so the tone it leaves in
the output scales with the position. Many real-FFT routines store a spectrum
"packed" as Re 0, Re 1, Im 1, Re 2, Im 2, …, and zeroing that array from an
even index on keeps the real part of the last bin. The search therefore
tried every FFT size N, zero padding a and first zeroed packed index p:
- At ratio 2 (odd n, where stage 2 is the identity) one combination is
  exact to 1e-13 and the next best is 1e-3 off: N = the next power of two
  ≥ n + 2000, the signal after 1000 zeros, and p = N/2 − 2.
- **Where the 2000 and the 1000 came from.** They were not found by that
  search. Both had been in the default resampler since 2026-04-26, with no
  recorded experiment, and the 2026-12-08 search tried only paddings of 0,
  500, 1000 and centered, at two FFT sizes. On 2026-12-16 they were searched
  for from nothing, twice:
  - `scripts/compat/resample_pad.py`: every FFT size from n to 12288,
    powers of two or not, every number of leading zeros, cut index within 4
    (n = 51, 151, 301: only N = 4096 with 1000 zeros is exact, 1e-16
    against 6e-8 for the best other); then powers of two up to 16 n with
    every padding at 31 lengths, the steps in N located by bisection
    (n = 2095 → 2097, 6191 → 6193, 14383 → 14385, i.e. N ≥ n + 2000); then
    eight rate pairs with the interpolation stage applied. 1000 is the only
    padding exact in every case (1e-13; best other 1e-7).
  - `scripts/cleanroom/resample_lowpass/`: a separate run in an empty
    directory, given the manual's text and Praat's output and no file of
    this repository. It was not free of priors: its task text said there
    are two stages, and project instructions loaded into its context
    mentioned an FFT brick-wall low-pass (its `NOTES.md` lists what it
    knew beforehand). It started from impulse responses, tested the filter
    family before using it, and arrived at the same rule, exact to 6e-15 on
    eight rate pairs for n from 10 to 300000. Its `NOTES.md` is the log.
  The padding is determined only up to an equivalence when the cut index is
  even (1000 + k·N/2 give the same filter at ratio 2), and not at all when
  it is odd; 1000 is the one value that holds at every length and ratio.
- Across ratios (16 → 11 and 11.025 kHz, 48 → 10, 22.05 → 16) the rule is
  p = floor(up·N) − 2, with up = new rate / old rate; the interior then
  matches to 2e-13 to 9e-13 relative rms.
- This also explains the earlier "lead": the position dependence of the
  impulse response is the half-kept bin, not block-wise filtering.
- p can be odd (22.05 or 24 → 11 kHz at some lengths). Then it is a real
  slot and whole bins are zeroed, with no half-kept bin. The first Python
  compat code assumed p even and zeroed the imaginary part below it as
  well, 2e-4 to 6e-4 off Praat there. The Rust port exposed this
  (2026-12-09), and the packed rule as stated matches Praat to 1.5e-12.

**E5: the interpolation next to the ends.** E4 left differences only in
the first and last ~50 outputs. Upsampling an impulse at every input
position of a 400-sample sound (11 → 16 kHz, Precision 10) reads every
output's weights:
- The depth shrinks so that no tap falls outside the sound: D = min(N,
  i0 + 1, n − 1 − i0), where i0 = floor(x). With D ≥ 3 the weights are
  eq. 22 with depth D, exact to 1e-15.
- D = 2 is a cubic: the weights (−0.0556, 0.9447, 0.1212, −0.0103 at phase
  0.156) are Catmull-Rom's. This is also E1's unexplained Precision 2.
- D = 1 is linear interpolation; D = 0 (an output beyond the first or last
  sample) takes that end sample.

**E6: the whole resampler.** E4 + eq. 22 + E5 matches Praat to 1e-12 to
7e-12 (maximum absolute difference, unit-variance noise) at 16 → 11 kHz,
22.05 → 16, 48 → 10, 44.1 → 11.025, at Precision 2, 5 and 50, and when
upsampling (11 → 16, 16 → 44.1). On the dev set (60 s Buckeye chunks and
TIMIT sentences, 16 → 11 kHz, N up to 2^20) the compat resample matches to
1e-11 to 5e-11. Precision 1 is still different (an error of order 1); it is
not used by any analysis.

**Consequences.**
- The structure in use since 0.1.6 stands on the manual plus E1–E2.
- The default's interpolation stage uses a symmetric Hann taper of
  half-width Precision + ½ and a whole-bin cut at floor(up·N/2). Both
  differ from Praat (E1, E4), but changing them would move every default
  formant value, so the default stays as it is.
- compat = "praat" uses E4–E6 (`_resample(..., compat=True)` in
  `src/praatfan/formant.py`). For downsampling, stage 2 alone hardly
  matters (eq. 22 instead of Hann moves the output by 6e-6); the cut and
  the ends were the gap.

### Exact positions, and the doubling case (2026-12-16)

- **The output axis** (`resample_axis_forms.py`): Praat reports the
  resampled sound's period and first sample time as doubles, so their
  arithmetic can be scored by exact equality. Over 186 sounds, 2460
  generated arrangements: one reproduces the first sample time on all 186,
  `(n/old/2 − (n_out − 1)/new/2)` (the next, 163); the period is `1/new`.
  Both were already what compat used.
- **Positions**: an output's position in input samples is
  `(x1 + k·dx − x1_in)/dx_in`. Of nine arrangements this one (and the same
  with 1 added and subtracted) gives Praat's samples to 2e-16 on sounds of
  up to 300,000 samples; the others, including the `x0 + k·ratio` compat
  used until now, 8e-12 to 1e-11.
- **A precision loss in the Rust eq. 22 sum**: `sin(π·φ)` was evaluated at
  φ next to 1 when an output fell just below an input sample, which left
  only the rounding error of π. Errors up to 1.5e-6 in the resampled
  sound, in Rust only. The sine now takes `min(φ, 1 − φ)`; Rust and Python
  agree to 1e-16, and the dev-set formant score of the Rust engine became
  the Python one (F1 p99 0.0013 → 0.0011 Hz).
- **Upsampling by two is a different method** (`../cleanroom/resample_doubling/`,
  an independent run in an empty directory, from Praat's output only). When
  |new/old − 2| < 1e-6 Praat does not interpolate and ignores the depth:
  the sound goes into the low-pass stage's zero buffer (same size rule,
  same 1000 leading zeros); the top of the spectrum is tapered linearly to
  zero over ceil(N/20) entries of the packed layout, ending two entries
  before the last; the spectrum is zero-extended to 2N and transformed
  back; the output is 2n samples from index 2000. The model reproduces
  Praat to 3e-15 for n = 1..100,000 at five rates and five depths; each
  constant was swept over its whole range (N: every even size; the offset:
  every value; the ramp length: every integer 1..N). Compat interpolated
  here before and was 0.15 away from Praat on unit noise. Note that
  against a known band-limited signal it is Praat's doubling output that is
  off (its values sit a quarter of an input sample from where its time
  axis puts them); the default mode keeps interpolating. Sounds whose
  doubled transform would pass 2^25 points take the general path.


## MP3 start and end (2026-12-10)

**Question.** Where does Praat's decoded MP3 start and end? Neither our
trimmed decode (`gapless: true`) nor our kept one (`false`) has Praat's
length, and the GPL engine's doesn't either (39695 Praat samples on the R
test MP3 against 39168 trimmed and 40320 kept).

**Method.** `scripts/compat/mp3_window.py` encodes one fixture with four
encoders (lame CBR and VBR, ffmpeg's libmp3lame, libshine), each with and
without a LAME/Xing header, at 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 and
48 kHz, at three lengths (189 files). It locates Praat's first sample in
our kept stream by cross-correlation. Then edge cases: bytes appended after
the last frame (zeros, random bytes, an ID3v1 `TAG`), a cut-off file, lame
ID3v2 + ID3v1 tags, stereo, and a block of random bytes inserted mid-stream.

**Findings.**
- **Samples.** Praat's samples equal ours to within f32 rounding
  (≤ 1.4e-6). Only the window differs.
- **Start.** Praat counts every frame of the file, the LAME/Xing header
  frame included (it decodes to exact zeros), and drops the first 625
  samples of that stream. It ignores the header's delay and padding fields.
  Against our kept stream that is 49 samples late on a tagged MPEG-2 file
  (header frame 576), 527 samples early, as zeros, on a tagged MPEG-1 file
  (1152), and 625 late on an untagged file.
- **End.** Praat outputs a complete frame only when at least 8 more bytes
  of the file follow it: 0–7 bytes of anything after the last frame drop
  it, 8 or more of anything keep it. A file that ends exactly at a frame,
  as encoders write it without an ID3v1 tag, therefore loses its last
  frame; a cut-off frame is never output and costs the frame before it too
  if fewer than 8 bytes of it are present.
- **Rule.** length = (complete frames with ≥ 8 bytes after them) ×
  samples per frame − 625, from the file's first frame. It predicts every
  file above (Praat errors on none of them).
- **libshine** files carry a header frame and one more frame that our
  decoder skips; Praat decodes both to zeros. Counting frames in the file,
  rather than decoded frames, covers it.

**Not matched (by decision).**
- **Intensity stereo in MPEG-2 files.** On real-world 22.05 kHz stereo
  files that use intensity stereo (mode extension 1 or 3), Praat's samples
  differ in those frames (up to 0.1). ffmpeg's decoder agrees with ours to
  1e-6 and lame's to 2e-2 (its mpglib), so Praat is the outlier; we keep
  the standard decode. Lengths still match. Mono files cannot use intensity
  stereo.
- **Damaged streams.** After junk inserted mid-stream, Praat's decoder
  skips one more frame than ours while resynchronizing, so the rest of the
  file is offset by a frame. Not pursued.

**Implementation.** `gapless: "praat"` (pipe, Python, R), the default under
`compat: "praat"`: `Mp3Window::Praat` in `rust/src/sound.rs` counts frames
by walking the frame headers (`mp3_frames`) and cuts our kept decode to the
rule, lined up from the end. On the edge-case files and the 189-file sweep
the result equals Praat's (246 channels checked; only the damaged file
differs).

## Spectrogram (not implemented)

Read from the grid of Praat's Spectrogram object (frame and band counts,
steps, first centers). The rules were first found by trial without a saved
script; `spectrogram_grid.py` is the record. It checks them on 18 settings
(16 / 22.05 / 44.1 kHz × 5 / 25 / 50 ms × two step requests) and scores the
alternatives named below. All 18 fit:
- **Minimum steps (documented in the manual):** the frequency step becomes
  at least √π/(8·window) and the time step at least window/(8√π).
- **FFT size:** the smallest power of two ≥ max(2·window·rate, rate/step).
  With the window counted once 9/18 fit, four times 6/18.
- **Bands:** each band sums B = floor(step/(rate/nfft)) FFT bins from bin 0,
  so dy = B·rate/nfft and the first band center is (B − 1)/2 · rate/nfft
  (rounding B up: 0/18; to nearest: 10/18).
- **Band count:** ny = floor(fmax/dy).
- **Time grid:** floor((duration − 2·window)/step) + 1 frames, centered
  (duration − window: 3/18; the others 0/18).

The values inside the bands were not derived: an earlier note here gave a
candidate normalization that held to 0.1 % at 50 ms and 1.8 % at 5 ms, with
no saved script, so it is not kept as a finding.

## Window lengths that are not whole samples (2026-12-10)

The dev set is 16 kHz at Praat's default settings, where every analysis
window is a whole number of samples (640 for pitch AC, 550 for formants at
11 kHz, 1024 for intensity). A code review asked what happens elsewhere,
and the answer was that compat fell back to default-mode accuracy: we
rounded the length to the nearest sample, and Praat does not.

`window_lengths.py` runs the pipe binary in compat mode against Praat on
three files (16, 24, 48 kHz), 15 pitch floors and ten formant settings.
Each candidate rule was tried through a temporary switch in the engine;
`window_support.py` (below, "Window lengths, read from Praat") is the
recorded search that needs no switch.

- **Formant.** n = floor(2·window_length·sr) with sr twice the ceiling.
  At 355.52 samples (ceiling 4444 Hz, window 0.02 s) a rounded length gave
  F1 median 0.35 Hz, floor gives 1.9e-5 Hz; the same at every pair tried,
  including 2·0.0249·10000, which is 498 on paper and 497.99… in doubles:
  Praat takes 497.
- **Pitch AC, harmonicity AC.** n = 2·floor(x/2), x = duration·sr. A
  rounded length was wrong whenever it differed (F0 median 2e-3 to 7e-3 Hz
  against 4e-5 to 1e-4), and so was plain floor when it came out odd.
- **Pitch CC, harmonicity CC.** n = 2·round(x/2) fits best: equal or better
  than a rounded length at all 45 settings, better by 2× or more at 10.
  2·floor(x/2) is worse here at several (289.59 → 288: F0 median 1.6e-2 Hz
  against 7e-4 with 290). CC stays the least exact analysis; settings with a
  whole-sample window show the same 1e-3 to 1e-2 Hz medians.
- **Intensity.** No whole-sample length works. Praat keeps the window's
  exact duration: the half width is H = 3.2/min_pitch·sr samples with its
  fraction, the samples are the offsets −floor(H) … floor(H) from the center
  sample, and the Kaiser shape is taken at offset/H. Median 7e-10 dB at all
  45 settings (it was 1e-4 to 5e-4 dB, p99 0.02 dB, wherever H was not
  whole). Placing the window on the frame's exact time instead of the
  center sample is worse (1e-3 dB).

## Frame grids, read from Praat (2026-12-16)

`frame_grid_forms.py` records the origin of the grid rules that both modes
share, several of which had only a dated comment behind them. It assumes
no constant: 160 noise sounds of random length, rate and setting per
analysis, and Praat's frame count, period and first time are read.

| Analysis | Step, as observed | Margin M bounded to | First frame | Default engine: same count and first time |
|---|---|---|---|---|
| pitch AC | 0.75/floor | (2.9925, 3.0000] / floor | centered 160/160 | 160/160 |
| pitch CC | 0.25/floor | (1.9994, 2.0000] / floor | centered | 160/160 |
| harmonicity AC, 4.5 periods | given | (8.997, 9.002] / floor | centered | 160/160 |
| harmonicity AC, 3 periods | given | (5.983, 6.000] / floor | centered | 160/160 |
| harmonicity CC, 1 period | given | (1.990, 2.007] / floor | centered | 160/160 |
| harmonicity CC, 2 periods | given | (2.988, 3.000] / floor | centered | 160/160 |
| intensity | 0.8/floor | (6.3949, 6.4000] / floor | centered | 160/160 |
| formant, ceiling = Nyquist | window/4 | 2.0000 window lengths | centered | 160/160 |

The margin is the M in nx = floor((duration − M)/dx) + 1: each sound bounds
it from both sides and the bounds are intersected. So the frames leave 3
periods free for pitch AC, 2 for CC, twice the periods per window for
harmonicity AC, the periods per window plus one for harmonicity CC, and
6.4 periods for intensity. "From the start" and "from the end" placements
of the first frame score 0 or 1 of 160.

At lengths where (duration − M)/dx is a whole number (54 to 90 sounds per
analysis) Praat's count is reproduced by the plain floor with the duration
written n·(1/sr): every sound for seven of the eight analyses, 88 of 90
for harmonicity AC with 4.5 periods. Writing the duration n/sr, or adding
1e-9 before the floor, is worse in every row but the formant one (equal).

## Markers and references, read from Praat (2026-12-16)

`markers_and_references.py` prints what Praat reports for constructed
sounds; nothing is fitted.

- Harmonicity of silence and of a constant: −200 dB in every frame, both
  methods.
- Intensity of silence: −300 dB (compat reports it; the default keeps −inf
  by decision).
- Intensity reference: sines of amplitude 1e-4, 1e-2 and 0.5 give a
  reference mean square of 4.000000e-10 (the manual's 2·10⁻⁵ Pa, squared).
- Formant analysis resamples upward: a sound sampled at 8 or 10 kHz,
  analyzed with a 5500 or 5000 Hz ceiling, gives the same values to the
  last digit as Praat's own Resample to twice the ceiling followed by an
  analysis at that rate (difference 0 in all 152 frames, three cases);
  analyzing at the sound's own rate differs by 21 to 65 Hz in F1.
- The depth of that resampling: Resample at every depth from 1 to 100,
  then the analysis. Depth 50 reproduces To Formant exactly (0 Hz); the
  next best, 62, is 0.011 Hz off.

## The local peak, read from Praat (2026-12-17)

Boersma (1993) eq. 23 uses the frame's "local absolute peak" without saying
which samples it covers. Praat stores local peak / global peak in each
Pitch frame, so `local_peak_region.py` reads the region directly: faint
noise plus one unit sample, a time step of one sample, and the ratio is
large exactly in the frames whose region contains the unit sample. Sixteen
settings (two rates, four floors, two lengths), 400 generated rules for
the run of samples (length forms a·rnd(P/a) + c, start forms
rnd(center − L/2 + e)), P the floor period in samples:

| | run length | start | settings exact | next best |
|---|---|---|---|---|
| AC | 2·floor(P/2) + 2 | ceil(center − L/2 + 0.5) | 16/16 | 15/16 |
| CC | 2·floor(P/2) − 2 | floor(center − L/2 + 1) | 16/16 | 12/16 (other lengths: 11/16) |

Inside the region the AC weight follows a Hann window over 3 periods (the
analysis window; rms difference 1.6e-3, Hamming 1e-2, the Gaussian 1.8e-2)
and the CC weight is flat (5e-6).

The default mode counts the samples within half a period of its center
sample, 2·floor(P/2) + 1 of them: one fewer than Praat for AC and three
more for CC. That is kept (defaults do not move). Compat AC uses the same
region as the default; compat CC uses the run read here, which is also the
segment its correlation runs over (see "Where the window sits").

## Candidate rules, read from Praat (2026-12-17)

`candidate_rules.py` reads the candidate lists Praat stores in each Pitch
frame, on four synthetic sounds (a gliding harmonic complex whose level
and noise drift), so it runs without the dev set. It makes the earlier
measurements ("K and A", "O") reproducible and gives each alternative an
equal chance.

- **Weakest candidate kept.** At voicing thresholds 0.1 to 0.8 the weakest
  stored candidate is 0.5002 to 0.519 of the threshold, AC and CC, and none
  is below half (hundreds to thousands lie between 1/2 and 2/3).
- **Shortest lag.** The highest candidate frequency is the rate divided by
  2.15 to 2.35 at 8, 16 and 22.05 kHz, whatever the ceiling: a maximum at
  lag 2 is a candidate.
- **Above the ceiling.** 12 to 35 % of stored candidates lie above the
  ceiling; none is ever selected.
- **How many.** With n = "Max. number of candidates" from 2 to 30 and six
  floor/ceiling pairs, the most candidates in a frame (the unvoiced one
  included) is max(n, floor(ceiling/floor)) in 42 of 42 cases; the next
  form, with round, gets 21.
- **Octave anchor.** Praat's candidates through the eq. 27 path finder,
  strength r − OC·log2(A/F), at four settings (octave cost 0.01 to 0.2):

  | anchor A | AC: voicing differs / other candidate (4,912 frames) | CC (14,760 frames) |
  |---|---|---|
  | ceiling | 0 / 0 | 0 / 0 |
  | ceiling / 2 | 180 / 2 | 501 / 10 |
  | 2 × ceiling | 201 / 0 | 661 / 6 |
  | sqrt(floor × ceiling) | 228 / 2 | 604 / 12 |
  | no octave term | 240 / 2 | 640 / 39 |
  | floor (eq. 24 as printed) | 283 / 3 | 786 / 21 |
  | Nyquist | 579 / 2 | 1,770 / 5 |
  | rate | 675 / 2 | 2,074 / 3 |

## Harmonicity ceiling, read from Praat (2026-12-17)

To Harmonicity has no ceiling setting. `hnr_ceiling.py` uses white noise
plus one copy of itself delayed by L samples: the correlation has a peak
of 0.5 (0 dB) at lag L and none at its multiples, so the result is near
0 dB only if lag L is searched. At 16 and 44.1 kHz, AC and CC alike, every
L from 2 to 120 gives −0.1 to +1.4 dB and L = 1 gives the plain-noise
value (−5.5 to −9.6 dB). Both methods search down to lag 2, the Nyquist
frequency. Compat does the same; the default CC harmonicity keeps its
600 Hz ceiling (a known difference: periodicity above 600 Hz is not
credited there).

## Window lengths, read from Praat (2026-12-17)

`window_support.py` changes one sample of a noise sound and lists the
frames whose values change at all: those are the frames that use the
sample. With a time step of 0.731 samples every offset between sample and
frame center occurs and none is an exact tie. Twelve settings per
analysis, none with a whole-sample window; the same 400 generated rules,
W the nominal window in samples:

| analysis | W | samples used | settings exact |
|---|---|---|---|
| formant (no resampling, no pre-emphasis) | 2 × window length | 2·floor(W/2) | 11/12 (one frame of one setting) |
| pitch AC | 3 periods | 2·floor(W/2) − 2 | 12/12 |
| harmonicity AC | 9 periods | 2·floor(W/2) − 2 | 12/12 |
| intensity | 6.4 periods | 2·floor(W/2) + 1 | 12/12 |
| pitch CC, harmonicity CC | 2 periods | none of the rules: about W + 1, starting about 0.6 sample early | 5/12 |

For AC and intensity this agrees with the lengths compat uses (an even
window 2·floor(W/2) whose two end weights are zero; offsets −floor(W/2) to
floor(W/2)). For the formant window compat takes floor(W) samples with
zero end weights, so it uses one or two samples fewer than Praat; the
weights there are of the order of 1e-5 and the scores do not show it. The
cross-correlation frame (segment plus lag reach) is not symmetric and is
not yet described by a rule.

## Intensity: which mean is subtracted (2026-12-17)

The manual says the mean is subtracted first, not which mean.
`intensity_mean.py` puts one unit sample in silence and compares the
frame energies with and without subtraction; that needs no knowledge of
the window. Near the window's edge a window-weighted mean would leave
almost nothing, and a plain average leaves 1/N². Praat's values follow the
plain average of the frame's N samples to 6e-15 (relative) in every frame
at three settings; the weighted mean is wrong by a factor of up to 10⁴ at
the edges. Both modes use the plain average.

## The longest candidate lag (2026-12-17)

`longest_lag.py` uses noise plus one delayed copy (a single correlation
peak at lag L) and looks for a candidate at rate/L in Praat's candidate
lists, for L around P = rate/floor, at ten settings; 63 generated forms.

- AC: the longest lag with a candidate is floor(P) at 9 of 10 settings
  (round(P): 8). The exception is P = 144.796, where lag 145 still has
  one. Both modes search to floor(P).
- CC: the largest odd lag not above floor(P) − 3, 10 of 10 (the same with
  round: 9). This is the rule compat uses (`cc_lag_limit.py` found it on
  speech); the default searches to floor(P).

## The sinc depth, swept (2026-12-17)

Section S above says the depth of 70 was a value we already had, confirmed
on six depths. `sinc_depth.py` records a sweep from nothing: compat pitch
analysis at 20 depths from 1 to 300, on five harmonic complexes with
vibrato and noise (periods that are not whole samples), against Praat's
strongest candidate in each frame.

| depth | AC median dF (Hz) | CC median dF (Hz) | CC median strength difference |
|---|---|---|---|
| 60 | 9.6e-4 | 3.8e-4 | 1.6e-6 |
| 68 | 3.0e-4 | 5.7e-5 | 2.0e-7 |
| 69 | 2.0e-4 | 2.7e-5 | 9.0e-8 |
| **70** | **1.0e-4** | **4.5e-7** | **1.1e-15** |
| 71 | 2.1e-4 | 2.5e-5 | 8.2e-8 |
| 72 | 2.9e-4 | 4.8e-5 | 1.7e-7 |
| 80 | 9.2e-4 | 2.0e-4 | 6.4e-7 |

The error has a single minimum at 70 for both methods and rises on both
sides. For CC (numbers after the frame rules of the next sections were
applied) depth 70 reproduces Praat's strengths to rounding, and 69 or 71
do not. For AC about 1e-4 Hz and 1e-4 in strength are left at every
depth, so something other than the depth accounts for that. The sweep's
grid was chosen by us and includes 68 to 72; the clean-directory
derivation below found 70 without being given it (its `s13`: 4e-16 at
70, 1e-4 at 69 and 71).

## Edge cases, read from Praat (2026-12-17)

`edge_cases.py` reads what Praat does at the edges of several analyses.

- **Pre-emphasis:** the first sample is kept as it is (1e-16; the two other
  forms tried are off by 0.15). Both modes do this.
- **Formants reported:** on noise the highest frequency reported is
  ceiling − 50.7 Hz or lower at four ceilings, and with a tone gliding
  from 20 to 150 Hz the lowest is 50.00 Hz. This is the manual's rule
  (formants below 50 Hz and above ceiling − 50 Hz are removed). No
  bandwidth at or below zero is reported.
- **Digital silence:** Praat reports no formants in such frames, and so
  do we.
- **Spectrum band energy:** Praat counts each bin as a rectangle one bin
  width wide around its center, cut at 0 Hz, at the Nyquist frequency and
  at the band's ends (1e-13 over 301 random bands). praatfan counts every
  whole bin from floor(f1/df) to ceil(f2/df). The two agree when both ends
  fall half-way between bin centers or cover the whole spectrum; otherwise
  praatfan counts up to about one bin too much at each end, which is large
  for a band narrower than a few bins. `compat = "praat"` uses Praat's
  rule (both engines, 1e-13 against Praat); the default keeps whole bins.
  A band above the Nyquist frequency is 0 in Praat.
- **Refused settings:** Praat refuses one pitch candidate (two are
  accepted), a harmonicity time step of 0, and fewer than 3 periods per
  window for harmonicity (ac).

## Cross-correlation frames and the formant window, derived in a clean directory (2026-12-17)

The rules still open after the reads above (which samples a
cross-correlation frame uses, where harmonicity (cc) puts its frames, the
exact formant window) were derived again by an agent working in an empty
directory with parselmouth as its only source: no praatfan code, no
manual pages and no paper were on that machine. Its scripts, their saved
output and its notes with the dead ends are in
`scripts/cleanroom/pitch_cc_frames/` (`NOTES.md`); fifteen of the scripts
are part of `run_all.py`. The notes mark two things as recalled rather
than measured: the form of the windowed sinc (Boersma's eq. 22) and the
Gaussian-minus-edge window with α = 12. Both are in the published paper
and the manual; their parameters here were chosen by residual.

Notation: sample k is centered at (k + 0.5)/rate, c = t·rate − 0.5,
P = rate/floor.

**Pitch (cc).**
- Frame grid: step 0.25/floor when 0 is given; count
  floor((duration − 2/floor)/step) + 1, centered (476 of 476 settings).
- The correlated segment has M = 2·floor(P/2) − 2 samples (66 of 66) and
  starts at floor((t − 1/floor)·rate − 0.5), not below 0 (144 of 144 ties).
- r(L) = Σ y(start + j)·y(start + j + L) / sqrt(Σ y(start + j)² ·
  Σ y(start + j + L)²) over j < M, for L = 0..M: no window, the first
  segment fixed, the second moving forward. y is the sound minus the plain
  mean of the samples floor(c) − floor(P) + 1 .. floor(c) + floor(P).
- Candidates are sampled maxima at L = 2..M − 1 above half the voicing
  threshold. (M − 1 is the largest odd lag not above floor(P) − 3, the
  rule `cc_lag_limit.py` and `longest_lag.py` found.)
- Refinement: eq. 22 with depth min(D, M − floor(lag)), lags below 0
  mirrored; Catmull-Rom when that depth is 2. D is 70, or 700 with "very
  accurate" and also when the parabola through the three samples peaks
  below lag 10/3. A refined value s above 1 is reported as 1/s.
- Check (`s39_final_check.py`, 180 runs): the candidate counts agree in
  all 180; strengths agree within 1e-9 in 156 (harmonic 45 of 45,
  low-passed noise 44, whole-period 41, white noise 26); at Praat's own
  lag the value agrees to 4e-16. What is left is where Praat's search for
  the maximum stops (lag differences up to 9e-6 samples).

**Harmonicity (cc)** with w periods per window.
- Frame count floor((duration − (w + 1)/floor)/step) + 1, centered (756 of
  756).
- Segment M = 2·floor(w·P/2) − 2 from floor((t − (w + 1)/(2·floor))·rate −
  0.5); r(L) as above for L up to min(M, floor(M/w) + 2) and 0 beyond; the
  mean over the same 2·floor(P) samples whatever w is; refinement with
  depth 700; the value is 10·log10(r/(1 − r)) of the strongest candidate.
- Check (`s71_hnr_final.py`, 216 runs): frames away from the ends agree
  within 1e-6 dB in 215.
- First and last frames are off in 11 of 216 runs, by up to 65 dB. At 0.5
  periods per window Praat itself does not repeat them: the same sound
  gives a different first frame from one call to the next
  (`scripts/compat/hnr_cc_edge_repeat.py`, 0.5 dB between six calls on one
  setting). Those frames cannot be matched.

**Formant (burg)**, on a sound already at twice the ceiling, W = window
length × rate.
- N = 2·floor(W) samples from ceil(c) − floor(W) (first 199 of 200 frames,
  last 198 of 200; one miss is an exact tie).
- Weight (exp(−12·p²) − exp(−12)) / (1 − exp(−12)) with
  p = (i − (N − 1)/2) / ((N + 1)/2): centered on the samples, not on the
  frame time, and not zero at the ends (5.6e-7 for N = 550). With the
  agent's own Burg and root finder this reproduces Praat's formants to
  1e-11 Hz, including probes that make the outermost samples dominate;
  the forms with N/2 or (N − 1)/2 in the denominator are off by 1 to 90 Hz.

**Applied to compat (2026-12-17).** Both engines now use the pitch (cc)
and harmonicity (cc) rules above, and the formant window's edge value.
On the dev set (`score.py rust_compat`):

| | before | after |
|---|---|---|
| pitch CC F0, p99 / max | 0.016 / 4.9 Hz | under 5e-5 / 0.001 Hz |
| pitch CC voicing disagreements | 8 | 10 of 242,376 |
| harmonicity CC, p99 / max | 2.5 / 16 dB | under 5e-4 / 0.003 dB |
| harmonicity CC state disagreements | 194 | 8 of 80,817 |
| formant F1, p99 / max | 0.0011 / 0.66 Hz | under 5e-5 / under 5e-4 Hz |

One rule was not taken over. The agent's formant window length,
2·floor(W), is wrong when W has a fraction of 0.5 or more: at 11 kHz and
a 0.0217 s window it gives 476 samples and F1 0.7 Hz off, where
floor(2·window/dx) = 477 gives 1e-10 Hz. Compat keeps floor(2·window/dx),
now divided by the sample period (0.0213 s at 10 kHz is 426 samples that
way and 425 when multiplied by the rate; Praat uses 426). Of ten forms
tried for the first sample of a frame, the one in use is the best; it
still misses 18 of 2,912 frames at six unusual settings, all frames whose
position falls exactly between two samples.

**Resample, precision 1:** linear interpolation between the two
neighboring samples (1e-13, 33 settings), 0 for output positions outside
the first and last sample centers. Not used by any analysis.

## Default-mode checks (2026-12-17)

`docs/provenance.md` lists what backs each rule of the default mode.
`default_checks.py` reads from Praat the rules in it that had no recorded
experiment:

- Pitch with "very accurate": the frames leave 6 periods of the floor
  free (bounded to (5.989, 6.022]); the default engine has the same count
  and first time on 120 of 120 sounds.
- Pitch queries: semitones are 12·log2(f/100). In mel and ERB Praat's
  output follows 550·ln(1 + f/550) and 11.17·ln((f + 312)/(f + 14680)) +
  43 (2e-4 and 9e-6); praatfan's queries use 1127·ln(1 + f/700) and
  21.4·log10(0.00437·f + 1), which are other published scales and are off
  by up to 140 mel and 0.5 ERB. Formants in Bark are 7·asinh(f/650) in
  both. Since 2026-12-17 `compat = "praat"` uses Praat's two scales and
  interpolates in the unit, as Praat's query does (within 1e-4 mel and
  3e-6 ERB of Praat on a test tone); the default keeps its own scales.
  Both modes accept Praat's unit names ("semitones re 100 Hz", any other
  reference, "logHertz") and refuse a unit they do not know. Before that
  an unknown unit, Praat's semitone spelling included, was answered in
  Hertz without notice.
- Intensity queries interpolate cubically when no method is named; our
  nearest, linear and cubic queries equal Praat's on equal frames (2e-11
  dB).
- Spectrum: N/2 + 1 bins of rate/N, with N the number of samples, or the
  next power of two when "fast" is on (14 of 14; values to 7e-11).
- Extract part takes the samples whose centers lie in the interval, which
  is the same as rounding both ends (300 of 300).
- The bandwidth of a root is −ln|z|·rate/π (ratio to Praat's
  1.000000000000 on 726 formants).

## The silence reference: stability under leaving out part of a file (2026-12-17)

Eq. 23 compares each frame's local peak with one value for the whole
sound, so every frame's voicing depends on the rest of the file. Praat's
output follows the absolute maximum; praatfan's default uses the 99.99th
percentile of |x|, which is our own choice. It was made on 2026-04-22 by
picking, among a few statistics, the one whose voicing decisions disagreed
least with the output of the GPL sibling engine on one long recording and
the fixtures (outputs only; the comparison table was kept in private notes
and no script was saved). The test below is independent of that engine.

`silence_reference_stability.py` measures the dependence directly. For
each recording and each candidate statistic it computes the reference
over the whole file, then 20 times over the file with a random 10 % left
out (one-second blocks), and runs the same analysis of the whole file
with each reference. It counts the frames, among those not left out,
whose voicing decision changes. Run on six full Buckeye recordings (410
to 623 s) and the four channels of two Switchboard conversations (299 s
each); no audio is in the repository. Per 10,000 frames, pitch AC (CC is
within a few percent of it):

| Reference | Frames the rule decides | Voicing flips, mean | Worst replicate | F0 moves > 1 % |
|---|---|---|---|---|
| maximum (Praat) | 4165 | 34.5 | 1661 | 0.4 |
| 99.999th percentile | 3550 | 26.6 | 299 | 1.2 |
| 99.99th percentile (default) | 3288 | 19.3 | 274 | 1.6 |
| 99.9th percentile | 2941 | 9.7 | 201 | 0.4 |
| 99th percentile | 1928 | 11.1 | 172 | 0.8 |
| 95th percentile | 994 | 19.3 | 182 | 2.2 |

"Frames the rule decides" counts frames whose voicing differs from a run
with the silence rule switched off; it shows how much work the rule does
with that reference.

- The maximum has the worst tail. On the Switchboard channels it moves by
  58 to 76 % when the loudest second is left out, and in the worst
  replicate 17 % of the remaining frames change their decision. The
  99.99th percentile's worst replicate is 2.7 %.
- On average the 99.99th percentile is more stable than the maximum (19
  against 35 flips per 10,000 frames) while the rule still decides four
  fifths as many frames.
- It is not the most stable choice on this measure: the 99.9th
  percentile has half the flips. Lower percentiles make the rule decide
  fewer and fewer frames, and below the 99th the flips rise again.
- It varies by recording: on one Buckeye file the 99.99th percentile is
  less stable than the maximum (60 against 13), on every Switchboard
  channel it is far more stable.

The default stays at the 99.99th percentile (defaults do not change).
This test records what that choice buys; it does not show that it is the
best one.

## Second review: searches redone with every candidate scored (2026-12-17)

A second review by the GPL sibling project (which parts, and why; no
values) pointed at three constants of the clean-directory derivation whose
searches used grids that could have been aimed, and at searches with no
saved output. They were redone so that nothing is chosen by hand:

- **The two depths** (`s93_depth_every_integer.py`). With a 10 Hz floor
  (M = 1598) every integer cap from 1 to 1500 is scored on candidates whose
  lag is small enough that only the cap matters. "Very accurate": best 700
  (1.5e-16; 699 and 701 give 6e-9). Standard, first-pass lag ≥ 4: best 70
  (1.2e-16; 69 and 71 give 7e-5). Standard, lag < 3: best 700. In each
  group exactly one depth is within a factor 10 of the best.
- **What switches between them** (`s94_depth_switch_forms.py`). Seven
  quantities are tried as the predictor at 8, 16, 22.05 and 44.1 kHz, about
  1800 candidates each. Only the vertex of the parabola through the raw
  maximum separates the two classes at every rate; the cut lies in
  (3.33327, 3.33336) samples, and the only fraction p/q with q ≤ 12 in
  that interval is 10/3 (as a frequency: 3/10 of the sample rate). The
  refined lag misplaces 1 to 3 candidates at three of the rates.
- **The last lag in Harmonicity (cc)** (`s95_hnr_last_lag_forms.py`). For
  72 settings the Lr that reproduces Praat is measured by trying every
  value from floor(P) − 4 to floor(P) + 6 (one fits each time). Of 2,100
  generated formulas one fits all 72: min(M, floor(M/w) + 2). The next
  best fits 64.

The same review reported behavior differences under compat, each checked
here against Praat before anything was changed:

- **Harmonicity (cc), more than one period per window:** compat marked too
  few frames silent (6 to 19 of 160 on one speech file at threshold 0.1).
  `s96_hnr_local_peak.py` reads the local-peak region from Praat's silence
  decisions with a probe sample and scores 252 generated rules on 48,527
  frames. Best (3 frames misplaced): floor(P/2) + 1 samples on each side
  of the frame position, and never more than the M samples already used
  for Pitch (cc), where M is smaller. After the change 0 to 3 frames per
  setting differ on three speech files.
- **Band energy** (`edge_cases.py`, part 4b). For a spectrum made from an
  odd number of samples the last bin's center is below half the sample
  rate; the rectangle of that bin runs up to half the sample rate (310
  bands: 1e-12; cutting at the center loses the bin). A band whose upper
  end is not above its lower end gives the whole spectrum in Praat,
  "3000 .. 0" included; compat now does the same.
- **Queries** (`default_checks.py`, part 2b). Between two frames Praat
  interpolates in the unit (pitch in mel, ERB, semitones, logHertz;
  formants in Bark): 1e-13 against 1e-3 to 1e-5 for converting the
  interpolated Hertz. "Hertz (logarithmic)" answers in Hertz, interpolating
  the logarithms. Next to an unvoiced frame the answer is the nearer
  frame's value, undefined when that frame is unvoiced (12/12). Praat
  refuses "semitones" without a reference. Compat does all four; the
  default mode keeps Hertz interpolation, the nearest voiced frame and
  "semitones" = re 100 Hz, and gives "Hertz (logarithmic)" its meaning.
- **Intensity of a constant signal:** Praat gives −300 dB, compat gave
  about −200 to −240 (the rounding error of the mean). Compat now
  subtracts the mean a second time, which leaves exactly zero; speech
  values are unchanged to the digits shown before.

## Scripts

All in `scripts/compat/`. They read the dev set from the scratch directory
named in each script (`ROOT`).

| Script | What it settles |
|---|---|
| `devset.py` | builds the dev set and caches Praat's outputs |
| `score.py`, `arms.py` | per-frame scoring of an arm |
| `pitch_stages.py` | candidate-level comparison with Praat's Pitch frames |
| `viterbi_praat_cands.py` | Praat's candidates through our path finder (octave anchor) |
| `local_peak_region.py` | the samples of the local peak (eq. 23), AC and CC, and their weight |
| `candidate_rules.py` | candidate cut, shortest lag, count, ceiling, octave anchor, from Praat's candidate lists |
| `hnr_ceiling.py` | the shortest lag the harmonicity analyses search |
| `window_support.py` | the samples each analysis frame depends on |
| `intensity_mean.py` | the mean that "Subtract mean" removes |
| `longest_lag.py` | the longest lag at which a candidate can sit, AC and CC |
| `sinc_depth.py` | the eq. 22 depth, swept from 1 to 300 |
| `edge_cases.py` | pre-emphasis start, formant range, silence, band-energy bin rule, refused settings |
| `default_checks.py` | very-accurate frames, query units, spectrum size, extract part, bandwidth formula (rows of `docs/provenance.md`) |
| `silence_reference_stability.py` | voicing stability of six silence references when 10 % of a recording is left out (needs long recordings; not in `run_all.py`) |
| `spectrogram_grid.py` | Praat's spectrogram grid against the written rules, with alternatives |
| `../cleanroom/pitch_cc_frames/s93`–`s96` | second-review searches: every integer depth, the depth switch, the last harmonicity lag, the harmonicity local peak |
| `hnr_cc_edge_repeat.py` | whether Praat repeats its harmonicity (cc) edge frames (not in `run_all.py`) |
| `../cleanroom/pitch_cc_frames/` | cross-correlation frames, harmonicity (cc) frames, the formant window, from an empty directory |
| `ac_frame_search.py`, `ac_taper_depth_search.py` | AC frame conventions; eq. 22 taper and depth |
| `cc_frame_search.py`, `cc_conv_search.py` | CC refinement near lag 0; CC frame conventions |
| `cc_lag_limit.py` | the last lag at which a CC peak counts |
| `hnr_frame_search.py` | HNR AC window (Gaussian) |
| `int_frame_search.py`, `int_impulse.py` | intensity conventions; the window from impulses |
| `fmt_frame_search.py` | formant frame on Praat's resampled sound |
| `fmt_tie_index.py`, `fmt_t1_forms.py` | frame index at exact ties; bit-exact frame times |
| `frame_times.py` | bit-exact frame times for pitch, HNR and intensity |
| `synthetic_truth.py` | sinc vs parabola against a known F0 |
| `mp3_window.py` | where Praat's MP3 decode starts and ends |
| `resample_pad.py` | the resampler's low-pass searched from nothing: FFT size, leading zeros, cut index |
| `t1_forms.py` | first frame time: every arrangement of the formula, generated mechanically |
| `center_index_forms.py` | where a pitch frame's window sits: generated rules scored on Praat's own choice per frame |
| `frame_grid_forms.py` | time step, margin, first frame and tie handling of every analysis, read from Praat with no constant assumed |
| `markers_and_references.py` | −200 and −300 dB markers, the intensity reference, upward resampling and its depth for formants |
| `resample_axis_forms.py` | the resampled sound's axis bit for bit; the position arrangement |
| `../cleanroom/resample_doubling/` | independent derivation of upsampling by two (see its NOTES.md) |
| `../cleanroom/resample_lowpass/` | independent derivation of the resampler's low-pass (see its NOTES.md) |
| `window_lengths.py` | compat against Praat at settings whose windows are not whole samples |
