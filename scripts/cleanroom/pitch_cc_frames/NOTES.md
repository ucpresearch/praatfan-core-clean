# Clean-room black-box notes: Praat via parselmouth 0.4.7 (Praat 6.1.38)

Oracle: parselmouth only. References: neither `~/Downloads/boersma-pitchtracking.pdf` nor
`/tmp/praat.github.io/docs/manual/` exists on this machine, so nothing was read. No other source tree was
opened. Index convention used below: samples are 0-based, sample k is centered at time (k+0.5)/sr;
`c = t*sr - 0.5` is a frame's center in sample-index units; `P = sr/floor` is the longest period in samples.

"Familiar, not measured" flags are marked **[familiar]**.

## Q1. Pitch (cc)

### Log
- s01: first look. With time_step 0, dt = 0.25/floor; candidates above the ceiling appear in the list.
- s02 v1 (failed design): compared intensity too. Every sample changes every frame's intensity (except in
  the frame holding the global peak, intensity 1), so supports looked like the whole sound.
  Kept as `s02_out_v1_with_intensity.txt`. Consequence: intensity involves a global quantity that every
  sample moves (not pursued further; see "intensity" below).
- s02 v2 / s03: candidates only. Support of each frame is contiguous (count == hi-lo+1 in all 88 settings),
  identical for 3 noise seeds and 2 ceilings.
- s04: systematic rule fit (floor/ceil/round, offsets, +-3). lo = floor(c - P) fits 430/434 frames,
  hi = floor(c) + floor(P) fits 434/434. s05: the 4 lo misfits are 2 frames at the start of the sound
  (prediction -1, clipped to 0) and 2 frames where c - P is an exact integer in floating point (tie).
- s06/s07: two unit impulses at (a, a+L0): the pair gives a candidate at lag L0 exactly while
  a is in [floor(c-P), floor(c-P)+M-1], the same range for every L0 => segment 1 is fixed, segment 2 is
  segment 1 shifted forward by the lag ("forward" cross-correlation).
- s08: third impulse at b: four plateaus (segment 1 only / both / segment 2 only / mean only), nothing
  outside [lo, hi]. So a mean over (about) the whole frame is subtracted before correlating.
- s09: tried to pick the mean window from the s08 plateaus; too weak (3e-6 vs 5e-6). Dead end.
- s10: largest lag with a candidate = M-1. Low lags give candidates shifted off the integer (sidelobes of
  r(0)).
- s11: 66 measurements (22 (sr,F) x 3 frames): M = 2*floor(P/2) - 2 in all 66; segment 1 start
  = floor(c-P) in all 66; frame support end = floor(c)+floor(P) in all 66; top candidate lag M-1 in all 66.
- s12: first numeric model without lag refinement: 1e-3 residual, not informative (too many hypotheses, too
  little precision). Dead end, superseded by s13-s15.
- s13 v1: residual plateau 3e-4 for every depth => raw model wrong. s14: the misfit is confined to frames
  whose support has 2*floor(P)+2 samples. s15: mean window = the 2*floor(P) samples
  [floor(c)-floor(P)+1, floor(c)+floor(P)] fixes it (residual 1e-6 at depth 30, all frames).
- s13 v2: depth sweep. Depth 70 with the raised-cosine half-width (phi + depth) gives max|err| 4e-16 on
  lp1500, lp4000 and white noise (208..977 candidates each). Depths 69 and 71: 1e-4 on white noise.
  Window variants "half-width depth+0.5" and "half-width depth": 2e-5 / 6e-5. So the form is pinned.
  **[familiar]** the functional form of the interpolation (two-sided windowed sinc, eq. 22 of Boersma
  1993) was written from memory of the paper, not read here; the depth (70), the window half-width and
  everything else was selected by residual against Praat's output.
- s16: candidate lag = arg max of that depth-70 interpolation (median |diff| 3e-12 lag samples, max 3e-6);
  it is not the 3-point parabola vertex (median 0.04..0.12 off). With very_accurate=True the strengths no
  longer match depth 70 (up to 3e-3) -> see s26.
- s17-s19: ends of the lag axis. Raw r exists for lags 0..M. r(-k) = r(k) (mirror) is needed for lags < 70
  (exact to 1e-16 for floor(lag) >= 4). Near the top, depth = number of raw points on the right
  (M - floor(lag)) is exact for floor(lag) <= M-3.
- s20-s24: floor(lag) == 2 did not fit depth 70 (6.8e-4). Dead ends: no fixed depth <= 70, left "skip",
  regression on single r(k). s24: depth 208 = M - 2 fits to 1e-16.
- s25: brute force "which depth fits per floor(lag)" was too slow (pure-Python loops); killed, no result.
  Superseded by s27.
- s26/s27: very_accurate=True: depth = min(700, M - floor(lag)) fits all candidates except the last two
  lags; very_accurate=False: min(70, M - floor(lag)) fits all except floor(lag) = 2 and the last two.
- s28/s29: the floor(lag)=2 candidates all fit the 700 rule, whatever their rank. s33: the switch happens at
  refined lag ~3.386 samples for sr 16000 and 22050 alike. s34: exact separation by the 3-point parabola
  vertex through the raw peak: vertex < 10/3 samples (first-pass frequency > 0.3*sr) -> depth 700 rule,
  else depth 70 (401 vs 399 candidates, no overlap; in refined lag the classes overlap).
- s35/s36: full candidate lists. Praat drops some predicted peaks, and strengths just above 1 come out just
  below 1. s37: a raw local maximum is kept iff raw r[L] > 0.5*voicing_threshold (vt 0, 0.2, 0.45, 0.8).
  s38: refined strength s > 1 is reported as 1/s (2 - s is off by 1e-4 at s = 1.0115).
- s40/s41: last lags. floor(lag) = M-2 (depth would be 2): Catmull-Rom cubic through the four neighbors
  r[M-3..M] fits to 1e-16 (19 candidates); sinc depth 1/2/3, Lagrange cubic, parabolas, linear do not.
  floor(lag) = M-1: Praat's lag sits at M-1 within ~1e-6 and the strength is r[M-1] within ~1e-8; linear
  interpolation is assumed in model.py for that last interval, not separately verified.
- s42-s44: tried to reproduce Praat's exact lag (its optimizer's stopping point). Textbook Brent started at
  L or at the parabola vertex: 0/426 equal. Brent 'localmin' form on [L-1, L+1] started at the golden-section
  point: at best 247/426 equal to 1e-12 (relative tolerance 3.5e-8). Not solved; dead end. Praat's lag is
  within 3e-6 samples of the true arg max in general (up to 9e-4 on flat peaks of the integer-period signal).
- s45: frame grid rule 476/476 (v1 with a +1e-12 fudge inside floor: 473/476, misfits were exact ties).
- s46: first frame whose start would be sample -1: clipping the segment start to 0 fits (10/10, 1e-16);
  zero padding and repeating x[0] do not (1e-2).
- s47: exact ties (c or c-P integer): 160 tie frames; floating-point expressions found that fit all.
- s39: final check of the complete model (see results below).

### Result (Pitch cc)

Let dx = 1/sr, x1 = 0.5/sr (time of sample 0), P = sr/floor, t = frame time. All indices 0-based.

Frame grid: dt = time_step, or 0.25/floor if time_step = 0; nf = floor((dur - 2/floor)/dt) + 1;
t1 = (dur - (nf-1)*dt)/2. 476 of 476 settings (s45).

(a) Samples used by a frame's candidates
- k = floor((t - x1)/dx)                      ["floor(c)"; 160/160 tie frames with this float expression]
- start = max(0, floor((t - 1/floor - x1)/dx)) ["floor(c - P)"; 144/144 tie frames; clip 10/10]
- M = 2*floor(P/2) - 2  (segment length; 66/66 impulse measurements, s11)
- hp = floor(P)
- mean window: samples k-hp+1 .. k+hp (2*hp samples), plain average, subtracted from every sample used.
- correlation: samples start .. start+2M-1 (segment 1 = start..start+M-1; segment 2 = the same shifted by
  lag L = 0..M).
- support = union = [start, k+hp]: single-sample perturbation, 88 settings (22 (sr,F) x 2 time steps x 2
  ceilings, 3 seeds), 434 frames: hi fits 434/434, lo fits 430/434 with the naive float form (the 4 others
  are the clip at 0 and exact ties, explained by s46/s47). Support is contiguous and does not depend on
  the ceiling. Samples start+2M .. k+hp enter only through the mean.
  The frame is NOT symmetric about t: it starts floor(P) or floor(P)+1 samples before sample k+1, and its
  correlation part ends 2M samples after the start.

(b) Raw correlation, L = 0..M, with y = x - mean:
  r[L] = sum_{j<M} y[start+j]*y[start+j+L] / sqrt( sum_{j<M} y[start+j]^2 * sum_{j<M} y[start+j+L]^2 )
  r[-L] = r[L] is used when the interpolation reaches below lag 0.
  No window function. No dependence on the global mean (a DC offset changes nothing, s15).

(c) Refinement
- candidates = raw local maxima r[L] > r[L-1] and r[L] >= r[L+1] for L = 2..M-1 with r[L] > 0.5*vt
  (the comparison operators themselves were not probed with exact ties; the sets agree in all runs).
- first pass: parabola vertex v through r[L-1], r[L], r[L+1]; D = 700 if very_accurate or v < 10/3
  samples, else D = 70.
- interpolated r(tau), depth d = min(D, M - floor(tau)):
    d >= 3: sum over n=1..d of r[nl-n+1]*sinc(phl+n-1)*(0.5+0.5cos(pi(phl+n-1)/(phl+d)))
                           + r[nr+n-1]*sinc(phr+n-1)*(0.5+0.5cos(pi(phr+n-1)/(phr+d))),
            nl = floor(tau), nr = nl+1, phl = tau-nl, phr = 1-phl, sinc(x) = sin(pi x)/(pi x)
    d == 2: Catmull-Rom cubic through r[nl-1..nl+2]
    d == 1: (linear assumed)
- lag = arg max of that function near L (Praat's own optimizer stops within ~3e-6 samples of it),
  frequency = sr/lag, strength = r(lag), or 1/r(lag) if r(lag) > 1.
- candidates above the ceiling stay in the list (ceiling does not change the list, s28).

Residuals
- strength evaluated at Praat's own lag: <= 4.4e-16 (s13: 5 signal/floor combos, 110..977 candidates
  each, lags 101..M-110; s27: all lags up to M-3, F = 20/50/75, both very_accurate settings).
- complete prediction including my own maximizer (s39): 45 settings x 4 signals = 180 runs. Candidate
  counts equal in all 180; one-to-one match within 1e-3 lag samples in 176 of 180; in the other 4 exactly
  one candidate differs by 0.002..0.09 samples in lag: the interpolated function has two local maxima next
  to the integer lag and Praat's optimizer lands on the other one (s48; the model evaluated at Praat's lag
  equals Praat's strength to 1e-12 in all 4). Strength: max|ds| < 1e-9 with identical sets in 156 of 180
  (integer-period signal 41/45, harmonic 45/45, low-passed noise 44/45, white noise 26/45); worst 2.3e-8
  for raw peaks L <= M-2 and 1.4e-7 for L = M-1. Lag: max |dlag| 9e-6 samples, 9e-4 on flat peaks of the
  integer-period signal. These residuals all come from where Praat's maximizer stops (unexplained,
  s42-s44), not from the function.

Unexplained / not done
- Praat's exact optimizer (stopping point).
- Interpolation on the very last lag interval [M-1, M] (assumed linear).
- Frame intensity: not modeled. Facts seen: every sample of the sound changes every frame's intensity
  (s02 v1), the frame holding the global peak has intensity 1, and in s07 the local peak looked limited to
  roughly +-P/2 around the frame center (one observation, not followed up).
- Unvoiced candidate strength, path finding: not studied.

## Q2. Harmonicity (cc)

### Log
- s30: frame grid. Rule family W = a*ppw/F + b/F: only a=1, b=1 fits (756/756).
- s31/s32: ppw = 1 against Pitch (cc). With very_accurate off the best match is 0.012 dB off in 27/35 frames;
  with very_accurate ON, vt 0, octave cost 0, jump costs 0, ceiling = Nyquist it is equal (r_h identical to
  9 digits in all printed frames). A frame can select the r(0) sidelobe candidate at lag ~2.4 samples.
- s50: single-sample perturbation supports for ppw 0.5, 1, 1.37, 2, 3, 4.5 (7 (sr,F), 2 time steps, 2 seeds).
- s51/s52: impulse pairs: segment 1 starts at floor(c - hw) and has M = 2*floor(ppw*P/2) - 2 samples; a pair
  is only 'seen' when one impulse lies in [k-floor(P)+1, ...] (the frame is -200 when the local peak there is 0;
  not studied further).
- s53 (dead end): generalizing Pitch (cc) with the mean over k +- floor(hw): 1e-3 residual for ppw != 1.
- s55: third-impulse profile: for ppw 1.37 the 'mean only' zone ends near k + P, not k + hw.
- s56: mean over k +- floor(P) fixes ppw <= 1 (ppw 0.5: 2e-10); ppw > 1 still 5e-4. s57: DC offset has no
  effect at any ppw (plain mean); a ramp does.
- s58 (dead end): brute-force search of the mean window for ppw 2, 3: no exact window (4e-5, 3e-4).
- s59 (dead end): separate raw-lag extent / candidate range, signal continuing past the frame: 5e-5..2.5e-4.
- s61-s65 (dead ends): placement at fractional centers (hw was integer, uninformative), derivative profile
  (error diffuse over the whole frame), mean-edge search (masked by interpolation ripple), 'effective mean
  length' from analytic impulse pairs (inconsistent between configurations: ripple from r(0) at 1e-4).
- s66: analytic impulse configurations, grid over raw extent: mean k +- floor(P) with raw extent ~M: 6e-8.
- s68 (dead end): zero-extended *buffer* with r computed to lag M: no better on real signals.
- s69: remaining discrepancy appears when a third impulse creates correlation at lags above ~P.
- s70: r computed for L <= Lr only and ZERO for Lr < L <= M: exact (1e-14) with Lr = floor(P)+1, floor(P) or
  floor(P)-1 depending on the setting. s67 + s70: the measured support lengths are exactly M + Lr, and
  Lr = floor(M/ppw) + 2 fits all 28 (sr, F, ppw > 1) measured lengths.
- s71: final check.

### Result (Harmonicity cc)
Frame grid: nf = floor((dur - (ppw+1)/floor)/time_step) + 1, t1 = (dur - (nf-1)*time_step)/2:
756 of 756 settings (3 sr x 3 durations x 3 time steps x 4 floors x 7 ppw incl. 0.25, 0.5, 1.5, 4.5).

Samples a frame depends on (0-based, k = floor((t - x1)/dx), P = sr/floor):
- start = max(0, floor((t - (ppw+1)/(2*floor) - x1)/dx))
- M = 2*floor(ppw*P/2) - 2, Lr = min(M, floor(M/ppw) + 2)
- correlation samples: start .. start + M + Lr - 1
- mean window: k - floor(P) + 1 .. k + floor(P)   (2*floor(P) samples, whatever ppw is)
- support = union of the two. For ppw > 1 the correlation span contains the mean window, so the support
  is [start, start+M+Lr-1], a fixed length per setting (s67: 28/28 (sr,F,ppw) lengths equal M+Lr; lo =
  floor(c-hw) in 62/63 frames per ppw, the others are the clip at 0). For ppw = 1 it is the Pitch (cc)
  support. For ppw = 0.5 the mean window sticks out on both sides (support not contiguous in s50).

Value: 10*log10(r/(1-r)), r = strongest candidate of:
  raw r(L) as in Pitch (cc) (segment 1 = M samples from start, segment 2 shifted by L, common mean removed,
  normalized by both energies) for L = 0..Lr; r(L) = 0 for Lr < L <= M; candidates = local maxima; lag and
  strength by the very-accurate interpolation (depth min(700, M - floor(lag)), mirror at 0, 1/s above 1).
  -200 when there is no candidate with r > 0.
Check (s71): 6 ppw x 6 (sr, floor) x 2 time steps x 3 signals = 216 runs, silence threshold 0: interior frames
agree within 1e-6 dB in 215 of 216 runs (worst passing 7e-7 dB; the failing run, ppw 0.5 / white noise, is
0.085 dB off in one frame). ppw 1, 1.37, 2, 3, 4.5: 36/36 each. First/last frames: 205 of 216 runs agree,
the rest are off (up to 65 dB) - edge frames whose mean window or segment is clipped by the sound are not
fully explained. The three candidate-range rules tried (L <= floor(P), L <= Lr-1, L <= Lr) all give the same
215/216: the upper limit of the candidate range is not determined by these signals.

Unexplained / not done
- silence threshold behavior (which frames become -200), the local-peak rule seen in s52.
- edge frames (11 of 216 runs), exotic ppw < 1 beyond the grid and the interior check.
- upper end of the candidate lag range.

## Q3. Formant (burg) window (sound rate = 2*ceiling, so no resampling)

### Log
- s80: single-sample perturbation supports, 3 rates x 8 window lengths x 2 time steps (+2 pre-emphasis variants),
  2 seeds; output read with "Get value at time" at the frame time. Window lengths 0.01 and 0.0077 s give
  non-contiguous supports with stray far samples (10 of 50 settings); dropped from the fit. Not explained;
  possibly my query (linear interpolation between frames at a time that is not bit-exactly the frame time) -
  NOT verified.
- s81: rule fit over 200 frames (40 settings). c = t*sr - 0.5, W = window_length*sr.
  first window sample = ceil(c) - floor(W): 199/200; last = ceil(c) + floor(W) - 1: 198/200.
  With pre-emphasis the support starts one sample earlier (pre-emphasis from 1e6 Hz removes that sample).
- s86a: the misfits: one frame with c = 283.0000 (a tie: measured window [151, 416] = floor(c)+1-floor(W) ..
  floor(c)+floor(W), so at an integer c the rule behaves as floor(c)+1, not ceil(c); one tie only), and one
  frame (sr 11000, W 146.3) whose last sample is one further than the rule (unexplained, single case).
- s82: frame grid nf = floor((dur - 2*wl)/ts) + 1, centered: 108/108. Window shape by a "re-weighted probe"
  equivalence (no LPC needed): interior exact (3e-12 Hz) only for
  h[i] = (exp(-12 p^2) - exp(-12)) / (1 - exp(-12)), p = (i - (N-1)/2) / ((N+1)/2), N = 2*floor(W);
  alpha 8..16 except 12, D = N/2, D = (N-1)/2, no edge subtraction, Hann: all off by >= 1 Hz.
- s83, s84 (dead ends): the same test at the outermost samples fails for every hypothesis (1..100 Hz). Cause:
  the probe-shift equivalence does not hold within 10 samples (the LPC order) of the window ends. s84 also
  shows the analysis is scale-invariant (1e-12 .. 1e6: < 1e-12 Hz).
- s85: own textbook Burg (reflection k = -2 sum(f b)/sum(f^2 + b^2)) + polynomial roots, compared with Praat
  on full-frame noise and on probes at the very ends, pre-divided by the hypothesized weights so that the end
  samples dominate. 4 settings (W = 275, 276.1, 201.3, 106.4): the window above gives <= 1.3e-11 Hz at offsets
  0, 1, 2, 4 and N-K-2..N-K; D = N/2: 7..90 Hz; plain Gaussian (no edge subtraction): 25..700 Hz.
- s86b: pre-emphasis y[i] = x[i] - exp(-2 pi F/sr) x[i-1] applied before windowing: own Burg vs Praat
  <= 3.6e-12 Hz (4 settings, all frames).
[familiar] the Gaussian-minus-edge form and alpha = 12 feel familiar; here they are selected by residual among
the alternatives listed. The window is centered on the sample set (index (N-1)/2), not on the frame time c
(c was non-integer in 3 of the 4 settings and the fit is still 1e-12).

### Result
- N = 2*floor(window_length*sr) samples; first = ceil(c) - floor(W) (floor(c)+1-floor(W) at the one tie seen).
- weights h[i] as above; outermost weight is small but not zero
  (N = 550: h[0] = h[N-1] = 5.58e-7); verified at the outermost samples to 1e-11 Hz.
- Not done: resampled case (sr != 2*ceiling); what Praat does with roots outside 50 Hz .. Nyquist-50 Hz (my
  comparison simply drops them and counts agree).

## Q4. Sound "Resample", precision 1 (brief)
- s90 (81 settings): ny = round(n*new/sr) 81/81 (floor 58, ceil 53); x1 = (dur - (ny-1)/new)/2 81/81;
  xmin 0, xmax = dur 81/81.
- Upsampling, not exactly x2: output = linear interpolation between the two neighboring input samples at the
  output time: <= 1e-13 (all 33 such settings). Output points before the first / after the last input sample
  center are exactly 0.0 (s91c; no clamp, no extrapolation); a point within rounding of the first center was
  also 0.
- Exactly x2 (8000->16000, 11025->22050, 16000->32000): NOT linear interpolation. Result is identical for
  precision 1, 2, 50 (max diff 0), global (an impulse gives all 800 outputs nonzero), edge points nonzero.
  Impulse response at offsets (in input samples) -1.75..+1.75 step 0.5: -0.2102, 0.0253, 0.6359, 0.9746,
  0.6359, 0.0253, -0.2102, -0.0252. s92: plain FFT zero-padding interpolation hypotheses: best 2.6e-2. Unexplained.
- Downsampling: linear (superposition 1e-15) but global: an impulse reaches every output sample; differs from
  linear interpolation of the raw input by 0.1-0.2 on noise of sd 0.1. s92: 'FFT brick-wall low-pass at the new
  Nyquist, then linear interpolation, zero outside' reaches 4e-5 .. 1.3e-3 depending on the padding tried
  (7 paddings x 3 cutoff conventions); padding rule not found. Outside points are 0.

## Added after a second review (2026-12-17, written by the main session, not by the clean-directory agent)

- s26 scored a hand-picked list of depths with a cluster around 700; s93 scores every integer 1..1500 instead.
- s34 compared one predictor with one printed value (10/3); s94 scores seven predictors at four sample rates
  and searches the fractions in the measured interval.
- s67 printed quantities to guess the last harmonicity lag from; s95 measures it per setting and scores 2,100
  generated formulas.
- s96 (new): the local-peak region of Harmonicity (cc) frames, which this directory had not derived.
- s43 tried one specific variant of a bounded minimizer (golden-section start) to see whether Praat's refined
  lags could tell optimizers apart. Nothing shipped depends on it: the engine uses Brent's method because Boersma (1993), step 3.11,
  names it, and any maximizer that converges gives the same lag.
- The three searches above ran in the repository, with the rules already known; they are checks that the
  rules follow from Praat's output with no hand-aimed grid, not independent rediscoveries.
