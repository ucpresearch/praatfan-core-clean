# Black-box measurement of Praat "Sound: Resample" (downsampling), parselmouth 0.4.7

All numbers come from the scripts in this directory. Python:
`python sNN_*.py`. Log is in the order the work was done.

## Priors I was aware of (not used to narrow any sweep)

- The task text itself says there are two stages (low-pass, then sinc).
- The project instructions that were auto-loaded into my context mention, in a history section, an
  "FFT brick-wall lowpass at source rate" for this resampler. So I expected an FFT brick wall before
  measuring. Step 2/3 below test the filter family without assuming it (shift-invariance test, then a
  sweep over every integer period), but the family "periodic DFT brick wall" was the first one I tried.
- When 0.499268 appeared in step 1, I did the arithmetic 2045/4096 in my head before any sweep.
- "Power of two", "1000 samples of padding" felt familiar when they came out. I cannot tell whether
  that is memory of an implementation or just that they are round numbers. They were not used as
  sweep centers: N was swept over every integer, the offset over every integer in [0, N).

## Step 1 (s01_impulse.py): impulses at ratio 2

16000->8000, n = 101, 257, 1001, impulse at several places. Output positions are integers (to 1e-13),
so the output is the low-pass stage sampled. For n=101/257 the rows are the even samples: 0.499268 at
the impulse and +-0.000732 alternating. For n=1001 the rows are the odd samples: 0.3183 = 1/pi (half-band
sinc at half-integers). The ripple amplitude and sign depend a little on the impulse position:
not shift-invariant.

## Step 2 (s02_matrix.py): full response matrix, n = 101, 103, 257

- Spread within a diagonal up to 1.8e-4: NOT shift-invariant.
- M[i,p] = f(i-p) + g(i+p) fits to 2e-15. g has period ~4 samples and slow drift: a "mirror" term,
  as one real sinusoid b(i)b(p) would give.
- Precision 2, 10, 200 give the same output as 50 (max diff 3e-18): stage 1 does not depend on Precision.

## Step 3 (s03_NK.py): period N and cut-off K

D(d) = M[i,p] - M[i+2,p-2] removes g. Family: periodic brick wall with period N, bins < K kept, bin K
with weight c/2, c in {0,1,2}. Swept every integer N in [101, 20000], every K in [1, N/2], every c.
n=101: N=4096, K=1023, c=1, err 3e-16. Tied: K=1025 (err 3e-16); artifact of using odd lags only
(fixed in step 5). Best other N: 4987 (2.8e-10).

## Step 4 (s04_offset.py): the single edge function

With bins < 1023 removed from the matrix, the residual has rank 1 (singular values 1.5e-3, 7e-16):
(2/N) b(i) b(p), b(i) = cos(theta (i+o) + phi). Swept every o in [0, 4096), phi = cos or sin.
Winners (3e-16): cos o=1000, sin o=2024, cos o=3048, sin o=4072 (the same operator four times).
Best non-tied: 7.5e-7. K=1025 and K=1024 fail (1e-3, 5e-4), so K=1023.

## Step 5 (s05_identify.py): per-n identification from 4 impulses, both lag parities

Mode `all` (every integer N in [n, 20000] (6000 for n=13), every K, c): n = 13, 33, 501, 3001 give
N = 2048, 2048, 4096, 8192; runner-up N at 4e-10..2e-8 (N=2493, 2493, 4100, 8196). So N is a power of two
in every exhaustive case. Mode `pow2` (every power of two from the first >= n up to 2^22) used after that.
Always c=1, K=N/4-1 at ratio 2. Offset: "cos, o=1000" is in the tie set for every n; the other members
move with N (o = 1000 + N/2 for cos; sin at 1000 + N/4 and 1000 + 3N/4, because K is odd here).

## Step 6 (s06_bisect.py, output in s06_bisect.out): thresholds of N(n), odd n, ratio 2

Doubling scan n = 9 .. 65537, then bisection wherever N changed:
N=2048 up to n=47, 4096 from 49 to 2095, 8192 from 2097 to 6191, 16384 from 6193 to 14383,
32768 from 14385 to 30767, 65536 from 30769 to 63535, 131072 from 63537.
Fits N = smallest power of two >= n + 2000 (even n resolved in step 14: 48 -> 2048, 2096 -> 4096,
6192 -> 8192, so ">=" and not ">").

## Step 7 (s07_J.py): other ratios; DEAD END first

Parametrized the cut as J = number of kept real coefficients in the order DC, Re1, Im1, Re2, ...
(J even = bin J/2 real part only). Swept every J in 0..NF for both stage-2 variants (interpolate on the n
samples only / on the whole filtered buffer). First run: only 16000->8000 odd n and 44100->10000 matched;
all others stuck at 1e-3..1e-1.

## Step 8 (s08_where.py), 9 (s09_edgeweights.py): where the mismatch is

Errors were confined to the first and last output (interior 1e-14). So stage 1 was right and the
"established" stage-2 edge rule was wrong. Step 9 (least squares for the edge weights from the filtered
signal) was uninformative (band-limited data, rank-deficient): dead end.

## Step 10 (s10_upsample_check.py), 11 (s11_upweights.py), 12 (s12_cubic.py): stage-2 edge rule

Measured on upsampling (no filter, impulses give exact weights):
- position outside [0, n-1]: one tap, weight 1 (nearest sample);
- effective depth d = min(P, i0+1, n-1-i0) = 1: two taps = linear (1e-16);
- d = 2: four taps summing to 1. Swept Keys cubic a in [-3, 3] step 0.0005, Lagrange cubic, eq. 22 at
  depth 2: a = -0.5000 (1.2e-13), next a = -0.5005 (7e-5), Lagrange 4.7e-2, eq. 22 2.2e-2;
- d >= 3: eq. 22.
Side finding, NOT investigated (outside the task): for upsampling by 2 or more (8000->16000,
10000->44100, 11000->48000) eq. 22 does not describe the output even in the interior; at 8000->16000
every input sample has a non-zero weight. The "established" statement holds only for the ratios I saw
working (8000->11000, 5000->8000, 8000->9000, 8000->15999).

With the edge rule in model.py, step 7 gives for all six pairs, n = 200 and 301:
winner J = floor(new/old*NF) - 2 with err <= 1.2e-13, runner-up >= 4e-5; variant "segment only".

## Step 13 (s13_Jrule.py, s13.out): rule for J

68 rate pairs (6 required, 60 random, 8 with integer or half-integer u = new/old*NF) x n in
{150, 2500, 7000}; every J in 0..NF. 222 cases (some pairs coincide in NF), worst winner 6.8e-12,
best runner-up 7e-6. Winning J is even in 122 cases, odd in 100. Candidate formulas: floor(u)-2 has
0 mismatches; next ceil(u)-3 (27 mismatches), 2*floor(u/2)-2 (100).

## Step 14 (s14_NF_offset.py, s14.out): NF for even n and non-2 ratios; offset at non-2 ratios

(a) every power of two from the first >= n up to 2^17, every J: see s14.out.
(b) every offset in [0, NF-n], cos or sin kept at the edge bin: see s14.out.

## Step 15/16/17: verification and the position arithmetic

First verification (positions = r.xs()*old - 0.5) gave errors growing linearly with n (3.6e-10 at
n = 300000). Step 16: at ratio 2 with odd n, a centered position formula gives 1e-15 on most of the
file, so stage 1 is exact and the residue is rounding in the output positions. Step 17: tried 9
floating-point orderings using the x1 and dx that Praat reports for both sounds. Winner (<= 4.4e-15
on 6 large cases): pos = ((r.x1 + k*r.dx - s.x1)/s.dx + 1.0) - 1.0, i.e. the position is formed in a
1-based index and the fractional part taken there. Without the "+1 -1": up to 6e-12. Others: 1e-11..4e-10.
Final table: s15.out (worst 6.2e-15).

## Step 18 (s18_precision.py)

Same model with stage-2 depth = Precision for Precision 1, 2, 3, 4, 10, 49, 50, 51, 200, 700: <= 6e-15.

## Step 14 results (added after the run)

(a) 16000->11000 and 44100->10000, n in {5, 12, 47, 48, 49, 50, 2095..2098, 6191..6194}: the winner is
always the power of two >= n + 2000 (48 -> 2048, 49 -> 4096, 2096 -> 4096, 2097 -> 8192, 6192 -> 8192,
6193 -> 16384), err <= 3e-12, best other NF >= 2e-6. J = floor(u) - 2 in each.
(b) (s14b.out) offset: "cos, o = 1000" wins for every pair with even J (err <= 1.2e-12; best non-tied
>= 8e-7). Exact ties are the offsets with 2K(o-1000)/NF integer (cos) or half-odd-integer (sin): the same
operator. For odd J (bin K kept whole) the offset has no effect at all. The first version of this script
assumed J even and printed a spurious 1e-6 "failure" for the two odd-J cases; fixed.
