# Black-box measurement: Praat "Resample" when new rate = 2 x old rate

Python: a venv with numpy, scipy and parselmouth (parselmouth 0.4.7).  All scripts in this directory;
run them from here.  Log is in the order things were done, dead ends included.

## s01_first_look.py
General model (given) reproduces 8000->11000/24000/15999/16001/32000/12000 at Precision 2 and 50 to ~1e-15.
Doubling (8000->16000, 5500->11000) is off by O(1).  Output length 2n, r.x1*new = 0.5, i.e. pos[0] = -0.25
(header says outputs sit at -0.25, 0.25, 0.75, ... input samples).
Side observation, not part of the task: at Precision 1 the general model as given did NOT match (0.3..2).
s11_prec1.py shows why: at Precision 1 Praat is linear interpolation but gives 0 (not x[0]/x[n-1]) for
outputs with pos<0 or pos>n-1, and also 0 at the output whose pos prints as -0.0 (tiny negative).

## s02_matrix.py  (response matrix, n = 5,6,8,9)
* linear; matrix identical (bitwise, diff 0.0) for Precision 1,2,10,50,200; identical for 5500->11000 and 8000->16000.
* even outputs ~ input (0.974 on the diagonal, +-0.026 alternating elsewhere, slowly decaying);
  odd outputs 0.636,-0.210,0.124,... (close to, not equal to, sinc(m/2)).  Every weight non-zero.
* so the VALUES are aligned as out[2j] ~ x[j] (pos = j, j+0.5), although the header x1 claims a -0.25 offset.
* no visible wrap-around in the small matrices (last odd row has row-sum ~0.5: it just lacks x[n]).

## s03/s04  shift invariance and n dependence
* kernel (impulse at 0) is bitwise constant in n over ranges; changes at n = 48|49, 2096|2097, and between 4098
  and 8143: looks like a transform length that depends on n (power of two >= n + 2000?  to be tested).
* NOT exactly shift invariant: 5e-5..3e-4 deviations at n<=48, ~1e-6 at n=100,257.

## s05/s06  structure of the deviation
* A[i,j] = f(i-2j) + g(i+2j) EXACTLY (lstsq residual 3e-16..7e-15) for n=12,48,49,80.  f alone: 7e-5/2e-4/7e-7.
  g is a "mirror image" term: depends on i+2j.  (f/g split is ambiguous for period-4 functions.)
* s08 (dead end): g is not a single sinusoid (best single-frequency fit leaves 30% residual); frequency ~0.475-0.488 pi.
* s07 (dead end, killed: too slow and wrong ansatz): tried f = Dirichlet kernel (brick wall at bin K of length N).
* s09 (dead end): direct periodicity scan of the kernel tails finds no period; g spoils the comparison.

## s10_binfit.py / s13 / s14  (the measurement that cracked it)
Ansatz with nothing fixed but circularity: A[i,j] = (1/N) sum_k Re(a_k e^{i pi k (i-2j)/N}) + (1/N) sum_k Re(b_k e^{i pi k (i+2j)/N}),
N = 4096 guessed from the n thresholds, n = 2096, 6 impulse responses, 8196 free reals.
Residual 1.7e-14; a held-out impulse response predicted to 1.1e-14.  So the system is circular with input period 4096.
Fitted gains: a_k = 2 (unit gain) with |b_k| ~ 1e-14 for k <= 1944; for k = 2047-q (q = 0..102):
(a+|b|)/2 = (2q+1)/205 and (a-|b|)/2 = 2q/205 (to 1e-9): a LINEAR ramp over the top ~5% of the band in which the two
real components of each bin have different gains (odd/even numerators) -> that is the mirror term g.
Phase of b_k = +|b| exp(-2 pi i k 2096/N)  ->  signal sits at offset 1000 in the buffer (mod N/2), and the larger gain
is on the real part.  DC gain 1, Nyquist gain 0.
(s13 printed a mis-indexed table; s14 is the usable one.)

## s15  first forward model (fwd.py): 1e-15 at n=2096, 2000, 49 (N=4096,o=1000,U=205) and n=48, 5 (N=2048,U=103).
U=102 at N=2048 fails (2e-3); o=1048 or centered padding fails.

## s16_sweeps.py (s16_a.out, s16_b.out)  exhaustive sweeps, n = 5,48,49,300,2096,2097,6192
winner / best non-winner (max abs error on unit noise):
 N (every even integer n+1002 .. 4(n+2000)+8): power of two >= n+2000 wins at 4e-16..1.4e-15; runner-up 1.9e-6 .. 2.7e-4
 o (every 0..N-1, circular): 1000 wins, exact tie with 1000+N/2 (provably equivalent); next 7.8e-8 .. 2.3e-4
 (T-N, U) (T-N = -12..12 step 0.5, U = 1..N): (-2, ceil(N/20)) wins (103, 205, 410); next 8.6e-6 .. 9e-4
 U non-integer (winner +-1 step 0.01, and N/20 itself): the integer wins; next 3.6e-7 .. 1.4e-5
 output start i0-2o (-8..8): 0 wins; next ~1..3
Note: sweep A used T=N-2, U=ceil(N/20) and o=1000 for non-power-of-two N as well (an assumption about how the
rules would extend), so "N is a power of two" is strictly "no other even N with those rules fits".

## s17_thresholds.py (s17.out)  model-free regime boundaries by bisection of a bitwise kernel fingerprint
first n of each regime: 49, 2097, 6193, 14385, 30769, 63537, 129073, 260145, 522289  = 2^k - 2000 + 1, k = 11..19.
At both ends of every regime, among 40 candidate N (2^k, 3*2^k, 5*2^k) the winner is the smallest 2^k >= n+2000
(<= 3.1e-15; runner-up 6.8e-6 .. 1.7e-3).  U = ceil(N/20) confirmed up to N = 2^20.

## s12_trigger.py / s18_tolerance.py  when it triggers
* 154 reduced fractions p/q (q<=8, ratio<=8) x 10 old rates x 3 n x 2 precisions: only ratio 2 triggers (60/60).
  300 random ratios: 0.  n=2..299 at doubling: all.  Precision 2..1000: all.
* NOT an exact-equality test: new = 2*old shifted by +-1,2,3 ulp triggers for all 2000 random old rates; all the
  exact-equality predicates I listed agree on only 2000-2445 of 14000 cases.
* bisection (10 old rates from 0.01 to 1e6): triggers iff |new/old - 2| < 1e-6 (boundary located to adjacent
  doubles; < vs <= at exactly 1e-6 not resolvable).  Relative in the ratio, not absolute in Hz.
* inside the tolerance the output is bitwise equal to exact doubling, with dx_out = dx_in/2 (not 1/new).
* no such neighborhood at ratios 1.5, 2.5, 3, 4, 8 (they follow the general model at r(1+-1e-7)).

## s19_verify.py (s19.out)  final table: worst 2.7e-15 over 23 lengths x 5 rates x 5 precisions; grid facts.

## Ties / equivalences
* o = 1000 == 1000 + N/2.
* U = ceil(N/20) == floor(N/20)+1 == N - floor(0.95 N) for powers of two (N/20 never an integer); 5% vs 95% forms not separable.
* "N >= n+2000" == "N > n+1999"; equally "2N >= 2n+4000".
* the element numbering/"T = N-2" is my parametrization; any packing giving bin N/2-1-q gains (Re (2q+1)/U, Im 2q/U),
  Nyquist 0, is the same thing.
* trigger: |new/old-2| vs |new*dx-2| vs |new-2 old| < 1e-6 old are not separable.
