# Pipe spec: Praat settings added in 0.1.18-rc3 (planned as 0.1.19)

Status: implemented in `praatfan-open-pipe` (MIT) on 2026-12-08; agreed
with `praatfan-gpl-pipe` (GPL) the same day. Both engines implement this text
independently. It describes requests and responses only; no implementation
is shared.

Every key below is optional. Omitting it gives exactly the output of 0.1.18
on both engines. Unknown keys stay errors, so an engine without them (0.1.18-rc1 or older)
refuses a request that sets one ("unknown field"), and a wrong JSON type
(e.g. `"subtract_mean": "yes"`, `"max_candidates": 2.5`) is an error naming
the analysis index. Harmonicity takes none of these (Praat's To Harmonicity
has no such settings).

## 1. `formant_burg.max_num_formants`: any multiple of 0.5

| value | meaning |
|---|---|
| `5` (default), `5.0` | unchanged: 10 poles |
| `5.5`, `4.5`, ... | the LPC order (number of poles) is twice the value: 11, 9, ... (Praat manual, *Sound: To Formant (burg)*) |

A frame reports at most `floor(max_num_formants)` formants, and the result
keys run `F1`..`F{floor(n)}` / `B1`..`B{floor(n)}`. (Praat 6.1.38, black-box:
with 5.5, no frame has more than 5 formants.) Values that are not a positive
multiple of 0.5 of at least 1, or not finite, are errors.

## 2. `intensity.subtract_mean`: boolean, default `true`

Praat's *Subtract mean*. `true` is today's behaviour; `false` keeps each
frame's mean pressure (a DC offset) in the measurement.

## 3. `pitch_ac` / `pitch_cc`: `max_candidates`, integer

Praat's *Max. number of candidates*, which counts the unvoiced candidate
(Praat manual). Absent = the engine's own default (unchanged output). Values
below 2 are errors here; Praat's form also accepts 1, but a pitch track with
only the unvoiced candidate is never voiced, so the pipe refuses it rather
than returning an all-unvoiced track.

A small value does not always change the output: in Praat 6.1.38, black-box,
a frame keeps up to `max(max_candidates, floor(pitch_ceiling / pitch_floor))`
candidates (e.g. 75-600 Hz keeps 8 even when 2 are asked for).

Known difference (open engine): Praat also ranks correlation peaks *above*
the pitch ceiling as candidates. With a small `max_candidates` these
high-frequency peaks can take every slot and turn voiced frames unvoiced (31
of 863 frames of a 48 kHz speech fixture with CC at 2). The open engine only
considers peaks between floor and ceiling, so there the setting rarely
changes the output.

## 4. `pitch_ac` / `pitch_cc`: `very_accurate`, boolean, default `false`

Praat's *Very accurate*. For AC the analysis window becomes a Gaussian with a
physical length of 6 / `pitch_floor` (twice the effective length) instead of
a Hanning window of 3 / `pitch_floor` (Praat manual, *pitch analysis by raw
autocorrelation*; window shape from Boersma 1993, postscript). Frames are
placed for the longer window, so a sound gets fewer frames and the first one
is later (Praat 6.1.38: 156 instead of 160 frames, first at 0.041 instead of
0.021 s, on a 1.632 s file at 75 Hz).

For CC, Praat's frames are unchanged and F0 moves by under 0.05 Hz (median
about 0.0003 Hz) on our fixtures. The open engine accepts the key for CC and
ignores it; the GPL engine reproduces Praat.

## 5. R

`pf_formants(max_num_formants = 5.5)`, `pf_intensity(subtract_mean =)`,
`pf_pitch(max_candidates =, very_accurate =)`. As with `gapless`, R sends a
key only when the user sets it (`NULL` = engine default), and rewrites an
older engine's "unknown field" error into an update hint.
