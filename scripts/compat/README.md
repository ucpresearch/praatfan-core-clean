# Discovery scripts

Every constant or rule in praatfan that Praat's manual and the cited papers
do not state has to come out of a search that is kept here (see
`CONTRIBUTING.md`). A search generates its candidates mechanically over a
wide range, scores each one against Praat's output, and prints the winner
and the runner-up. `docs/compat-findings.md` describes each result.

## Re-running everything

    python scripts/compat/run_all.py            # re-run, compare with expected/
    python scripts/compat/run_all.py --list     # what there is
    python scripts/compat/run_all.py --only resample_pad t1_forms
    python scripts/compat/run_all.py --update   # rewrite expected/

`expected/NAME.txt` is the saved output of each search (Praat 6.1.38 through
parselmouth 0.4.7, x86_64 Linux). A search whose winner changes shows up as
a difference. A full run takes about an hour.

## What you need

- **Everywhere:** the repository's Python environment with `parselmouth`
  and `scipy`.
- **Dev set:** the entries marked `[dev set]` in `--list` read 60 TIMIT
  sentences and 10 one-minute Buckeye chunks from
  `~/local/scr/praatfan-compat/dev`. Both corpora are licensed and are not
  in the repository; `devset.py build` makes the copies from your own
  corpus directories and caches Praat's output for them. Without the dev
  set those entries are skipped. The resampler searches, the window-length
  checks, the intensity window fit, the reads of frame grids, markers,
  local peak, candidate rules, harmonicity ceiling and window support, and
  both clean-room directories use synthetic signals only and run anywhere.
- **The two `score_*` entries** also need the pipe binary
  (`cargo build --release --features pipe --bin praatfan-open-pipe` in
  `rust/`).

## The pieces

| File | Role |
|---|---|
| `devset.py` | builds the dev set and caches Praat's outputs |
| `arms.py`, `score.py` | an "arm" is one variant of an analysis; `score.py ARM` scores it per frame against the cache |
| `pitch_stages.py` | exploration tool: our pitch candidates against Praat's, frame by frame (not in `run_all.py`) |
| `mp3_window.py` | needs MP3 encoders and source audio (not in `run_all.py`) |
| every other `*.py` | one search each; the table at the end of `docs/compat-findings.md` says which finding it supports |
| `../cleanroom/*/` | derivations done by an independent session in an empty directory, with its numbered scripts, outputs and notes |

`center_index_forms.py` uses a hook in `src/praatfan/pitch.py`
(`_center_index_hook`) that exists only for it.

## Retired searches

`center_index_forms.py cc ...` and `cc_frame_search.py` instrumented the
compat cross-correlation path as it was up to commit a49b41b. That path was
replaced by the rules derived in `scripts/cleanroom/pitch_cc_frames/`, so
they no longer run against the current engine. `run_all.py --list` shows
them as retired; their saved outputs stay in `expected/`, and checking out
a49b41b repeats them.
