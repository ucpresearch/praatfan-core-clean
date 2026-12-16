# Contributing to praatfan

praatfan is original code under the MIT license. It reproduces Praat's
analyses without containing, or being derived from, Praat's source code. The
rules below keep it that way. They follow the policy of the
[uutils coreutils](https://github.com/uutils/coreutils/blob/main/CONTRIBUTING.md)
project, which reimplements GNU coreutils under the same constraint, with
two additions that suit a numerical project (the search record and the
handling of design notes).

## What you must not use

- **Praat's source code.** Do not read it, and do not base a change on it.
  Do not link to it from code, comments, commit messages or issues.
- **Any other implementation under a reciprocal license** (GPL, LGPL),
  including the sibling GPL engine `praatfan-core-rs` and its notes.
- **Descriptions of what the source does**, from anyone who has read it:
  constants, formulas, names of variables or functions, the order of
  operations. A statement about behaviour ("Praat's output has one more
  frame here") is fine. A statement about the code is not.

A change based on any of these cannot be accepted.

## What you may use

- Praat's public manual, and the papers it cites (Boersma 1993, Childers
  1978, Press et al.).
- Standard signal-processing and numerical-methods texts.
- Implementations under MIT, BSD, ISC, Apache-2.0 or CC0 licenses.
- **Praat itself as an oracle**: run it (for example through parselmouth)
  and compare its output with ours. Differences from Praat in
  `compat = "praat"` mode are treated as bugs; `docs/pipe-compat.md` states
  how close each analysis is.

## Constants and rules need a recorded search

A value or rule that the manual and the papers do not state must come out
of an experiment that is kept in the repository:

- a script under `scripts/` that generates the candidates mechanically over
  a wide range (every integer in an interval, every arrangement of a
  formula), with no candidate given a special place;
- a score against Praat's output for every candidate;
- an entry in `docs/compat-findings.md` with the winner, the runner-up and
  the date.

"It matches Praat" is not enough on its own: a value that was written down
first and confirmed afterwards has no recorded origin. If you find such a
value, open an issue. It is then searched for from nothing, and the code
around it is rewritten from the result.

## AI-assisted contributions

praatfan was written with the help of AI assistants, and AI-assisted
contributions are welcome under the same rules as any other.

AI assistants are trained on public code, GPL code included, and can
reproduce names, constants and structure from it without knowing or saying
so. An assistant that has never been shown Praat's source in a session may
still carry traces of it. This project cannot accept such material, and it
cannot detect it by inspection.

The safeguards are therefore procedural:

- An assistant is never given Praat's source, the GPL sibling's source, or
  notes written from either.
- Nothing an assistant proposes is kept because it "matches Praat". A
  constant or rule is kept only when a recorded search (previous section)
  selects it from mechanically generated alternatives that had an equal
  chance.
- Identifiers are plain descriptions of what the code does. A name that
  reads like a term of art with no source in the manual or the cited papers
  is replaced.
- When the origin of a piece of code is in doubt, it is derived again in an
  empty directory by a session that is given only the manual text and Praat
  as an oracle, and the code is rewritten from that derivation. The scripts
  and notes of each such run are kept under `scripts/cleanroom/`.
- A review may come from people who have read the source. It may say where
  to look; it may not say what the answer is.

You are responsible for every line you submit, whoever or whatever drafted
it.

## Design notes from people who have read the source

A classic clean room has two teams: one reads the original and writes a
specification, the other implements from the specification alone. This
project is stricter: it takes no specification written from the source. Tell
us about behaviour you observed; do not send hypotheses about the
implementation.

## Everything else

- Defaults do not change. New behaviour that moves output goes behind an
  opt-in setting.
- Run `pytest tests` and `cargo test` (in `rust/`) before sending a change.
- Mono audio only.
