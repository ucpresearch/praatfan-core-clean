# praatfan for R

Praat-compatible acoustic analysis in R: pitch (F0), formants (Burg LPC),
intensity, harmonicity (HNR), spectral moments, and band energy, with values
validated frame-by-frame against Praat, plus spectrograms with a plot method.
The Rust engine ships inside the
package compiled to WebAssembly and runs in R through the `V8` package, so it
works as soon as the package is installed; the native binary
(`praatfan-open-pipe`, JSON stdin/stdout) is an optional speed-up with the
same numbers. No Python, pip, or conda required.

## Install

```r
# install.packages("remotes")
remotes::install_github("ucpresearch/praatfan-core-clean", subdir = "r-package")
```

That's it — with no native binary installed, analysis runs in the WASM
engine inside R (a message says so once per session). For native speed —
several threads per file — install the binary with `pf_setup()`; once it is
present it is used automatically. `pf_setup()` also pre-provisions cluster
nodes, pins a version with `ref =`, and installs the GPL engine.

`pf_setup()` tries, in order: a pre-built binary from GitHub Releases, a git
clone built with cargo, and a local source tree. A downloaded binary is
checked against the release's `SHA256SUMS` and refused if it does not match
(older releases without that file install with a note). This is a
consistency check — it catches a corrupt, truncated or mismatched download —
not protection against a compromised release: the checksum file comes from
the same release as the binary, so whoever could replace one could replace
both. Point the package at an existing binary instead with
`options(praatfan.pipe = "/path/to/praatfan-open-pipe")` or
`PRAATFAN_PIPE=/path/to/praatfan-open-pipe`; either one naming a missing
file is an error, not a fallback to another binary.

Where binaries go, `pf_setup(where = "auto" | "user" | "package")`:
- `"user"`: your own data directory, `$XDG_DATA_HOME/praatfan` (default
  `~/.local/share/praatfan`; `%LOCALAPPDATA%\praatfan` on Windows).
- `"package"`: inside the installed package, shared by everyone who uses
  that library. Reinstalling or updating the package removes it, so run
  `pf_setup()` again afterwards.
- `"auto"` (default): `"package"` when the package sits in a library outside
  your home that you can write to (an admin, or the account that owns a site
  library), otherwise `"user"`.

Lookup checks your own directory first, then the package's, then `PATH`. A
per-user binary that shadows a shared one of another version prints a
warning, as does an open engine whose version differs from the package's,
or a `"gpl"` binary and `"gpl_wasm"` bundle of different versions.

## Use

Every function takes an audio file (WAV, FLAC, MP3, OGG/Vorbis, NIST SPHERE
incl. shorten; not AIFF) and returns a tidy data.frame whose `file` column
holds the path as you passed it. Mono only; pass `channel = "left"` or
`"right"` (or a number counting from 0, unlike Praat's 1) to pick one
channel of a multi-channel file.

```r
p <- pf_pitch("audio.wav")                    # time, f0 (NA = unvoiced), strength, voiced
f <- pf_formants("audio.wav",                 # time, n_formants, F1..F5, B1..B5
                 max_formant_hz = 5000)
i <- pf_intensity("audio.wav")                # time, intensity (dB)
h <- pf_harmonicity("audio.wav")              # time, hnr (dB; -200 = no periodicity, NA = undefined)
h <- pf_harmonicity("audio.wav", undefined = NA)  # NA for both, for means

# Praat-parity spectral scalars at chosen times
m <- pf_spectral_moments("audio.wav", times = c(0.10, 0.15, 0.20))
b <- pf_band_energy("audio.wav", times = c(0.10, 0.15), f_min = 0, f_max = 1000)
```

Analysis parameters mirror Praat's commands (`pf_pitch` also exposes the
Boersma 1993 tuning set: `voicing_threshold`, `octave_cost`, ...). Omitted
parameters take Praat's defaults; misspelled parameter names are errors, not
silent fallbacks.

To compute several measures from one file load, use the batch interface:

```r
res <- pf_analyze("audio.wav", list(
  list(type = "pitch_ac"),
  list(type = "formant_burg", max_formant_hz = 5000),
  list(type = "spectral_moments", times = I(c(0.10, 0.15)))
))
```

(Wrap vector fields like `times` in `I()` so length-1 vectors stay JSON
arrays.)

#### What NA means

| Column | `NA` means |
|--------|------------|
| `f0` | unvoiced frame (`voiced` is `FALSE`) |
| `F1`..`Fk`, `B1`..`Bk` | the frame has fewer formants than that |
| `intensity` | digital silence (minus infinity dB) |
| `hnr` | correlation too close to 1 to give a value; `-200` (or `undefined`) means no periodicity |
| point measures | the time was `NA` or outside the sound (with a warning) |

Pitch `strength` is a correlation (near 0-1) on voiced frames; on unvoiced
frames it is the unvoiced candidate's strength, which can exceed 1.

### Measuring at times and over intervals

Each measure has its own frame grid, so read tracks at the times you need
with `pf_at()` rather than merging on `time`, and summarize them over
intervals with `pf_summarize()`. A table of intervals, e.g. from a
TextGrid, needs no other glue:

```r
iv <- read.csv("vowels.csv")                   # file, start, end, label, ...
fm <- pf_formants(unique(iv$file), max_formant_hz = 5000)
pf_summarize(fm, iv)                           # mean F1..F5 per interval
pf_summarize(pf_pitch(unique(iv$file)), iv, median)

iv$time <- (iv$start + iv$end) / 2
pf_at(fm, iv)                                  # F1..F5 at each midpoint
```

`pf_at()` interpolates linearly between frames and gives `NA` rather than
bridging an unvoiced frame or a missing formant (`method = "nearest"` is
the alternative). The `file` values must match the track's, i.e. the paths
as you passed them.

### Many files

Every analysis function takes a vector of paths and stacks the results,
with a progress bar in interactive sessions
(`options(praatfan.progress = FALSE)` hides it). With
`on_error = "warn"`, a file that fails is skipped and listed in
`attr(result, "errors")` instead of stopping the run:

```r
files <- list.files("corpus", "\\.wav$", full.names = TRUE, recursive = TRUE)
fm <- pf_formants(files, on_error = "warn")
attr(fm, "errors")                             # file, error
```

Each call is independent, so corpora parallelise per file, e.g.
`parallel::mclapply(files, pf_formants, mc.cores = 8)` on Linux and macOS,
then `do.call(rbind, ...)`.

### Clips

The analysis functions also take a `pf_sound` from `pf_read_sound()`, and
report times in the original file's time:

```r
s <- pf_read_sound("long.flac", start_time = 60, end_time = 75)
pf_pitch(s)                                    # times between 60 and 75 s
```

### Coming from Praat

| Praat | praatfan |
|-------|----------|
| Sound: To Pitch (ac) / (cc) | `pf_pitch(method = "ac" / "cc")`, incl. `max_candidates`, `very_accurate` |
| Sound: To Formant (burg) | `pf_formants()` (`max_num_formants = 5.5` works, as in Praat) |
| Sound: To Intensity | `pf_intensity()`, incl. `subtract_mean` |
| Sound: To Harmonicity (ac) / (cc) | `pf_harmonicity(method = "ac" / "cc")` |
| Sound: To Spectrogram | `pf_spectrogram()` |
| Spectrum: Get centre of gravity, standard deviation, skewness, kurtosis | `pf_spectral_moments(times = )` |
| Spectrum: Get band energy | `pf_band_energy(times = )` |
| Pitch / Formant / ...: Get value at time | `pf_at()` |
| Get mean (over a time range) | `pf_summarize()` |
| Read from file, Extract part | `pf_read_sound(start_time = , end_time = )` |
| Save as WAV file | `pf_write_sound()` |

Channels count from 0 here (Praat's channel 1 is `channel = 0`, or
`"left"`).

### Spectrograms

```r
sg <- pf_spectrogram("audio.wav")             # wide-band (0.005 s window)
plot(sg)                                       # grey scale, 50 dB range, +6 dB/octave
plot(pf_spectrogram("audio.wav", "narrow",     # narrow-band (0.025 s): harmonics
                    max_frequency = 3000))
pf_spectrogram("audio.wav", window_length = 0.01)  # or any window in seconds
```

For ggplot2, ask for the long format: one row per frame and bin, with the
step sizes and settings kept as attributes.

```r
library(ggplot2)
d <- pf_spectrogram("audio.wav", format = "long")  # file, time, frequency, power
d$db <- 10 * log10(d$power)
top <- max(d$db)
ggplot(d, aes(time, frequency, fill = db)) +
  geom_raster() +
  scale_fill_gradient(low = "white", high = "black", name = "dB",
                      limits = c(top - 50, top), oob = scales::squish)
```

`as.data.frame(sg)` gives the same data.frame from a matrix result.

`sg$power` is a frames × bins matrix of linear power; `sg$times` and
`sg$freqs` give the grid. Parameters follow Praat's *To Spectrogram*
(`max_frequency`, `time_step`, `frequency_step`, `window_shape`). For long
files, `start_time`/`end_time` return part of the file and
`precision = "single"` halves the transfer: the defaults produce about
125,000 values per second of audio.

The open engines compute a standard short-time Fourier transform: the time
grid matches Praat's at common settings, but the frequency grid and values
are close to Praat's, not identical. Use the `"gpl"` engine when you need
Praat's exact spectrogram.

### Reading audio

`pf_read_sound()` returns the samples the engine decodes, so R can read
every format the engine reads (FLAC, MP3, Ogg, shorten SPHERE...), not only
the ones tuneR reads:

```r
s <- pf_read_sound("speaker.sph")              # $samples, $sample_rate, ...
w <- pf_read_sound("clip.mp3", as = "tuneR")   # a float tuneR::Wave
pf_read_sound("audio.flac", start_time = 1, end_time = 1.5)  # part of a file
pf_write_sound(s, "speaker.wav")                     # 32-bit float WAV
pf_write_sound(s, "speaker16.wav", format = "pcm16") # or float64, pcm24
```

`pf_write_sound()` writes mono WAV in plain R, from a `pf_sound`, a mono
`tuneR::Wave` or a numeric vector with `sample_rate =`. Float formats keep
the samples exactly; PCM rounds, and warns if it has to clip.

The samples are exactly the ones the analyses use. By default the open
engines trim an MP3's encoder delay and padding and the GPL engine keeps
them. Every function takes `gapless = TRUE` / `FALSE` to get the same
decoding, and the same numbers, on every engine. Praat itself starts and
ends an MP3 at yet another point; `gapless = "praat"` on the open engines
gives that.

## Engines

Four interchangeable engines speak the same JSON schema; every analysis
function works identically with any of them:

| Engine | Runs as | License | Notes |
|--------|---------|---------|-------|
| `"open"` | `praatfan-open-pipe` binary | MIT | Clean-room implementation, validated frame-by-frame against Praat |
| `"wasm"` | the open engine as WebAssembly, in `V8` | MIT | Ships with the package; same numbers as `"open"` (bit for bit since 0.1.14), one thread per call |
| `"gpl"` | `praatfan-gpl-pipe` binary | GPL | Tracks Praat's values even more closely |
| `"gpl_wasm"` | the GPL engine as WebAssembly, in `V8` | GPL | Not shipped (GPL): `pf_setup(engine = "gpl_wasm")` downloads it; one thread per call |

With no engine chosen, `"open"` is used when its binary is available and
`"wasm"` otherwise. Likewise `"gpl"` uses the GPL binary when it is installed
and otherwise the GPL WASM build if you downloaded it, so the GPL engine also
works on machines where its binary cannot run:

```r
pf_setup(engine = "gpl_wasm")   # download + checksum check; no compiler, no binary
pf_engine("gpl")                # binary if installed, else the WASM build
```

`pf_setup(engine = "gpl_wasm", source = "praatfan-gpl-wasm-v8.zip")` installs
a local copy of the bundle instead (offline; not checked).

```r
pf_setup(engine = "gpl")     # install alongside the default engine
pf_engine("gpl")             # use it for the rest of the session
pf_engine()                  # query the current engine

# Or per call, e.g. to compare engines side by side:
a <- pf_formants("audio.wav", engine = "open")
b <- pf_formants("audio.wav", engine = "gpl")
```

A GPL engine is installed only by `pf_setup()`; selecting one that is not
installed is an error, never a download.

Selection precedence: the `engine =` argument of any function >
`pf_engine(...)` >
`PRAATFAN_ENGINE` environment variable > `"open"` if its binary is available,
else `"wasm"`. `options(praatfan.pipe)`, then `PRAATFAN_PIPE` (an explicit
binary path) always win for the native engines and make the open binary
available. The engine choice affects only
which subprocess runs; this package itself remains MIT either way.

## Notes

- The `"open"` engine's binary uses all CPU cores for each file. When you
  run analyses in parallel yourself (`parallel::mclapply`, `future`, ...),
  limit its threads with `Sys.setenv(RAYON_NUM_THREADS = 1)` (or cores ÷
  workers) before the first call. Results are identical at any thread count.
- The `"wasm"` engine runs one thread per call; to use more cores, analyse
  several files at once in separate R processes (PSOCK clusters,
  `future::plan(multisession)`). Each process builds its own engine.
- Long recordings: an hour of 44.1 kHz audio needs several GB of memory,
  most with the `"wasm"` engine (~6-7 GB peak in a browser; less in R's V8,
  less again with `"open"`). Use a 16 GB machine for hour-long files in one
  piece. On 8 GB machines, **split recordings into ~10-minute pieces**: cut
  at pauses, or overlap by a second and drop the overlap, since frames next
  to a cut lose context. Downsampling first (e.g.
  `sox in.wav -r 24000 out.wav`) is safe only for formants. It removes
  everything above the new Nyquist, so spectral moments (e.g. /s/ centre of
  gravity), band energies, spectrograms, HNR and intensity change; never mix
  downsampled and original-rate files in one study for those.
- `pf_uninstall()` removes the installed binary and cached sources.
