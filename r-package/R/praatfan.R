#' praatfan — Praat-compatible acoustic analysis in R
#'
#' R wrapper around the praatfan Rust engine, a clean-room reimplementation
#' of Praat's core acoustic analysis algorithms validated frame-by-frame
#' against Praat.  Analysis runs in the \code{praatfan-open-pipe} binary
#' (JSON stdin/stdout) when it is installed, and otherwise in the same engine
#' compiled to WebAssembly and run inside R (see \code{\link{pf_engine}});
#' no Python required.
#'
#' Quick start:
#'   library(praatfan)
#'   pf_setup()                          # optional: native binary, faster
#'   f0  <- pf_pitch("audio.wav")
#'   fmt <- pf_formants("audio.wav")
#'
#' All analysis functions accept audio in any format the engine reads
#' (WAV, FLAC, MP3, OGG/Vorbis, NIST SPHERE incl. shorten; not AIFF).  Mono only;
#' pass \code{channel} to select one channel of a multi-channel file.
#'
#' Long recordings need memory: an hour of 44.1 kHz audio takes several GB,
#' most with the \code{"wasm"} engine.  Use a 16 GB machine for hour-long
#' files in one piece; on 8 GB machines, split recordings into pieces of
#' about 10 minutes (frames next to a cut lose context: cut at pauses, or
#' overlap the pieces and drop the overlap).  Downsampling first is safe for
#' formants only: it removes high frequencies, so spectral moments, band
#' energies, spectrograms, HNR and intensity change.
#'
#' @author Uriel Cohen Priva
"_PACKAGE"

# ---------------------------------------------------------------------------
# Batch interface
# ---------------------------------------------------------------------------

#' Run a batch of analyses against one audio file.
#'
#' The audio file is loaded once and every analysis in \code{analyses} runs
#' against it — the cheapest way to compute several measures per file.  Most
#' users want the typed wrappers (\code{\link{pf_pitch}},
#' \code{\link{pf_formants}}, ...) instead; this is the raw interface.
#'
#' @param wav      Path to an audio file, or a \code{pf_sound} from
#'   \code{\link{pf_read_sound}} (its times then count from the start of
#'   the clip; the typed wrappers convert them back to the file's times).
#' @param analyses A list of analysis specs, each a named list with a
#'   \code{type} field (\code{"pitch_ac"}, \code{"pitch_cc"},
#'   \code{"formant_burg"}, \code{"intensity"}, \code{"harmonicity_ac"},
#'   \code{"harmonicity_cc"}, \code{"spectral_moments"},
#'   \code{"band_energy"}, \code{"spectrogram"}, \code{"sound"}) plus that analysis's
#'   parameters.  Omitted parameters take Praat's defaults; unknown
#'   parameter names are errors.  Vector-valued fields (e.g. \code{times}) should be wrapped in
#'   \code{I()} so length-1 vectors stay JSON arrays.
#' @param channel  Channel of a multi-channel file: \code{"left"},
#'   \code{"right"}, or a number counting from 0 (0 = left, 1 = right;
#'   Praat counts from 1).  Default \code{NULL}: the file must be mono.
#' @param engine   Engine for this call: \code{"open"}, \code{"wasm"},
#'   \code{"gpl"} or \code{"gpl_wasm"}.
#'   Default \code{NULL} = the session engine (see \code{\link{pf_engine}}).
#'   Both engines speak the same schema, so this is handy for side-by-side
#'   comparisons.
#' @param gapless  How to decode MP3 files: \code{TRUE} trims the encoder
#'   delay and padding, so the samples line up with the original audio;
#'   \code{FALSE} keeps every decoded sample (an ffmpeg/LAME MP3 then starts
#'   1105 samples late and is 1152 samples longer); \code{"praat"} (open
#'   engines, 0.1.18 or later) cuts the sound where Praat starts and ends
#'   it.  \code{NULL} (default) uses the engine's default: trim on the open
#'   engines (\code{"open"}, \code{"wasm"}); on the GPL engines keep up to
#'   0.1.18 and Praat's cut from 0.2.0.  Pass
#'   \code{TRUE} or \code{FALSE} to get the same samples on every engine.
#'   Other formats (WAV, FLAC, Ogg, SPHERE) decode the same either way.
#' @param compat   \code{"praat"} asks the open engines (\code{"open"},
#'   \code{"wasm"}) to get as close to Praat's own output as they can
#'   (pitch, harmonicity, intensity, formants, band energy; MP3s are then cut as Praat
#'   cuts them, as with \code{gapless = "praat"}); \code{"default"} keeps their own
#'   values, which never change between releases.  The GPL engines are
#'   Praat-compatible already, so there it changes nothing.  \code{NULL}
#'   (default) = the session setting (see \code{\link{pf_compat}}).
#'   Explicit parameters still win.  The setting is sent only with an
#'   analysis it changes; for the others (spectral moments, band energy,
#'   spectrogram, sound) it only sets \code{gapless = "praat"} on MP3s.
#' @return The parsed response: a list with \code{duration},
#'   \code{sample_rate}, \code{version}, and \code{results} — one entry per
#'   analysis, in request order, each a list of parallel vectors.
#' @export
pf_analyze <- function(wav, analyses, channel = NULL, engine = NULL,
                       gapless = NULL, compat = NULL) {
  channel <- .pf_channel(channel)
  inp <- .pf_input(wav, channel)
  if (inp$temp) on.exit(unlink(inp$path))
  eng <- .pf_runtime_engine(.pf_engine_of(engine))
  if (is.null(eng$wasm)) .pf_ensure_ready(eng)
  req <- list(
    wav_path = normalizePath(inp$path, mustWork = TRUE),
    analyses = analyses
  )
  if (!is.null(channel)) req$channel <- channel
  if (!is.null(gapless)) {
    if (!(identical(gapless, TRUE) || identical(gapless, FALSE) ||
          identical(gapless, "praat"))) {
      stop("gapless must be TRUE, FALSE, \"praat\" or NULL", call. = FALSE)
    }
    req$gapless <- gapless
  }
  compat <- .pf_compat_of(compat)
  # Only "praat" is sent, and only to the open engines: an engine that
  # predates the key refuses it, and the GPL engines need no switch.
  # The key goes only with an analysis it changes, so a session setting
  # does not make an older engine refuse, say, spectral moments.  For the
  # others its one effect is on MP3 decoding, sent as gapless = "praat".
  if (identical(compat, "praat") && eng$name %in% c("open", "wasm")) {
    types <- vapply(analyses, function(a) as.character(a$type)[1], "")
    if (any(types %in% .pf_compat_types)) {
      req$compat <- compat
    } else if (is.null(gapless) && grepl("\\.mp3$", inp$path, ignore.case = TRUE)) {
      req$gapless <- "praat"
    }
  }
  tryCatch(
    .pf_pipe_call(req, eng$name),
    error = function(e) {
      msg <- conditionMessage(e)
      if (identical(req$gapless, "praat") &&
          grepl("expected a boolean", msg, fixed = TRUE)) {
        msg <- paste0(msg, "\nThis engine predates gapless = \"praat\"",
                      if (eng$name %in% c("open", "wasm"))
                        paste0("; update it with pf_setup(engine = \"",
                               eng$name, "\", force = TRUE)") else
                        " (open engines only)", ".")
      } else if (!is.null(gapless) && grepl("unknown field `gapless`", msg, fixed = TRUE)) {
        msg <- paste0(msg, "\nThis engine's installed version predates the ",
                      "gapless option; update it with pf_setup(engine = \"",
                      eng$name, "\", force = TRUE), or leave gapless = NULL.")
      }
      m <- regmatches(msg, regexpr("unknown field `[a-z_]+`", msg))
      if (identical(req$compat, "praat") &&
          grepl("unknown field `compat`", msg, fixed = TRUE)) {
        msg <- paste0(msg, "\nThis engine's installed version predates ",
                      "compat = \"praat\"; update it with pf_setup(engine = \"",
                      eng$name, "\", force = TRUE).")
      } else if (length(m) && !grepl("gapless", m, fixed = TRUE)) {
        msg <- paste0(msg, "\nThis engine's installed version may predate ",
                      "that setting; update it with pf_setup(engine = \"",
                      eng$name, "\", force = TRUE).")
      }
      if (is.null(channel) && grepl("mono", msg, ignore.case = TRUE)) {
        msg <- paste0(msg, "\nPick one channel with channel = \"left\" or ",
                      "\"right\", or a number counting from 0 (0 = left).")
      }
      stop(msg, call. = FALSE)
    })
}

# ---------------------------------------------------------------------------
# Typed wrappers
# ---------------------------------------------------------------------------

#' Pitch (F0) contour.
#'
#' Equivalent to Praat's \emph{Sound: To Pitch (ac)} / \emph{(cc)}.
#'
#' @param wav           Path to an audio file, a vector of paths (the
#'   results are stacked; see \code{on_error}), or a \code{pf_sound} from
#'   \code{\link{pf_read_sound}} (times stay those of the file it came
#'   from).
#' @param method        \code{"ac"} (autocorrelation, default) or \code{"cc"}
#'   (cross-correlation).
#' @param time_step     Frame step in seconds; 0 = auto (0.75/floor for ac,
#'   0.25/floor for cc).
#' @param pitch_floor   Minimum pitch in Hz (default 75).
#' @param pitch_ceiling Maximum pitch in Hz (default 600).
#' @param voicing_threshold,silence_threshold,octave_cost,octave_jump_cost,voiced_unvoiced_cost
#'   Optional tuning parameters (Boersma 1993).  \code{NULL} (default) uses
#'   the engine defaults 0.45 / 0.03 / 0.01 / 0.35 / 0.14.
#' @param max_candidates Praat's "Max. number of candidates", counting the
#'   unvoiced one (whole number, at least 2).  \code{NULL} (default) keeps
#'   the engine's own default.  Praat keeps at least
#'   \code{floor(pitch_ceiling / pitch_floor)} candidates whatever you ask,
#'   so small values often change nothing.  The open engines only consider
#'   peaks between floor and ceiling, so there it rarely matters; in Praat
#'   (and the GPL engine) peaks above the ceiling compete too, and a small
#'   value can make frames unvoiced.
#' @param very_accurate  Praat's "Very accurate": \code{TRUE} makes
#'   \code{method = "ac"} use a Gaussian window twice as long (6 periods of
#'   the floor instead of a 3-period Hanning window); frames then start
#'   later and there are fewer of them.  For \code{"cc"} the open engines
#'   ignore it (in Praat it moves F0 by under 0.05 Hz).  \code{NULL}
#'   (default) = off.  Needs engine version 0.1.18 or later.
#' @param channel       Channel of a multi-channel file: \code{"left"},
#'   \code{"right"}, or a number counting from 0 (see
#'   \code{\link{pf_analyze}}).
#' @param gapless       MP3 decoding (see \code{\link{pf_analyze}}).
#' @param engine        Engine for this call (see \code{\link{pf_engine}});
#'   \code{NULL} = the session engine.
#' @param compat        \code{"praat"} for Praat's own values on the open
#'   engines, \code{"default"} for theirs; \code{NULL} = the session setting
#'   (see \code{\link{pf_compat}} and \code{\link{pf_analyze}}).
#' @param on_error      With several files: \code{"stop"} (default) at the
#'   first failure, or \code{"warn"}: skip failing files, warn once, and
#'   list them in \code{attr(result, "errors")}.  A progress bar shows in
#'   interactive sessions (\code{options(praatfan.progress = FALSE)} hides
#'   it).
#' @return A data.frame with one row per frame: \code{file} (the path as
#'   given), \code{time} (s, frame center), \code{f0} (Hz; \code{NA} for
#'   unvoiced frames), \code{strength} and \code{voiced}.  For voiced frames
#'   \code{strength} is the normalized autocorrelation (or cross-correlation)
#'   of the chosen candidate, near 0 to 1; for unvoiced frames it is the
#'   strength of the unvoiced candidate (Boersma 1993), which is the voicing
#'   threshold plus a silence term and can exceed 1.  Compare strengths of
#'   voiced frames only.
#' @examples
#' \dontrun{
#' p <- pf_pitch("speaker.wav")
#' mean(p$f0, na.rm = TRUE)
#' p <- pf_pitch("speaker.wav", pitch_floor = 100, pitch_ceiling = 500)
#' all <- pf_pitch(list.files("corpus", "\\.wav$", full.names = TRUE),
#'                 on_error = "warn")
#' }
#' @export
pf_pitch <- function(wav, method = c("ac", "cc"), time_step = 0,
                     pitch_floor = 75, pitch_ceiling = 600,
                     voicing_threshold = NULL, silence_threshold = NULL,
                     octave_cost = NULL, octave_jump_cost = NULL,
                     voiced_unvoiced_cost = NULL, channel = NULL, gapless = NULL,
                     engine = NULL, on_error = c("stop", "warn"),
                     max_candidates = NULL, very_accurate = NULL, compat = NULL) {
  method <- match.arg(method)
  spec <- list(
    type = paste0("pitch_", method),
    time_step = time_step,
    pitch_floor = pitch_floor,
    pitch_ceiling = pitch_ceiling
  )
  spec$voicing_threshold <- voicing_threshold
  spec$silence_threshold <- silence_threshold
  spec$octave_cost <- octave_cost
  spec$octave_jump_cost <- octave_jump_cost
  spec$voiced_unvoiced_cost <- voiced_unvoiced_cost
  if (!is.null(max_candidates)) {
    if (!is.numeric(max_candidates) || length(max_candidates) != 1L ||
        is.na(max_candidates) || max_candidates != round(max_candidates) ||
        max_candidates < 2) {
      stop("praatfan: max_candidates must be a whole number of at least 2",
           call. = FALSE)
    }
    spec$max_candidates <- as.integer(max_candidates)
  }
  if (!is.null(very_accurate)) {
    stopifnot(is.logical(very_accurate), length(very_accurate) == 1L,
              !is.na(very_accurate))
    spec$very_accurate <- very_accurate
  }
  .pf_each(wav, on_error[1], function(w) {
    r <- .pf_track(w, spec, channel, engine, gapless, compat)
    f0 <- as.numeric(r$frequencies)
    voiced <- f0 > 0
    f0[!voiced] <- NA_real_
    data.frame(file = r$file, time = r$times, f0 = f0,
               strength = as.numeric(r$strengths), voiced = voiced,
               stringsAsFactors = FALSE)
  })
}


#' Formant tracks (Burg LPC).
#'
#' Equivalent to Praat's \emph{Sound: To Formant (burg)}.
#'
#' @inheritParams pf_pitch
#' @param time_step        Frame step in seconds; 0 = auto (a quarter of the window).
#' @param max_num_formants Maximum formants per frame (default 5).  Like
#'   Praat, any multiple of 0.5: the LPC order is twice it (5.5 = 11
#'   poles), and a frame reports at most \code{floor(max_num_formants)}
#'   formants.  Half values need engine version 0.1.18 or later.
#' @param max_formant_hz   Formant ceiling in Hz (default 5500; use ~5000
#'   for a typical male speaker).
#' @param window_length    Analysis window parameter in seconds (default
#'   0.025; the effective window is twice this, per Praat).
#' @param pre_emphasis_from Pre-emphasis onset frequency in Hz (default 50).
#' @return A data.frame with one row per frame: \code{file}, \code{time},
#'   \code{n_formants}, then \code{F1..Fk} and \code{B1..Bk} (Hz; \code{NA}
#'   where the frame has fewer formants than that).
#' @examples
#' \dontrun{
#' fm <- pf_formants("speaker.wav", max_formant_hz = 5000)
#' plot(fm$time, fm$F1, ylim = c(0, 3000)); points(fm$time, fm$F2)
#' }
#' @export
pf_formants <- function(wav, time_step = 0, max_num_formants = 5,
                        max_formant_hz = 5500, window_length = 0.025,
                        pre_emphasis_from = 50, channel = NULL, gapless = NULL,
                        engine = NULL, on_error = c("stop", "warn"),
                        compat = NULL) {
  if (!is.numeric(max_num_formants) || length(max_num_formants) != 1L ||
      is.na(max_num_formants) || 2 * max_num_formants != round(2 * max_num_formants) ||
      max_num_formants < 1) {
    stop("praatfan: max_num_formants must be a multiple of 0.5 of at least 1 ",
         "(e.g. 5 or 5.5)", call. = FALSE)
  }
  n_tracks <- floor(max_num_formants)
  spec <- list(
    type = "formant_burg",
    time_step = time_step,
    max_num_formants = max_num_formants,
    max_formant_hz = max_formant_hz,
    window_length = window_length,
    pre_emphasis_from = pre_emphasis_from
  )
  .pf_each(wav, on_error[1], function(w) {
    r <- .pf_track(w, spec, channel, engine, gapless, compat)
    df <- data.frame(file = r$file, time = r$times,
                     n_formants = as.integer(unlist(r$n_formants)),
                     stringsAsFactors = FALSE)
    num <- function(v) as.numeric(unlist(lapply(v, function(x) if (is.null(x)) NA else x)))
    for (n in seq_len(n_tracks)) {
      df[[paste0("F", n)]] <- num(r[[paste0("F", n)]])
    }
    for (n in seq_len(n_tracks)) {
      df[[paste0("B", n)]] <- num(r[[paste0("B", n)]])
    }
    df
  })
}


#' Intensity contour.
#'
#' Equivalent to Praat's \emph{Sound: To Intensity}.
#'
#' @inheritParams pf_pitch
#' @param min_pitch Minimum pitch in Hz; sets the analysis window length
#'   (default 100).
#' @param time_step Frame step in seconds; 0 = auto (0.8/min_pitch).
#' @param subtract_mean Praat's "Subtract mean": remove each frame's mean
#'   pressure (a DC offset) before measuring.  \code{NULL} (default) = the
#'   engine default, which is \code{TRUE}; \code{FALSE} needs engine
#'   version 0.1.18 or later.
#' @return A data.frame with one row per frame: \code{file}, \code{time},
#'   \code{intensity} (dB).  \code{NA} marks frames of digital silence
#'   (all-zero samples), whose intensity is minus infinity.  With
#'   \code{compat = "praat"} such frames are \code{-300} instead, as in
#'   Praat; drop them before averaging.
#' @examples
#' \dontrun{
#' it <- pf_intensity("speaker.wav")
#' plot(it$time, it$intensity, type = "l")
#' }
#' @export
pf_intensity <- function(wav, min_pitch = 100, time_step = 0,
                         channel = NULL, gapless = NULL,
                         engine = NULL, on_error = c("stop", "warn"),
                         subtract_mean = NULL, compat = NULL) {
  spec <- list(type = "intensity", min_pitch = min_pitch,
               time_step = time_step)
  if (!is.null(subtract_mean)) {
    stopifnot(is.logical(subtract_mean), length(subtract_mean) == 1L,
              !is.na(subtract_mean))
    spec$subtract_mean <- subtract_mean
  }
  .pf_each(wav, on_error[1], function(w) {
    r <- .pf_track(w, spec, channel, engine, gapless, compat)
    data.frame(file = r$file, time = r$times,
               intensity = as.numeric(unlist(lapply(r$values, function(x) if (is.null(x)) NA else x))),
               stringsAsFactors = FALSE)
  })
}


#' Harmonicity (HNR) contour.
#'
#' Equivalent to Praat's \emph{Sound: To Harmonicity (ac)} / \emph{(cc)}.
#'
#' @inheritParams pf_pitch
#' @param method             \code{"ac"} (default) or \code{"cc"}.
#' @param time_step          Frame step in seconds (default 0.01).
#' @param min_pitch          Minimum pitch in Hz (default 75).
#' @param silence_threshold  Silence threshold, 0-1 (default 0.1).
#' @param periods_per_window Periods per analysis window.  \code{NULL}
#'   (default) uses Praat's default for the method: 4.5 for ac, 1.0 for cc.
#'   For \code{method = "ac"} this must be at least 3.0; below that the
#'   estimator is ill-conditioned and frames come back as \code{NA}.  1.0 is
#'   the cc default, not an ac value.
#' @param undefined          Value for frames where no periodicity was
#'   found (silence, DC, unvoiced): \code{-200} (default, as Praat) or
#'   \code{NA}, which keeps them out of means and interpolation.
#' @return A data.frame with one row per frame: \code{file}, \code{time},
#'   \code{hnr} (dB).  Two kinds of "no reading" are distinguished and
#'   neither is a dB value: \code{undefined} (default \code{-200}) means no
#'   periodicity was found, while \code{NA} means the correlation was not
#'   resolvable from 1, so no HNR could be derived.  With the default,
#'   averaging the column folds \code{-200} into the mean: pass
#'   \code{undefined = NA}, or drop those frames first.
#' @examples
#' \dontrun{
#' h <- pf_harmonicity("speaker.wav", undefined = NA)
#' mean(h$hnr, na.rm = TRUE)
#' }
#' @export
pf_harmonicity <- function(wav, method = c("ac", "cc"), time_step = 0.01,
                           min_pitch = 75, silence_threshold = 0.1,
                           periods_per_window = NULL, channel = NULL,
                           gapless = NULL, undefined = -200,
                           engine = NULL, on_error = c("stop", "warn"),
                           compat = NULL) {
  method <- match.arg(method)
  stopifnot(length(undefined) == 1L, is.na(undefined) || is.numeric(undefined))
  spec <- list(
    type = paste0("harmonicity_", method),
    time_step = time_step,
    min_pitch = min_pitch,
    silence_threshold = silence_threshold
  )
  spec$periods_per_window <- periods_per_window
  .pf_each(wav, on_error[1], function(w) {
    r <- .pf_track(w, spec, channel, engine, gapless, compat)
    hnr <- as.numeric(unlist(lapply(r$values, function(x) if (is.null(x)) NA else x)))
    hnr[!is.na(hnr) & hnr == -200] <- as.numeric(undefined)
    data.frame(file = r$file, time = r$times, hnr = hnr,
               stringsAsFactors = FALSE)
  })
}


#' Spectral moments at given times.
#'
#' Windows the signal around each time point (clamped at the signal edges)
#' and computes Praat's spectral moments of that window's spectrum —
#' equivalent to \emph{Spectrum: Get centre of gravity} and friends on an
#' extracted slice.
#'
#' @inheritParams pf_pitch
#' @param times         Numeric vector of measurement times in seconds (in
#'   the file's time).  With several files, the same times are measured in
#'   each; for different times per file see \code{\link{pf_at}}'s example.
#'   \code{NA} gives an \code{NA} row; a time outside the sound gives
#'   \code{NA} values and a warning.
#' @param window_length Window length in seconds (default 0.025).
#' @param power         Moment power parameter (default 2, as Praat).
#' @return A data.frame with one row per time: \code{file}, \code{time},
#'   \code{center_of_gravity}, \code{standard_deviation} (Hz),
#'   \code{skewness}, \code{kurtosis}.
#' @examples
#' \dontrun{
#' pf_spectral_moments("speaker.wav", times = c(0.5, 0.75, 1))
#' }
#' @export
pf_spectral_moments <- function(wav, times, window_length = 0.025,
                                power = 2, channel = NULL, gapless = NULL,
                                engine = NULL, on_error = c("stop", "warn")) {
  spec <- list(type = "spectral_moments", window_length = window_length,
               power = power)
  .pf_each(wav, on_error[1], function(w) {
    .pf_points(w, times, spec, channel, engine, gapless, function(r) list(
      center_of_gravity = r$center_of_gravity,
      standard_deviation = r$standard_deviation,
      skewness = r$skewness, kurtosis = r$kurtosis))
  })
}


#' Band energy at given times.
#'
#' Windows the signal around each time point (clamped at the signal edges)
#' and integrates spectral energy over \code{[f_min, f_max]} — equivalent
#' to Praat's \emph{Spectrum: Get band energy} on an extracted slice.
#'
#' @inheritParams pf_spectral_moments
#' @param f_min         Lower band edge in Hz (default 0).
#' @param f_max         Upper band edge in Hz; 0 (default) = Nyquist.
#' @param compat        \code{"praat"}: on the open engines, a band that
#'   does not end half-way between two spectrum bins counts the bins at its
#'   ends in part, as Praat does; \code{"default"} counts them whole.
#'   \code{NULL} = the session setting (see \code{\link{pf_compat}}).
#' @return A data.frame with one row per time: \code{file}, \code{time},
#'   \code{energy} (Pa^2 s).
#' @examples
#' \dontrun{
#' pf_band_energy("speaker.wav", times = c(0.5, 1), f_min = 2000, f_max = 8000)
#' }
#' @export
pf_band_energy <- function(wav, times, f_min = 0, f_max = 0,
                           window_length = 0.025, channel = NULL, gapless = NULL,
                           engine = NULL, on_error = c("stop", "warn"),
                           compat = NULL) {
  if (f_min < 0 || (f_max > 0 && f_min >= f_max)) {
    stop("praatfan: need 0 <= f_min < f_max (f_max = 0 means the Nyquist ",
         "frequency); got f_min = ", f_min, ", f_max = ", f_max, call. = FALSE)
  }
  spec <- list(type = "band_energy", f_min = f_min, f_max = f_max,
               window_length = window_length)
  .pf_each(wav, on_error[1], function(w) {
    .pf_points(w, times, spec, channel, engine, gapless,
               function(r) list(energy = r$values), compat)
  })
}

# Analyses that compat = "praat" changes (docs/pipe-compat.md).
.pf_compat_types <- c("pitch_ac", "pitch_cc", "harmonicity_ac", "harmonicity_cc",
                      "intensity", "formant_burg", "band_energy")
