#' Read an audio file through the engine's decoder.
#'
#' Returns the samples the engine analyses, so that R gets every format the
#' engine reads: WAV, FLAC, MP3, OGG/Vorbis and NIST SPHERE, including
#' shorten-compressed SPHERE. \pkg{tuneR} reads only some of these.  A
#' multi-channel file needs \code{channel}; the result is always one
#' channel.
#'
#' The samples are floats, nominally between -1 and 1, exactly as the engine
#' decoded them: no rescaling, dithering or resampling.  With
#' \code{precision = "double"} they are bit-identical to what every other
#' \code{pf_*} function analyses.
#'
#' Engines decode MP3 differently by default: the open engines
#' (\code{"open"}, \code{"wasm"}) remove the encoder delay and padding,
#' while the GPL engine keeps them.  Pass \code{gapless = TRUE} or
#' \code{FALSE} to get the same samples, and length, on every engine, or
#' \code{"praat"} on the open engines for Praat's own start and end (see
#' \code{\link{pf_analyze}}).  WAV, FLAC, Ogg
#' and SPHERE decode the same on every engine.
#'
#' @param wav        Path to an audio file.
#' @param start_time,end_time Optional: return only the samples whose
#'   centre time, \code{(i - 0.5) / sample_rate} for the i-th sample,
#'   lies in this range (both ends inclusive).
#' @param precision  \code{"double"} (default, exact) or \code{"single"}
#'   (halves the transfer; lossless for PCM of 24 bits or fewer).  The
#'   vector in R is double either way.
#' @param as         \code{"list"} (default) or \code{"tuneR"}: a mono
#'   float \code{tuneR::Wave} (\code{pcm = FALSE}, \code{bit = 32}), which
#'   \code{tuneR::writeWave()} saves as a 32-bit float WAV.  This needs
#'   \pkg{tuneR}.  To get 16-bit PCM instead, use
#'   \code{tuneR::normalize(w, "16")}.
#' @param channel    Channel of a multi-channel file: \code{"left"},
#'   \code{"right"}, or a number counting from 0.
#' @param gapless    MP3 decoding (see \code{\link{pf_analyze}}).
#' @param engine     Engine for this call (see \code{\link{pf_engine}}).
#' @return With \code{as = "list"}, an object of class \code{pf_sound}: a
#'   list with \code{file} (the path as given), \code{samples} (numeric vector),
#'   \code{sample_rate} (Hz), \code{start_time} (the start of the first
#'   returned sample, s; 0 for the whole file), \code{first_sample}
#'   (1-based index of that sample in the file), \code{duration} (s, of the
#'   returned samples), and \code{file_duration} (s, of the whole file).
#'   It has \code{print()} and \code{as.data.frame()} methods.  With
#'   \code{as = "tuneR"}, a \code{tuneR::Wave}.
#' @examples
#' \dontrun{
#' s <- pf_read_sound("speaker.sph")          # shorten SPHERE
#' plot(s$samples, type = "l")
#' w <- pf_read_sound("clip.mp3", as = "tuneR")
#' tuneR::writeWave(w, "clip.wav")
#' part <- pf_read_sound("audio.flac", start_time = 1, end_time = 1.5)
#' }
#' @export
pf_read_sound <- function(wav, start_time = NULL, end_time = NULL,
                          precision = c("double", "single"),
                          as = c("list", "tuneR"),
                          channel = NULL, engine = NULL,
                          gapless = NULL) {
  precision <- match.arg(precision)
  as <- match.arg(as)
  if (as == "tuneR" && !requireNamespace("tuneR", quietly = TRUE)) {
    stop("as = \"tuneR\" needs the tuneR package: install.packages(\"tuneR\")",
         call. = FALSE)
  }
  spec <- list(type = "sound",
               dtype = if (precision == "single") "f32le" else "f64le")
  if (!is.null(start_time)) spec$start_time <- start_time
  if (!is.null(end_time)) spec$end_time <- end_time
  resp <- tryCatch(
    pf_analyze(wav, list(spec), channel, engine, gapless),
    error = function(e) {
      msg <- conditionMessage(e)
      if (grepl("unknown type \"sound\"", msg, fixed = TRUE)) {
        msg <- paste0(msg, "\nThis engine's installed version cannot return ",
                      "samples yet; update it with pf_setup(engine = \"",
                      engine %||% pf_engine(), "\", force = TRUE), or use ",
                      "engine = \"wasm\", which ships with this package.")
      }
      stop(msg, call. = FALSE)
    })
  r <- resp$results[[1]]

  n <- as.integer(r$n_samples)
  size <- if (identical(r$dtype, "f32le")) 4L else 8L
  raw <- if (nzchar(r$samples_b64)) jsonlite::base64_dec(r$samples_b64) else raw(0)
  if (length(raw) != n * size) {
    stop("praatfan: malformed sound from the engine (", length(raw),
         " bytes for ", n, " ", r$dtype, " samples)", call. = FALSE)
  }
  samples <- readBin(raw, "double", n = n, size = size, endian = "little")
  sr <- as.numeric(r$sample_rate)

  if (as == "tuneR") {
    return(tuneR::Wave(left = samples, samp.rate = sr, bit = 32, pcm = FALSE))
  }
  structure(list(
    file = wav,
    samples = samples,
    sample_rate = sr,
    start_time = r$first_sample / sr,
    first_sample = r$first_sample + 1,
    duration = n / sr,
    file_duration = resp$duration
  ), class = "pf_sound")
}

#' @export
print.pf_sound <- function(x, ...) {
  cat(sprintf("<pf_sound> %s: %d samples at %g Hz, %.4g s",
              x$file, length(x$samples), x$sample_rate, x$duration))
  if (x$first_sample > 1 || x$duration < x$file_duration) {
    cat(sprintf(" (from %.4g s of %.4g s)", x$start_time, x$file_duration))
  }
  cat("\n")
  invisible(x)
}

#' One row per sample.
#'
#' @param x A \code{pf_sound}.
#' @param row.names,optional Ignored.
#' @param ... Ignored.
#' @return A data.frame with \code{file}, \code{time} (the sample's centre,
#'   s, in the file's time) and \code{amplitude}.
#' @export
as.data.frame.pf_sound <- function(x, row.names = NULL, optional = FALSE, ...) {
  n <- length(x$samples)
  data.frame(file = rep(x$file, n),
             time = (x$first_sample - 0.5 + seq_len(n) - 1) / x$sample_rate,
             amplitude = x$samples, stringsAsFactors = FALSE)
}

#' Write a mono WAV file.
#'
#' Writes samples, such as those from \code{\link{pf_read_sound}}, to a WAV
#' file in plain R.  No engine is involved, so this works the same whichever
#' engine is selected.
#'
#' Float formats store the samples as they are: \code{"float64"} is
#' bit-exact, and \code{"float32"} is exact for samples from
#' \code{precision = "single"} and for any source of 24 bits or fewer.
#' Praat, libsndfile, soundfile, ffmpeg and tuneR read both.  The PCM
#' formats scale by \eqn{2^{bits-1}} (so a sample read from a 16-bit file
#' is written back unchanged), round to the nearest integer, and clip to
#' the format's range with a warning that counts the clipped samples.
#'
#' @param x          A \code{pf_sound}, a mono \code{tuneR::Wave}, or a
#'   numeric vector of samples (nominally between -1 and 1).
#' @param file       Path to write.
#' @param format     \code{"float32"} (default), \code{"float64"},
#'   \code{"pcm16"} or \code{"pcm24"}.
#' @param sample_rate Sample rate in Hz: required for a numeric vector, and
#'   must be absent or equal for the others.  WAV stores a whole number.
#' @param overwrite  Replace an existing \code{file}?
#' @return \code{file}, invisibly.
#' @examples
#' \dontrun{
#' s <- pf_read_sound("speaker.sph")
#' pf_write_sound(s, "speaker.wav")
#' pf_write_sound(s, "speaker16.wav", format = "pcm16")
#' pf_write_sound(sin(2 * pi * 440 * (0:15999) / 16000) / 2, "tone.wav",
#'                sample_rate = 16000)
#' }
#' @export
pf_write_sound <- function(x, file,
                           format = c("float32", "float64", "pcm16", "pcm24"),
                           sample_rate = NULL, overwrite = FALSE) {
  format <- match.arg(format)
  stopifnot(is.character(file), length(file) == 1L, !is.na(file))
  if (file.exists(file) && !isTRUE(overwrite)) {
    stop("praatfan: ", file, " exists; pass overwrite = TRUE to replace it",
         call. = FALSE)
  }

  sr <- NULL
  if (inherits(x, "pf_sound")) {
    samples <- x$samples
    sr <- x$sample_rate
  } else if (inherits(x, "Wave")) {
    if (isTRUE(x@stereo)) {
      stop("praatfan: pf_write_sound writes mono only; pass tuneR::mono(x, \"left\") ",
           "or another single channel", call. = FALSE)
    }
    samples <- as.numeric(x@left)
    if (isTRUE(x@pcm)) {
      samples <- if (x@bit == 8) (samples - 128) / 128 else samples / 2^(x@bit - 1)
    }
    sr <- as.numeric(x@samp.rate)
  } else if (is.numeric(x) && is.null(dim(x))) {
    samples <- as.numeric(x)
  } else {
    stop("praatfan: x must be a pf_sound, a mono tuneR::Wave or a numeric vector",
         call. = FALSE)
  }
  if (is.null(sr)) {
    if (is.null(sample_rate)) {
      stop("praatfan: sample_rate is required for a numeric vector", call. = FALSE)
    }
    sr <- sample_rate
  } else if (!is.null(sample_rate) && !isTRUE(all.equal(sample_rate, sr))) {
    stop("praatfan: sample_rate = ", sample_rate, " but x is at ", sr, " Hz",
         call. = FALSE)
  }
  if (!is.numeric(sr) || length(sr) != 1L || !is.finite(sr) || sr <= 0 ||
      sr != round(sr) || sr >= 2^32) {
    stop("praatfan: WAV needs a positive whole-number sample rate, not ", sr,
         call. = FALSE)
  }
  if (anyNA(samples) || any(!is.finite(samples))) {
    stop("praatfan: samples contain NA, NaN or Inf", call. = FALSE)
  }

  bits <- switch(format, float32 = 32L, float64 = 64L, pcm16 = 16L, pcm24 = 24L)
  is_float <- startsWith(format, "float")
  if (is_float) {
    data <- writeBin(samples, raw(), size = bits / 8L, endian = "little")
  } else {
    full <- 2^(bits - 1L)
    v <- round(samples * full)
    clipped <- sum(v < -full | v > full - 1)
    if (clipped > 0) {
      warning(sprintf("praatfan: clipped %d of %d samples to the %s range",
                      clipped, length(v), format), call. = FALSE)
      v <- pmin(pmax(v, -full), full - 1)
    }
    if (bits == 16L) {
      data <- writeBin(as.integer(v), raw(), size = 2L, endian = "little")
    } else {
      u <- v %% 2^24
      data <- as.raw(rbind(u %% 256, (u %/% 256) %% 256, u %/% 65536))
    }
  }

  n <- length(samples)
  block <- bits %/% 8L
  if (length(data) > 2^32 - 100) {
    stop("praatfan: too long for a WAV file (4 GiB limit)", call. = FALSE)
  }
  u32 <- function(v) writeBin(as.integer(if (v >= 2^31) v - 2^32 else v),
                              raw(), size = 4L, endian = "little")
  u16 <- function(v) writeBin(as.integer(v), raw(), size = 2L, endian = "little")
  # Non-PCM WAV (IEEE float, format tag 3) takes an 18-byte fmt chunk and
  # a fact chunk with the sample count.
  fmt <- c(u16(if (is_float) 3L else 1L), u16(1L), u32(sr), u32(sr * block),
           u16(block), u16(bits), if (is_float) u16(0L))
  chunks <- c(charToRaw("fmt "), u32(length(fmt)), fmt,
              if (is_float) c(charToRaw("fact"), u32(4), u32(n)),
              charToRaw("data"), u32(length(data)), data,
              if (length(data) %% 2L == 1L) as.raw(0))
  con <- file(file, "wb")
  on.exit(close(con))
  writeBin(c(charToRaw("RIFF"), u32(length(chunks) + 4), charToRaw("WAVE"),
             chunks), con)
  invisible(file)
}
