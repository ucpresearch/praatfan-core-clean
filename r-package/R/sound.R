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
#' while the GPL engine keeps them, as Praat does.  Pass
#' \code{gapless = TRUE} or \code{FALSE} to get the same samples, and
#' length, on every engine (see \code{\link{pf_analyze}}).  WAV, FLAC, Ogg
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
#' @param channel    0-based channel for multi-channel files.
#' @param gapless    MP3 decoding (see \code{\link{pf_analyze}}).
#' @param engine     Engine for this call (see \code{\link{pf_engine}}).
#' @return With \code{as = "list"}, an object of class \code{pf_sound}: a
#'   list with \code{file}, \code{samples} (numeric vector),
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
    file = basename(wav),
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
