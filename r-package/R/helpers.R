# Shared plumbing for the typed wrappers: channel names, pf_sound input,
# several files per call, and measurement times.

# "left" / "right", or a whole number counting from 0.
.pf_channel <- function(channel) {
  if (is.null(channel)) return(NULL)
  bad <- function() {
    stop("praatfan: channel must be \"left\", \"right\" or a whole number ",
         "counting from 0 (0 = left, 1 = right)", call. = FALSE)
  }
  if (length(channel) != 1L || is.na(channel)) bad()
  if (is.character(channel)) {
    ch <- match(tolower(channel), c("left", "right"))
    if (is.na(ch)) bad()
    return(ch - 1L)
  }
  if (!is.numeric(channel) || channel < 0 || channel != round(channel)) bad()
  as.integer(channel)
}

# One input (a path or a pf_sound) as list(path, file, offset, temp).
# A pf_sound goes to the engine as a temporary 64-bit float WAV, so its
# samples arrive unchanged; offset maps the engine's times (from the start
# of the clip) back to the times of the file it came from.
.pf_input <- function(wav, channel = NULL) {
  if (inherits(wav, "pf_sound")) {
    if (!is.null(channel)) {
      stop("praatfan: a pf_sound is already one channel; drop channel =",
           call. = FALSE)
    }
    path <- tempfile(fileext = ".wav")
    pf_write_sound(wav, path, format = "float64")
    return(list(path = path, file = wav$file, offset = wav$start_time,
                temp = TRUE))
  }
  if (!is.character(wav) || length(wav) != 1L || is.na(wav)) {
    stop("praatfan: wav must be a file path or a pf_sound", call. = FALSE)
  }
  if (!file.exists(wav)) stop("praatfan: file not found: ", wav, call. = FALSE)
  list(path = wav, file = wav, offset = 0, temp = FALSE)
}

.pf_label <- function(wav) if (inherits(wav, "pf_sound")) wav$file else wav

# Run one(input) for each file (or pf_sound) in wav and rbind the results.
# on_error = "warn" skips a failing file and lists it in attr(, "errors").
# A progress bar shows for several files in an interactive session
# (options(praatfan.progress = FALSE) turns it off).
.pf_each <- function(wav, on_error, one) {
  on_error <- match.arg(on_error, c("stop", "warn"))
  if (inherits(wav, "pf_sound")) {
    wav <- list(wav)
  } else if (is.list(wav) && all(vapply(wav, inherits, TRUE, "pf_sound"))) {
    # a list of pf_sound objects
  } else if (is.character(wav)) {
    wav <- as.list(wav)
  } else {
    stop("praatfan: wav must be file paths, a pf_sound, or a list of them",
         call. = FALSE)
  }
  n <- length(wav)
  if (n == 0L) stop("praatfan: no files given", call. = FALSE)
  if (n == 1L && on_error == "stop") return(one(wav[[1L]]))

  show <- n > 1L && interactive() && !isFALSE(getOption("praatfan.progress"))
  if (show) {
    pb <- utils::txtProgressBar(0, n, style = 3)
    on.exit(close(pb))
  }
  out <- vector("list", n)
  errs <- NULL
  for (i in seq_len(n)) {
    res <- tryCatch(one(wav[[i]]), error = function(e) e)
    if (inherits(res, "error")) {
      lab <- .pf_label(wav[[i]])
      msg <- sub("^praatfan: ", "", conditionMessage(res))
      if (on_error == "stop") {
        stop("praatfan: ", lab, ": ", msg, call. = FALSE)
      }
      errs <- rbind(errs, data.frame(file = lab, error = msg,
                                     stringsAsFactors = FALSE))
      res <- NULL
    }
    out[[i]] <- res
    if (show) utils::setTxtProgressBar(pb, i)
  }
  ok <- !vapply(out, is.null, TRUE)
  df <- if (any(ok)) do.call(rbind, out[ok]) else data.frame()
  rownames(df) <- NULL
  if (!is.null(errs)) {
    attr(df, "errors") <- errs
    warning(sprintf("praatfan: %d of %d files failed; see attr(x, \"errors\")",
                    nrow(errs), n), call. = FALSE)
  }
  df
}

# A track analysis (frames on the engine's grid) for one input.
.pf_track <- function(wav, spec, channel, engine, gapless, compat = NULL) {
  inp <- .pf_input(wav, channel)
  if (inp$temp) on.exit(unlink(inp$path))
  r <- pf_analyze(inp$path, list(spec), channel, engine, gapless, compat)$results[[1]]
  r$times <- as.numeric(unlist(r$times)) + inp$offset
  r$file <- rep(inp$file, length(r$times))
  r
}

# A point analysis (one value per requested time) for one input.  collect(r)
# turns the engine's result into named columns, one value per time sent.
# Times that are NA give NA rows; times outside the sound give NA with a
# warning (the engine would measure a clamped window instead).
.pf_points <- function(wav, times, spec, channel, engine, gapless, collect,
                       compat = NULL) {
  inp <- .pf_input(wav, channel)
  if (inp$temp) on.exit(unlink(inp$path))
  t <- as.numeric(times)
  ok <- which(is.finite(t))
  cols <- NULL
  if (length(ok)) {
    spec$times <- I(t[ok] - inp$offset)
    resp <- pf_analyze(inp$path, list(spec), channel, engine, gapless, compat)
    got <- collect(resp$results[[1]])
    outside <- spec$times < 0 | spec$times > resp$duration
    if (any(outside)) {
      warning(sprintf(paste0("praatfan: %d of %d times lie outside %s ",
                             "(%.4g-%.4g s); their values are NA"),
                      sum(outside), length(outside), inp$file, inp$offset,
                      inp$offset + resp$duration), call. = FALSE)
    }
    cols <- lapply(got, function(v) {
      full <- rep(NA_real_, length(t))
      v <- as.numeric(unlist(lapply(v, function(x) if (is.null(x)) NA else x)))
      v[outside] <- NA
      full[ok] <- v
      full
    })
  } else {
    cols <- lapply(collect(NULL), function(.) rep(NA_real_, length(t)))
  }
  data.frame(file = rep(inp$file, length(t)), time = t, cols,
             stringsAsFactors = FALSE, check.names = FALSE)
}
