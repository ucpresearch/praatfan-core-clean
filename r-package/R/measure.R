#' Values of a track at given times.
#'
#' Reads a track from \code{\link{pf_pitch}}, \code{\link{pf_formants}},
#' \code{\link{pf_intensity}} or \code{\link{pf_harmonicity}} at arbitrary
#' times, such as interval midpoints from a TextGrid.  Each measure has its
#' own frame grid, so this, rather than a merge on \code{time}, is how to
#' put several measures side by side.
#'
#' With \code{method = "linear"}, a value lies between the two frames around
#' the time; it is \code{NA} if either frame is \code{NA} (an unvoiced pitch
#' frame, a missing formant), so values never bridge a gap.  With
#' \code{"nearest"}, it is the value of the nearest frame.  Columns that are
#' not double (\code{voiced}, \code{n_formants}) always take the nearest
#' frame's value.  Times before the first frame or after the last get that
#' frame's value if they are within half a frame step of it, else
#' \code{NA}.  The same holds at a hole in the track (frames of two clips
#' of one file): a time inside the hole is \code{NA} unless it is within
#' half a frame step of a frame.
#'
#' Harmonicity's \code{-200} marker is a number to this function: pass
#' \code{undefined = NA} to \code{\link{pf_harmonicity}} first.
#'
#' @param track  A data.frame with \code{file}, \code{time} and measure
#'   columns, from one of the track functions (several files allowed).
#' @param times  A numeric vector of times (when \code{track} holds one
#'   file), or a data.frame with columns \code{file} and \code{time}; its
#'   other columns are kept, so a table of intervals with a \code{time}
#'   column added works directly.  \code{file} must match the track's
#'   \code{file} column exactly (the path as it was passed).
#' @param method \code{"linear"} (default) or \code{"nearest"}.
#' @return \code{times} as a data.frame, in the same row order, with the
#'   track's measure columns added.
#' @examples
#' \dontrun{
#' fm <- pf_formants("speaker.wav")
#' pf_at(fm, c(0.52, 0.81))
#'
#' # vowel midpoints from a table of intervals (file, start, end, label)
#' iv <- read.csv("vowels.csv")
#' fm <- pf_formants(unique(iv$file))
#' iv$time <- (iv$start + iv$end) / 2
#' pf_at(fm, iv)
#' }
#' @export
pf_at <- function(track, times, method = c("linear", "nearest")) {
  method <- match.arg(method)
  .pf_check_track(track)
  if (is.numeric(times) && is.null(dim(times))) {
    files <- unique(track$file)
    if (length(files) != 1L) {
      stop("praatfan: track holds ", length(files), " files; pass times as a ",
           "data.frame with file and time columns", call. = FALSE)
    }
    times <- data.frame(file = rep(files, length(times)), time = times,
                        stringsAsFactors = FALSE)
  }
  if (!is.data.frame(times) || !all(c("file", "time") %in% names(times))) {
    stop("praatfan: times must be numeric or a data.frame with file and time ",
         "columns", call. = FALSE)
  }
  measures <- setdiff(names(track), c("file", "time"))
  clash <- intersect(measures, names(times))
  if (length(clash)) {
    stop("praatfan: times already has column(s) ", paste(clash, collapse = ", "),
         " from the track; rename them first", call. = FALSE)
  }
  out <- times
  for (m in measures) {
    proto <- if (is.double(track[[m]])) NA_real_ else track[[m]][NA_integer_]
    out[[m]] <- rep(proto, nrow(out))
  }
  # Match files by name (factors compare by level set otherwise).
  time_files <- as.character(times$file)
  track_files <- as.character(track$file)
  for (f in unique(time_files)) {
    rows <- which(time_files == f)
    tr <- track[track_files == f, , drop = FALSE]
    if (!nrow(tr)) {
      stop("praatfan: no frames for file ", f, " in track", call. = FALSE)
    }
    tr <- tr[order(tr$time), , drop = FALSE]
    pos <- .pf_frame_pos(tr$time, times$time[rows])
    for (m in measures) {
      v <- tr[[m]]
      out[[m]][rows] <- if (method == "linear" && is.double(v)) {
        v[pos$i] * (1 - pos$w) + v[pos$j] * pos$w
      } else {
        v[pos$nearest]
      }
    }
  }
  out
}

# For each time x on the sorted frame times tt: the frames before (i) and
# after (j), the weight of j (w), and the nearest frame; NA indices where x
# is NA or more than half a frame step from the frames.  The frame step is
# the median spacing.  A spacing over 1.5 steps is a hole (two clips of one
# file): inside it a time takes the frame within half a step, else NA.
.pf_frame_pos <- function(tt, x) {
  n <- length(tt)
  step <- if (n > 1) sort(diff(tt))[n %/% 2] else 0
  half <- step / 2
  i <- findInterval(x, tt)
  i[which(i < 1)] <- 1
  j <- pmin(i + 1L, n)
  span <- tt[j] - tt[i]
  w <- ifelse(span > 0, (x - tt[i]) / span, 0)
  w <- pmin(pmax(w, 0), 1)
  tol <- half + 1e-12
  hole <- which(span > 1.5 * step & w > 0 & w < 1)
  near_i <- x[hole] - tt[i[hole]] <= tol
  near_j <- tt[j[hole]] - x[hole] <= tol
  w[hole] <- ifelse(near_i, 0, ifelse(near_j, 1, NA))
  in_hole <- rep(FALSE, length(x))
  in_hole[hole[is.na(w[hole])]] <- TRUE
  # weight 0 or 1 must not touch the other frame: NA * 0 is NA
  z <- which(w == 0)
  j[z] <- i[z]
  o <- which(w == 1)
  i[o] <- j[o]
  nearest <- ifelse(w > 0.5, j, i)
  bad <- is.na(x) | in_hole | x < tt[1] - tol | x > tt[n] + tol
  i[bad] <- NA
  j[bad] <- NA
  nearest[bad] <- NA
  w[is.na(w)] <- 0
  list(i = i, j = j, w = w, nearest = nearest)
}

#' Summarize a track over intervals.
#'
#' For each interval, applies \code{fun} to every measure column over the
#' frames whose time lies in \code{[start, end]}: mean F1 per vowel, median
#' F0 per word, proportion of voiced frames (\code{voiced} becomes 0/1).
#'
#' @param track     A data.frame from a track function, as for
#'   \code{\link{pf_at}}.
#' @param intervals A data.frame with columns \code{start} and \code{end}
#'   (s), and \code{file} unless the track holds one file; other columns
#'   (labels, speakers) are kept.
#' @param fun       A function from a numeric vector to one number
#'   (default \code{mean}).
#' @param na.rm     Drop \code{NA} values (unvoiced frames, missing
#'   formants) before calling \code{fun} (default \code{TRUE}).  A measure
#'   with no values left is \code{NA}.
#' @return \code{intervals} with \code{n_frames} (frames in the interval)
#'   and the summarized measure columns added, in the same row order.
#' @examples
#' \dontrun{
#' iv <- read.csv("vowels.csv")            # file, start, end, label
#' fm <- pf_formants(unique(iv$file))
#' pf_summarize(fm, iv)                    # mean F1..F5 per vowel
#' pf_summarize(pf_pitch(unique(iv$file)), iv, median)
#' }
#' @export
pf_summarize <- function(track, intervals, fun = mean, na.rm = TRUE) {
  .pf_check_track(track)
  fun <- match.fun(fun)
  if (!is.data.frame(intervals) || !all(c("start", "end") %in% names(intervals))) {
    stop("praatfan: intervals must be a data.frame with start and end columns",
         call. = FALSE)
  }
  if (!"file" %in% names(intervals)) {
    files <- unique(track$file)
    if (length(files) != 1L) {
      stop("praatfan: track holds ", length(files), " files; intervals needs ",
           "a file column", call. = FALSE)
    }
    intervals$file <- rep(files, nrow(intervals))
  }
  measures <- setdiff(names(track), c("file", "time"))
  clash <- intersect(c("n_frames", measures), names(intervals))
  if (length(clash)) {
    stop("praatfan: intervals already has column(s) ",
         paste(clash, collapse = ", "), "; rename them first", call. = FALSE)
  }
  # Files are matched by name: a factor column would otherwise index the
  # per-file list by its integer code.
  keys <- as.character(intervals$file)
  missing <- setdiff(unique(keys), unique(as.character(track$file)))
  if (length(missing)) {
    stop("praatfan: no frames in track for ", paste(utils::head(missing, 3),
         collapse = ", "), if (length(missing) > 3) ", ...", call. = FALSE)
  }
  by_file <- split(seq_len(nrow(track)), as.character(track$file))
  out <- intervals
  out$n_frames <- integer(nrow(intervals))
  for (m in measures) out[[m]] <- NA_real_
  for (k in seq_len(nrow(intervals))) {
    rows <- by_file[[keys[k]]]
    t <- track$time[rows]
    sel <- rows[which(t >= intervals$start[k] & t <= intervals$end[k])]
    out$n_frames[k] <- length(sel)
    for (m in measures) {
      v <- as.numeric(track[[m]][sel])
      if (na.rm) v <- v[!is.na(v)]
      out[[m]][k] <- if (length(v)) fun(v) else NA_real_
    }
  }
  out
}

#' @rdname pf_summarize
#' @export
pf_summarise <- pf_summarize

.pf_check_track <- function(track) {
  if (!is.data.frame(track) || !all(c("file", "time") %in% names(track))) {
    stop("praatfan: track must be a data.frame with file and time columns ",
         "(from pf_pitch, pf_formants, pf_intensity or pf_harmonicity)",
         call. = FALSE)
  }
}
