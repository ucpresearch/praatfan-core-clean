# pf_read_sound() on the shipped WASM engine: the samples come back exactly.

write_pcm16 <- function(path, left, right = NULL, sr = 16000) {
  w <- if (is.null(right)) {
    tuneR::Wave(left = left, samp.rate = sr, bit = 16)
  } else {
    tuneR::Wave(left = left, right = right, samp.rate = sr, bit = 16)
  }
  tuneR::writeWave(w, path)
}

test_that("pf_read_sound returns the file's samples, whole and in part", {
  skip_if_not_installed("tuneR")
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  set.seed(1)
  pcm <- as.integer(round(runif(1600, -20000, 20000)))
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  write_pcm16(f, pcm)

  s <- pf_read_sound(f, engine = "wasm")
  expect_s3_class(s, "pf_sound")
  expect_identical(s$samples, pcm / 32768)
  expect_identical(s$sample_rate, 16000)
  expect_identical(s$first_sample, 1)
  expect_identical(s$start_time, 0)
  expect_equal(s$duration, 0.1)

  # sample i (1-based) is centered at (i - 0.5) / sr; both ends inclusive
  p <- pf_read_sound(f, start_time = 10.5 / 16000, end_time = 20.5 / 16000,
                     precision = "single", engine = "wasm")
  expect_identical(p$first_sample, 11)
  expect_identical(p$samples, pcm[11:21] / 32768)
  df <- as.data.frame(p)
  expect_equal(df$time, (10:20 + 0.5) / 16000)

  expect_length(pf_read_sound(f, start_time = 5, engine = "wasm")$samples, 0)
  expect_error(pf_read_sound(f, start_time = 0.2, end_time = 0.1, engine = "wasm"),
               "start_time <= end_time")
})

test_that("pf_read_sound picks a channel and builds a tuneR Wave", {
  skip_if_not_installed("tuneR")
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  l <- as.integer(seq(-1000, 1000, length.out = 800))
  r <- rev(l)
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  write_pcm16(f, l, r)

  expect_error(pf_read_sound(f, engine = "wasm"))
  expect_identical(pf_read_sound(f, channel = 1, engine = "wasm")$samples, r / 32768)

  w <- pf_read_sound(f, channel = 0, as = "tuneR", engine = "wasm")
  expect_s4_class(w, "Wave")
  expect_false(w@pcm)
  expect_identical(w@samp.rate, 16000)
  expect_identical(w@left, l / 32768)
})

test_that("gapless = FALSE keeps the MP3 encoder delay; NULL is the engine default", {
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  f <- test_path("one_two_three_four_five.mp3")
  dflt <- pf_read_sound(f, engine = "wasm")
  on <- pf_read_sound(f, engine = "wasm", gapless = TRUE)
  off <- pf_read_sound(f, engine = "wasm", gapless = FALSE)
  expect_identical(dflt$samples, on$samples)
  expect_length(off$samples, length(on$samples) + 1152)
  expect_identical(off$file_duration, length(off$samples) / off$sample_rate)
  # the delay shifts every analysis, not just the samples
  p_on <- pf_pitch(f, gapless = TRUE)
  p_off <- pf_pitch(f, gapless = FALSE)
  expect_false(identical(nrow(p_on), nrow(p_off)) && identical(p_on$f0, p_off$f0))
  expect_error(pf_read_sound(f, engine = "wasm", gapless = NA))
  expect_error(pf_read_sound(f, engine = "wasm", gapless = "parselmouth"))
})

test_that("gapless = \"praat\" gives Praat's MP3 start and end", {
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  f <- test_path("one_two_three_four_five.mp3")
  off <- pf_read_sound(f, engine = "wasm", gapless = FALSE)
  pr <- pf_read_sound(f, engine = "wasm", gapless = "praat")
  # this LAME-tagged file: from sample 50 of the kept ones to a frame early
  expect_length(pr$samples, 39695)
  expect_identical(pr$samples, off$samples[50:(length(off$samples) - 576)])
})

test_that("pf_write_sound round-trips through the engine in every format", {
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  set.seed(2)
  x <- c(runif(997, -0.9, 0.9), -1, 0, 0.5)
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  back <- function(format) {
    pf_write_sound(x, f, format = format, sample_rate = 22050, overwrite = TRUE)
    s <- pf_read_sound(f, engine = "wasm")
    expect_identical(s$sample_rate, 22050)
    s$samples
  }
  expect_identical(back("float64"), x)
  expect_identical(back("float32"),
                   readBin(writeBin(x, raw(), size = 4), "double", length(x), size = 4))
  expect_identical(back("pcm16"), round(x * 32768) / 32768)
  expect_identical(back("pcm24"), round(x * 2^23) / 2^23)

  # a pf_sound carries its rate; 16-bit samples survive pcm16 unchanged
  s16 <- pf_read_sound(f, engine = "wasm")
  g <- tempfile(fileext = ".wav")
  on.exit(unlink(g), add = TRUE)
  pf_write_sound(s16, g, format = "pcm24")
  expect_identical(pf_read_sound(g, engine = "wasm")$samples, s16$samples)
})

test_that("pf_write_sound writes what tuneR reads, and takes a Wave", {
  skip_if_not_installed("tuneR")
  x <- sin(2 * pi * 440 * (0:799) / 8000) / 2
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  pf_write_sound(x, f, format = "float32", sample_rate = 8000)
  w <- tuneR::readWave(f)
  expect_false(w@pcm)
  expect_equal(w@bit, 32)
  expect_equal(w@left, x, tolerance = 1e-7)
  pf_write_sound(x, f, format = "pcm16", sample_rate = 8000, overwrite = TRUE)
  w <- tuneR::readWave(f)
  expect_identical(w@left, as.integer(round(x * 32768)))

  pf_write_sound(w, f, format = "pcm16", overwrite = TRUE)
  expect_identical(tuneR::readWave(f)@left, w@left)
  st <- tuneR::Wave(left = 1:10, right = 1:10, samp.rate = 8000, bit = 16)
  expect_error(pf_write_sound(st, f, overwrite = TRUE), "mono")
})

test_that("pf_write_sound checks its input", {
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  expect_error(pf_write_sound(c(0, 0.1), f), "sample_rate is required")
  expect_error(pf_write_sound(c(0, NA), f, sample_rate = 8000), "NA")
  expect_error(pf_write_sound(c(0, 0.1), f, sample_rate = 8000.5), "whole-number")
  expect_warning(pf_write_sound(c(0, 1, -1.5), f, format = "pcm16",
                                sample_rate = 8000), "clipped 2 of 3")
  expect_error(pf_write_sound(0, f, sample_rate = 8000), "exists")
  s <- structure(list(samples = 0, sample_rate = 16000), class = "pf_sound")
  expect_error(pf_write_sound(s, f, sample_rate = 8000, overwrite = TRUE),
               "16000 Hz")
})
