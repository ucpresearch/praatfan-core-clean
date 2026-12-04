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

  # sample i (1-based) is centred at (i - 0.5) / sr; both ends inclusive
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
})
