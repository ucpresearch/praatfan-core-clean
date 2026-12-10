# The typed wrappers on the shipped WASM engine: columns, files, times,
# channels, several files, pf_sound input, and pf_at / pf_summarize.

fx <- function(name) {
  p <- test_path("..", "..", "..", "tests", "fixtures", name)
  if (!file.exists(p)) skip(paste("fixture not found:", name))
  p
}
skip_no_wasm <- function() {
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
}

test_that("every track function keeps the path as given and takes engine =", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  p <- pf_pitch(f, engine = "wasm")
  expect_named(p, c("file", "time", "f0", "strength", "voiced"))
  expect_identical(unique(p$file), f)
  expect_type(p$voiced, "logical")
  fm <- pf_formants(f, engine = "wasm")
  expect_named(fm, c("file", "time", "n_formants", paste0("F", 1:5), paste0("B", 1:5)))
  expect_type(fm$n_formants, "integer")
  expect_named(pf_intensity(f, engine = "wasm"), c("file", "time", "intensity"))
  expect_named(pf_harmonicity(f, engine = "wasm"), c("file", "time", "hnr"))
  expect_identical(pf_read_sound(f, engine = "wasm")$file, f)
  expect_error(pf_formants(f, max_num_formants = 5.25, engine = "wasm"),
               "multiple of 0.5")
})

test_that("files with the same name in different folders stay apart", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  d <- tempfile()
  dir.create(file.path(d, "spk1"), recursive = TRUE)
  dir.create(file.path(d, "spk2"))
  on.exit(unlink(d, recursive = TRUE))
  a <- file.path(d, c("spk1", "spk2"), "a.wav")
  file.copy(f, a[1])
  file.copy(f, a[2])
  p <- pf_pitch(a, engine = "wasm")
  expect_identical(unique(p$file), a)
})

test_that("several files stack; on_error = \"warn\" lists the failures", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  g <- fx("one_two_three_four_five.flac")
  expect_error(pf_intensity(c(f, "no-such.wav"), engine = "wasm"),
               "no-such.wav: file not found")
  expect_warning(it <- pf_intensity(c(f, "no-such.wav", g), engine = "wasm",
                                    on_error = "warn"), "1 of 3 files failed")
  expect_identical(unique(it$file), c(f, g))
  expect_identical(attr(it, "errors")$file, "no-such.wav")
  expect_identical(rownames(it), as.character(seq_len(nrow(it))))
})

test_that("measurement times: NA rows, NA outside the sound, no 0s", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  expect_warning(m <- pf_spectral_moments(f, c(-1, NA, 0.5, 100), engine = "wasm"),
                 "2 of 3 times lie outside")
  expect_identical(m$time, c(-1, NA, 0.5, 100))
  expect_identical(is.na(m$center_of_gravity), c(TRUE, TRUE, FALSE, TRUE))
  expect_gt(m$center_of_gravity[3], 0)
  expect_identical(nrow(pf_band_energy(f, numeric(0), engine = "wasm")), 0L)
  expect_identical(pf_band_energy(f, NA, engine = "wasm")$energy, NA_real_)
  expect_error(pf_band_energy(f, 0.5, f_min = 1000, f_max = 500), "f_min < f_max")
})

test_that("channel takes left/right or a number from 0, and the error says so", {
  skip_no_wasm()
  skip_if_not_installed("tuneR")
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  t <- (0:7999) / 16000
  l <- as.integer(round(8000 * sin(2 * pi * 200 * t)))
  r <- as.integer(round(8000 * sin(2 * pi * 300 * t)))
  tuneR::writeWave(tuneR::Wave(left = l, right = r, samp.rate = 16000, bit = 16), f)
  expect_error(pf_pitch(f, engine = "wasm"), "channel = \"left\"")
  left <- pf_pitch(f, channel = "left", engine = "wasm")
  expect_identical(left, pf_pitch(f, channel = 0, engine = "wasm"))
  expect_identical(pf_pitch(f, channel = "right", engine = "wasm"),
                   pf_pitch(f, channel = 1, engine = "wasm"))
  expect_equal(median(left$f0, na.rm = TRUE), 200, tolerance = 0.01)
  expect_error(pf_pitch(f, channel = "centre", engine = "wasm"), "counting from 0")
  expect_error(pf_pitch(f, channel = 0.5, engine = "wasm"), "counting from 0")
})

test_that("a pf_sound clip is analysed in the file's time", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  s <- pf_read_sound(f, start_time = 0.5, end_time = 1, engine = "wasm")
  p <- pf_pitch(s, engine = "wasm")
  expect_identical(unique(p$file), f)
  expect_gte(min(p$time), 0.5)
  expect_lte(max(p$time), 1)
  # a window inside the clip sees the same samples as in the whole file
  expect_identical(pf_spectral_moments(s, 0.75, engine = "wasm"),
                   pf_spectral_moments(f, 0.75, engine = "wasm"))
  expect_warning(pf_spectral_moments(s, 0.2, engine = "wasm"), "0.5-1 s")
  sg <- pf_spectrogram(s, engine = "wasm")
  expect_gte(min(sg$times), 0.5)
  expect_error(pf_pitch(s, channel = 0, engine = "wasm"), "already one channel")
})

test_that("harmonicity's undefined marker can be NA", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  h <- pf_harmonicity(f, engine = "wasm")
  hn <- pf_harmonicity(f, undefined = NA, engine = "wasm")
  expect_true(any(h$hnr == -200, na.rm = TRUE))
  expect_identical(is.na(hn$hnr), is.na(h$hnr) | h$hnr == -200)
})

test_that("pf_at interpolates within frames and never across a gap", {
  tr <- data.frame(file = "x.wav", time = c(0.1, 0.2, 0.3, 0.4),
                   f0 = c(100, 200, NA, 400), voiced = c(TRUE, TRUE, FALSE, TRUE),
                   stringsAsFactors = FALSE)
  a <- pf_at(tr, c(0.1, 0.15, 0.2, 0.25, 0.4, 0.44, 0.46, 0.06, NA))
  expect_equal(a$f0, c(100, 150, 200, NA, 400, 400, NA, 100, NA))
  expect_identical(a$voiced, c(TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, NA, TRUE, NA))
  n <- pf_at(tr, c(0.14, 0.16), method = "nearest")
  expect_identical(n$f0, c(100, 200))

  two <- rbind(tr, transform(tr, file = "y.wav", f0 = f0 * 2))
  expect_error(pf_at(two, 0.15), "data.frame with file and time")
  q <- data.frame(label = c("a", "b"), file = c("y.wav", "x.wav"), time = 0.15,
                  stringsAsFactors = FALSE)
  expect_identical(pf_at(two, q)$f0, c(300, 150))
  expect_identical(names(pf_at(two, q)), c("label", "file", "time", "f0", "voiced"))
  expect_error(pf_at(two, data.frame(file = "z.wav", time = 0.1)), "no frames for file z.wav")
  expect_identical(nrow(pf_at(tr, numeric(0))), 0L)

  # two clips of one file: a hole in the frame times is not interpolated
  clips <- data.frame(file = "x.wav", time = c(0.1, 0.2, 0.3, 1.0, 1.1, 1.2),
                      db = c(10, 20, 30, 40, 50, 60), stringsAsFactors = FALSE)
  h <- pf_at(clips, c(0.25, 0.34, 0.36, 0.65, 0.94, 0.96, 1.05, 1.26))
  expect_equal(h$db, c(25, 30, NA, NA, NA, 40, 45, NA))
  expect_equal(pf_at(clips, c(0.34, 0.65, 0.96), method = "nearest")$db, c(30, NA, 40))
})

test_that("pf_summarize applies fun per interval and keeps the interval columns", {
  tr <- data.frame(file = "x.wav", time = c(0.1, 0.2, 0.3, 0.4),
                   f0 = c(100, 200, NA, 400), voiced = c(TRUE, TRUE, FALSE, TRUE),
                   stringsAsFactors = FALSE)
  iv <- data.frame(label = c("a", "b", "c"), start = c(0.1, 0.25, 0.31),
                   end = c(0.2, 0.4, 0.39))
  s <- pf_summarize(tr, iv)
  expect_identical(names(s), c("label", "start", "end", "file", "n_frames", "f0", "voiced"))
  expect_identical(s$n_frames, c(2L, 2L, 0L))
  expect_equal(s$f0, c(150, 400, NA))
  expect_equal(s$voiced, c(1, 0.5, NA))
  expect_equal(pf_summarise(tr, iv, max)$f0, c(200, 400, NA))
  expect_equal(pf_summarize(tr, iv, na.rm = FALSE)$f0, c(150, NA, NA))
  na <- pf_summarize(tr, data.frame(start = c(0.1, NA, 0.3), end = c(0.2, 0.3, NA)))
  expect_identical(na$n_frames, c(2L, 0L, 0L))
  expect_equal(na$f0, c(150, NA, NA))
})

test_that("pf_summarize and pf_at match files by name, factors included", {
  tr <- data.frame(file = c("a.wav", "a.wav", "b.wav", "b.wav"),
                   time = c(1, 2, 1, 2), f0 = c(1, 1, 9, 9),
                   stringsAsFactors = FALSE)
  iv <- data.frame(file = factor("b.wav"), start = 0, end = 5)
  expect_equal(pf_summarize(tr, iv)$f0, 9)
  tr$file <- factor(tr$file)
  expect_equal(pf_summarize(tr, data.frame(file = "b.wav", start = 0, end = 5))$f0, 9)
  expect_equal(pf_at(tr, data.frame(file = factor("b.wav"), time = 1.5))$f0, 9)
})

test_that("a GPL engine is never installed as a side effect", {
  skip_if(praatfan:::.pf_is_ready(praatfan:::.pf_engines$gpl), "GPL engine installed")
  skip_if(praatfan:::.pf_is_ready(praatfan:::.pf_engines$gpl_wasm), "GPL WASM installed")
  f <- fx("one_two_three_four_five_16k.wav")
  expect_error(pf_pitch(f, engine = "gpl"), "pf_setup\\(engine = \"gpl\"\\)")
})

test_that("Praat settings added in 0.1.18 reach the engine", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  fm <- pf_formants(f, max_num_formants = 5.5, engine = "wasm")
  expect_true(all(paste0("F", 1:5) %in% names(fm)))
  expect_false("F6" %in% names(fm))
  expect_false(identical(fm$F1, pf_formants(f, engine = "wasm")$F1))
  expect_error(pf_formants(f, max_num_formants = 5.3), "multiple of 0.5")

  i0 <- pf_intensity(f, engine = "wasm")
  expect_identical(pf_intensity(f, subtract_mean = TRUE, engine = "wasm"), i0)
  expect_false(identical(pf_intensity(f, subtract_mean = FALSE, engine = "wasm"), i0))

  p0 <- pf_pitch(f, engine = "wasm")
  pv <- pf_pitch(f, very_accurate = TRUE, engine = "wasm")
  expect_lt(nrow(pv), nrow(p0))
  expect_gt(min(pv$time), min(p0$time))
  expect_identical(nrow(pf_pitch(f, max_candidates = 4, engine = "wasm")), nrow(p0))
  expect_error(pf_pitch(f, max_candidates = 1), "at least 2")
  expect_error(pf_pitch(f, max_candidates = 2.5), "at least 2")
})

test_that("compat goes only with analyses it changes; elsewhere it keeps MP3 delay", {
  skip_no_wasm()
  sent <- list()
  testthat::local_mocked_bindings(
    .pf_pipe_call = function(req, engine) {
      sent[[length(sent) + 1L]] <<- req
      list(results = list(list()))
    })
  w <- fx("one_two_three_four_five_16k.wav")
  m <- testthat::test_path("one_two_three_four_five.mp3")
  pf_analyze(w, list(list(type = "spectral_moments", times = 0.5)), engine = "wasm",
             compat = "praat")
  pf_analyze(m, list(list(type = "spectral_moments", times = 0.5)), engine = "wasm",
             compat = "praat")
  pf_analyze(m, list(list(type = "spectral_moments", times = 0.5)), engine = "wasm",
             compat = "praat", gapless = TRUE)
  pf_analyze(m, list(list(type = "intensity")), engine = "wasm", compat = "praat")
  pf_analyze(m, list(list(type = "intensity")), engine = "gpl_wasm", compat = "praat")
  expect_null(sent[[1]]$compat)
  expect_null(sent[[1]]$gapless)
  expect_null(sent[[2]]$compat)
  expect_identical(sent[[2]]$gapless, "praat")
  expect_true(sent[[3]]$gapless)
  expect_identical(sent[[4]]$compat, "praat")
  expect_null(sent[[4]]$gapless)
  expect_null(sent[[5]]$compat)
})

test_that("compat = \"praat\" reaches the open engine; the session setting works", {
  skip_no_wasm()
  f <- fx("one_two_three_four_five_16k.wav")
  old <- options(praatfan.compat = NULL)
  on.exit(options(old))
  d <- pf_intensity(f, engine = "wasm")
  p <- pf_intensity(f, engine = "wasm", compat = "praat")
  expect_false(isTRUE(all.equal(d$intensity, p$intensity)))
  expect_identical(pf_intensity(f, engine = "wasm", compat = "default"), d)
  expect_identical(pf_compat(), "default")
  pf_compat("praat")
  expect_identical(pf_compat(), "praat")
  expect_identical(pf_intensity(f, engine = "wasm"), p)
  expect_identical(pf_intensity(f, engine = "wasm", compat = "default"), d)
  options(praatfan.compat = NULL)
  expect_error(pf_intensity(f, engine = "wasm", compat = "exact"), "compat must be")
  for (fn in list(pf_pitch, pf_formants, pf_harmonicity)) {
    expect_false(identical(fn(f, engine = "wasm"), fn(f, engine = "wasm", compat = "praat")))
  }
})
