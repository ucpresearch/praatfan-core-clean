# pf_spectrogram(format = "long") on the shipped WASM engine.

test_that("format = \"long\" holds the same grid and values as the matrix", {
  skip_if(!is.null(praatfan:::.pf_wasm_unavailable()), "no WASM engine")
  f <- tempfile(fileext = ".wav")
  on.exit(unlink(f))
  t <- (0:3199) / 16000
  pf_write_sound(0.3 * sin(2 * pi * 440 * t) + 0.1 * sin(2 * pi * 1800 * t), f,
                 sample_rate = 16000)

  sg <- pf_spectrogram(f, engine = "wasm")
  d <- pf_spectrogram(f, engine = "wasm", format = "long")
  expect_s3_class(d, c("pf_spectrogram_df", "data.frame"), exact = TRUE)
  expect_named(d, c("file", "time", "frequency", "power"))
  nt <- length(sg$times)
  nf <- length(sg$freqs)
  expect_identical(nrow(d), nt * nf)
  expect_identical(d$time, rep(sg$times, each = nf))
  expect_identical(d$frequency, rep(sg$freqs, times = nt))
  expect_identical(d$power, as.vector(t(sg$power)))
  expect_identical(attr(d, "time_step"), sg$time_step)
  expect_identical(attr(d, "frequency_step"), sg$frequency_step)
  expect_identical(attr(d, "settings"), sg$settings)

  # exactly as.data.frame() of the matrix result, plus class and attributes
  expect_identical(structure(d, class = "data.frame", time_step = NULL,
                             frequency_step = NULL, settings = NULL),
                   as.data.frame(sg))
  expect_identical(sg$file, f)

  out <- capture.output(print(d))
  expect_match(out[1], sprintf("%d frames x %d bins", nt, nf), fixed = TRUE)
  expect_match(out[length(out)], "more rows")
  # a subset prints as a plain data.frame
  expect_false(any(grepl("pf_spectrogram", capture.output(print(d[1:3, 2:4])))))

  part <- pf_spectrogram(f, engine = "wasm", format = "long",
                         start_time = 0.05, end_time = 0.1)
  expect_true(all(part$time >= 0.05 & part$time <= 0.1))
})
