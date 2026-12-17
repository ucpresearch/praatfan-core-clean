test_that("pf_setup() installs the package's own version by default", {
  tag <- paste0("v", as.character(utils::packageVersion("praatfan")))
  expect_equal(praatfan:::.pf_default_ref(), tag)
  expect_equal(praatfan:::.pf_release_url("o/r", praatfan:::.pf_default_ref(), "a.bin"),
               paste0("https://github.com/o/r/releases/download/", tag, "/a.bin"))
  expect_equal(praatfan:::.pf_release_url("o/r", NULL, "a.bin"),
               "https://github.com/o/r/releases/latest/download/a.bin")
})

test_that("a missing version tag falls back to the latest release with a message", {
  eng <- list(repo = "o/r")
  seen <- character()
  route <- function(r) {
    seen <<- c(seen, if (is.null(r)) "latest" else r)
    if (!is.null(r)) stop("no such release")
    "ok"
  }
  expect_message(out <- praatfan:::.pf_with_ref_fallback(eng, "v9.9.9", TRUE, route),
                 "latest release instead")
  expect_equal(out, "ok")
  expect_equal(seen, c("v9.9.9", "latest"))
  # an explicit ref never falls back
  expect_error(praatfan:::.pf_with_ref_fallback(eng, "v9.9.9", FALSE, route), "no such release")
})

test_that("a GPL engine of another version is reported once", {
  rm(list = ls(praatfan:::.pf_version_warned), envir = praatfan:::.pf_version_warned)
  rm(list = ls(praatfan:::.pf_gpl_seen), envir = praatfan:::.pf_gpl_seen)
  eng <- list(name = "gpl")
  expect_warning(praatfan:::.pf_check_engine_version(eng, "0.0.1"), "released separately")
  expect_silent(praatfan:::.pf_check_engine_version(eng, "0.0.1"))
})
