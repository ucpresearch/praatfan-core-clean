#' praatfan — installation of the native backend
#'
#' Installs the native pipe engine binary (\code{praatfan-open-pipe} by
#' default; see \code{\link{pf_engine}} for the GPL alternative).  Optional
#' for the open engine: without it, analysis runs in the same engine compiled
#' to WebAssembly inside R.  No Python, pip, or conda required.
#'
#' @name setup
#' @keywords internal
NULL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Functions, not constants: a top-level value would be computed once, when
# the package is installed, and so would point every user of a shared
# library at the installing user's home.
.pf_home <- function() {
  if (.Platform$OS.type == "windows") {
    file.path(Sys.getenv("LOCALAPPDATA", Sys.getenv("APPDATA")), "praatfan")
  } else {
    file.path(Sys.getenv("XDG_DATA_HOME", path.expand("~/.local/share")),
              "praatfan")
  }
}
.pf_bin_dir <- function() file.path(.pf_home(), "bin")
.pf_src_dir <- function() file.path(.pf_home(), "src")

# The shared location: inside the installed package, so the account that
# owns a site library can install one engine for every user of it.
# Reinstalling the package replaces the package directory, and with it
# anything installed there.
.pf_pkg_dir <- function() system.file(package = "praatfan")
.pf_pkg_bin_dir <- function() file.path(.pf_pkg_dir(), "bin")

# Engine binary directories in lookup order: the caller's own first, so a
# per-user install keeps winning over a shared one.
.pf_bin_dirs <- function() c(.pf_bin_dir(), .pf_pkg_bin_dir())

# Is `path` inside the caller's home directory?
.pf_under_home <- function(path) {
  homes <- unique(c(Sys.getenv("HOME"), Sys.getenv("USERPROFILE"),
                    path.expand("~")))
  homes <- homes[nzchar(homes)]
  p <- normalizePath(path, winslash = "/", mustWork = FALSE)
  for (h in homes) {
    h <- normalizePath(h, winslash = "/", mustWork = FALSE)
    if (identical(p, h) || startsWith(p, paste0(sub("/$", "", h), "/"))) {
      return(TRUE)
    }
  }
  FALSE
}

#' Resolve \code{pf_setup(where = )} to \code{"user"} or \code{"package"}.
#'
#' \code{"auto"} picks \code{"package"} when the package sits in a library
#' outside the caller's home that the caller can write to (an admin, or the
#' account that owns a site library), and \code{"user"} otherwise.
#' @keywords internal
.pf_resolve_where <- function(where) {
  if (where != "auto") return(where)
  pkg <- .pf_pkg_dir()
  if (nzchar(pkg) && !.pf_under_home(pkg) && file.access(pkg, 2L) == 0L) {
    "package"
  } else {
    "user"
  }
}

# Where the running pf_setup() installs binaries (set for its duration).
.pf_state <- new.env(parent = emptyenv())
.pf_install_bin_dir <- function() .pf_state$install_bin %||% .pf_bin_dir()

#' An explicitly pinned engine binary: \code{options(praatfan.pipe)}, then
#' \code{PRAATFAN_PIPE}.  \code{NULL} when neither is set.  A pin that names a
#' missing file is an error, so a pinned build is never silently replaced by
#' another one.
#' @keywords internal
.pf_pinned_pipe <- function() {
  opt <- getOption("praatfan.pipe")
  if (!is.null(opt) && nzchar(opt)) {
    if (!file.exists(opt)) {
      stop("options(praatfan.pipe) names ", opt, ", which does not exist.",
           call. = FALSE)
    }
    return(opt)
  }
  env <- Sys.getenv("PRAATFAN_PIPE", "")
  if (nzchar(env)) {
    if (!file.exists(env)) {
      stop("PRAATFAN_PIPE names ", env, ", which does not exist.",
           call. = FALSE)
    }
    return(env)
  }
  NULL
}

# HTTPS is tried first (works anonymously for a public repo, and with a
# credential helper for a private one); SSH is the fallback.
.pf_repo_urls <- function(slug) {
  c(paste0("https://github.com/", slug, ".git"),
    paste0("git@github.com:", slug, ".git"))
}

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

#' Install a pipe engine binary.
#'
#' Fetches a pre-built engine binary; compiling is a last resort.  No
#' Python, pip, or venv required.  Total footprint ~7 MB per engine.
#'
#' Three routes, tried in this order by \code{method = "auto"}:
#' \describe{
#'   \item{\code{"binary"}}{Download the binary for this platform from the
#'     engine repository's GitHub Releases.  If the repository is private
#'     and \code{gh} is installed and authenticated, the download is
#'     retried through \code{gh release download}, which carries the
#'     user's token.}
#'   \item{\code{"git"}}{Clone the engine's source repository and build
#'     with \code{cargo}.  Cloning inherits the user's git credentials
#'     (SSH key or credential helper), so this reaches a private
#'     repository without \code{gh}.  Requires a Rust toolchain.}
#'   \item{\code{"source"}}{Build a local source tree with \code{cargo}.}
#' }
#'
#' @param engine  Which engine to install: \code{"open"} (default),
#'   \code{"gpl"}, or \code{"gpl_wasm"} (the GPL engine as WebAssembly: a
#'   download, no binary; runs wherever the \pkg{V8} package does).  See
#'   \code{\link{pf_engine}}.  All can be installed side by side.
#'   (\code{"wasm"} ships with the package: nothing to install.)
#' @param source  For \code{"gpl_wasm"}: a local
#'   \code{praatfan-gpl-wasm-v8.zip} to install instead of downloading one
#'   (it is not checked against any SHA256SUMS).  Otherwise: path to a source tree — either a repository root
#'   (containing \code{rust/Cargo.toml}) or the crate directory itself.
#'   If given, it is built directly and the other routes are skipped.  If
#'   \code{NULL} (default), the \code{"source"} route auto-detects a
#'   checkout relative to the current working directory and the installed
#'   package.
#' @param repo    Git URL for the \code{"git"} route.  Defaults to the
#'   engine's public HTTPS URL with an SSH fallback.
#' @param ref     Version to install: a release tag for the \code{"binary"}
#'   route and for \code{"gpl_wasm"}, a branch or tag for the \code{"git"}
#'   route.  Default \code{NULL}: the tag of this package's own version
#'   (\code{v<packageVersion("praatfan")>}), so the same package always
#'   installs the same engine.  If the engine's repository has no such
#'   release (the GPL engine is released separately), the latest release is
#'   installed instead, with a message.  \code{"latest"} asks for the latest
#'   release (for \code{"git"}: the default branch) outright.
#' @param method  Which install route to take: \code{"auto"} (default), or one
#'   of \code{"binary"}, \code{"git"}, \code{"source"} to force a single route.
#' @param force   Re-install even if already present.
#' @param where   Where to install: \code{"user"} (the caller's data
#'   directory: \code{$XDG_DATA_HOME/praatfan}, default
#'   \code{~/.local/share/praatfan}; \code{\%LOCALAPPDATA\%\\praatfan} on Windows),
#'   \code{"package"} (inside the installed package, shared by every user
#'   of its library; reinstalling the package removes it, so run
#'   \code{pf_setup()} again after an update), or \code{"auto"} (default):
#'   \code{"package"} when the package sits in a writable library outside
#'   the caller's home, otherwise \code{"user"}.  Lookup checks the user
#'   directory first, then the package directory.
#' @export
pf_setup <- function(engine = NULL, source = NULL, repo = NULL, ref = NULL,
                     method = c("auto", "binary", "git", "source"),
                     force = FALSE, where = c("auto", "user", "package")) {
  method <- match.arg(method)
  where <- .pf_resolve_where(match.arg(where))
  install_bin <- if (where == "package") .pf_pkg_bin_dir() else .pf_bin_dir()
  old_bin <- .pf_state$install_bin
  .pf_state$install_bin <- install_bin
  .pf_state$where <- where
  on.exit({
    .pf_state$install_bin <- old_bin
    .pf_state$where <- NULL
  }, add = TRUE)
  # the auto engine may be "wasm" exactly because nothing is installed yet:
  # with no explicit request, install the open binary
  eng <- .pf_engine_of(engine %||% .pf_engine_requested() %||% "open")
  # ref: NULL = this package's version tag, falling back to the latest
  # release; "latest" = the latest release; anything else is used as given.
  # Below, a NULL ref means "latest".
  fallback <- is.null(ref)
  ref <- if (is.null(ref)) .pf_default_ref() else if (identical(ref, "latest")) NULL else ref
  if (eng$name == "wasm") {
    message("The WASM engine ships with the package; nothing to install. ",
            "pf_setup(engine = \"open\") installs the faster native binary.")
    return(invisible(TRUE))
  }
  if (eng$name == "gpl_wasm") {
    return(.pf_install_gpl_wasm(eng, ref = ref, zip = source, force = force,
                                fallback = fallback))
  }

  # Already there?  A shared install looks only at the package directory,
  # so a per-user binary does not stop an admin from installing for all.
  present <- if (where == "package") {
    any(file.exists(file.path(install_bin, c(eng$bin, paste0(eng$bin, ".exe")))))
  } else {
    .pf_is_ready(eng)
  }
  if (!force && present) {
    bin <- tryCatch(.pf_pipe_bin(eng), error = function(e) "")
    message(eng$bin, " already available: ", bin)
    return(invisible(TRUE))
  }

  dir.create(install_bin, showWarnings = FALSE, recursive = TRUE)

  if (!is.null(source)) {
    # Explicit source tree: use it, and let its errors surface directly.
    .pf_build_from_source(.pf_resolve_manifest_dir(source), eng)
  } else {
    routes <- switch(method,
                     auto   = c("binary", "git", "source"),
                     binary = "binary",
                     git    = "git",
                     source = "source")
    failures <- list()
    for (route in routes) {
      err <- tryCatch({
        switch(route,
               binary = .pf_with_ref_fallback(
                 eng, ref, fallback, function(r) .pf_download_binary(eng, r)),
               git    = .pf_with_ref_fallback(
                 eng, ref, fallback, function(r) .pf_clone_and_build(eng, repo, r)),
               source = {
                 found <- .pf_find_source(eng)
                 if (is.null(found)) {
                   stop("no local ", eng$src, " source tree found",
                        call. = FALSE)
                 }
                 .pf_build_from_source(found, eng)
               })
        NULL
      }, error = function(e) conditionMessage(e))

      if (is.null(err)) break
      failures[[route]] <- err
      if (length(routes) > 1L) message("  ", route, ": ", err)
    }

    if (length(failures) == length(routes)) {
      stop("Could not install ", eng$bin, ". Tried:\n",
           paste0("  - ", names(failures), ": ", unlist(failures),
                  collapse = "\n"),
           call. = FALSE)
    }
  }

  if (.pf_is_ready(eng)) {
    message(eng$bin, " ready at ", install_bin)
  } else {
    stop("Installation failed. Check the output above for errors.",
         call. = FALSE)
  }
  invisible(TRUE)
}


#' Remove installed engine binaries.
#'
#' @param sources  Also remove the cached git clones created by
#'   \code{pf_setup(method = "git")}.  Default \code{TRUE}.
#' @export
pf_uninstall <- function(sources = TRUE) {
  if (dir.exists(.pf_bin_dir())) {
    message("Removing: ", .pf_bin_dir())
    unlink(.pf_bin_dir(), recursive = TRUE)
  } else {
    message("Nothing to remove at ", .pf_bin_dir())
  }
  if (dir.exists(dirname(.pf_user_gpl_wasm_dir()))) {
    message("Removing: ", dirname(.pf_user_gpl_wasm_dir()))
    unlink(dirname(.pf_user_gpl_wasm_dir()), recursive = TRUE)
  }
  # the shared, in-package installs, when this account may remove them
  for (d in c(.pf_pkg_bin_dir(), .pf_pkg_gpl_wasm_dir())) {
    if (dir.exists(d)) {
      if (file.access(d, 2L) == 0L) {
        message("Removing: ", d)
        unlink(d, recursive = TRUE)
      } else {
        message("Shared install left in place (not writable here): ", d)
      }
    }
  }
  .pf_wasm_reset("gpl")
  if (sources && dir.exists(.pf_src_dir())) {
    message("Removing: ", .pf_src_dir())
    unlink(.pf_src_dir(), recursive = TRUE)
  }
  remaining <- list.files(.pf_home(), all.files = TRUE, no.. = TRUE)
  if (length(remaining) == 0L && dir.exists(.pf_home())) {
    unlink(.pf_home(), recursive = TRUE)
  }
  invisible(TRUE)
}

# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

#' Platform naming for this machine (GitHub Releases asset names).
#'
#' Asset names are \code{<binary>-<os>-<arch>[.exe]} with Rust-target arch
#' spellings — the shared convention both engine repos publish under.
#'
#' @keywords internal
.pf_platform <- function(eng) {
  os <- tolower(Sys.info()[["sysname"]])
  arch <- Sys.info()[["machine"]]

  suffix <- if (os == "darwin" && arch == "arm64") {
    "macos-aarch64"
  } else if (os == "darwin") {
    "macos-x86_64"
  } else if (os == "linux" && arch == "aarch64") {
    "linux-aarch64"
  } else if (os == "linux") {
    "linux-x86_64"
  } else if (os == "windows" && .pf_windows_is_arm64(arch)) {
    # Native ARM64 first; the x86_64 build runs under Windows' x64 emulation
    # if an engine release carries no ARM64 asset.
    c("windows-aarch64.exe", "windows-x86_64.exe")
  } else if (os == "windows") {
    "windows-x86_64.exe"
  } else {
    stop("Unsupported platform: ", os, " ", arch, call. = FALSE)
  }

  assets <- paste0(eng$bin, "-", suffix)
  list(os = os, arch = arch,
       asset = assets[[1]],
       assets = assets,
       exe = if (os == "windows") paste0(eng$bin, ".exe") else eng$bin)
}

#' Whether this Windows machine has an ARM64 CPU.
#'
#' Checks the OS-reported machine, R's own build architecture, and the
#' processor variables Windows sets (an emulated x64 R still sees ARM64 in
#' one of them).
#'
#' @keywords internal
.pf_windows_is_arm64 <- function(machine) {
  candidates <- c(machine, R.version$arch,
                  Sys.getenv("PROCESSOR_ARCHITECTURE"),
                  Sys.getenv("PROCESSOR_ARCHITEW6432"))
  any(tolower(candidates) %in% c("arm64", "aarch64"))
}


#' Copy a binary into the install directory and make it executable.
#' @keywords internal
.pf_install_file <- function(src, plat) {
  dest <- file.path(.pf_install_bin_dir(), plat$exe)
  if (!file.copy(src, dest, overwrite = TRUE)) {
    stop("could not copy ", src, " to ", dest, call. = FALSE)
  }
  if (plat$os != "windows") Sys.chmod(dest, "0755")
  message("  Installed: ", dest)
  invisible(dest)
}


#' Accept either a repository root or the Rust crate directory.
#' @keywords internal
.pf_resolve_manifest_dir <- function(tree) {
  tree <- normalizePath(tree, mustWork = TRUE)
  found <- .pf_try_manifest_dir(tree)
  if (is.null(found)) {
    stop("No Cargo.toml under ", tree, " or ", file.path(tree, "rust"),
         call. = FALSE)
  }
  found
}


#' Non-throwing variant: manifest dir under `tree`, or NULL.
#' @keywords internal
.pf_try_manifest_dir <- function(tree) {
  if (file.exists(file.path(tree, "rust", "Cargo.toml"))) {
    return(file.path(tree, "rust"))
  }
  if (file.exists(file.path(tree, "Cargo.toml"))) {
    return(tree)
  }
  NULL
}


#' @keywords internal
.pf_find_source <- function(eng) {
  roots <- c(
    normalizePath(".", mustWork = FALSE),
    normalizePath(file.path("..", eng$src), mustWork = FALSE),
    normalizePath(file.path(system.file(package = "praatfan"),
                            "..", "..", ".."),
                  mustWork = FALSE)
  )
  for (root in roots) {
    found <- .pf_try_manifest_dir(root)
    if (!is.null(found)) return(found)
  }
  NULL
}


#' @keywords internal
.pf_git <- function(args) {
  system2("git", args, stdout = "", stderr = "")
}


#' @keywords internal
.pf_git_out <- function(args) {
  out <- suppressWarnings(
    tryCatch(system2("git", args, stdout = TRUE, stderr = FALSE),
             error = function(e) character(0)))
  if (!is.null(attr(out, "status")) && attr(out, "status") != 0L) {
    return("")
  }
  paste(out, collapse = "")
}


#' Clone the engine's source repository with git and build its binary.
#'
#' The clone is cached under \code{<data dir>/src} and updated in place on
#' later calls.  git is used rather than a release download because it picks
#' up the user's own credentials, so a private repository works.
#'
#' @keywords internal
.pf_clone_and_build <- function(eng, repo = NULL, ref = NULL) {
  if (Sys.which("git") == "") {
    stop("git not found on PATH", call. = FALSE)
  }
  if (Sys.which("cargo") == "") {
    stop("cargo (Rust toolchain) not found on PATH. ",
         "Install from https://rustup.rs/", call. = FALSE)
  }

  dir.create(.pf_src_dir(), showWarnings = FALSE, recursive = TRUE)
  dest <- file.path(.pf_src_dir(), eng$src)
  urls <- if (is.null(repo)) .pf_repo_urls(eng$repo) else repo

  # A cached clone of some other remote must not silently satisfy an explicit
  # repo = ...; drop it and clone the requested one instead.
  if (dir.exists(file.path(dest, ".git"))) {
    origin <- .pf_git_out(c("-C", shQuote(dest), "remote", "get-url", "origin"))
    if (!origin %in% urls) {
      message("Cached clone points at ", origin, "; re-cloning.")
      unlink(dest, recursive = TRUE)
    }
  }

  # Update an existing clone in place; fall back to a fresh clone if that
  # fails (e.g. the cached checkout is corrupt or the ref has gone away).
  if (dir.exists(file.path(dest, ".git"))) {
    message("Updating clone: ", dest)
    ok <- .pf_git(c("-C", shQuote(dest), "fetch", "--depth", "1", "--tags",
                    "origin", ref %||% "HEAD")) == 0L
    if (ok) {
      ok <- .pf_git(c("-C", shQuote(dest), "checkout", "--force",
                      "FETCH_HEAD")) == 0L
    }
    if (!ok) {
      message("  Update failed; re-cloning.")
      unlink(dest, recursive = TRUE)
    }
  }

  if (!dir.exists(file.path(dest, ".git"))) {
    cloned <- FALSE
    for (url in urls) {
      message("Cloning ", url,
              if (is.null(ref)) "" else paste0(" (", ref, ")"), " ...")
      args <- c("clone", "--depth", "1")
      if (!is.null(ref)) args <- c(args, "--branch", ref)
      if (.pf_git(c(args, shQuote(url), shQuote(dest))) == 0L) {
        cloned <- TRUE
        break
      }
      unlink(dest, recursive = TRUE)
    }
    if (!cloned) {
      stop("git clone failed for ", paste(urls, collapse = " and "), ". ",
           "For a private repository, check that your git credentials ",
           "(SSH key or credential helper) are set up, or pass an explicit ",
           "repo = \"git@github.com:owner/repo.git\".", call. = FALSE)
    }
  }

  .pf_build_from_source(.pf_resolve_manifest_dir(dest), eng)
}


#' @keywords internal
.pf_build_from_source <- function(source, eng) {
  cargo <- Sys.which("cargo")
  if (cargo == "") {
    stop("cargo (Rust toolchain) not found on PATH.\n",
         "Install from https://rustup.rs/ or provide a pre-built binary.",
         call. = FALSE)
  }

  plat <- .pf_platform(eng)
  source <- normalizePath(source, mustWork = TRUE)
  manifest <- file.path(source, "Cargo.toml")
  message("Building ", eng$bin, " from source: ", source)
  status <- system2(cargo,
                    c("build", "--release", "--features", "pipe",
                      "--bin", eng$bin,
                      "--manifest-path", shQuote(manifest)),
                    stdout = "", stderr = "")
  if (status != 0L) {
    stop("cargo build failed (exit ", status, ")", call. = FALSE)
  }

  built <- file.path(source, "target", "release", plat$exe)
  if (!file.exists(built)) {
    stop("Build succeeded but binary not found at: ", built, call. = FALSE)
  }
  .pf_install_file(built, plat)
}


#' Download a pre-built binary from the engine's GitHub Releases.
#'
#' The binary is checked against the release's \code{SHA256SUMS} when the
#' release has one (see \code{.pf_verify_sha256}).
#'
#' @param ref  Release tag to pull from; \code{NULL} uses the latest release
#'   (\code{pf_setup()} passes the package's version tag by default).
#' @keywords internal
.pf_download_binary <- function(eng, ref = NULL) {
  plat <- .pf_platform(eng)

  message("Downloading ", eng$bin, " for ", plat$os, "/", plat$arch,
          if (is.null(ref)) "" else paste0(" (", ref, ")"), "...")

  tmp <- tempfile()
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  dir.create(tmp)

  # Candidate assets in order of preference (e.g. native ARM64, then x86_64).
  src <- NULL
  for (name in plat$assets) {
    src <- .pf_release_asset(eng, ref, name, tmp)
    if (!is.null(src)) break
    if (name != plat$assets[[length(plat$assets)]]) {
      message("  ", name, " not available; trying the next build.")
    }
  }

  if (is.null(src)) {
    stop("could not download ", paste(plat$assets, collapse = " or "),
         " from ", eng$repo,
         " (a private repository needs an authenticated `gh`, or use ",
         "method = \"git\")", call. = FALSE)
  }

  .pf_verify_sha256(src, name, .pf_release_asset(eng, ref, "SHA256SUMS", tmp))
  .pf_install_file(src, plat)
}


#' Install the GPL engine's WASM build.
#'
#' Downloads \code{praatfan-gpl-wasm-v8.zip} from the GPL engine's release
#' (\code{ref}, or the latest), checks it against that release's
#' SHA256SUMS (\code{.pf_verify_sha256}), unpacks it, and test-loads it in
#' V8 before replacing any previous install.  \code{zip} installs a local
#' file instead (offline; not checked).
#' @keywords internal
.pf_install_gpl_wasm <- function(eng, ref = NULL, zip = NULL, force = FALSE,
                                 fallback = FALSE) {
  why <- .pf_wasm_unavailable("open")
  if (!is.null(why) && grepl("V8", why)) stop("praatfan: ", why, call. = FALSE)
  shared <- identical(.pf_state$where, "package")
  present <- if (shared) {
    file.exists(file.path(.pf_pkg_gpl_wasm_dir(), "praatfan_gpl_bg.wasm"))
  } else {
    .pf_is_ready(eng)
  }
  if (!force && is.null(zip) && present) {
    message("The GPL WASM engine is already installed: ", .pf_gpl_wasm_dir())
    return(invisible(TRUE))
  }
  tmp <- tempfile()
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)

  if (is.null(zip)) {
    message("Downloading ", eng$asset, " from ", eng$repo,
            if (is.null(ref)) "" else paste0(" (", ref, ")"), "...")
    zip <- .pf_release_asset(eng, ref, eng$asset, tmp)
    if (is.null(zip) && fallback && !is.null(ref)) {
      .pf_note_ref_fallback(eng, ref)
      ref <- NULL
      zip <- .pf_release_asset(eng, ref, eng$asset, tmp)
    }
    if (is.null(zip)) {
      stop("could not download ", eng$asset, " from ", eng$repo,
           if (is.null(ref)) " (latest release)" else paste0(" (", ref, ")"),
           call. = FALSE)
    }
    .pf_verify_sha256(zip, eng$asset,
                      .pf_release_asset(eng, ref, "SHA256SUMS", tmp))
  } else {
    zip <- normalizePath(zip, mustWork = TRUE)
    message("Installing ", basename(zip), " from a local file (not checked).")
  }

  unpacked <- file.path(tmp, "unpacked")
  utils::unzip(zip, exdir = unpacked, junkpaths = TRUE)
  need <- c("praatfan_gpl.js", "praatfan_gpl_bg.wasm", "LICENSE")
  missing <- need[!file.exists(file.path(unpacked, need))]
  if (length(missing)) {
    stop(basename(zip), " lacks ", paste(missing, collapse = ", "),
         call. = FALSE)
  }
  # it must load and answer before it replaces anything
  version <- tryCatch({
    ctx <- .pf_wasm_load(file.path(unpacked, "praatfan_gpl.js"),
                         file.path(unpacked, "praatfan_gpl_bg.wasm"))
    ctx$eval("wasm_bindgen.version()")
  }, error = function(e) {
    stop("the GPL WASM bundle does not load: ", conditionMessage(e),
         call. = FALSE)
  })

  dest <- if (shared) .pf_pkg_gpl_wasm_dir() else .pf_user_gpl_wasm_dir()
  unlink(dest, recursive = TRUE)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  files <- list.files(unpacked, full.names = TRUE)
  if (!all(file.copy(files, dest, overwrite = TRUE))) {
    stop("could not copy the GPL WASM bundle to ", dest, call. = FALSE)
  }
  .pf_wasm_reset("gpl")
  message("GPL WASM engine ", version, " installed at ", dest,
          " (GPL-3.0; see its LICENSE).")
  invisible(TRUE)
}


#' The release tag of this package's own version, e.g. "v0.2.0".
#' @keywords internal
.pf_default_ref <- function() {
  paste0("v", as.character(utils::packageVersion("praatfan")))
}

#' Where one asset of a release is downloaded from; `ref = NULL` is the
#' latest release.
#' @keywords internal
.pf_release_url <- function(repo, ref, name) {
  if (is.null(ref)) {
    paste0("https://github.com/", repo, "/releases/latest/download/", name)
  } else {
    paste0("https://github.com/", repo, "/releases/download/", ref, "/", name)
  }
}

.pf_note_ref_fallback <- function(eng, ref) {
  message("  ", eng$repo, " has no release ", ref,
          " for this platform; installing its latest release instead. ",
          "Pass ref = to choose a version.")
}

#' Run an install route at `ref`; when that was the package's default tag
#' and it fails, run it again for the latest release, saying so.
#' @keywords internal
.pf_with_ref_fallback <- function(eng, ref, fallback, route) {
  if (!fallback || is.null(ref)) return(route(ref))
  tryCatch(route(ref), error = function(e) {
    .pf_note_ref_fallback(eng, ref)
    route(NULL)
  })
}

#' Download one asset of a release into `dir`; its path, or NULL.
#'
#' Tries a direct download first.  A private repository serves 404 to an
#' unauthenticated download; gh carries the user's token, so it is the
#' fallback when available.
#' @keywords internal
.pf_release_asset <- function(eng, ref, name, dir) {
  dest <- file.path(dir, name)
  url <- .pf_release_url(eng$repo, ref, name)
  got <- tryCatch({
    suppressWarnings(
      utils::download.file(url, dest, mode = "wb", quiet = TRUE))
    file.exists(dest) && file.size(dest) > 0L
  }, error = function(e) FALSE)
  if (!got && Sys.which("gh") != "") {
    unlink(dest)
    status <- suppressWarnings(system2(
      "gh", c("release", "download", ref, "--repo", eng$repo,
              "--pattern", shQuote(name), "--dir", shQuote(dir), "--clobber"),
      stdout = FALSE, stderr = FALSE))
    got <- identical(status, 0L) && file.exists(dest)
  }
  if (got) dest else NULL
}


#' Check a downloaded asset against the release's SHA256SUMS.
#'
#' A self-consistency check, not an authenticity check: SHA256SUMS comes
#' from the same release (same origin, same credentials) as the asset, so it
#' catches corrupt, truncated or mismatched downloads, but not a release
#' whose assets were replaced together.
#'
#' \code{sums} is the downloaded SHA256SUMS (\code{sha256sum} format: hash,
#' two spaces or " *", file name), or NULL when the release has none --
#' releases made before checksums were published -- in which case the asset
#' is installed with a note.  A release that has the file must list the
#' asset with a matching hash; anything else is an error.
#' @keywords internal
.pf_verify_sha256 <- function(path, name, sums) {
  if (is.null(sums)) {
    message("  This release publishes no SHA256SUMS; ", name,
            " was not checked.")
    return(invisible(FALSE))
  }
  lines <- readLines(sums, warn = FALSE)
  m <- regmatches(lines, regexec("^([0-9a-fA-F]{64}) [ *](.+)$", lines))
  m <- m[lengths(m) == 3L]
  want <- tolower(vapply(m, `[[`, "", 2L))[vapply(m, `[[`, "", 3L) == name]
  if (length(want) != 1L) {
    stop("SHA256SUMS of this release does not list ", name,
         "; refusing to install it", call. = FALSE)
  }
  # openssl reads the connection to the end and closes it
  got <- as.vector(as.character(openssl::sha256(file(path))))
  if (!identical(got, want)) {
    stop("checksum mismatch for ", name, ": expected ", want, ", got ", got,
         ". The download is corrupt or incomplete, or the release's assets ",
         "are inconsistent; try again, and report it if it persists.",
         call. = FALSE)
  }
  message("  ", name, " matches the release's SHA256SUMS.")
  invisible(TRUE)
}


.pf_is_ready <- function(eng = .pf_engine_of()) {
  if (!is.null(eng$wasm)) return(is.null(.pf_wasm_unavailable(eng$wasm)))
  if (!is.null(.pf_pinned_pipe())) return(TRUE)   # errors on a missing pin
  !is.null(.pf_find_installed_bin(eng)) || Sys.which(eng$bin) != ""
}

#' The installed binary of an engine: user directory, then package
#' directory.  \code{NULL} when neither has it.
#' @keywords internal
.pf_find_installed_bin <- function(eng) {
  found <- character()
  for (d in .pf_bin_dirs()) {
    candidate <- file.path(d, eng$bin)
    if (file.exists(candidate)) {
      found <- c(found, candidate)
    } else if (file.exists(paste0(candidate, ".exe"))) {
      found <- c(found, paste0(candidate, ".exe"))
    }
  }
  if (length(found) == 0L) return(NULL)
  if (length(found) > 1L) .pf_check_shadowing(eng, found)
  found[[1]]
}

#' Warn once when a per-user binary shadows a shared one of another version
#' (the per-user directory wins the lookup, so a stale copy there would hide
#' a newer shared install).
#' @keywords internal
.pf_check_shadowing <- function(eng, paths) {
  key <- paste("shadow", paste(paths, collapse = "|"))
  if (isTRUE(.pf_version_warned[[key]])) return(invisible())
  assign(key, TRUE, envir = .pf_version_warned)
  ver <- vapply(paths, function(p) {
    out <- tryCatch(suppressWarnings(system2(p, "--version", stdout = TRUE,
                                             stderr = FALSE)),
                    error = function(e) character())
    if (length(out)) out[[1]] else NA_character_
  }, character(1))
  if (!anyNA(ver) && !identical(ver[[1]], ver[[2]])) {
    warning("praatfan: ", paths[[1]], " (", ver[[1]], ") is used, and it ",
            "shadows the shared ", paths[[2]], " (", ver[[2]], "). ",
            "Delete the per-user copy to use the shared one, or update it ",
            "with pf_setup(where = \"user\", force = TRUE).",
            call. = FALSE)
  }
  invisible()
}

#' Ensure the engine binary is available, bootstrapping it if needed.
#'
#' On first use after `install_github`, the binary is fetched automatically
#' (the standard R pattern for packages wrapping a native tool — the GitHub
#' tarball that `install_github` installs contains no binaries).  Disable
#' with `options(praatfan.auto_setup = FALSE)` for a hard error instead.
#'
#' @keywords internal
.pf_ensure_ready <- function(eng = .pf_engine_of()) {
  if (.pf_is_ready(eng)) return(invisible(TRUE))
  if (startsWith(eng$name, "gpl")) {
    # GPL-licensed: installed only when asked for, never as a side effect
    stop("The GPL engine is not installed. Install it once with ",
         "pf_setup(engine = \"", eng$name, "\").", call. = FALSE)
  }
  if (isFALSE(getOption("praatfan.auto_setup", TRUE))) {
    stop(eng$bin, " not installed. Run pf_setup(engine = \"", eng$name,
         "\") first.", call. = FALSE)
  }
  message(eng$bin, " not found; installing it now. ",
          "(Disable with options(praatfan.auto_setup = FALSE).)")
  pf_setup(engine = eng$name)
}
