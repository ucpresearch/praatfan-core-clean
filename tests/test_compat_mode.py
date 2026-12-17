"""compat = "praat" through the unified Python API (docs/pipe-compat.md).

On every open backend that is installed: "default" and an unset mode give
the same values as before; "praat" changes them, by argument, by
set_compat(), by set_backend(..., compat=) and by PRAATFAN_COMPAT; the
open backends agree with each other in compat mode."""
import numpy as np
import pytest

import praatfan
from praatfan import Sound, get_available_backends, set_backend, set_compat

FIXTURE = "tests/fixtures/one_two_three_four_five.wav"
OPEN = [b for b in ("praatfan", "praatfan_rust", "praatfan_wasm")
        if b in get_available_backends()]


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("PRAATFAN_COMPAT", raising=False)
    prev = praatfan.get_backend()
    yield
    set_compat(None)
    set_backend(prev)


def _all(snd, **kw):
    """Every compat-aware analysis, as arrays (unvoiced F0 as nan)."""
    return [
        snd.to_pitch_ac(**kw).values(),
        snd.to_pitch_cc(**kw).values(),
        snd.to_formant_burg(**kw).formant_values(1),
        snd.to_formant_burg_multi([5000.0, 5500.0], **kw)[1].formant_values(2),
        np.asarray(snd.to_intensity(**kw).values(), float),
        np.asarray(snd.to_harmonicity_ac(**kw).values(), float),
        np.asarray(snd.to_harmonicity_cc(**kw).values(), float),
    ]


def _same(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


@pytest.mark.parametrize("backend", OPEN)
def test_default_is_unchanged_and_praat_differs(backend):
    set_backend(backend)
    snd = Sound(FIXTURE)
    plain = _all(snd)
    dflt = _all(snd, compat="default")
    praat = _all(snd, compat="praat")
    for i, (a, b, c) in enumerate(zip(plain, dflt, praat)):
        assert _same(a, b), i
        assert not _same(a, c), i


@pytest.mark.parametrize("backend", OPEN)
def test_session_settings(backend, monkeypatch):
    set_backend(backend)
    snd = Sound(FIXTURE)
    want = snd.to_intensity(compat="praat").values()
    set_compat("praat")
    assert praatfan.get_compat() == "praat"
    assert _same(snd.to_intensity().values(), want)
    # an explicit argument wins over the session
    assert not _same(snd.to_intensity(compat="default").values(), want)
    set_compat(None)
    set_backend(backend, compat="praat")
    assert _same(snd.to_intensity().values(), want)
    set_compat(None)
    monkeypatch.setenv("PRAATFAN_COMPAT", "praat")
    assert _same(snd.to_intensity().values(), want)


def test_unknown_value_is_refused():
    with pytest.raises(ValueError):
        set_compat("parselmouth")
    snd = Sound(FIXTURE)
    with pytest.raises(ValueError):
        snd.to_intensity(compat="exact")


@pytest.mark.skipif(len(OPEN) < 2, reason="needs two open backends")
def test_open_backends_agree_in_compat():
    results = {}
    for b in OPEN:
        set_backend(b)
        results[b] = _all(Sound(FIXTURE), compat="praat")
    ref = results[OPEN[0]]
    for b in OPEN[1:]:
        for i, (a, c) in enumerate(zip(ref, results[b])):
            a, c = np.asarray(a, float), np.asarray(c, float)
            assert a.shape == c.shape, (b, i)
            assert np.array_equal(np.isfinite(a), np.isfinite(c)), (b, i)
            ok = np.isfinite(a)
            assert np.max(np.abs(a[ok] - c[ok]), initial=0.0) < 1e-4, (b, i)


def test_set_backend_checks_compat_before_switching():
    before = praatfan.get_backend()
    other = next((b for b in get_available_backends() if b != before), before)
    with pytest.raises(ValueError):
        set_backend(other, compat="Praat")
    assert praatfan.get_backend() == before


def test_simple_toml_parser_matches_whole_keys(tmp_path):
    from praatfan.selector import _simple_toml_parse
    p = tmp_path / "praatfan.toml"
    p.write_text('compat_note = "x"\ncompatibility = "y"\n')
    assert _simple_toml_parse(p, "compat") is None
    p.write_text('compat_note = "x"\ncompat = "praat"\n')
    assert _simple_toml_parse(p, "compat") == "praat"


def test_referenced_methods_warn_that_compat_does_not_apply():
    snd = Sound(FIXTURE)
    with pytest.warns(praatfan.CompatIgnoredWarning):
        snd.to_pitch_ac_referenced(compat="praat")
    set_compat("praat")
    with pytest.warns(praatfan.CompatIgnoredWarning):
        snd.to_harmonicity_cc_referenced()
    set_compat(None)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", praatfan.CompatIgnoredWarning)
        snd.to_pitch_cc_referenced()


def test_to_pitch_alias_takes_praat_settings():
    snd = Sound(FIXTURE)
    a = snd.to_pitch(max_candidates=4, very_accurate=True).values()
    b = snd.to_pitch_ac(max_candidates=4, very_accurate=True).values()
    assert _same(a, b)


MP3 = "r-package/tests/testthat/one_two_three_four_five.mp3"


def _decoders():
    """Can this environment keep an MP3's encoder delay?"""
    from praatfan import _wasm
    try:
        import praatfan_rust
        praatfan_rust.Sound(MP3, gapless=False)
        return True
    except (ImportError, TypeError):
        return _wasm.unavailable_reason() is None


@pytest.mark.skipif(not _decoders(), reason="no decoder that keeps the MP3 delay")
@pytest.mark.parametrize("backend", OPEN)
def test_gapless_and_compat_mp3_windows(backend):
    set_backend(backend)
    trimmed = Sound(MP3).values
    kept = Sound(MP3, gapless=False).values
    praat = Sound(MP3, gapless="praat").values
    assert len(kept) == len(trimmed) + 1152
    # Praat's window for this LAME-tagged file: from 49 to one frame early
    assert _same(praat, kept[49:-576])
    assert _same(Sound(MP3, gapless=True).values, trimmed)
    set_compat("praat")
    assert _same(Sound(MP3).values, praat)
    assert _same(Sound(MP3, gapless=True).values, trimmed)
    assert _same(Sound(MP3, gapless=False).values, kept)
    # WAV is unaffected
    assert _same(Sound(FIXTURE).values, Sound(FIXTURE, gapless="praat").values)


def test_gapless_value_is_checked():
    with pytest.raises(ValueError, match="gapless"):
        Sound(MP3, gapless="parselmouth")


@pytest.mark.skipif(not _decoders() or len(OPEN) < 2, reason="needs two open backends")
@pytest.mark.parametrize("gapless", [False, "praat"])
def test_mp3_samples_agree_across_backends(gapless):
    got = []
    for b in OPEN:
        set_backend(b)
        got.append(np.asarray(Sound(MP3, gapless=gapless).values, float))
    for g in got[1:]:
        assert g.shape == got[0].shape
        assert np.max(np.abs(g - got[0])) < 1e-6


@pytest.mark.skipif(not _decoders(), reason="no decoder that keeps the MP3 delay")
def test_praat_mp3_window_matches_parselmouth():
    parselmouth = pytest.importorskip("parselmouth")
    want = parselmouth.Sound(MP3).values[0]
    set_backend(OPEN[0])
    got = np.asarray(Sound(MP3, gapless="praat").values, float).ravel()
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) < 5e-6


F16 = "tests/fixtures/one_two_three_four_five_16k.wav"


def _median_diff(ours, praat):
    ours, praat = np.asarray(ours, float), np.asarray(praat, float)
    assert ours.shape == praat.shape
    ok = np.isfinite(ours) & np.isfinite(praat)
    return float(np.median(np.abs(ours[ok] - praat[ok])))


@pytest.mark.parametrize("backend", OPEN)
def test_compat_windows_that_are_not_whole_samples(backend):
    """Settings whose window is a fraction of a sample long, against Praat:
    formant floor(n), pitch AC 2 floor(n / 2), intensity the exact duration.
    A rounded window gave 0.3 Hz, 6e-3 Hz and 5e-4 dB here."""
    parselmouth = pytest.importorskip("parselmouth")
    from parselmouth.praat import call
    set_backend(backend)
    snd, ref = Sound(F16), parselmouth.Sound(F16)

    # 2 x 0.02 s at 8888 Hz = 355.52 samples
    f = call(ref, "To Formant (burg)", 0, 5, 4444, 0.02, 50)
    want = [call(f, "Get value at time", 1, call(f, "Get time from frame number", i),
                 "Hertz", "Linear") for i in range(1, call(f, "Get number of frames") + 1)]
    got = snd.to_formant_burg(0.0, 5, 4444.0, 0.02, 50.0, compat="praat").formant_values(1)
    assert _median_diff(got, want) < 1e-3

    # 3 / 77 s at 16 kHz = 623.38 samples
    want = call(ref, "To Pitch (ac)", 0, 77, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14,
                600).selected_array["frequency"]
    want = np.where(want == 0, np.nan, want)
    got = snd.to_pitch_ac(0.0, 77.0, 600.0, compat="praat").values()
    assert _median_diff(got, want) < 1e-3

    # 6.4 / 75 s at 16 kHz = 1365.33 samples
    want = call(ref, "To Intensity", 75, 0, "yes").values[0]
    got = snd.to_intensity(75.0, 0.0, compat="praat").values()
    assert _median_diff(got, want) < 1e-6


@pytest.mark.parametrize("backend", OPEN)
def test_harmonicity_cc_with_a_floor_above_the_ceiling(backend):
    """A min_pitch above the 600 Hz CC ceiling leaves no lag to search:
    every frame is undefined, not a crash (the Rust engine used to panic)."""
    set_backend(backend)
    values = np.asarray(Sound(F16).to_harmonicity_cc(0.01, 700.0, 0.1, 1.0).values(), float)
    assert len(values) > 0
    assert np.all(values[np.isfinite(values)] == -200.0)


def test_user_config_supplies_keys_the_local_one_lacks(tmp_path, monkeypatch):
    from praatfan.selector import _read_config_file
    home = tmp_path / "home"
    (home / ".praatfan").mkdir(parents=True)
    (home / ".praatfan" / "config.toml").write_text('compat = "praat"\nbackend = "praatfan"\n')
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.chdir(work)
    assert _read_config_file("compat") == "praat"
    (work / "praatfan.toml").write_text('backend = "praatfan_rust"\n')
    assert _read_config_file("compat") == "praat"
    assert _read_config_file("backend") == "praatfan_rust"
    (work / "praatfan.toml").write_text('compat = "default"\n')
    assert _read_config_file("compat") == "default"
    assert _read_config_file("backend") == "praatfan"


@pytest.mark.parametrize("backend", OPEN)
def test_compat_formant_when_the_ceiling_is_the_sample_rate(backend):
    """A ceiling equal to the sample rate resamples by exactly two, where
    Praat does not interpolate: it widens the spectrum
    (scripts/cleanroom/resample_doubling/). Interpolating there gave formant
    errors of tens of Hz against Praat."""
    parselmouth = pytest.importorskip("parselmouth")
    from parselmouth.praat import call
    set_backend(backend)
    sr = float(parselmouth.Sound(F16).sampling_frequency)
    f = call(parselmouth.Sound(F16), "To Formant (burg)", 0, 5, sr, 0.025, 50)
    want = [call(f, "Get value at time", 1, call(f, "Get time from frame number", i),
                 "Hertz", "Linear") for i in range(1, call(f, "Get number of frames") + 1)]
    got = Sound(F16).to_formant_burg(0.0, 5, sr, 0.025, 50.0, compat="praat").formant_values(1)
    assert len(got) == len(want)
    assert _median_diff(got, want) < 1e-3


def test_compat_resampler_matches_praat():
    """Sample for sample, at a ratio that interpolates and at exactly two."""
    parselmouth = pytest.importorskip("parselmouth")
    from parselmouth.praat import call
    from praatfan.formant import _resample
    x = np.random.default_rng(5).standard_normal(30001) * 0.1
    for old, new in ((16000.0, 11000.0), (8000.0, 11000.0), (8000.0, 16000.0)):
        want = call(parselmouth.Sound(x, old), "Resample", new, 50).values[0]
        got = _resample(x, old, new, compat=True)
        assert len(got) == len(want)
        assert np.max(np.abs(got - want)) < 1e-13, (old, new)


@pytest.mark.parametrize("backend", OPEN)
def test_compat_band_energy_matches_praat(backend):
    """compat counts the bins at a band's ends in part, as Praat does
    (scripts/compat/edge_cases.py); the default counts whole bins."""
    parselmouth = pytest.importorskip("parselmouth")
    rng = np.random.default_rng(5)
    x = 0.1 * rng.standard_normal(4000)
    theirs = parselmouth.Sound(x, 16000.0).to_spectrum(fast=False)
    set_backend(backend)
    snd = Sound(x, 16000.0)
    ours = snd.to_spectrum(fast=False)
    for f1, f2 in ((100.3, 1234.5), (500.0, 501.0), (0.0, 37.1), (7990.0, 9000.0)):
        ref = theirs.get_band_energy(f1, f2)
        assert ours.get_band_energy(f1, f2, compat="praat") == pytest.approx(ref, rel=1e-11)
        assert ours.get_band_energy(f1, f2) != pytest.approx(ref, rel=1e-3)
    assert ours.get_band_energy(0.0, 0.0, compat="praat") == pytest.approx(
        ours.get_band_energy(0.0, 0.0), rel=1e-12)
    times = np.array([0.05, 0.1, 0.2])
    plain = snd.get_band_energy_at_times(times, 100.3, 1234.5)
    praat = snd.get_band_energy_at_times(times, 100.3, 1234.5, compat="praat")
    assert np.all(praat < plain)
    set_compat("praat")
    try:
        assert np.array_equal(snd.get_band_energy_at_times(times, 100.3, 1234.5), praat)
    finally:
        set_compat("default")
