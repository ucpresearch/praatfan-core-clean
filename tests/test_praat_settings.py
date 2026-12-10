"""Praat settings added in 0.1.18-rc3 (docs/pipe-params-0119.md) through the
unified Python API, on every open backend that is installed: max number of
formants in halves, intensity subtract mean, pitch max candidates and very
accurate. Defaults must not move."""
import numpy as np
import pytest

import praatfan
from praatfan import Sound, call, set_backend, get_available_backends

FIXTURE = "tests/fixtures/one_two_three_four_five.wav"
OPEN = [b for b in ("praatfan", "praatfan_rust", "praatfan_wasm")
        if b in get_available_backends()]


@pytest.fixture(params=OPEN)
def snd(request):
    prev = praatfan.get_backend()
    set_backend(request.param)
    try:
        yield Sound(FIXTURE)
    finally:
        set_backend(prev)


def _same(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def test_half_formants(snd):
    f5 = snd.to_formant_burg(max_number_of_formants=5)
    f55 = snd.to_formant_burg(max_number_of_formants=5.5)
    assert f55.n_frames == f5.n_frames
    assert not _same(f55.formant_values(1), f5.formant_values(1))
    via_call = call(snd, "To Formant (burg)", 0, 5.5, 5500, 0.025, 50)
    assert _same(via_call.formant_values(1), f55.formant_values(1))


def test_half_formants_validated(snd):
    with pytest.raises((ValueError, NotImplementedError)):
        snd.to_formant_burg(max_number_of_formants=5.25)


def test_subtract_mean(snd):
    on = snd.to_intensity()
    assert _same(snd.to_intensity(subtract_mean=True).values(), on.values())
    off = snd.to_intensity(subtract_mean=False)
    assert not _same(off.values(), on.values())
    assert _same(call(snd, "To Intensity", 100, 0, "no").values(), off.values())


def test_pitch_settings(snd):
    plain = snd.to_pitch_ac()
    va = snd.to_pitch_ac(very_accurate=True)
    assert va.n_frames < plain.n_frames          # 6/floor window, frames placed for it
    # CC accepts very_accurate and ignores it
    assert _same(snd.to_pitch_cc(very_accurate=True).values(), snd.to_pitch_cc().values())
    # Praat keeps at least floor(ceiling / floor) candidates: 2 means 8 here
    assert _same(snd.to_pitch_ac(max_candidates=2).values(),
                 snd.to_pitch_ac(max_candidates=8).values())
    with pytest.raises(ValueError):
        snd.to_pitch_ac(max_candidates=1)


def test_backends_agree():
    if len(OPEN) < 2:
        pytest.skip("one open backend")
    prev = praatfan.get_backend()
    out = {}
    try:
        for b in OPEN:
            set_backend(b)
            s = Sound(FIXTURE)
            out[b] = (s.to_pitch_ac(very_accurate=True, max_candidates=5).values(),
                      s.to_intensity(subtract_mean=False).values(),
                      s.to_formant_burg(max_number_of_formants=5.5).formant_values(2))
    finally:
        set_backend(prev)
    ref = out[OPEN[0]]
    for b in OPEN[1:]:
        for x, y in zip(ref, out[b]):
            x, y = np.asarray(x, float), np.asarray(y, float)
            assert np.array_equal(np.isnan(x), np.isnan(y))
            assert np.allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=0, atol=1e-8)
