import numpy as np
import pytest
from scipy import ndimage as ndi

from synthetic import make, match


@pytest.fixture(scope="session")
def record(tmp_path_factory):
    from groovescan.align import align
    from groovescan.render import render
    work = tmp_path_factory.mktemp("record")
    s = make(work)
    render(work, work / "sound", mosaics=align(work))
    return work, s


def test_recovers_the_known_sound(record):
    work, s = record
    z = np.load(work / "sound.npz")
    q, seconds = match(z["y"], float(z["fs"]), s)
    print(f"coherence {q:.3f} over {seconds:.1f} s")
    assert seconds > 60
    assert q > .8


def test_writes_every_file(record):
    work, _ = record
    for f in ("align.npz", "mosaic.npy", "weight.npy", "sound.wav", "sound_raw.wav", "sound.npz"):
        assert (work / f).stat().st_size > 0


def test_gaussians_match_scipy():
    from groovescan import native
    m = np.random.default_rng(1).standard_normal((700, 300)).astype("f")
    for sq, sr in ((1.5, .7), (9, 4)):
        np.testing.assert_allclose(native.gauss2(m, sq, sr), ndi.gaussian_filter(m, (sq, sr), mode=("wrap", "nearest")), atol=1e-5)


def test_phase_correlation_finds_a_known_shift():
    from groovescan import native
    m = ndi.gaussian_filter(np.random.default_rng(2).standard_normal((200, 200)).astype("f"), 1)
    a, b = m[20:148, 20:148].copy(), m[25:153, 17:145].copy()
    w = np.hanning(128).astype("f")
    r = native.paircorr(a, b, w, h2=24, sr=10)
    assert np.unravel_index(r.argmax(), r.shape) == (24 + 5, 10 - 3)


def test_finds_the_pause_between_two_songs():
    from groovescan.songs import find_pauses, split
    rows, cols, pitch = 7200, 600, 9.
    turn = np.arange(rows)[:, None] / rows
    sway = 8 * np.sin(2 * np.pi * turn)
    r = np.arange(cols)[None] - sway - pitch * turn  # a spiral that sways with the record
    pause = abs(r - 300) < 9
    m = np.where(pause, 0, np.cos(2 * np.pi * r / pitch)) + .2 * np.random.default_rng(3).standard_normal((rows, cols))
    found = find_pauses(m.astype("f"))
    assert len(found) == 1
    assert abs(found[0] - (300 + sway + pitch * turn)[:, 0]).max() < 7
    assert len(split(rows, cols, found)) == 2
    whole = np.cos(2 * np.pi * r / pitch) + .2 * np.random.default_rng(3).standard_normal((rows, cols))
    assert find_pauses(whole.astype("f")) == []


def test_a_piece_without_grooves_is_an_error_not_a_crash():
    from groovescan.tracks import contrast_norm, find_tracks
    for seed in range(3):
        m = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal((12000, 60)), (3, 1.5)).astype("f") * 160
        w = np.ones_like(m)
        with pytest.raises(ValueError):
            find_tracks(contrast_norm(m, w), w)
