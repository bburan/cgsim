'''
Vowel-in-noise stimuli (Hillenbrand corpus, Jin & Liu 2014 format).

Needs the corpus (CGSIM_HILLENBRAND or CGSIM_ROOT); skipped otherwise.
'''
import numpy as np
import pytest
from scipy import signal

from cgsim.stimuli.common import rms_to_level
from cgsim.stimuli.speech import VOWELS, HillenbrandCorpus, VowelInNoise, default_corpus_dir


def _corpus_dir():
    try:
        d = default_corpus_dir()
    except RuntimeError:
        return None
    return d if (d / 'timedata.dat').exists() else None


pytestmark = pytest.mark.skipif(_corpus_dir() is None, reason='Hillenbrand corpus not available')


@pytest.fixture(scope='module')
def task():
    return VowelInNoise()


def test_corpus_inventory():
    c = HillenbrandCorpus()
    assert len(c.names) == 1668
    assert len(c.talkers('m')) == 45 and len(c.talkers('w')) == 48
    assert {n[3:5] for n in c.names} == set(VOWELS)


def test_nucleus_window_inside_when_long_enough():
    c = HillenbrandCorpus()
    for name in c.names[::25]:
        info = c.nucleus_info(name, 0.17)
        w0, w1 = info['window']
        assert w1 - w0 == pytest.approx(0.17)
        s, e = info['nucleus']
        if e - s >= 0.17:
            assert info['inside']


def test_levels_and_timing(task):
    i0, i1 = (np.array(task.analysis_window()) * task.fs).round().astype(int)
    q = task.stimulus('w12ae')
    assert q.size == int(round(task.masker_duration * task.fs))
    assert rms_to_level(q[i0:i1]) == pytest.approx(task.quiet_level, abs=0.01)
    assert np.all(q[:i0] == 0) and np.all(q[i1:] == 0)
    for snr in (-15, 0):
        s = task.stimulus('w12ae', snr, 0)
        v = task.vowel('w12ae') * 10 ** ((task.level + snr - 93.9794) / 20)
        noise = s.copy()
        noise[i0:i1] -= v
        assert rms_to_level(s[i0:i1] - noise[i0:i1]) == pytest.approx(task.level + snr, abs=0.01)
        # Masker level over its plateau, averaged over tokens (each token is unit RMS overall).
        assert rms_to_level(noise[i0:i1]) == pytest.approx(task.level, abs=1.0)


def test_masker_fresh_and_reproducible(task):
    a = task.stimulus('w12ae', -6, 0)
    b = task.stimulus('w12ae', -6, 0)
    c = task.stimulus('w12ae', -6, 1)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_masker_follows_corpus_spectrum(task):
    rng = np.random.default_rng(0)
    n = int(task.fs)
    x = np.mean([signal.welch(task.masker.generate(n, task.fs, rng), task.fs, nperseg=4096)[1]
                 for _ in range(4)], axis=0)
    f = signal.welch(np.zeros(n), task.fs, nperseg=4096)[0]
    target = task.masker.magnitude(f) ** 2
    band = (f > 200) & (f < 6000)
    ratio_db = 10 * np.log10(x[band] / target[band])
    ratio_db -= np.median(ratio_db)
    assert np.percentile(np.abs(ratio_db), 90) < 2.0
    assert x[f > 9000].sum() < 1e-6 * x.sum()


def test_jin_liu_spectrum_and_band_cap():
    from cgsim.stimuli.speech import JIN_LIU_2019_LTSS
    t = VowelInNoise(masker={'type': 'ssn', 'spectrum': 'jin_liu_2019'}, lowpass=6100)
    assert t.masker.fmax == 6100
    pts = np.array(JIN_LIU_2019_LTSS, float)
    m = 20 * np.log10(t.masker.magnitude(pts[:, 0]))
    assert np.allclose(m - m[3], pts[:, 1] - pts[3, 1], atol=1e-6)      # re 1 kHz
    assert t.masker.magnitude(np.array([7000.0]))[0] == 0
    # Generated masker: no energy above the cap; vowel and masker levels hold within the band.
    rng = np.random.default_rng(0)
    f, p = signal.welch(t.masker.generate(int(t.fs), t.fs, rng), t.fs, nperseg=4096)
    assert p[f > 6300].sum() < 1e-6 * p.sum()
    i0, i1 = (np.array(t.analysis_window()) * t.fs).round().astype(int)
    q = t.stimulus('w12iy')
    assert rms_to_level(q[i0:i1]) == pytest.approx(70.0, abs=0.01)
    f, p = signal.welch(q[i0:i1], t.fs, nperseg=4096)
    assert p[f > 7000].sum() < 1e-4 * p.sum()


def test_spectrum_slope_extrapolation():
    from cgsim.stimuli.speech import SpeechShapedNoise
    s = SpeechShapedNoise('jin_liu_2019', extrapolate='slope', fmax=8000)
    db = 20 * np.log10(s.magnitude(np.array([6000.0, 7000.0, 8000.0])))
    assert db[1] - db[0] == pytest.approx(db[2] - db[1], abs=1e-6)
    assert -4 < db[1] - db[0] < -1
    with pytest.raises(ValueError):
        SpeechShapedNoise('nonsense')
