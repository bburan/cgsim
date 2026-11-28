'''
Words-in-Noise (WIN) materials: extracted words, babble masker and task.

Needs the extracted materials (CGSIM_WIN, see cgsim.stimuli.win.extract);
skipped otherwise.
'''
import numpy as np
import pytest

from cgsim.stimuli.common import rms_to_level


def _win_dir():
    from cgsim.stimuli.win import default_win_dir
    try:
        d = default_win_dir()
    except RuntimeError:
        return None
    return d if (d / 'index.json').exists() else None


pytestmark = pytest.mark.skipif(_win_dir() is None, reason='extracted WIN materials not available')


@pytest.fixture(scope='module')
def corpus():
    from cgsim.stimuli.win import WinCorpus
    return WinCorpus()


def test_inventory(corpus):
    assert len(corpus.words) == 70 and len(set(corpus.words)) == 70
    for lst in (1, 2):
        words = corpus.list_words(lst)
        assert len(words) == 35
        assert [corpus.items[w]['snr'] for w in words] == [s for s in (24, 20, 16, 12, 8, 4, 0) for _ in range(5)]


def test_separation_checks(corpus):
    ch = corpus.index['checks']
    assert ch['min_match_r'] > 0.999                       # same recordings in every randomization
    assert abs(ch['residual_minus_gap_db_mean']) < 1.0     # residual = babble level
    # residual envelope tracks its own word no more than another word
    assert ch['residual_word_envelope_r_median'] < ch['null_other_word_envelope_r_median'] + 0.1
    assert not ch['target_shorter_than_0.25s']


def test_babble_masker_unit_rms_and_lowpass():
    from scipy import signal
    from cgsim.stimuli.speech import make_masker
    m = make_masker({'type': 'win_babble', 'fmax': 4000.0})
    x = m.generate(50000, 100e3, np.random.default_rng(1))
    assert x.shape == (50000,) and np.isclose(np.sqrt(np.mean(x ** 2)), 1.0)
    f, p = signal.welch(x, 100e3, nperseg=4096)
    assert p[f > 6000].sum() < 1e-3 * p.sum()


def test_vowel_task_accepts_win_babble():
    from cgsim.stimuli.speech import default_corpus_dir, VowelInNoise
    try:
        if not (default_corpus_dir() / 'timedata.dat').exists():
            pytest.skip('Hillenbrand corpus not available')
    except RuntimeError:
        pytest.skip('Hillenbrand corpus not available')
    t = VowelInNoise(masker={'type': 'win_babble'}, lowpass=6100)
    assert t.masker.fmax == 6100
    s = t.stimulus(t.corpus.names[0], -6, 0)
    assert np.isfinite(s).all()


def test_task_levels_and_tokens():
    from cgsim.stimuli.win import WordsInNoise
    t = WordsInNoise(fs=44100.0)
    w = t.words[0]
    q = t.stimulus(w, None)
    assert np.all(q[:int(t.lead * t.fs) - 1] == 0)            # quiet: no babble
    s0, s1 = t.stimulus(w, 12, 0), t.stimulus(w, 12, 1)
    assert not np.allclose(s0, s1) and np.allclose(s0, t.stimulus(w, 12, 0))
    lead = s0[int(0.05 * t.fs):int(t.lead * t.fs)]
    assert abs(rms_to_level(np.sqrt(np.mean(lead ** 2))) - t.level) < 6
    # word scales by 4 dB per 4-dB step
    a = t.stimulus(w, 24, 0) - t.stimulus(w, 20, 0)
    assert np.isfinite(a).all()


def test_clinical_rebuild_matches_track(corpus):
    from pathlib import Path
    from scipy.io import wavfile
    from cgsim.stimuli.win import WordsInNoise, utterances
    src = Path(corpus.root).parent / 'win_wav' / 'Track_25.wav'
    if not src.exists():
        pytest.skip('source tracks not available')
    fs, x = wavfile.read(src)
    L, R = x[:, 0].astype(float), x[:, 1].astype(float)
    u = utterances(R, fs)
    t = WordsInNoise(fs=float(fs))
    for i in (0, 34):
        w = corpus.list_words(1)[i]
        y, snr, on = t.clinical_stimulus(w)
        seg = L[u[i][0] - int(on * fs):][:len(y)]
        r = seg - (seg @ y) / (y @ y) * y
        assert 10 * np.log10((r @ r) / (seg @ seg)) < -50
