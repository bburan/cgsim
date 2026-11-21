import os
import zipfile

import numpy as np
import pytest

from cgsim import PERIPHERY, HearingProfile, SynaptogramProfile
from cgsim.config import ExperimentConfig
from cgsim.data import validate_an_response
from cgsim.profiles import (age_synaptograms_available, load_profile_library,
                            load_profile_sets, resolve_profile_list)
from cgsim.periphery import bruce2018, connear
from cgsim.util import verhulst_path


FS = 100e3


def tone(level, freq=4000, dur=0.03, fs=FS):
    t = np.arange(int(dur * fs)) / fs
    x = np.sqrt(2) * 20e-6 * 10 ** (level / 20) * np.sin(2 * np.pi * freq * t)
    n = int(0.0025 * fs)
    r = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    x[:n] *= r
    x[-n:] *= r[::-1]
    return x


###############################################################################
# Profile library
###############################################################################
def test_profile_sets_load():
    sets = load_profile_sets()
    h = sets['hearing']
    assert [p.name for p in h['sets']['standard']] == \
        ['NH', 'flat10', 'flat20', 'flat30', 'slope20', 'slope30', 'slope40', 'hf4k']
    assert h['profiles']['NH'].is_normal
    assert h['profiles']['flat20'].interp([1000])[0] == pytest.approx(20)
    assert h['profiles']['slope30'].interp([1000, 8000]) == pytest.approx([0, 30])
    hf = h['profiles']['hf4k']
    f = np.geomspace(250, 16000, 200)
    assert f[np.argmax(hf.interp(f))] == pytest.approx(4000, rel=0.03)
    s = sets['synaptogram']['profiles']
    np.testing.assert_allclose(s['lowsr25'].counts([4000]).values[:, 0], [0, 1.25, 13])
    np.testing.assert_allclose(s['lowsr50'].counts([4000]).values[:, 0], [0, 0, 9.5])
    np.testing.assert_allclose(s['uniform75'].counts([4000]).values[:, 0].sum(), 19 * 0.25)
    tot = s['hf_graded'].counts([1000, 4000, 8000]).sum('fiber').values
    np.testing.assert_allclose(tot, [19, 9.5, 7.6])


def test_age_profiles_need_base_path():
    s = load_profile_sets()['synaptogram']['profiles']['age50']
    assert s.reference == 'age' and s.age == 50
    if age_synaptograms_available():
        assert s.counts([4000]).values.sum() > 0
    else:
        with pytest.raises(Exception):
            s.counts([4000])


def test_experiment_config_resolves_names():
    cfg = ExperimentConfig.from_dict({
        'name': 't', 'task': {'name': 'am'},
        'hearing': ['NH', {'set': 'sloping'}, {'name': 'inline', 'audiogram': {4000: 15}}],
        'synaptogram': [{'set': 'low_sr_first'}],
    })
    conds = list(cfg.expand())
    names = sorted({c.hearing.name for c in conds})
    assert names == sorted(['NH', 'slope20', 'slope30', 'slope40', 'inline'])
    # NH is named and also in the 'sloping' set; it runs once.
    assert len(conds) == 5 * 3
    lsr = [c for c in conds if c.synaptogram.name == 'lowsr25'][0]
    assert lsr.synaptogram.loss_pattern == 'low_sr_first'


def test_resolve_profile_list_passthrough_and_errors():
    inline = [{'name': 'x', 'audiogram': {1000: 10}}]
    assert resolve_profile_list('hearing', inline) == inline
    with pytest.raises(KeyError):
        resolve_profile_list('hearing', ['nope'])
    with pytest.raises(KeyError):
        resolve_profile_list('synaptogram', [{'set': 'nope'}])


def test_verhulst_saturation_flags_match_shortfall():
    from cgsim.periphery.verhulst2018 import ohc_shortfall
    lib = load_profile_library()['hearing']['profiles']
    for name, h in load_profile_sets()['hearing']['profiles'].items():
        cf, short = ohc_shortfall(h)
        band = (cf >= 250) & (cf <= 8000)
        saturates = short[band].max() > 0.5
        assert saturates == bool(lib[name].get('saturates_verhulst', False)), name


def test_verhulst_poles_match_reference_pole_files():
    # Verhulstetal2018Model/Poles.zip holds the pole functions the lab made
    # for its Flat/Slope profiles; compute_poles_audiogram should reproduce
    # them across the audiometric range.
    from cgsim.periphery.verhulst2018 import poles_for_hearing
    from deafferentation_model.poles import _load_pole_constants
    path = verhulst_path() / 'Poles.zip'
    if not path.exists():
        pytest.skip('Poles.zip not available')
    z = zipfile.ZipFile(path)
    cf, _, _ = _load_pole_constants()
    band = (cf >= 250) & (cf <= 8000)
    profiles = load_profile_sets()['hearing']['profiles']
    for ref, name in [('Flat25', 'flat25'), ('Slope25', 'slope25'), ('Slope35', 'slope35'), ('Flat10', 'flat10')]:
        target = np.array(z.read(f'/Poles/{ref}/StartingPoles.dat').decode().split(), float)
        poles = poles_for_hearing(profiles[name])
        assert np.abs(poles[:1000][band] - target[:1000][band]).max() < 0.01, ref


###############################################################################
# Bruce 2018: audiogram mapping and fibre population (no model needed)
###############################################################################
def test_fitaudiogram_normal_and_ohc_only():
    cohc, cihc, ohc, total = bruce2018.fitaudiogram([4000], [0.0])
    assert cohc[0] == 1 and cihc[0] == 1 and total[0] == 0
    cohc, cihc, ohc, total = bruce2018.fitaudiogram([4000], [30.0], ohc_loss=[30.0])
    assert 0 < cohc[0] < 1 and cihc[0] == 1
    # The threshold table is coarse (COHC steps of 0.05), so the fitted
    # shift can miss by a dB or two.
    assert abs(total[0] - 30) <= 2.0


def test_fitaudiogram_default_two_thirds():
    cohc, cihc, ohc, total = bruce2018.fitaudiogram([1000, 4000], [30.0, 30.0])
    assert np.all(cihc < 1) and np.all(cohc < 1)
    np.testing.assert_allclose(ohc, 20, atol=2.0)
    np.testing.assert_allclose(total, 30, atol=2.0)


def test_bez_max_ohc_loss_exceeds_verhulst_at_4k():
    cf, loss = bruce2018.max_ohc_loss()
    assert loss[np.argmin(np.abs(cf - 4000))] > 45


def test_impairment_for_hearing_overrides():
    h = HearingProfile('x', {1000: 20}, params={'bruce2018': {'cohc': 0.5, 'cihc': 0.9}})
    imp = bruce2018.impairment_for_hearing(h, [1000, 2000])
    np.testing.assert_allclose(imp['cohc'], 0.5)
    np.testing.assert_allclose(imp['cihc'], 0.9)
    imp = bruce2018.impairment_for_hearing(HearingProfile(), [1000])
    assert imp['cohc'][0] == 1 and imp['cihc'][0] == 1


def test_fiber_population():
    cf = np.array([1000.0, 4000.0])
    counts = bruce2018.fiber_counts(SynaptogramProfile(), cf)
    np.testing.assert_array_equal(counts, [[3, 3], [3, 3], [13, 13]])
    counts = bruce2018.fiber_counts(SynaptogramProfile(loss=0.5, loss_pattern='low_sr_first'), cf)
    # LSR and MSR are gone but one fibre each is still simulated.
    np.testing.assert_array_equal(counts[:, 0], [1, 1, 10])
    f1 = bruce2018.draw_fibers(counts, seed=3)
    f2 = bruce2018.draw_fibers(counts, seed=3)
    np.testing.assert_array_equal(f1['spont'], f2['spont'])
    assert f1['spont'].size == counts.sum()
    for k, (_, _, lo, hi) in enumerate(bruce2018.SPONT_DIST):
        s = f1['spont'][f1['fiber_class'] == k]
        assert np.all((s >= lo) & (s <= hi))


def test_bruce_job_and_registry():
    model = PERIPHERY.create('bruce2018', n_cf=4)
    assert model.needs_synaptogram
    job, imp, counts = model.build_job(tone(60), HearingProfile.flat(20), SynaptogramProfile())
    assert job['cf'].size == 4 and job['spont'].size == counts.sum()
    k1 = model.cache_key(tone(60), FS, HearingProfile(), SynaptogramProfile())
    k2 = model.cache_key(tone(60), FS, HearingProfile(), SynaptogramProfile(loss=0.5))
    assert k1 != k2


def _bez_runnable():
    return bruce2018.brucezilany_available() or bool(os.environ.get('CGSIM_BEZ2018_PYTHON'))


def test_bruce_missing_dependency_message():
    if _bez_runnable():
        pytest.skip('brucezilany is available')
    with pytest.raises(RuntimeError, match='brucezilany'):
        PERIPHERY.create('bruce2018', n_cf=2).run(tone(60), FS, HearingProfile(), SynaptogramProfile())


@pytest.mark.slow
def test_bruce_runs():
    if not _bez_runnable():
        pytest.skip('brucezilany not available (see cgsim.periphery.bruce2018.INSTALL_HINT)')
    model = PERIPHERY.create('bruce2018', cfs=[4000.0])
    an = model.run(tone(70, dur=0.05), FS, HearingProfile(), SynaptogramProfile())
    validate_an_response(an)
    assert an.attrs['fs'] == 20e3
    r = an.isel(cf=0).sel(time=slice(0.01, 0.045)).mean('time')
    assert float(r.sel(fiber='HSR')) > 50


###############################################################################
# CoNNear
###############################################################################
def _ref_conv_same(x, k, stride):
    # Direct definition of TensorFlow 'same' cross-correlation.
    n = x.shape[1]
    n_out = -(-n // stride)
    pad = max((n_out - 1) * stride + k.shape[0] - n, 0)
    left = pad // 2
    y = np.zeros((x.shape[0], n_out, k.shape[2]))
    for t in range(n_out):
        for j in range(k.shape[0]):
            i = t * stride + j - left
            if 0 <= i < n:
                y[:, t] += x[:, i] @ k[j]
    return y


def _ref_conv_transpose_same(x, k, stride):
    # Gradient of the 'same' convolution above with respect to its input.
    n = x.shape[1]
    n_out = n * stride
    left = max(k.shape[0] - stride, 0) // 2
    y = np.zeros((x.shape[0], n_out, k.shape[1]))
    for t in range(n):
        for j in range(k.shape[0]):
            i = t * stride + j - left
            if 0 <= i < n_out:
                y[:, i] += x[:, t] @ k[j].T
    return y


@pytest.mark.parametrize('k', [3, 8, 16, 64])
@pytest.mark.parametrize('stride', [1, 2])
def test_connear_conv_primitives(k, stride):
    rng = np.random.default_rng(k + stride)
    x = rng.standard_normal((2, 96, 3)).astype(np.float32)
    w = rng.standard_normal((k, 3, 4)).astype(np.float32)
    np.testing.assert_allclose(connear._conv_same(x, w, None, stride),
                               _ref_conv_same(x, w, stride), rtol=1e-4, atol=1e-4)
    wt = rng.standard_normal((k, 4, 3)).astype(np.float32)
    np.testing.assert_allclose(connear._conv_transpose_same(x, wt, None, stride),
                               _ref_conv_transpose_same(x, wt, stride), rtol=1e-4, atol=1e-4)


def test_connear_sigmoid_matches_logistic():
    x = np.linspace(-80, 80, 2001).astype(np.float32)
    np.testing.assert_allclose(connear._activation(x, 'sigmoid'), 1 / (1 + np.exp(-x.astype(float))),
                               rtol=1e-6, atol=1e-7)


def test_connear_variant_mapping():
    profiles = load_profile_sets()['hearing']['profiles']
    assert connear.variant_for_hearing(profiles['NH']) == 'NH'
    for name, variant in [('flat25', 'Flat25'), ('flat35', 'Flat35'),
                          ('slope25', 'Slope25'), ('slope35', 'Slope35')]:
        assert connear.variant_for_hearing(profiles[name]) == variant
    # HearingProfile.sloping(25) is within 0.5 dB of Verhulst's Slope25.
    assert connear.variant_for_hearing(HearingProfile.sloping(25)) == 'Slope25'
    with pytest.raises(ValueError, match='CoNNear'):
        connear.variant_for_hearing(profiles['flat20'])
    h = HearingProfile('x', {1000: 20}, params={'connear': {'variant': 'slope35'}})
    assert connear.variant_for_hearing(h) == 'Slope35'


@pytest.mark.slow
def test_connear_runs():
    if not connear.connear_available():
        pytest.skip('CoNNear model files not available (set CGSIM_CONNEAR_PATH)')
    an = PERIPHERY.create('connear').run(tone(70, dur=0.05), FS, HearingProfile())
    validate_an_response(an)
    assert an.sizes['cf'] == 201 and an.attrs['fs'] == 20e3
    assert an.sizes['time'] == int(0.05 * 20e3)
    r = an.sel(cf=4000, method='nearest').sel(time=slice(0.01, 0.045)).mean('time')
    assert float(r.sel(fiber='HSR')) > float(r.sel(fiber='LSR')) > 0
