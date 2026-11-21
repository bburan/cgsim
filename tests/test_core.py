import sys

import numpy as np
import pytest
import xarray as xr

from cgsim import CENTRAL, PERIPHERY, CentralGain, HearingProfile, SynaptogramProfile
from cgsim.config import ExperimentConfig
from cgsim.data import make_an_response, validate_an_response
from cgsim.deafferentation import population_rate, sample_population
from cgsim.observer.base import FeatureSpec
from cgsim.periphery.cache import PeripheryCache
from cgsim.profiles import SR_DISTRIBUTIONS
from cgsim.util import verhulst_path


def fake_an(n_cf=20, n_t=400, fs=20e3, seed=0):
    rng = np.random.default_rng(seed)
    return make_an_response(rng.random((3, n_cf, n_t)) * 100,
                            np.geomspace(500, 16000, n_cf)[::-1], fs, 'fake')


def test_registry_lists_backends():
    assert 'verhulst2018' in PERIPHERY
    assert {'sfie', 'carney_ic', 'dau1997', 'casp', 'chi_ru_shamma'} <= set(CENTRAL.available())
    with pytest.raises(KeyError):
        CENTRAL.get('nope')


def test_an_contract_sorts_cf():
    an = fake_an()
    validate_an_response(an)
    assert np.all(np.diff(an.cf.values) > 0)


def test_sr_distributions_match_deafferentation_model():
    synaptogram = pytest.importorskip('deafferentation_model.synaptogram')
    assert SR_DISTRIBUTIONS == synaptogram.SR_DISTRIBUTIONS


def test_synaptogram_verhulst_reference():
    n = SynaptogramProfile().counts([1000, 4000])
    np.testing.assert_allclose(n.sel(cf=4000).values, [3, 3, 13])


def test_synaptogram_low_sr_first():
    n = SynaptogramProfile(loss=6 / 19, loss_pattern='low_sr_first').counts([4000])
    np.testing.assert_allclose(n.values[:, 0], [0, 0, 13])
    n = SynaptogramProfile(loss=0.5).counts([4000])
    np.testing.assert_allclose(n.values[:, 0], [1.5, 1.5, 6.5])


def test_synaptogram_cf_dependent_loss():
    s = SynaptogramProfile(loss={1000: 0.0, 8000: 0.6})
    total = s.counts([1000, 8000]).sum('fiber').values
    np.testing.assert_allclose(total, [19, 19 * 0.4])


def test_population_and_poisson():
    an = fake_an(n_t=4000)
    pop = population_rate(an, SynaptogramProfile().counts(an.cf.values))
    np.testing.assert_allclose(pop.values, (an * xr.DataArray([3, 3, 13], dims='fiber')).sum('fiber'),
                               rtol=1e-5)
    noisy = sample_population(pop, np.random.default_rng(0), n_trials=50)
    assert noisy.dims == ('trial', 'cf', 'time')
    assert abs(float(noisy.mean()) / float(pop.mean()) - 1) < 0.01


def test_sfie_matches_canonical():
    sys.path.append(str(verhulst_path()))
    canon = pytest.importorskip('ic_cn2018')
    fs = 20e3
    rng = np.random.default_rng(0)
    x = rng.random((10, 1000)) * 1000
    cn_c, _ = canon.cochlearNuclei(x.T, 0 * x.T, 0 * x.T, 1, 0, 0, fs)
    ic_c = canon.inferiorColliculus(cn_c, fs)
    pop = xr.DataArray(x, dims=('cf', 'time'), coords={'cf': np.arange(10.0)}, attrs={'fs': fs})
    out = CENTRAL.create('sfie').process(pop, stages=['cn', 'ic'])
    np.testing.assert_allclose(out.sel(stage='cn').values, cn_c.T)
    np.testing.assert_allclose(out.sel(stage='ic').values, ic_c.T)


def test_fixed_gain_scales_linear_sfie():
    an = fake_an()
    pop = population_rate(an, SynaptogramProfile().counts(an.cf.values))
    sfie = CENTRAL.create('sfie')
    g = CentralGain(name='x2', mode='fixed', stages={'ic': 2.0})
    np.testing.assert_allclose(sfie.process(pop, g.fixed_gains()).values,
                               2 * sfie.process(pop).values, rtol=1e-6)


def test_homeostatic_gain():
    g = CentralGain(mode='homeostatic', per_cf=True, max_gain=3)
    gains = g.resolve([10, 10, 10], [10, 5, 1])
    np.testing.assert_allclose(gains['ic'], [1, 2, 3])


def test_post_noise_requires_rng():
    an = fake_an()
    pop = population_rate(an, SynaptogramProfile().counts(an.cf.values))
    sfie = CENTRAL.create('sfie', post_noise={'ic': 1.0})
    with pytest.raises(ValueError):
        sfie.process(pop)
    assert sfie.process(pop, rng=np.random.default_rng(0)).shape == pop.shape


def test_feature_spec_reduce():
    an = fake_an(n_cf=20, n_t=400)
    pop = population_rate(an, SynaptogramProfile().counts(an.cf.values))
    trials = sample_population(pop, np.random.default_rng(0), n_trials=3)
    f = FeatureSpec(cf_range=(1000, 8000), cf_pool=2, bin_width=0.001).reduce(trials)
    n_cf = int(((pop.cf >= 1000) & (pop.cf <= 8000)).sum()) // 2
    assert f.shape == (3, n_cf * 20)


def test_cache_roundtrip(tmp_path):
    cache = PeripheryCache(tmp_path)
    an = fake_an()
    cache.save('an', 'abc123', an, {'note': 'x'})
    back = cache.load('an', 'abc123')
    assert back.dims == an.dims
    np.testing.assert_allclose(back.values, an.values, rtol=1e-6)
    np.testing.assert_allclose(back.cf.values, an.cf.values)
    assert back.attrs['fs'] == an.attrs['fs']


def test_hearing_profiles():
    assert HearingProfile().is_normal
    s = HearingProfile.sloping(40)
    assert s.interp([500])[0] == 0 and abs(s.interp([8000])[0] - 40) < 1e-9
    assert HearingProfile.flat(20).key != HearingProfile.flat(30).key


def test_config_expand():
    cfg = ExperimentConfig.from_dict({
        'name': 't', 'task': {'name': 'am', 'params': {'mod_rate': 4}},
        'hearing': [{'name': 'NH'}, {'name': 'f30', 'audiogram': {1000: 30}}],
        'synaptogram': [{'name': 'intact'}, {'name': 'l50', 'loss': 0.5}],
        'gain': [{'name': 'none'}],
        'sweep': {'task.params.mod_rate': [2, 4, 8]},
    })
    conds = list(cfg.expand())
    assert len(conds) == 3 * 2 * 2 * 1
    assert {c.task.params['mod_rate'] for c in conds} == {2, 4, 8}
    assert len({c.key for c in conds}) == len(conds)


@pytest.mark.slow
def test_verhulst_runs():
    psiaudio = pytest.importorskip('psiaudio')
    from psiaudio import stim
    from psiaudio.calibration import FlatCalibration
    fs = 100e3
    w = stim.tone(fs, 4000, 60, duration=0.03, calibration=FlatCalibration.from_spl(94))
    an = PERIPHERY.create('verhulst2018').run(w, fs, HearingProfile())
    validate_an_response(an)
    assert an.sizes['cf'] == 1000 and an.attrs['fs'] == 20e3
    r = an.sel(cf=4000, method='nearest').sel(time=slice(0.01, 0.03)).mean('time')
    assert float(r.sel(fiber='HSR')) > float(r.sel(fiber='LSR')) > 0
