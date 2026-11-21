'''
Pre- vs post-gain internal noise: with pre-gain noise the output SNR is
unchanged by central gain; with post-gain noise it rises with gain.
'''
import numpy as np
import pytest
import xarray as xr

from cgsim import CENTRAL

FS = 20e3


def population(n_trials=40, n_cf=4, n_t=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = 500 + 50 * rng.standard_normal((n_trials, n_cf, n_t))
    return xr.DataArray(x, dims=('trial', 'cf', 'time'),
                        coords={'trial': np.arange(n_trials), 'cf': np.geomspace(2e3, 8e3, n_cf)},
                        attrs={'fs': FS})


def noise_sd(backend_name, gain, placement, stage, sd=5.0, params=None, gain_array=False):
    pop = population()
    kw = {f'{placement}_noise': {stage: sd}, **(params or {})}
    b = CENTRAL.create(backend_name, **kw)
    g = np.full(pop.sizes['cf'], gain) if gain_array else gain
    gains = {stage: g}
    # Same input, with and without the noise: the difference is the noise.
    clean = CENTRAL.create(backend_name, **(params or {})).process(pop, gains=gains)
    noisy = b.process(pop, gains=gains, rng=np.random.default_rng(1))
    return float((noisy - clean).std())


@pytest.mark.parametrize('gain_array', [False, True])
@pytest.mark.parametrize('name,stage,params', [
    ('sfie', 'ic', {}),
    ('carney_ic', 'ic', {'bmf': [4.0], 'cell_types': ['BE']}),
    ('dau1997', 'modfb', {'max_mfc': 20}),
])
def test_pre_noise_scales_with_gain(name, stage, params, gain_array):
    for g in (1.0, 3.0):
        pre = noise_sd(name, g, 'pre', stage, params=params, gain_array=gain_array)
        post = noise_sd(name, g, 'post', stage, params=params, gain_array=gain_array)
        assert pre == pytest.approx(5.0 * g, rel=0.05)
        assert post == pytest.approx(5.0, rel=0.05)


def test_pre_noise_listed_in_config_only_when_used():
    assert 'pre_noise' not in CENTRAL.create('sfie').config()
    assert CENTRAL.create('sfie', pre_noise={'ic': 1.0}).config()['pre_noise'] == {'ic': 1.0}


def test_unknown_pre_noise_stage_rejected():
    with pytest.raises(ValueError):
        CENTRAL.create('sfie', pre_noise={'nope': 1.0})
