'''
Tests for per-trial stage caching (cgsim.trialcache) and
ConditionRunner.stage_outputs.
'''
import numpy as np
import pytest

from cgsim.experiments import ConditionRunner, _cf_range
from cgsim.trialcache import TrialCache, stage_key, trialset_spec

from test_experiments import make_config  # registers the dummy periphery


def test_trialcache_roundtrip(tmp_path):
    cache = TrialCache(tmp_path)
    spec = trialset_spec(['k0', 'k1'], {'cf_range': [1, 2]}, {'fano': 1.0}, 5, [1, 2])
    assert cache.trialset_key(spec) == cache.trialset_key(
        trialset_spec(['k0', 'k1'], {'cf_range': [1, 2]}, {'fano': 1.0}, 5, [1, 2]))
    assert cache.trialset_key(spec) != cache.trialset_key(
        trialset_spec(['k0', 'k1'], {'cf_range': [1, 2]}, {'fano': 1.0}, 5, [1, 3]))
    sk = stage_key({'cn': 1}, {'ic': 2})
    cache.prepare(spec, 'ic', sk, {'dims': ['a', 'time'], 'fs': 10.0}, n_chunks=2)
    x = np.arange(5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4)
    cache.save_chunk(spec, 'ic', sk, 1, x[3:])
    assert not cache.complete(spec, 'ic', sk)
    with pytest.raises(FileNotFoundError):
        cache.load(spec, 'ic', sk)
    cache.save_chunk(spec, 'ic', sk, 0, x[:3])
    assert cache.complete(spec, 'ic', sk)
    np.testing.assert_array_equal(cache.load(spec, 'ic', sk), x)
    np.testing.assert_array_equal(cache.load(spec, 'ic', sk, index=(1,)), x[:, 1])
    assert cache.meta(spec, 'ic', sk)['fs'] == 10.0


def test_stage_outputs_match_features(tmp_path):
    '''Reducing the cached stage output gives the same features as features_for.'''
    cfg = make_config(tmp_path)
    cond = next(iter(cfg.expand()))
    r = ConditionRunner(cond, cfg.cache_dir, log=lambda *a: None)
    keys = r.simulate_periphery()
    cf = r.cache.load('an', keys[('reference', None, 0)]).cf.values
    cfr = _cf_range(r.cond, cf)
    gains, _ = r.resolve_gains(keys, cfr)
    key = keys[('target', -12, 0)]
    r.rng = np.random.default_rng(11)
    feats = r.features_for(key, 10, cfr, gains)
    r.rng = np.random.default_rng(11)
    vals, info = r.stage_outputs(key, 10, cfr, gains, stages=('an', 'cn'))
    import xarray as xr
    da = xr.DataArray(vals['cn'], dims=['trial'] + info['cn']['dims'],
                      coords={'cf': info['cn']['coords']['cf'],
                              'time': np.arange(vals['cn'].shape[-1]) / info['cn']['fs']},
                      attrs={'fs': info['cn']['fs']})
    np.testing.assert_allclose(cond.features.reduce(da, default_window=r.task.analysis_window()),
                               feats, rtol=1e-6)
    # Noise-free output equals expected_features.
    v0, i0 = r.stage_outputs(key, 1, cfr, gains, stages=('cn',), noise=False)
    da0 = xr.DataArray(v0['cn'][0], dims=i0['cn']['dims'],
                       coords={'cf': i0['cn']['coords']['cf'],
                               'time': np.arange(v0['cn'].shape[-1]) / i0['cn']['fs']},
                       attrs={'fs': i0['cn']['fs']})
    np.testing.assert_allclose(cond.features.reduce(da0, default_window=r.task.analysis_window()),
                               r.expected_features(key, cfr, gains), rtol=1e-5)
