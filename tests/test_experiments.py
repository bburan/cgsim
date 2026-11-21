'''
Plumbing tests for the experiment runner, using a fast dummy periphery
that follows the stimulus envelope (no cochlear model).
'''
import numpy as np
from scipy import signal

from cgsim.config import ExperimentConfig
from cgsim.data import make_an_response
from cgsim.experiments import ConditionRunner, run_experiment
from cgsim.periphery.base import PeripheryBackend
from cgsim.registry import PERIPHERY


@PERIPHERY.register('dummy_envelope')
class DummyEnvelope(PeripheryBackend):
    '''
    Rate = spont + gain * smoothed Hilbert envelope, same at a few CFs,
    scaled down by a fixed "hearing loss" factor from the audiogram mean.
    '''
    input_fs = 20e3

    def config(self):
        return {}

    def _run(self, waveform, fs, hearing, synaptogram=None):
        env = np.abs(signal.hilbert(waveform))
        b, a = signal.butter(2, 200 / (fs / 2))
        env = signal.filtfilt(b, a, env)
        env = env / 0.02  # ~1 at 60 dB SPL
        loss = 10 ** (-np.mean(list(hearing.audiogram.values()) or [0]) / 40)
        cf = np.array([2000.0, 3000.0, 4000.0, 6000.0, 8000.0])
        base = np.array([1.0, 5.0, 60.0])[:, None, None]
        drive = np.array([60.0, 150.0, 200.0])[:, None, None]
        rates = base + drive * loss * env[None, None, :] * np.ones((1, cf.size, 1))
        return make_an_response(rates, cf, fs, 'dummy_envelope')


def make_config(tmp_path, **over):
    raw = {
        'name': 'test_am',
        'task': {'name': 'am', 'params': {'fs': 20e3, 'steady': 0.1, 'modulated': 0.5}},
        'values': [-48, -40, -32, -24, -12],
        'periphery': {'name': 'dummy_envelope'},
        'central': {'name': 'sfie', 'params': {'output_stage': 'cn'}},
        'features': {'cf_range': [2000, 8000], 'bin_width': 0.025},
        'observer': {'name': 'template'},
        'paradigms': [{'type': 'nafc', 'n': 3}, {'type': 'gonogo', 'criterion_dprime': 1.0}],
        'trials': {'n_tokens': 6, 'n_train': 30, 'n_test': 60},
        'hearing': [{'name': 'NH'}],
        'synaptogram': [{'name': 'intact'}],
        'gain': [{'name': 'none'}],
        'cache_dir': str(tmp_path / 'cache'),
        'run': {'n_boot': 0},
        'seed': 3,
    }
    raw.update(over)
    return ExperimentConfig.from_dict(raw)


def test_runner_end_to_end(tmp_path):
    cfg = make_config(tmp_path)
    perf, thr = run_experiment(cfg, results_dir=tmp_path / 'results', log=lambda *a: None)
    assert set(thr['paradigm']) == {'3afc', 'gonogo'}
    nafc = perf[perf['paradigm'] == '3afc'].sort_values('value')
    # Performance should increase with modulation depth, from near chance.
    assert nafc['performance'].iloc[-1] > nafc['performance'].iloc[0] + 0.3
    assert np.isfinite(thr['threshold']).all()
    assert thr['threshold'].between(-50, 0).all()
    assert (tmp_path / 'results' / 'thresholds.csv').exists()
    # Second run reuses results.
    msgs = []
    run_experiment(cfg, results_dir=tmp_path / 'results', log=msgs.append)
    assert any('cached' in m for m in msgs)


def test_no_token_leak_at_zero_modulation(tmp_path):
    '''
    With disjoint train/test tokens, a vanishing modulation must give chance
    performance; frozen-carrier identity must not be learnable.
    '''
    cfg = make_config(tmp_path, values=[-120.0], paradigms=[{'type': 'nafc', 'n': 3}],
                      trials={'n_tokens': 6, 'n_train': 60, 'n_test': 300})
    perf, _ = run_experiment(cfg, results_dir=tmp_path / 'r', log=lambda *a: None)
    pc = float(perf['performance'].iloc[0])
    # Chance = 1/3; SE of the exact Pc estimate with 300 trials is ~0.03.
    assert abs(pc - 1 / 3) < 0.12, pc


def test_periphery_cache_reused(tmp_path):
    cfg = make_config(tmp_path)
    cond = next(cfg.expand())
    r = ConditionRunner(cond, cfg.cache_dir, log=lambda *a: None)
    keys1 = r.simulate_periphery()
    msgs = []
    r.log = msgs.append
    keys2 = r.simulate_periphery()
    assert keys1 == keys2
    assert '0 to simulate' in msgs[0]


def test_homeostatic_gain_restores_mean(tmp_path):
    cfg = make_config(tmp_path, hearing=[{'name': 'HL', 'audiogram': {1000: 30, 8000: 30}}],
                      gain=[{'name': 'homeo', 'mode': 'homeostatic', 'homeostatic_stage': 'cn',
                             'per_cf': True, 'max_gain': 20}])
    cond = next(cfg.expand())
    r = ConditionRunner(cond, cfg.cache_dir, log=lambda *a: None)
    keys = r.simulate_periphery()
    cf = r.cache.load('an', keys[('reference', None, 0)]).cf.values
    gains, info = r.resolve_gains(keys, (cf.min(), cf.max()))
    assert info['homeostatic_gain_mean'] > 1
    # Gained impaired CN mean matches the NH reference.
    from cgsim.profiles import HearingProfile, SynaptogramProfile
    from cgsim.periphery.cache import run_cached
    k_ref = run_cached(r.periphery, r._waveform('reference', None, 0), r.task.fs, HearingProfile(), r.cache,
                       SynaptogramProfile()).attrs['cache_key']
    pop_ref = r._population(k_ref, SynaptogramProfile(), (cf.min(), cf.max()))
    pop_imp = r._population(keys[('reference', None, 0)], cond.synaptogram, (cf.min(), cf.max()))
    win = r.task.analysis_window()
    ref = r.central.process(pop_ref, stages=['cn']).sel(time=slice(*win)).mean('time').values
    imp = r.central.process(pop_imp, gains=gains, stages=['cn']).sel(time=slice(*win)).mean('time').values
    np.testing.assert_allclose(imp, ref, rtol=1e-4)
