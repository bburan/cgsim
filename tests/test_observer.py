import numpy as np
import pytest
import xarray as xr
from scipy import stats

from cgsim import OBSERVER
from cgsim import psychometrics as P
from cgsim.config import ExperimentConfig
from cgsim.observer import (FeatureSpec, FineStructureFeatures, ModulationSpectrumFeatures,
                            crossfit_dvs, make_features, train_test_dvs)
from cgsim.observer.template import TemplateObserver, ledoit_wolf_from_gram


################################################################################
# Signal detection theory
################################################################################
def test_pc_nafc_analytic():
    d = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(P.pc_nafc_from_dprime(d, 2), stats.norm.cdf(d / np.sqrt(2)), atol=1e-9)
    assert abs(P.pc_nafc_from_dprime(0.0, 3) - 1 / 3) < 1e-9
    assert abs(P.pc_nafc_from_dprime(0.0, 4) - 1 / 4) < 1e-9
    # Round trip through the lookup-table inverse.
    np.testing.assert_allclose(P.dprime_from_pc_nafc(P.pc_nafc_from_dprime(d, 3), 3), d, atol=1e-5)
    assert np.isnan(P.dprime_from_pc_nafc(0.2, 3))


@pytest.mark.parametrize('n', [2, 3, 4])
def test_nafc_matches_sdt(n):
    rng = np.random.default_rng(n)
    d = 1.3
    ref, tgt = rng.standard_normal(20000), rng.standard_normal(20000) + d
    pc = P.pc_nafc_from_dprime(d, n)
    assert abs(P.nafc_pc(ref, tgt, n, 'exact') - pc) < 0.01
    assert abs(P.nafc_pc(ref, tgt, n, 'sample', n_trials=40000, rng=rng) - pc) < 0.012


def test_nafc_ties_are_chance():
    assert P.nafc_pc(np.zeros(10), np.zeros(10), 3) == pytest.approx(1 / 3)
    rng = np.random.default_rng(0)
    assert abs(P.nafc_pc(np.zeros(10), np.zeros(10), 3, 'sample', 30000, rng) - 1 / 3) < 0.01
    assert P.roc_auc(np.zeros(5), np.zeros(5)) == pytest.approx(0.5)


def test_gonogo_stats():
    rng = np.random.default_rng(1)
    d = 1.5
    s = P.gonogo_stats(rng.standard_normal(20000), rng.standard_normal(20000) + d)
    for k in ('dprime_gauss', 'dprime_auc', 'dprime_rates'):
        assert abs(s[k] - d) < 0.05, k
    assert abs(s['c']) < 0.03
    s = P.gonogo_stats(rng.standard_normal(20000), rng.standard_normal(20000) + d, fa_rate=0.1)
    assert abs(s['fa'] - 0.1) < 0.005
    assert abs(s['hit'] - stats.norm.cdf(d - stats.norm.ppf(0.9))) < 0.015
    # Perfect separation gives a finite d'.
    s = P.gonogo_stats(np.zeros(50), np.ones(50))
    assert np.isfinite(s['dprime_auc']) and np.isfinite(s['dprime_rates'])


################################################################################
# Psychometric fits
################################################################################
@pytest.mark.parametrize('family', ['logistic', 'weibull'])
def test_fit_recovers_threshold_noiseless(family):
    psi = P.PsychometricFunction(family, 'db', guess=1 / 3)
    x = np.arange(-24, 1, 3.0)
    loc, slope = psi.transform(-10.0), {'logistic': 0.4, 'weibull': 1.5}[family]
    n = np.full(x.size, 1e5)
    k = psi(x, loc, slope) * n
    fit = P.fit_psychometric(x, k, n, 0.707, guess=1 / 3, family=family)
    assert fit['flag'] == 'ok'
    assert fit['threshold'] == pytest.approx(psi.threshold(0.707, loc, slope), abs=1e-2)


def test_fit_flags_out_of_range():
    x = np.arange(5.0)
    n = np.full(5, 100.0)
    fit = P.fit_psychometric(x, np.full(5, 40.0), n, 0.707, guess=1 / 3)
    assert fit['flag'] == 'above_range' and np.isnan(fit['threshold'])
    fit = P.fit_psychometric(x, np.full(5, 95.0), n, 0.707, guess=1 / 3)
    assert fit['flag'] == 'below_range' and np.isnan(fit['threshold'])


def test_weibull_linear_scale_requires_positive():
    with pytest.raises(ValueError):
        P.PsychometricFunction('weibull', 'linear').transform([-1.0, 1.0])


def synthetic_dvs(rng, n=400, threshold=-6.0, beta=1.0):
    values = np.arange(-21, 10, 3.0)
    d = {v: 10 ** (beta * (v - threshold) / 20) for v in values}
    return P.dvs_by_value_from_dprime(d, n, n, rng)


def test_run_detection_tables_and_accuracy():
    rng = np.random.default_rng(3)
    ref, tgt = synthetic_dvs(rng)
    paradigms = [{'type': 'nafc', 'n': 3}, {'type': 'gonogo'}, {'type': 'gonogo', 'fa_rate': 0.1}]
    perf, thr = P.run_detection(ref, tgt, paradigms, n_boot=50, seed=1, labels={'task': 'toy'})
    assert set(perf.paradigm) == {'3afc', 'gonogo'}
    assert {'value', 'paradigm', 'performance', 'n', 'task'} <= set(perf.columns)
    assert len(thr) == 3 and {'threshold', 'ci_low', 'ci_high', 'flag'} <= set(thr.columns)
    # True thresholds: d' = 1 at -6 dB for go/no-go; d' giving 70.7% for 3-AFC.
    true_nafc = -6 + 20 * np.log10(P.dprime_from_pc_nafc(0.707, 3))
    t = thr.set_index(['paradigm', 'measure'])['threshold']
    assert abs(t[('3afc', 'pc')] - true_nafc) < 1.5
    assert abs(t[('gonogo', 'auc')] - -6) < 1.5
    assert abs(t[('gonogo', 'hit')] - -6) < 2.0
    assert (thr.ci_low < thr.threshold).all() and (thr.threshold < thr.ci_high).all()


@pytest.mark.parametrize('paradigm', [{'type': 'nafc', 'n': 3}, {'type': 'nafc', 'n': 2},
                                      {'type': 'gonogo'}, {'type': 'gonogo', 'dprime': 'gauss'},
                                      {'type': 'gonogo', 'fa_rate': 0.1}])
def test_dprime_family_unbiased_large_samples(paradigm):
    # With power-law d' the SDT family is the true model, so the threshold
    # from near-noiseless DVs matches the truth closely for every paradigm.
    rng = np.random.default_rng(5)
    values = np.arange(-21, 10, 3.0)
    d = {v: 10 ** (2 * (v + 6) / 20) for v in values}
    ref, tgt = P.dvs_by_value_from_dprime(d, 20000, 20000, rng)
    p = P.parse_paradigm(paradigm)
    d_crit = P.dprime_from_pc_nafc(p['criterion'], p['n']) if p['type'] == 'nafc' else 1.0
    _, thr = P.run_detection(ref, tgt, [paradigm])
    assert thr.threshold.iloc[0] == pytest.approx(-6 + 10 * np.log10(d_crit), abs=0.15)
    assert thr.slope.iloc[0] == pytest.approx(2.0, rel=0.05)


def test_run_detection_shared_reference():
    rng = np.random.default_rng(4)
    ref, tgt = synthetic_dvs(rng)
    perf, thr = P.run_detection(ref[0.0], tgt, [{'type': 'nafc', 'n': 2}], n_boot=10, seed=0)
    assert thr.flag.iloc[0] == 'ok'


################################################################################
# Observers
################################################################################
def test_ledoit_wolf_matches_sklearn():
    cov = pytest.importorskip('sklearn.covariance')
    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 300)) * rng.uniform(0.5, 2, 300)
    xc = x - x.mean(0)
    a, _ = ledoit_wolf_from_gram(xc @ xc.T, 40, 300)
    assert a == pytest.approx(cov.ledoit_wolf(xc, assume_centered=True)[1], rel=1e-10)


def test_template_shrinkage_dual_equals_primal():
    rng = np.random.default_rng(1)
    r, t = rng.standard_normal((30, 200)), rng.standard_normal((30, 200)) + 0.3
    o = TemplateObserver('shrinkage', shrinkage=0.3).fit(r, t)
    xc = np.concatenate([r - r.mean(0), t - t.mean(0)])
    sd = np.sqrt(np.sum(xc ** 2, axis=0) / 58)
    corr = (xc / sd).T @ (xc / sd) / 58
    w = np.linalg.solve(0.3 * np.eye(200) + 0.7 * corr, o.template_ / sd) / sd
    np.testing.assert_allclose(o.weights_, w, rtol=1e-8)
    # Full shrinkage is the diagonal template.
    w1 = TemplateObserver('shrinkage', shrinkage=1.0).fit(r, t).weights_
    np.testing.assert_allclose(w1, TemplateObserver('diagonal').fit(r, t).weights_, rtol=1e-8)


def test_template_reaches_ideal_dprime():
    # Independent Gaussian noise with unequal variances: the diagonal template
    # is the ideal observer, d'_ideal = ||mu / sigma||.
    rng = np.random.default_rng(2)
    p = 50
    sigma = rng.uniform(0.5, 3, p)
    mu = rng.standard_normal(p)
    mu *= 2.0 / np.linalg.norm(mu / sigma)

    def draw(n, shift):
        return rng.standard_normal((n, p)) * sigma + shift

    obs = OBSERVER.create('template', normalization='diagonal')
    dr, dt = train_test_dvs(obs, draw(2000, 0), draw(2000, mu), draw(5000, 0), draw(5000, mu))
    assert abs(P.gonogo_stats(dr, dt)['dprime_gauss'] - 2.0) < 0.1


def test_linear_observer():
    pytest.importorskip('sklearn')
    rng = np.random.default_rng(3)
    r, t = rng.standard_normal((60, 20)), rng.standard_normal((60, 20)) + 0.4
    for method in ('lda', 'logistic'):
        obs = OBSERVER.create('linear', method=method)
        obs.fit(r, t)
        assert obs.decision_variable(t).shape == (60,)
        assert obs.decision_variable(t).mean() > obs.decision_variable(r).mean()
        assert obs.best_params_ is not None


def test_crossfit_dvs():
    rng = np.random.default_rng(4)
    r, t = rng.standard_normal((50, 10)), rng.standard_normal((40, 10)) + 0.5
    obs = TemplateObserver()
    dr, dt = crossfit_dvs(obs, r, t, n_folds=5, rng=rng)
    assert dr.shape == (50,) and dt.shape == (40,)
    assert not hasattr(obs, 'weights_')
    assert dt.mean() > dr.mean()


################################################################################
# Features
################################################################################
FS = 20e3
TT = np.arange(int(0.5 * FS)) / FS


def test_modspec_depth_and_amplitude():
    x = 100 * (1 + 0.3 * np.cos(2 * np.pi * 4 * TT + 1.0))
    da = xr.DataArray(np.stack([x, x]), dims=('cf', 'time'), coords={'cf': [3000.0, 4000.0], 'time': TT},
                      attrs={'fs': FS})
    np.testing.assert_allclose(ModulationSpectrumFeatures(output='depth').reduce(da), 0.3, rtol=1e-3)
    np.testing.assert_allclose(ModulationSpectrumFeatures().reduce(da), 30, rtol=1e-3)
    f = ModulationSpectrumFeatures(mod_rates=(4, 8), cf_pool=2).reduce(da.expand_dims(trial=3))
    assert f.shape == (3, 2)


def test_finestructure_inst_freq():
    def fm(df):
        phase = 2 * np.pi * 4000 * TT + (df / 4) * np.sin(2 * np.pi * 4 * TT + 0.3)
        rate = 200 * (1 + 0.5 * np.cos(phase))
        return xr.DataArray(np.stack([rate, rate]), dims=('cf', 'time'),
                            coords={'cf': [3500.0, 4000.0], 'time': TT}, attrs={'fs': FS})
    spec = FineStructureFeatures(carrier=4000, readout='inst_freq', bin_width=0.0125)
    # Keep the window clear of the record edges, where the zero-phase
    # low-pass has transients.
    inst = spec.reduce(fm(20), (0.05, 0.45))
    # Peak IF deviation of the binned estimate approaches the 20 Hz excursion.
    assert 18 < np.abs(inst).max() <= 20.5
    assert np.abs(spec.reduce(fm(0), (0.05, 0.45))).max() < 1e-6
    mod = FineStructureFeatures(carrier=4000, readout='inst_freq_mod').reduce(fm(20), (0.05, 0.45))
    assert 17 < mod[0] < 21
    with pytest.raises(ValueError):
        FineStructureFeatures(carrier=9500).reduce(fm(0))


def test_make_features_and_config():
    assert isinstance(make_features({'bin_width': 0.01}), FeatureSpec)
    assert make_features({'bin_width': 0.01}).key == FeatureSpec(bin_width=0.01).key
    assert isinstance(make_features({'type': 'modspec', 'mod_rates': [4]}), ModulationSpectrumFeatures)
    with pytest.raises(ValueError):
        make_features({'type': 'nope'})
    cfg = ExperimentConfig.from_dict({'task': {'name': 'fm'},
                                      'features': {'type': 'finestructure', 'carrier': 4000}})
    cond = next(cfg.expand())
    assert isinstance(cond.features, FineStructureFeatures)
    assert cond.key
