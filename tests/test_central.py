'''
Tests of the central backends: shapes and dims, modulation tuning measured
with synthetic SAM / moving-ripple inputs, gain linearity and internal
noise calibration. Inputs are synthetic population rates, so no cochlear
run is needed.
'''
import numpy as np
import pytest
import xarray as xr

from cgsim import CENTRAL, CentralGain
from cgsim.central.carney import CarneyIC, linear_bmf, tau_for_bmf
from cgsim.central.dau1997 import (adaptation_loops, calibrate_internal_noise, dprime_mafc,
                                   modulation_centres)


FS = 20e3


def sam_population(fms, dur, r0=2000.0, depth=1.0, cfs=(1000.0, 4000.0), fs=FS):
    '''
    SAM population rates, one trial per modulation frequency (0 = unmodulated).
    '''
    t = np.arange(int(dur * fs)) / fs
    x = np.stack([r0 * (1 + (depth if f > 0 else 0) * np.sin(2 * np.pi * f * t)) for f in fms])
    x = np.repeat(x[:, np.newaxis], len(cfs), 1)
    return xr.DataArray(x, dims=('trial', 'cf', 'time'), coords={'cf': list(cfs)},
                        attrs={'fs': fs})


def ripple_population(rate, scale, direction, dur=1.0, fs=2000.0, n_cf=400, depth=0.5):
    cf = np.geomspace(125, 8000, n_cf)
    t = np.arange(int(dur * fs)) / fs
    x = np.log2(cf / 125)
    sign = -1 if direction == 'up' else 1
    v = 1000 * (1 + depth * np.cos(2 * np.pi * (rate * t[np.newaxis] + sign * scale * x[:, np.newaxis])))
    return xr.DataArray(v, dims=('cf', 'time'), coords={'cf': cf}, attrs={'fs': fs})


def steady_mean(out, fms, dur, skip=10):
    '''
    Mean over an integer number of modulation periods at the end of each
    trial (skipping the last samples, which carry resampling edge effects).
    '''
    fs = out.attrs['fs']
    vals = []
    for i, f in enumerate(fms):
        win = np.floor((dur - 0.3) * f) / f if f > 0 else dur - 0.3
        n = int(round(win * fs))
        vals.append(out.isel(trial=i).values[..., -n - skip:-skip].mean(-1))
    return np.array(vals)


def log_peak(f, y, mode='max'):
    '''
    Peak of y(f) with parabolic interpolation on a log-frequency axis.
    '''
    y = np.asarray(y, dtype=float)
    i = int(np.argmax(y) if mode == 'max' else np.argmin(y))
    if i in (0, len(y) - 1):
        return float(f[i])
    a, b, c = y[i - 1:i + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    lf = np.log(f)
    return float(np.exp(lf[i] + d * (lf[i + 1] - lf[i])))


def small_population(n_trial=2, n_cf=6, dur=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = 1000 + 500 * rng.random((n_trial, n_cf, int(dur * FS)))
    return xr.DataArray(x, dims=('trial', 'cf', 'time'),
                        coords={'cf': np.geomspace(500, 8000, n_cf)}, attrs={'fs': FS})


@pytest.mark.parametrize('name, dims', [
    ('carney_ic', ('trial', 'type', 'bmf', 'cf', 'time')),
    ('dau1997', ('trial', 'bmf', 'cf', 'time')),
    ('casp', ('trial', 'bmf', 'cf', 'time')),
    ('chi_ru_shamma', ('trial', 'rate', 'scale', 'cf', 'time')),
])
def test_backend_dims(name, dims):
    backend = CENTRAL.create(name)
    out = backend.process(small_population())
    assert out.dims == dims
    assert out.attrs['fs'] > 0
    assert np.all(np.isfinite(out.values))
    for d in dims[1:-2]:
        assert d in out.coords


def test_carney_tau_rule_linear():
    ic = CarneyIC.IC_DEFAULT
    from cgsim.central.sfie import SFIE
    for b in (2, 4, 8, 16, 32, 64):
        tau = tau_for_bmf(b)
        assert abs(linear_bmf(tau, ic, SFIE.CN_DEFAULT) / b - 1) < 0.01


def test_carney_rate_mtf():
    '''
    BE rate MTFs peak near their BMF; BS rates dip below the unmodulated
    rate near the BMF.
    '''
    ic = CarneyIC(bmf=(4.0, 32.0), fs_out=1000.0)
    fms = np.geomspace(1, 128, 29)
    dur = 2.8
    r = steady_mean(ic.process(sam_population(np.r_[0, fms], dur)), np.r_[0, fms], dur)
    # r: (fm, type, bmf, cf)
    be4 = log_peak(fms, r[1:, 0, 0, 0])
    be32 = log_peak(fms, r[1:, 0, 1, 0])
    assert 3.6 < be4 < 4.4
    assert 25 < be32 < 36
    assert r[0, 0, :, 0].max() < 1e-6  # BE silent to unmodulated input
    for j in range(2):
        assert r[1:, 1, j, 0].min() < 0.8 * r[0, 1, j, 0]
    np.testing.assert_allclose(r[..., 0], r[..., 1])  # same at every CF


def test_adaptation_steady_state():
    # From silence the 500 ms loop needs several seconds to settle.
    x = np.ones((2, 10000))
    x[1] = 1e-5
    y = adaptation_loops(x, 1e3, init='silence', limit=0)
    np.testing.assert_allclose(y[:, -1], [100.0, 0.0], atol=0.5)
    # 'first' starts adapted: no onset overshoot for a constant input.
    y = adaptation_loops(x[:1], 10e3, init='first')
    np.testing.assert_allclose(y[0], 100.0, atol=1e-6)


def test_overshoot_limit():
    x = np.full((1, 5000), 1e-5)
    x[:, 1000:] = 1.0
    peak_lim = adaptation_loops(x, 10e3, init='silence', limit=10).max()
    peak_free = adaptation_loops(x, 10e3, init='silence', limit=0).max()
    assert peak_lim < peak_free


def test_modulation_centres():
    np.testing.assert_allclose(modulation_centres(150),
                               [0, 5, 10, 16.6667, 27.7778, 46.2963, 77.1605, 128.6008],
                               rtol=1e-4)


@pytest.mark.parametrize('name', ['dau1997', 'casp'])
def test_modulation_filter_tuning(name):
    backend = CENTRAL.create(name)
    fms = np.geomspace(4, 256, 25)
    dur = 1.6
    pop = sam_population(np.r_[0, fms], dur, depth=0.5)
    out = backend.process(pop)
    n = int(1.0 * out.attrs['fs'])
    y = out.values[..., -n - 20:-20].astype(float)
    rms = np.sqrt((y ** 2).mean(-1))
    resp = rms[1:] - rms[0]
    mfc = out['bmf'].values
    for f in (10.0, 27.7778, 77.1605):
        k = int(np.argmin(np.abs(mfc - f)))
        assert abs(log_peak(fms, resp[:, k, 0]) / mfc[k] - 1) < 0.1


def test_casp_cf_limit():
    out = CENTRAL.create('casp').process(small_population(n_cf=2).assign_coords(cf=[200.0, 4000.0]))
    mfc = out['bmf'].values
    above = mfc > 50.0
    assert np.all(out.isel(cf=0).values[:, above] == 0)
    assert np.any(out.isel(cf=1).values[:, above] != 0)


@pytest.mark.parametrize('direction, sign', [('up', 1), ('down', -1)])
def test_strf_ripple_peak(direction, sign):
    backend = CENTRAL.create('chi_ru_shamma')
    out = backend.process(ripple_population(4.0, 2.0, direction))
    m = out.isel(cf=slice(24, -24), time=slice(50, -50)).mean(['cf', 'time'])
    i, j = np.unravel_index(int(np.argmax(m.values)), m.shape)
    assert float(m['rate'][i]) == sign * 4.0
    assert float(m['scale'][j]) == 2.0
    # Direction selectivity: the mirror cell responds far less.
    assert float(m.sel(rate=-sign * 4.0, scale=2.0)) < 0.05 * float(m[i, j])


def test_strf_upstream_and_reduce():
    backend = CENTRAL.create('chi_ru_shamma', upstream={'name': 'sfie', 'stage': 'cn'},
                             reduce='time', rates=(4.0,), scales=(1.0, 2.0))
    pop = small_population(n_cf=40)
    out = backend.process(pop)
    assert out.sizes['time'] == 1 and out.sizes['rate'] == 2


LINEAR_CASES = [
    ('sfie', {}, 'ic'), ('sfie', {}, 'cn'),
    ('carney_ic', {}, 'an'), ('carney_ic', {}, 'cn'), ('carney_ic', {}, 'ic'),
    ('dau1997', {}, 'adaptation'), ('dau1997', {}, 'modfb'),
    ('casp', {}, 'adaptation'), ('casp', {}, 'modfb'),
    ('chi_ru_shamma', {}, 'input'), ('chi_ru_shamma', {}, 'cortex'),
]


@pytest.mark.parametrize('name, params, stage', LINEAR_CASES)
def test_fixed_gain_scales_output(name, params, stage):
    '''
    With no post_noise, a fixed gain on these stages scales the output
    exactly (linear stages, or positively homogeneous rectification).
    '''
    backend = CENTRAL.create(name, **params)
    pop = small_population()
    g = CentralGain(mode='fixed', stages={stage: 2.5}).fixed_gains()
    ref = backend.process(pop).values
    np.testing.assert_allclose(backend.process(pop, g).values, 2.5 * ref, rtol=1e-4,
                               atol=1e-4 * np.abs(ref).max())


@pytest.mark.parametrize('name', ['dau1997', 'casp'])
def test_gain_before_adaptation_is_compressed(name):
    backend = CENTRAL.create(name)
    pop = small_population()
    ref = backend.process(pop, stages=['adaptation']).values
    out = backend.process(pop, {'an': 2.5}, stages=['adaptation']).values
    ratio = np.median(out[..., 100:] / ref[..., 100:])
    assert 1.0 < ratio < 1.2


def test_per_cf_gain_and_noise():
    pop = small_population(n_cf=6)
    g = np.linspace(1, 2, 6)
    for name, stage in [('carney_ic', 'ic'), ('dau1997', 'modfb'), ('chi_ru_shamma', 'input')]:
        b = CENTRAL.create(name)
        ref = b.process(pop).values
        out = b.process(pop, {stage: g}).values
        if name != 'chi_ru_shamma':
            np.testing.assert_allclose(out, ref * g[:, np.newaxis], rtol=1e-4,
                                       atol=1e-4 * np.abs(ref).max())
        else:
            assert out.max() > ref.max()
        noisy = CENTRAL.create(name, post_noise={stage: 1.0})
        with pytest.raises(ValueError):
            noisy.process(pop)
        assert noisy.process(pop, rng=np.random.default_rng(0)).shape == ref.shape


def test_calibrate_internal_noise():
    rng = np.random.default_rng(1)
    ref = rng.random(200)
    tgt = ref + 0.05 * rng.standard_normal(200)
    sd = calibrate_internal_noise(ref, tgt, dprime=1.5)
    w = tgt - ref
    dv_r = (ref + sd * rng.standard_normal((4000, 200))) @ w
    dv_t = (tgt + sd * rng.standard_normal((4000, 200))) @ w
    d = (dv_t.mean() - dv_r.mean()) / np.sqrt(0.5 * (dv_t.var() + dv_r.var()))
    assert abs(d - 1.5) < 0.1
    assert abs(dprime_mafc(0.707, 3) - 1.27) < 0.02
    assert abs(dprime_mafc(0.76, 2) - 1.0) < 0.02


def test_carney_bs_fixed_tau_and_delay():
    '''
    BS 'tau_in' (absolute) equal to tau_in_ratio x tau_ex reproduces the ratio
    rule; 'inh_delay' changes the output (Carney et al. 2015 LPBR cell).
    '''
    import numpy as np
    from cgsim.central.carney import CarneyIC
    fs, t = 10000.0, np.arange(4000) / 10000.0
    x = (200 * (1 + np.sin(2 * np.pi * 64 * t)))[None]
    ref = CarneyIC(bmf=[64.0], fs_internal=fs)
    tau = ref.tau_ex[0]
    same = CarneyIC(bmf=[64.0], fs_internal=fs, bs={'tau_in': 1.5 * tau})
    late = CarneyIC(bmf=[64.0], fs_internal=fs, bs={'tau_in': 5e-3, 'inh_delay': 0.7e-3})
    a, b, c = (m._ic_bank(x, fs) for m in (ref, same, late))
    np.testing.assert_allclose(a, b, rtol=1e-12)
    assert not np.allclose(a[:, 1], c[:, 1])
    np.testing.assert_allclose(a[:, 0], c[:, 0])      # BE unaffected
