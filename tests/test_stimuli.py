'''
Acoustic verification of the FM, AM and STM detection tasks.

Tokens are shortened (0.2 s steady + 0.3 s modulated) to keep the suite
fast; the checks do not depend on duration.
'''
import numpy as np
import pytest
from scipy import signal

from cgsim import TASK
from cgsim.stimuli.common import rms_to_level

pytest.importorskip('psiaudio')

SHORT = {'steady': 0.2, 'modulated': 0.3}
TASKS = ('fm', 'am', 'stm')


def make(name, **kw):
    return TASK.create(name, **{**SHORT, **kw})


def max_value(task):
    return task.default_values()[-1]


def zero_value(task):
    # Value that produces no modulation.
    return 0.0 if task.registry_name == 'fm' else -np.inf


def sinfit(y, t, f):
    '''
    Least-squares fit y = c + a sin(2 pi f t + phi); returns c, a, phi.
    '''
    X = np.column_stack([np.ones_like(t), np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b[0], np.hypot(b[1], b[2]), np.arctan2(b[2], b[1])


def band_fraction(x, fs, lo, hi):
    X = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.size, 1 / fs)
    return X[(f >= lo) & (f <= hi)].sum() / X.sum()


def stm_components(task, x, chunk=4000):
    '''
    Complex amplitudes of every carrier tone and its +-fm sidebands over the
    modulated plateau, from a joint least-squares fit.

    Returns
    -------
    comp : dict from task.components()
    C, U, L : complex arrays
        Carrier, upper and lower sideband amplitudes (a e^{j theta}).
    '''
    comp = task.components()
    f = comp['freq']
    freqs = np.concatenate([f, f + task.mod_rate, f - task.mod_rate])
    k = freqs.size
    sl = task.layout.mod_plateau
    t, y = task.layout.t[sl], x[sl]
    gram = np.zeros((2 * k, 2 * k))
    rhs = np.zeros(2 * k)
    # Accumulate the normal equations in blocks of samples to bound memory.
    for s0 in range(0, t.size, chunk):
        ph = 2 * np.pi * np.outer(t[s0:s0 + chunk], freqs)
        X = np.hstack([np.cos(ph), np.sin(ph)])
        gram += X.T @ X
        rhs += X.T @ y[s0:s0 + chunk]
    b = np.linalg.solve(gram, rhs)
    z = b[:k] - 1j * b[k:]
    n = f.size
    return comp, z[:n], z[n:2 * n], z[2 * n:]


# --- registry and interface -------------------------------------------------

def test_registry():
    assert set(TASKS) <= set(TASK.available())
    # The vowel task is an identification task, not a detection task, so it
    # is used directly (cgsim.stimuli.speech) rather than through TASK.
    assert 'speech' not in TASK.available()


@pytest.mark.parametrize('name', TASKS)
def test_interface(name):
    task = make(name)
    assert task.duration == pytest.approx(0.5)
    assert task.analysis_window() == pytest.approx((0.2, 0.5))
    v = task.default_values()
    assert np.all(np.diff(v) > 0) and task.increasing_is_easier
    assert task.reference(0).shape == task.target(v[-1], 0).shape == (50000,)
    # Every constructor argument is part of the config and the key.
    assert make(name, mod_rate=8).key != task.key
    assert make(name, level_rove=10).config()['level_rove'] == 10


def test_fm_percent():
    assert make('fm').percent(40) == pytest.approx(1.0)


# --- determinism ---------------------------------------------------------------

@pytest.mark.parametrize('name', TASKS)
def test_tokens_are_frozen(name):
    task = make(name)
    v = max_value(task)
    np.testing.assert_array_equal(task.target(v, 3), task.target(v, 3))
    np.testing.assert_array_equal(task.reference(3), make(name).reference(3))
    assert not np.allclose(task.target(v, 3), task.target(v, 4))
    assert not np.allclose(task.reference(3), make(name, seed=1).reference(3))
    # Reference and target of the same token use independent carriers.
    z = zero_value(task)
    assert not np.allclose(task.reference(3), task.target(z, 3))


@pytest.mark.parametrize('name', TASKS)
def test_carrier_is_shared_across_values(name):
    # Within a token only the modulation changes with the adaptive value,
    # so the steady segment is identical.
    task = make(name)
    n = task.layout.n_steady
    a = task.target(task.default_values()[0], 2)
    b = task.target(max_value(task), 2)
    np.testing.assert_allclose(a[:n], b[:n], rtol=0, atol=1e-12)


# --- level calibration and RMS equalization -----------------------------------

@pytest.mark.parametrize('name', TASKS)
@pytest.mark.parametrize('level', [40.0, 60.0, 75.0])
def test_level_calibration(name, level):
    task = make(name, level=level)
    L = task.layout
    for x in (task.reference(0), task.target(max_value(task), 0)):
        assert rms_to_level(x[L.steady_plateau]) == pytest.approx(level, abs=0.01)
        assert rms_to_level(x[L.mod_plateau]) == pytest.approx(level, abs=0.01)


@pytest.mark.parametrize('name', TASKS)
def test_rms_equal_modulated_vs_unmodulated(name):
    task = make(name)
    L = task.layout
    for token in range(3):
        ref = rms_to_level(task.reference(token)[L.mod_plateau])
        for v in task.default_values():
            x = task.target(v, token)
            mod = rms_to_level(x[L.mod_plateau])
            assert abs(mod - rms_to_level(x[L.steady_plateau])) < 0.1
            assert abs(mod - ref) < 0.1


@pytest.mark.parametrize('name', ('am', 'stm'))
def test_expected_equalization(name):
    # Without the exact correction, segment levels still match on average.
    task = make(name, equalize='expected')
    L = task.layout
    d = []
    for token in range(10):
        x = task.target(0.0, token)
        d.append(rms_to_level(x[L.mod_plateau]) - rms_to_level(x[L.steady_plateau]))
    assert abs(np.mean(d)) < 0.2


@pytest.mark.parametrize('name', TASKS)
def test_level_rove(name):
    rove = 10.0
    task = make(name, level_rove=rove)
    plain = make(name)
    L = task.layout
    levels = []
    for token in range(8):
        x = task.target(max_value(task), token)
        y = plain.target(max_value(task), token)
        shift = rms_to_level(x[L.steady_plateau]) - 60
        levels.append(shift)
        assert abs(shift) <= rove / 2 + 1e-9
        # The rove scales the token without changing the carrier.
        np.testing.assert_allclose(x, y * 10 ** (shift / 20), rtol=1e-9, atol=1e-15)
    assert np.std(levels) > 1


# --- FM ------------------------------------------------------------------------

@pytest.mark.parametrize('deviation', [2.0, 16.0, 64.0])
def test_fm_instantaneous_frequency(deviation):
    task = make('fm')
    L = task.layout
    x = task.target(deviation, 5)
    inst = np.diff(np.unwrap(np.angle(signal.hilbert(x)))) * task.fs / (2 * np.pi)
    t_mod = L.t_mod[:-1] + 0.5 / task.fs
    edge = 2000      # skip Hilbert edge effects and ramps
    sl = slice(L.n_steady + edge, L.n - edge)
    c, a, phi = sinfit(inst[sl], t_mod[sl], task.mod_rate)
    assert c == pytest.approx(task.fc, abs=0.01)
    assert a == pytest.approx(deviation, rel=1e-3)
    assert phi == pytest.approx(0, abs=1e-3)    # sine phase, starting at zero
    steady = inst[L.n_ramp + edge:L.n_steady - edge]
    assert np.abs(steady - task.fc).max() < 0.01
    # Modulation rate from the spectrum of the instantaneous frequency.
    seg = inst[sl] - inst[sl].mean()
    n_fft = 2 ** 20
    f = np.fft.rfftfreq(n_fft, 1 / task.fs)
    assert f[np.argmax(np.abs(np.fft.rfft(seg, n_fft)))] == pytest.approx(task.mod_rate, abs=0.2)


def test_fm_onset_is_phase_continuous():
    task = make('fm')
    L = task.layout
    x = task.target(max_value(task), 1)
    i = L.n_steady
    # No step in the waveform: sample-to-sample changes at the onset are no
    # larger than anywhere else in the plateau.
    d = np.abs(np.diff(x))
    assert d[i - 50:i + 50].max() <= d[L.n_ramp:L.n - L.n_ramp].max() * 1.001
    # Instantaneous frequency equals the carrier at the onset.
    f = task.instantaneous_frequency(max_value(task))
    assert f[i] == pytest.approx(task.fc) and f[i - 1] == task.fc
    # Reference: random starting phase differs across tokens.
    p = [np.angle(signal.hilbert(task.reference(k))[1000]) for k in range(4)]
    assert np.ptp(p) > 0.1


# --- AM ------------------------------------------------------------------------

@pytest.mark.parametrize('depth_db', [-20.0, -6.0, 0.0])
def test_am_envelope_depth_and_rate(depth_db):
    task = make('am')
    L = task.layout
    sl = L.mod_plateau
    m = 10 ** (depth_db / 20)
    direct = []
    for token in range(5):
        x = task.target(depth_db, token)
        x0 = task.target(-np.inf, token)
        env = np.abs(signal.hilbert(x))
        # Dividing by the same token's unmodulated envelope removes the
        # intrinsic noise fluctuations and isolates the applied modulator.
        ratio = env / np.abs(signal.hilbert(x0))
        c, a, phi = sinfit(ratio[sl], L.t_mod[sl], task.mod_rate)
        assert a / c == pytest.approx(m, rel=2e-3)
        assert phi == pytest.approx(task.mod_phase, abs=0.01)
        c, a, _ = sinfit(env[sl], L.t_mod[sl], task.mod_rate)
        direct.append(a / c)
    # Direct estimate from the noise envelope is unbiased within noise.
    assert np.mean(direct) == pytest.approx(m, abs=0.05)


def test_am_modulation_spectrum_peak():
    task = make('am', modulated=1.0)
    L = task.layout
    env = np.abs(signal.hilbert(task.target(0.0, 0)))[L.mod_plateau]
    env = env - env.mean()
    n_fft = 2 ** 21
    f = np.fft.rfftfreq(n_fft, 1 / task.fs)
    spec = np.abs(np.fft.rfft(env, n_fft))
    assert f[np.argmax(spec[f < 100])] == pytest.approx(task.mod_rate, abs=0.25)


def test_am_band_edges():
    task = make('am')
    fl, fh = task.band
    assert (fl, fh) == pytest.approx((4000 / np.sqrt(2), 4000 * np.sqrt(2)))
    for x in (task.reference(0), task.target(0.0, 0)):
        assert band_fraction(x, task.fs, fl * 0.95, fh * 1.05) > 0.9999
        f, p = signal.welch(x, task.fs, nperseg=8192)
        inside = p[(f > fl * 1.05) & (f < fh * 0.95)].mean()
        outside = p[(f < fl * 0.85) | (f > fh * 1.15)].max()
        assert 10 * np.log10(outside / inside) < -35


# --- STM -----------------------------------------------------------------------

@pytest.mark.parametrize('direction, density, depth_db, phase',
                         [('up', 2.0, -6.0, 0.0), ('down', 2.0, -12.0, 1.0),
                          ('up', 1.0, 0.0, 0.0)])
def test_stm_ripple(direction, density, depth_db, phase):
    task = make('stm', direction=direction, ripple_density=density, ripple_phase=phase)
    comp, C, U, L = stm_components(task, task.target(depth_db, 1))
    target = comp['band'] == 0
    m = (np.abs(U) + np.abs(L)) / np.abs(C)
    np.testing.assert_allclose(m[target], 10 ** (depth_db / 20), rtol=1e-6)
    assert m[~target].max() < 1e-6                      # flankers unmodulated
    # Sideband phase re carrier = ripple phase - s * 2 pi Omega x (+ const).
    dphi = np.unwrap(np.angle(U[target]) - np.angle(C[target]))
    slope, intercept = np.polyfit(comp['x'][target], dphi, 1)
    assert slope / (2 * np.pi) == pytest.approx(-task.ripple_sign() * density, abs=1e-6)
    # Intercept at fc: ripple_phase - 2 pi w t0 - pi / 2 (fit on absolute time).
    expected = phase - 2 * np.pi * task.mod_rate * task.layout.n_steady / task.fs - np.pi / 2
    assert np.angle(np.exp(1j * (intercept - expected))) == pytest.approx(0, abs=1e-6)


def test_stm_tone_density_and_spectrum():
    task = make('stm', tones_per_octave=24)
    comp = task.components()
    assert np.sum(comp['band'] == 0) == 24
    assert np.allclose(np.diff(comp['x']), 1 / 24)
    # Flat spectrum: power per tone proportional to frequency.
    p = comp['amplitude'] ** 2
    np.testing.assert_allclose(p / comp['freq'], p[0] / comp['freq'][0])
    eq = make('stm', spectrum='equal').components()['amplitude']
    np.testing.assert_allclose(eq, eq[0])


def test_stm_band_edges_and_flankers():
    task = make('stm')
    e = task.band_edges()
    assert e['target'] == pytest.approx((4000 / np.sqrt(2), 4000 * np.sqrt(2)))
    assert e['lower'] == pytest.approx((1000 * np.sqrt(2), 2000 * np.sqrt(2)))
    assert e['upper'] == pytest.approx((4000 * np.sqrt(2), 8000 * np.sqrt(2)))
    x = task.reference(0)
    assert band_fraction(x, task.fs, e['lower'][0] * 0.99, e['upper'][1] * 1.01) > 0.9999
    # Flat spectrum: each band's power share equals its share of bandwidth.
    width = {k: hi - lo for k, (lo, hi) in e.items()}
    total = sum(width.values())
    comp = task.components()
    for k, band in (('lower', -1), ('target', 0), ('upper', 1)):
        share = np.sum(comp['amplitude'][comp['band'] == band] ** 2) / np.sum(comp['amplitude'] ** 2)
        assert share == pytest.approx(width[k] / total, rel=0.02)
    # Gaps, widths and relative level are honoured.
    g = make('stm', flank_gap=0.5, flank_width=(0.5, 0.0), flank_level=-10)
    e = g.band_edges()
    assert e['upper'] is None
    assert e['lower'] == pytest.approx((4000 * 2 ** -1.5, 4000 * 2 ** -1.0))
    x = g.reference(0)
    assert band_fraction(x, g.fs, e['lower'][1] * 1.02, e['target'][0] * 0.98) < 1e-4
    comp = g.components()
    lower = comp['band'] == -1
    target = comp['band'] == 0
    # Relative spectrum level: compare power density per Hz in the two bands.
    dens = lambda sel: np.sum(comp['amplitude'][sel] ** 2) / np.ptp(comp['freq'][sel])
    assert 10 * np.log10(dens(lower) / dens(target)) == pytest.approx(-10, abs=0.5)


# --- onset of modulation --------------------------------------------------------

@pytest.mark.parametrize('name', ('am', 'stm'))
def test_modulation_onset_is_continuous(name):
    task = make(name)
    L = task.layout
    i = L.n_steady
    x = task.target(0.0, 1)
    x0 = task.target(-np.inf, 1)
    rms = np.sqrt(np.mean(x0[L.steady_plateau] ** 2))
    d = np.abs(x - x0) / rms
    # Identical before the onset, and the modulation grows from zero.
    assert d[:i].max() < 1e-9
    assert d[i:i + 100].max() < 0.01                 # first 1 ms
    assert d[i + L.n_depth_ramp:].max() > 0.5        # fully modulated later


# --- periphery ------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize('name', TASKS)
def test_periphery_accepts_stimulus(name):
    from cgsim import PERIPHERY, HearingProfile
    from cgsim.data import validate_an_response
    kw = {} if name == 'fm' else {'depth_ramp': 0.005}
    task = TASK.create(name, steady=0.02, modulated=0.04, ramp=0.005, **kw)
    an = PERIPHERY.create('verhulst2018').run(task.target(max_value(task), 0), task.fs,
                                               HearingProfile())
    validate_an_response(an)
    r = an.sel(cf=4000, method='nearest').sel(time=slice(*task.analysis_window())).mean('time')
    assert float(r.sel(fiber='HSR')) > float(r.sel(fiber='LSR')) > 0


def test_stm_random_ripple_phase():
    '''Random ripple phase varies by token and role; carriers and keys are unaffected.'''
    task = make('stm', ripple_phase='random', tones_per_octave=50)
    fixed = make('stm', tones_per_octave=50)
    phases = [task.ripple_start_phase(k, 'target') for k in range(6)]
    assert len(set(np.round(phases, 6))) == 6
    assert all(0 <= p < 2 * np.pi for p in phases)
    assert task.ripple_start_phase(0, 'target') != task.ripple_start_phase(0, 'reference')
    # Same carrier phases and rove as the fixed-phase task.
    np.testing.assert_array_equal(task.tone_phases(3, 'target')[0], fixed.tone_phases(3, 'target')[0])
    # The modulated waveform uses the drawn phase (sideband phase at fc).
    comp, C, U, L = stm_components(task, task.target(-6.0, 2))
    t0 = task.layout.n_steady / task.fs
    target = comp['band'] == 0
    dphi = np.unwrap(np.angle(U[target]) - np.angle(C[target]))
    _, intercept = np.polyfit(comp['x'][target], dphi, 1)
    expected = task.ripple_start_phase(2, 'target') - 2 * np.pi * task.mod_rate * t0 - np.pi / 2
    assert np.angle(np.exp(1j * (intercept - expected))) == pytest.approx(0, abs=1e-6)


def test_stm_defaults_keep_cache_key():
    '''New options enter the config only when not default.'''
    cfg = make('stm').config()
    assert 'power_normalize' not in cfg
    assert make('stm', power_normalize=False).config()['power_normalize'] is False


def test_stm_unnormalized_full_modulation():
    '''Mehraei layout: modulated throughout, linear 1 + m sin, sidebands add power.'''
    kw = dict(steady=0.0, modulated=0.5, ramp=0.02, depth_ramp=0.0, equalize='none',
              power_normalize=False, flank_width=0.0, tones_per_octave=50, ripple_phase='random')
    task = make('stm', **kw)
    assert task.analysis_window() == pytest.approx((0.0, 0.5))
    comp, C, U, L = stm_components(task, task.target(0.0, 1))
    m = (np.abs(U) + np.abs(L)) / np.abs(C)
    np.testing.assert_allclose(m[comp['band'] == 0], 1.0, rtol=1e-6)
    # Carrier amplitude is the same as in the unmodulated reference (no normalisation).
    _, C0, _, _ = stm_components(task, task.target(-np.inf, 1))
    np.testing.assert_allclose(np.abs(C), np.abs(C0), rtol=1e-6)
    with pytest.raises(ValueError):
        make('stm', **{**kw, 'equalize': 'exact'})


def _psiaudio_stm(task, value, token, role='target'):
    '''
    The cgsim STM waveform rebuilt with psiaudio.stim.stm (method='sum'):
    target-band tones with the ripple, flanker tones unmodulated, then the
    same level scaling and ramps. Needs steady=0 (psiaudio has no depth ramp).
    '''
    from psiaudio import stim as pstim
    from cgsim.stimuli.common import depth_db_to_m, level_to_rms
    assert task.steady == 0 and task.depth_ramp == 0 and task.equalize != 'exact'
    comp = task.components()
    phases, rove = task.tone_phases(token, role)
    m = depth_db_to_m(value)
    tgt = comp['band'] == 0
    f_t = comp['freq'][tgt]
    s = task.ripple_sign()
    # cgsim: 1 + m sin(2 pi (w t - s Omega x) + rp), x = log2(f / fc).
    # psiaudio: 1 + d cos(2 pi cps t + 2 pi cpo log2(f / f_min) + rp').
    rp = task.ripple_start_phase(token, role) \
        - 2 * np.pi * s * task.ripple_density * np.log2(f_t.min() / task.fc) - np.pi / 2
    kw = dict(fs=task.fs, duration=task.duration, amplitude=None, method='sum', mod_type='linear')
    x = np.zeros(task.layout.n)
    # Equal-amplitude tones within each band: one call per band with that amplitude.
    for band in (-1, 0, 1):
        sel = comp['band'] == band
        if not sel.any():
            continue
        amp = comp['amplitude'][sel]
        assert np.allclose(amp, amp[0])
        x += pstim.stm(frequency=comp['freq'][sel], level=amp[0] / np.sqrt(2), phase=phases[sel],
                       depth=m if band == 0 else 0.0, cps=task.mod_rate,
                       cpo=-s * task.ripple_density if band == 0 else 0.0,
                       ripple_phase=rp if band == 0 else 0.0,
                       normalize=task.power_normalize, **kw)
    x = x * level_to_rms(task.level + rove)
    return x * task.layout.onset_offset_envelope()


MEHRAEI = dict(fc=4000, bandwidth=1.0, tones_per_octave=1000, spectrum='equal',
               flank_width=(3.0, 0.0), flank_gap=0.0, flank_level=-15.0, mod_rate=4,
               ripple_phase='random', level=86, level_rove=5.0, steady=0.0, modulated=0.5,
               ramp=0.02, depth_ramp=0.0, equalize='none', power_normalize=False)


@pytest.mark.slow
@pytest.mark.parametrize('density, direction, value, normalize',
                         [(2.0, 'up', 0.0, False), (4.0, 'down', -12.0, False),
                          (0.5, 'up', -6.0, False), (2.0, 'down', -3.0, True)])
def test_stm_matches_psiaudio(density, direction, value, normalize):
    '''cgsim's STM equals psiaudio.stim.stm for the Mehraei et al. (2014) stimulus.'''
    stim_mod = pytest.importorskip('psiaudio.stim')
    if 'method' not in stim_mod.stm.__code__.co_varnames:
        pytest.skip("psiaudio without stm(method='sum') (fix-stm branch)")
    task = TASK.create('stm', **{**MEHRAEI, 'ripple_density': density, 'direction': direction,
                                 'power_normalize': normalize})
    for token in (0, 5):
        a = task.target(value, token)
        b = _psiaudio_stm(task, value, token)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(a).max())
    a = task.reference(3)
    b = _psiaudio_stm(task, -np.inf, 3, role='reference')
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(a).max())
