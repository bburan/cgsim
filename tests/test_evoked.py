'''
Tests for click stimuli and evoked-potential backends.
'''
import numpy as np
import pytest

from cgsim import EVOKED
from cgsim.evoked import peak_measures
from cgsim.stimuli.click import click
from cgsim.stimuli.common import level_to_rms

FS = 20000.0
ONSET = 0.05


def test_click_level_and_polarity():
    x = click(fs=100e3, level=80, duration=0.1, onset=0.01, polarity='rarefaction')
    assert x.min() == pytest.approx(-np.sqrt(2) * level_to_rms(80))
    assert np.count_nonzero(x) == 10                       # 100 us at 100 kHz
    assert np.flatnonzero(x)[0] == 1000
    with pytest.raises(ValueError):
        click(polarity='both')


def _stages(scale=1.0, delay=0.0):
    '''Synthetic population responses: an onset burst per stage at increasing latency.'''
    n = int(0.6 * FS)
    t = np.arange(n) / FS - ONSET
    burst = lambda lat, w: np.exp(-0.5 * ((t - lat - delay) / w) ** 2)
    an = 100 + scale * 500 * burst(1.5e-3, 0.3e-3)[None].repeat(4, 0)
    cn = 50 + scale * 400 * burst(3.6e-3, 0.4e-3)[None].repeat(4, 0)
    ic = np.stack([10 + scale * 300 * burst(5.5e-3 + 1e-3 * j, 1e-3 * (1 + j))[None].repeat(4, 0)
                   for j in range(3)])
    return {'an': (an, FS), 'cn': (cn, FS), 'ic': (ic, FS, [8.0, 32.0, 64.0])}


def test_calibration_reproduces_targets():
    ep = EVOKED.create('unitary_kernels', ic_latency=0.006)
    st = _stages()
    ep.calibrate(st, onset=ONSET)
    out = ep.potentials(st, onset=ONSET)
    fs = out['fs']
    for grp, peaks in (('mlr', ep.mlr), ('llr', ep.llr)):
        for k, p in peaks.items():
            i = int(round((ONSET + p['latency']) * fs))
            assert out[grp][i] == pytest.approx(p['amplitude'], rel=1e-6)
    m = ep.measure(out, onset=ONSET)
    for k, p in ep.abr.items():
        assert m[k][1] == pytest.approx(p['amplitude'], rel=1e-6)
        assert m[k][0] == pytest.approx(p['model_latency'], abs=1 / fs)


def test_potentials_scale_and_shift_with_drive():
    ep = EVOKED.create('unitary_kernels', ic_latency=0.006)
    ep.calibrate(_stages(), onset=ONSET)
    base = ep.potentials(_stages(), onset=ONSET)
    half = ep.potentials(_stages(scale=0.5), onset=ONSET)
    late = ep.potentials(_stages(delay=0.004), onset=ONSET)
    for grp in ('abr', 'mlr', 'llr'):
        np.testing.assert_allclose(half[grp], 0.5 * base[grp], atol=1e-9)   # linear in the drive
    pk = lambda o: peak_measures(o['mlr'], o['fs'], ONSET, ep.mlr)['Pa'][0]
    assert pk(late) - pk(base) == pytest.approx(0.004, abs=2 / FS)        # latency follows the drive


def test_backend_key_changes_with_weights():
    a = EVOKED.create('unitary_kernels')
    b = EVOKED.create('unitary_kernels')
    assert a.key == b.key
    b.calibrate(_stages(), onset=ONSET)
    assert a.key != b.key


def test_abr_latency_follows_model_not_norm():
    '''A model with early waves (no acoustic delay) is calibrated and measured at its own latencies.'''
    ep = EVOKED.create('unitary_kernels', ic_latency=0.006)
    early = _stages(delay=-0.0008)
    ep.calibrate(early, onset=ONSET)
    assert ep.abr['I']['model_latency'] == pytest.approx(0.0015 - 0.0008, abs=3e-4)
    later = ep.measure(ep.potentials(_stages(delay=0.0002), onset=ONSET), onset=ONSET)
    base = ep.measure(ep.potentials(early, onset=ONSET), onset=ONSET)
    assert later['I'][0] - base['I'][0] == pytest.approx(0.001, abs=2 / FS)
