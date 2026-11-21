'''
Same-frequency inhibition-excitation (SFIE) CN and IC stages.

Default parameters reproduce the canonical ``Verhulstetal2018Model/ic_cn2018``
exactly: each stage is ``A * (h_ex * x - S * h_in * delay(x))`` with
second-order low-pass kernels from the bilinear transform. With these time
constants the IC is a band-pass modulation filter with a best modulation
frequency near 80-100 Hz, which suits EFRs but strongly attenuates 4 Hz
envelopes; use :class:`cgsim.central.carney.CarneyIC` (BMF bank) or read
out the CN for slow-modulation tasks.

The Verhulst stages are linear and unrectified. ``rectify=True`` applies
half-wave rectification after each stage, as in rate-based Nelson & Carney
(2004) implementations, which makes gain interact with the input level.
'''
import numpy as np
from scipy import signal

from ..registry import CENTRAL
from .base import CentralBackend


def bilinear_lowpass(fs, tau):
    '''
    Second-order low-pass from the bilinear transform (ic_cn2018).
    '''
    m = 2 * tau * fs
    a = (m - 1) / (m + 1)
    b = 1.0 / (m + 1) ** 2 * np.array([1, 2, 1])
    a = np.array([1, -2 * a, a ** 2])
    return b, a


def delay(x, d, fs):
    '''
    Delay ``x`` along the last axis by ``d`` seconds, zero-filling.
    '''
    n = int(round(d * fs))
    if n == 0:
        return x
    y = np.zeros_like(x)
    y[..., n:] = x[..., :-n]
    return y


def sfie_stage(x, fs, A, S, tau_ex, tau_in, inh_delay, rectify=False):
    '''
    One SFIE stage applied along the last axis of ``x``.
    '''
    b_ex, a_ex = bilinear_lowpass(fs, tau_ex)
    b_in, a_in = bilinear_lowpass(fs, tau_in)
    ex = signal.lfilter(b_ex, a_ex, x, axis=-1)
    inh = signal.lfilter(b_in, a_in, delay(x, inh_delay, fs), axis=-1)
    y = A * (ex - S * inh)
    if rectify:
        np.clip(y, 0, None, out=y)
    return y


@CENTRAL.register('sfie')
class SFIE(CentralBackend):
    '''
    Verhulst et al. (2018) CN and IC.

    Parameters
    ----------
    cn, ic : dict, optional
        Overrides for each stage's ``A``, ``S``, ``tau_ex``, ``tau_in`` and
        ``inh_delay`` (s). Defaults are the canonical values.
    rectify : bool
        Half-wave rectify each stage's output.
    post_noise, output_stage :
        See :class:`~cgsim.central.base.CentralBackend`.
    '''
    stages = ('an', 'cn', 'ic')
    output_stage = 'ic'

    CN_DEFAULT = {'A': 1.5, 'S': 0.6, 'tau_ex': 0.5e-3, 'tau_in': 2e-3, 'inh_delay': 1e-3}
    IC_DEFAULT = {'A': 1.0, 'S': 1.5, 'tau_ex': 0.5e-3, 'tau_in': 2e-3, 'inh_delay': 2e-3}

    def __init__(self, cn=None, ic=None, rectify=False, post_noise=None, output_stage=None,
                 pre_noise=None):
        self.cn = {**self.CN_DEFAULT, **(cn or {})}
        self.ic = {**self.IC_DEFAULT, **(ic or {})}
        self.rectify = bool(rectify)
        super().__init__(post_noise, output_stage, pre_noise)

    def _config(self):
        return {'cn': self.cn, 'ic': self.ic, 'rectify': self.rectify}

    def _process(self, x, fs, cf, gains, rng):
        info = {'dims': ['cf', 'time'], 'coords': {'cf': cf}, 'fs': fs}
        an = self._noise('an', self._gain(gains, 'an', x), rng, self._gain_bcast(gains, 'an'))
        cn = sfie_stage(an, fs, rectify=self.rectify, **self._stage_args(self.cn))
        cn = self._noise('cn', self._gain(gains, 'cn', cn), rng, self._gain_bcast(gains, 'cn'))
        ic = sfie_stage(cn, fs, rectify=self.rectify, **self._stage_args(self.ic))
        ic = self._noise('ic', self._gain(gains, 'ic', ic), rng, self._gain_bcast(gains, 'ic'))
        return {'an': (an, info), 'cn': (cn, info), 'ic': (ic, info)}

    @staticmethod
    def _stage_args(p):
        return {'A': p['A'], 'S': p['S'], 'tau_ex': p['tau_ex'], 'tau_in': p['tau_in'],
                'inh_delay': p['inh_delay']}
