'''
Bank of SFIE inferior colliculus (IC) cells tuned to a set of best
modulation frequencies (BMFs).

Structure (Nelson & Carney 2004; Carney et al. 2015)::

    AN population -> CN (SFIE, fixed) -> BE IC cell (SFIE, one per BMF)
                                     \\-> BS IC cell: excited by CN,
                                         inhibited by the BE cell of the same BMF

Band-enhanced (BE) cells receive excitation and delayed, slower inhibition
from the CN; their rate-based modulation transfer function (MTF, mean rate
vs modulation frequency) is band-pass. Band-suppressed (BS) cells receive
excitation from the CN and inhibition from the BE cell, so their rate dips
near the BE cell's BMF (the "LPBR" cell of Carney et al. 2015).

BMF-to-time-constant rule
-------------------------
Every BE cell uses the same shape, scaled in time: ``tau_in = 1.5 tau_ex``
and inhibitory delay ``D = 2 tau_ex``, inhibition strength ``S = 1.5`` and
``A = 1``. A linear SFIE stage with all time constants proportional to
``tau_ex`` has a modulation gain peaking at ``f = k / tau_ex``; for this
shape alone ``k = 0.088``. The CN stage in front (Verhulst/Nelson-Carney
defaults) is not flat over 2-100 Hz, so ``tau_ex`` for each requested BMF
is found numerically (Brent's method) such that the modulation gain of the
complete linear CN -> IC chain (continuous-time second-order low-pass
kernels ``1 / (1 + j 2 pi f tau)^2``) peaks at that BMF. For the default
BMFs this gives ``tau_ex`` of about 44.5, 22.9, 12.5, 7.4, 4.1 and 1.7 ms for
2, 4, 8, 16, 32 and 64 Hz. ``CarneyIC.tau_ex`` holds the values used, and
:func:`tau_for_bmf` computes them. The rule is checked against the
time-domain model with SAM input in ``tests/test_central.py``
(``test_carney_tau_rule_linear``, ``test_carney_rate_mtf``) and in
``scripts/validate_central.py``. In that script the unrectified model's
modulation gain peaks at 2.2, 4.0, 8.0, 15.9, 32.1 and 63.4 Hz for the
default BMFs. With half-wave rectification, the rate MTF (mean rate vs
modulation frequency, 100 % SAM on a 2000 spikes/s population) peaks at
2.0, 4.0, 7.7, 14.0, 27.0 and 59.7 Hz. The rule therefore holds at low
BMFs, and rectification pulls the rate peaks of the 16-64 Hz cells
7-16 % low. BS rate minima fall at 2.0, 4.0, 7.5, 13.0, 22.4 and 48.0 Hz.

Rectification and central gain
------------------------------
Each stage is half-wave rectified by default (rate-based implementation of
the Nelson & Carney cells; without it, a linear cell's mean rate does not
depend on modulation frequency and BE/BS MTFs cannot be defined). Half-wave
rectification is positively homogeneous, ``max(g x, 0) = g max(x, 0)`` for
``g > 0``, so a pure fixed gain still scales the output exactly. Gain
interacts with level only once noise is added before a later rectifying
stage (e.g., ``post_noise={'cn': ...}``).

Memory
------
The CN runs at the input rate (CN time constants are 0.5-2 ms) in blocks of
rows; its output is then downsampled to ``fs_internal`` (default 2 kHz) for
the IC bank, and the IC output to ``fs_out``. The IC output holds
``n_type x n_bmf`` channels per CF, e.g. 2 x 6 x 1000 CFs x 1000 samples x
4 bytes = 48 MB per trial-second at ``fs_out = 1 kHz``.
'''
import numpy as np
from scipy import optimize, signal

from ..registry import CENTRAL
from .base import CentralBackend
from .common import (apply_row_gain, as_rows, blocks, from_rows, resample,
                     resampled_length, row_gain, row_gain_like)
from .sfie import SFIE, bilinear_lowpass, delay, sfie_stage


DEFAULT_BMF = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def lowpass_response(f, tau):
    '''
    Continuous-time response of the second-order low-pass kernel.

    The SFIE kernels are the bilinear transform of ``1 / (1 + s tau)^2``
    (the Laplace transform of an alpha function), so this matches the
    digital filters well below the Nyquist rate.
    '''
    return 1.0 / (1.0 + 2j * np.pi * np.asarray(f) * tau) ** 2


def sfie_response(f, A, S, tau_ex, tau_in, inh_delay):
    '''
    Linear (unrectified) modulation transfer function of one SFIE stage.
    '''
    f = np.asarray(f)
    return A * (lowpass_response(f, tau_ex)
                - S * np.exp(-2j * np.pi * f * inh_delay) * lowpass_response(f, tau_in))


def be_stage_params(tau_ex, ic):
    '''
    SFIE parameters of a BE cell with excitatory time constant ``tau_ex``.
    '''
    return {'A': ic['A'], 'S': ic['S'], 'tau_ex': tau_ex,
            'tau_in': ic['tau_in_ratio'] * tau_ex,
            'inh_delay': ic['delay_ratio'] * tau_ex}


def linear_bmf(tau_ex, ic, cn, f=None):
    '''
    Peak frequency (Hz) of the linear CN -> BE chain's modulation gain.
    '''
    if f is None:
        f = np.geomspace(0.05, 5000, 6000)
    h = sfie_response(f, **be_stage_params(tau_ex, ic)) * sfie_response(f, **cn)
    return float(f[np.argmax(np.abs(h))])


def tau_for_bmf(bmf, ic=None, cn=None):
    '''
    Excitatory time constant (s) of a BE cell with best modulation
    frequency ``bmf`` (Hz).

    Solves ``linear_bmf(tau_ex) = bmf`` with Brent's method on log scales.
    The peak frequency falls monotonically with ``tau_ex`` above the
    ``tau_ex`` that gives the highest reachable BMF; below it the CN stage's
    own low-pass dominates and the peak falls again. The search uses the
    monotonic branch only. With the canonical CN the highest reachable BMF
    is about 172 Hz (``tau_ex`` about 0.2 ms); higher BMFs raise ValueError.
    '''
    ic = {**CarneyIC.IC_DEFAULT, **(ic or {})}
    cn = {**SFIE.CN_DEFAULT, **(cn or {})}
    grid = np.geomspace(1e-5, 5.0, 200)
    peaks = np.array([linear_bmf(t, ic, cn) for t in grid])
    i_max = int(np.argmax(peaks))
    if bmf > peaks[i_max]:
        raise ValueError(f'BMF {bmf} Hz is above the highest BMF this CN -> IC chain reaches '
                         f'({peaks[i_max]:.0f} Hz at tau_ex {grid[i_max] * 1e3:.3f} ms)')

    def err(log_tau):
        return np.log(linear_bmf(np.exp(log_tau), ic, cn)) - np.log(bmf)

    if np.isclose(bmf, peaks[i_max]):
        return float(grid[i_max])
    return float(np.exp(optimize.brentq(err, np.log(grid[i_max]), np.log(5.0), xtol=1e-6)))


@CENTRAL.register('carney_ic')
class CarneyIC(CentralBackend):
    '''
    CN followed by a bank of BE and BS IC cells with different BMFs.

    Parameters
    ----------
    bmf : sequence of float
        Best modulation frequencies (Hz) of the BE cells.
    cell_types : sequence of {'BE', 'BS'}
        Cell types to return, in this order (the 'type' axis).
    tau_ex : sequence of float, optional
        Excitatory time constants (s) per BMF, overriding the rule in
        :func:`tau_for_bmf` (the 'bmf' coordinate then still holds ``bmf``).
    cn : dict, optional
        Overrides for the CN stage (as in :class:`~cgsim.central.sfie.SFIE`).
    ic : dict, optional
        BE shape: ``A``, ``S``, ``tau_in_ratio`` (tau_in / tau_ex) and
        ``delay_ratio`` (inhibitory delay / tau_ex).
    bs : dict, optional
        BS cell: ``A``, ``S`` (strength of BE inhibition), ``tau_ex_ratio``
        and ``tau_in_ratio`` (time constants of the CN excitation and the
        BE inhibition, relative to the BE cell's tau_ex). Optional
        ``tau_in`` (s) sets the BE-inhibition time constant for every BMF
        instead of ``tau_in_ratio``, and ``inh_delay`` (s, default 0) delays
        the BE inhibition (Carney et al. 2015 LPBR cell: 5 ms and 0.7 ms).
    rectify : bool
        Half-wave rectify each stage (default True; see module notes).
    fs_internal : float
        Sampling rate (Hz) of the IC bank; the CN output is downsampled to
        it.
    fs_out : float, optional
        Sampling rate of the returned IC output (default ``fs_internal``).
    block_rows : int
        Rows (leading index x CF) processed at once; bounds memory.
    post_noise, output_stage :
        See :class:`~cgsim.central.base.CentralBackend`. Stages are 'an'
        (input), 'cn' and 'ic'. Gain and noise on 'ic' apply to the BE and
        BS outputs after the BS cell has been computed from the BE cell, so
        they model gain on the IC output, not within the IC circuit.

    Notes
    -----
    Output dims of 'ic' are ``(type, bmf, cf, time)``; of 'an' and 'cn'
    ``(cf, time)``. The output 'fs' attribute records the sampling rate.
    '''
    stages = ('an', 'cn', 'ic')
    output_stage = 'ic'

    IC_DEFAULT = {'A': 1.0, 'S': 1.5, 'tau_in_ratio': 1.5, 'delay_ratio': 2.0}
    BS_DEFAULT = {'A': 1.0, 'S': 2.0, 'tau_ex_ratio': 1.0, 'tau_in_ratio': 1.5}

    def __init__(self, bmf=DEFAULT_BMF, cell_types=('BE', 'BS'), tau_ex=None, cn=None,
                 ic=None, bs=None, rectify=True, fs_internal=2000.0, fs_out=None,
                 block_rows=64, post_noise=None, output_stage=None, pre_noise=None):
        self.bmf = [float(b) for b in bmf]
        self.cell_types = [str(c) for c in cell_types]
        if set(self.cell_types) - {'BE', 'BS'} or not self.cell_types:
            raise ValueError(f'cell_types must be drawn from BE, BS; got {cell_types}')
        self.cn = {**SFIE.CN_DEFAULT, **(cn or {})}
        self.ic = {**self.IC_DEFAULT, **(ic or {})}
        self.bs = {**self.BS_DEFAULT, **(bs or {})}
        if tau_ex is None:
            tau_ex = [tau_for_bmf(b, self.ic, self.cn) for b in self.bmf]
        if len(tau_ex) != len(self.bmf):
            raise ValueError('tau_ex needs one value per BMF')
        self.tau_ex = [float(t) for t in tau_ex]
        self.rectify = bool(rectify)
        self.fs_internal = float(fs_internal)
        self.fs_out = float(fs_out) if fs_out is not None else self.fs_internal
        self.block_rows = int(block_rows)
        super().__init__(post_noise, output_stage, pre_noise)

    def _config(self):
        # block_rows only changes the order of noise draws, but that changes
        # noisy outputs, so it is part of the configuration.
        return {'bmf': self.bmf, 'cell_types': self.cell_types, 'tau_ex': self.tau_ex,
                'cn': self.cn, 'ic': self.ic, 'bs': self.bs, 'rectify': self.rectify,
                'fs_internal': self.fs_internal, 'fs_out': self.fs_out,
                'block_rows': self.block_rows}

    def _ic_bank(self, cn, fs):
        '''
        BE/BS outputs (rows, type, bmf, time) for CN rows sampled at ``fs``.
        '''
        out = np.empty((cn.shape[0], len(self.cell_types), len(self.bmf), cn.shape[-1]))
        for j, tau in enumerate(self.tau_ex):
            be = sfie_stage(cn, fs, rectify=self.rectify, **be_stage_params(tau, self.ic))
            if 'BE' in self.cell_types:
                out[:, self.cell_types.index('BE'), j] = be
            if 'BS' in self.cell_types:
                b_ex, a_ex = bilinear_lowpass(fs, self.bs['tau_ex_ratio'] * tau)
                tau_in = self.bs.get('tau_in') or self.bs['tau_in_ratio'] * tau
                b_in, a_in = bilinear_lowpass(fs, tau_in)
                inh = delay(be, self.bs.get('inh_delay', 0.0), fs)
                y = self.bs['A'] * (signal.lfilter(b_ex, a_ex, cn, axis=-1)
                                    - self.bs['S'] * signal.lfilter(b_in, a_in, inh, axis=-1))
                if self.rectify:
                    np.clip(y, 0, None, out=y)
                out[:, self.cell_types.index('BS'), j] = y
        return out

    def _process(self, x, fs, cf, gains, rng):
        rows, cf_index, lead_shape = as_rows(x)
        n_rows, n_t = rows.shape
        n_cn = resampled_length(n_t, fs, self.fs_internal)
        fs_cn = min(fs, self.fs_internal)
        n_ic = resampled_length(n_cn, fs_cn, self.fs_out)
        fs_ic = min(fs_cn, self.fs_out)

        an_out = np.empty(rows.shape, dtype=rows.dtype)
        cn_out = np.empty((n_rows, n_cn), dtype=np.float32)
        ic_out = np.empty((n_rows, len(self.cell_types), len(self.bmf), n_ic), dtype=np.float32)
        for sl in blocks(n_rows, self.block_rows):
            idx = cf_index[sl]
            g = row_gain(gains, 'an', idx)
            an = apply_row_gain(rows[sl].astype(float), g)
            an = self._noise('an', an, rng, row_gain_like(g, an))
            an_out[sl] = an
            cn = sfie_stage(an, fs, rectify=self.rectify, **self.cn)
            cn, _ = resample(cn, fs, self.fs_internal)
            g = row_gain(gains, 'cn', idx)
            cn = self._noise('cn', apply_row_gain(cn, g), rng, row_gain_like(g, cn))
            cn_out[sl] = cn
            ic = self._ic_bank(cn, fs_cn)
            ic, _ = resample(ic, fs_cn, self.fs_out)
            g = row_gain(gains, 'ic', idx)
            ic = self._noise('ic', apply_row_gain(ic, g), rng, row_gain_like(g, ic))
            ic_out[sl] = ic

        n_cf = cf.size
        tc_info = {'dims': ['cf', 'time'], 'coords': {'cf': cf}}
        ic_info = {'dims': ['type', 'bmf', 'cf', 'time'],
                   'coords': {'type': list(self.cell_types), 'bmf': np.array(self.bmf), 'cf': cf},
                   'fs': fs_ic, 'tau_ex': list(self.tau_ex)}
        return {
            'an': (from_rows(an_out, lead_shape, n_cf), {**tc_info, 'fs': fs}),
            'cn': (from_rows(cn_out, lead_shape, n_cf), {**tc_info, 'fs': fs_cn}),
            'ic': (from_rows(ic_out, lead_shape, n_cf), ic_info),
        }
