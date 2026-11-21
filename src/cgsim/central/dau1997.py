'''
Dau et al. (1997) post-peripheral stages: adaptation loops and modulation
filterbank, driven by the population AN rate.

Published model (Dau, Kollmeier & Kohlrausch 1997a)::

    gammatone -> HWR + 1 kHz low-pass -> 5 adaptation loops
              -> modulation filterbank -> + internal noise -> optimal detector

Here the periphery backend replaces the gammatone/hair-cell stage, so the
input is the population AN rate (spikes/s summed over synapses). The stages
are:

'an'
    The input rate (gain/noise hooks only).
'adaptation'
    Input conditioning (see below), the optional 1 kHz first-order
    low-pass of the Dau hair-cell stage, downsampling to ``fs_internal``,
    and five feedback adaptation loops (time constants 5, 50, 129, 253 and
    500 ms) with the Muenkner (1993) overshoot limit. Output in model
    units (MU).
'modfb'
    Modulation filterbank: a second-order Butterworth low-pass at 2.5 Hz,
    then complex first-order resonators at 5 and 10 Hz (5 Hz bandwidth)
    and, above 10 Hz, constant-Q (Q = 2) resonators spaced so that adjacent
    filters cross at their -3 dB points (ratio 5/3: 16.7, 27.8, 46.3, 77.2,
    128.6, 214.3 Hz, ...), up to ``max_mfc``. Alternatively
    (``modfb='lowpass8'``) the single 8 Hz first-order low-pass of Dau et al.
    (1996a). The 'bmf' coordinate holds the centre frequency (0 for the
    low-pass channel).

Input conditioning for AN-rate input
------------------------------------
The adaptation loops expect a non-negative input with a floor ``minlvl``
(1e-5, corresponding to 0 dB SPL when 1 = 100 dB SPL in the original
model). The AN rate is mapped to ``max(rate - input_offset, 0) /
input_ref``, then floored at ``minlvl``. The steady-state output of the
loops is ``(x ** (1/32) - corr) * mult``, so a change of ``input_ref`` mostly
shifts the output by a near-constant amount; it does matter for the
overshoot limit and for where the floor sits. Defaults: ``input_ref`` =
1000 spikes/s (a population of 19 synapses fires roughly 1000 spikes/s
spontaneously and up to about 4000-5000 spikes/s when saturated), and
``input_offset`` = 0, so spontaneous activity keeps the loops above the
floor. Set ``input_offset`` to the spontaneous population rate to make
silence map to the floor, as in the original sound-driven model. The loop
states start at the steady state for the first input sample
(``adapt_init='first'``), because AN input begins at the spontaneous rate,
not at silence; ``'silence'`` starts at the floor, as in AMT.

Output scaling of the filterbank
--------------------------------
Real-valued channels return ``2 Re(y)`` of the complex resonator output
``y``, so a sinusoidal modulation at the centre frequency passes with unit
amplitude. Envelope channels (CASP, above 10 Hz) return ``sqrt(2) |y|``,
the RMS of the corresponding real output. These scalings set the units
of the internal noise and could not be compared with AMT here.

Internal noise and decision device
----------------------------------
The published models add Gaussian internal noise to the filterbank output
and use an optimal (template-matching) detector. Here the noise is
``post_noise={'modfb': sd}`` (added after the central gain, so CG on
'adaptation' or 'modfb' raises the signal relative to the noise), and the
detector is the Observer layer's template observer. For a template
observer with white Gaussian noise, ``d' = ||target - reference|| / sd``,
so the noise can be calibrated in closed form with
:func:`calibrate_internal_noise`, e.g. to a 1 dB intensity JND at the
criterion d' of the tracking procedure (:func:`dprime_mafc`).

Central gain and linearity
--------------------------
The adaptation loops are strongly compressive (about ``x ** (1/32)`` in
steady state), so gain on 'an' (before the loops) is almost entirely
removed and interacts with level. Gain on 'adaptation' or 'modfb' acts on
linear stages and scales the output exactly.
'''
import numpy as np
from scipy import integrate, optimize, signal, stats

from ..registry import CENTRAL
from .base import CentralBackend
from .common import (apply_row_gain, as_rows, blocks, from_rows, resample,
                     resampled_length, row_gain, row_gain_like)

try:
    import numba
except ImportError:  # pragma: no cover - numba is optional
    numba = None


ADAPT_TAU = (0.005, 0.050, 0.129, 0.253, 0.500)


def _adapt_kernel(x, a1, b0, state0, minlvl, corr, mult, factor, expfac, offset,
                  use_limit, out):
    '''
    Adaptation loops along time for each row (compiled with numba if
    available).
    '''
    n_rows, n_t = x.shape
    n_loops = a1.shape[0]
    for r in range(n_rows):
        state = state0[r].copy()
        for t in range(n_t):
            tmp = x[r, t]
            if tmp < minlvl:
                tmp = minlvl
            for i in range(n_loops):
                tmp = tmp / state[i]
                if use_limit and tmp > 1.0:
                    tmp = factor[i] / (1.0 + np.exp(expfac[i] * (tmp - 1.0))) - offset[i]
                state[i] = a1[i] * state[i] + b0[i] * tmp
            out[r, t] = (tmp - corr) * mult


if numba is not None:
    _adapt_kernel = numba.njit(cache=False)(_adapt_kernel)


def adaptation_loops(x, fs, tau=ADAPT_TAU, minlvl=1e-5, limit=10.0, init='first'):
    '''
    Feedback adaptation loops (Dau et al. 1996a; Puschel 1988) with the
    optional overshoot limit of Muenkner (1993), as in AMT ``adaptloop``.

    Parameters
    ----------
    x : array, shape (n_rows, n_time)
        Non-negative input; values below ``minlvl`` are floored.
    fs : float
    tau : sequence of float
        Loop time constants (s).
    minlvl : float
        Input floor.
    limit : float
        Overshoot limit factor; <= 1 disables the limit.
    init : {'first', 'silence'}
        Initial loop states: steady state for the first sample of each row
        or for an input at ``minlvl``.

    Returns
    -------
    array, shape (n_rows, n_time)
        Output in model units (MU): 0 at the floor, 100 at input 1 in steady
        state.
    '''
    x = np.ascontiguousarray(x, dtype=float)
    tau = np.asarray(tau, dtype=float)
    n_loops = tau.size
    exponents = 0.5 ** np.arange(1, n_loops + 1)
    a1 = np.exp(-1.0 / (tau * fs))
    b0 = 1.0 - a1
    floor_state = minlvl ** exponents
    corr = minlvl ** (0.5 ** n_loops)
    mult = 100.0 / (1.0 - corr)
    if init == 'silence':
        state0 = np.tile(floor_state, (x.shape[0], 1))
    elif init == 'first':
        x0 = np.maximum(x[:, :1], minlvl)
        state0 = x0 ** exponents[np.newaxis, :]
    else:
        raise ValueError(f'Unknown init {init!r}')
    use_limit = limit > 1
    maxvalue = (1.0 - floor_state ** 2) * limit - 1.0 if use_limit else np.ones(n_loops)
    factor = maxvalue * 2.0
    expfac = -2.0 / maxvalue
    offset = maxvalue - 1.0
    out = np.empty_like(x)
    _adapt_kernel(x, a1, b0, np.ascontiguousarray(state0), float(minlvl), float(corr),
                  float(mult), factor, expfac, offset, bool(use_limit), out)
    return out


def modulation_centres(max_mfc=150.0, q=2.0, low_bw=5.0):
    '''
    Centre frequencies (Hz) of the Dau et al. (1997a) modulation filterbank.

    Returns 0 (the 2.5 Hz low-pass), 5 and 10 Hz (bandwidth ``low_bw``),
    then constant-Q filters from 10 Hz with ratio ``(1 + 1/(2q)) /
    (1 - 1/(2q))`` between neighbours (adjacent -3 dB points touch), up to
    and including ``max_mfc``.
    '''
    fc = [0.0, 5.0, 10.0]
    ratio = (1 + 1 / (2 * q)) / (1 - 1 / (2 * q))
    f = 10.0 * ratio
    while f <= max_mfc * (1 + 1e-9):
        fc.append(f)
        f *= ratio
    return np.array([c for c in fc if c <= max_mfc])


def modulation_bandwidths(fc, q=2.0, low_bw=5.0):
    '''
    Bandwidths (Hz) of the band-pass channels: ``low_bw`` up to 10 Hz, then
    ``fc / q``. The low-pass channel (fc = 0) has bandwidth 0 here.
    '''
    fc = np.asarray(fc, dtype=float)
    return np.where(fc == 0, 0.0, np.where(fc <= 10.0, low_bw, fc / q))


def modulation_filterbank(x, fs, fc, bw, envelope_above=None, lowpass_fc=2.5):
    '''
    Apply the modulation filterbank along the last axis.

    Parameters
    ----------
    x : array, shape (n_rows, n_time)
    fs : float
    fc, bw : array
        Centre frequencies and bandwidths (Hz); fc = 0 is the
        second-order Butterworth low-pass at ``lowpass_fc``.
    envelope_above : float, optional
        Channels with fc above this return the envelope ``sqrt(2) |y|``
        instead of ``2 Re(y)`` (CASP: 10 Hz).

    Returns
    -------
    array, shape (n_rows, n_fc, n_time)
    '''
    out = np.empty((x.shape[0], len(fc), x.shape[-1]))
    for k, (f, b) in enumerate(zip(fc, bw)):
        if f == 0:
            bl, al = signal.butter(2, lowpass_fc / (fs / 2))
            out[:, k] = signal.lfilter(bl, al, x, axis=-1)
            continue
        # Complex frequency-shifted first-order low-pass: unit gain at f,
        # -3 dB bandwidth b.
        e0 = np.exp(-np.pi * b / fs)
        y = signal.lfilter([1 - e0], [1, -e0 * np.exp(2j * np.pi * f / fs)], x, axis=-1)
        if envelope_above is not None and f > envelope_above:
            out[:, k] = np.sqrt(2) * np.abs(y)
        else:
            out[:, k] = 2 * y.real
    return out


def dprime_mafc(pc, m):
    '''
    d' giving proportion correct ``pc`` in an m-alternative forced choice
    task with an unbiased observer (e.g. 0.707 in 3-AFC gives about 1.27).
    '''
    def pc_of(d):
        f = lambda z: stats.norm.pdf(z - d) * stats.norm.cdf(z) ** (m - 1)
        return integrate.quad(f, -np.inf, np.inf)[0]
    return float(optimize.brentq(lambda d: pc_of(d) - pc, -5, 10))


def calibrate_internal_noise(reference, target, dprime=1.0):
    '''
    SD of white Gaussian internal noise that gives ``dprime`` for a
    template observer.

    With noise of SD ``sd`` on every output sample and a template
    proportional to ``target - reference``, the decision variable has
    ``d' = ||target - reference|| / sd``.

    Parameters
    ----------
    reference, target : array or DataArray
        Noiseless outputs (same shape) of the calibration pair, e.g. the
        filterbank output for a 60 dB and a 61 dB tone. Restrict them to the
        samples the observer uses.
    dprime : float
        d' at threshold.

    Returns
    -------
    float
    '''
    delta = np.asarray(target, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.sqrt(np.sum(delta ** 2)) / dprime)


@CENTRAL.register('dau1997')
class Dau1997(CentralBackend):
    '''
    Adaptation loops and modulation filterbank (Dau et al. 1997a).

    Parameters
    ----------
    input_ref, input_offset : float
        Input conditioning, ``max(rate - input_offset, 0) / input_ref``
        (spikes/s); see module notes.
    minlvl : float
        Floor of the adaptation loops.
    ihc_lowpass : float or None
        Cutoff (Hz) of the first-order low-pass applied to the conditioned
        input at the input rate (Dau hair-cell stage). None skips it.
    expansion : float
        Exponent applied after the low-pass (1 here; 2 in CASP).
    adapt_tau : sequence of float
        Adaptation loop time constants (s).
    limit : float
        Overshoot limit of the loops (<= 1 disables it).
    adapt_init : {'first', 'silence'}
    modfb : {'filterbank', 'lowpass8'}
        Modulation filterbank (Dau 1997a) or a single 8 Hz first-order
        low-pass (Dau 1996a).
    max_mfc : float
        Highest modulation filter centre frequency (Hz).
    mod_lowpass : float or None
        First-order low-pass (Hz) applied before the filterbank (150 Hz in
        CASP; none in Dau 1997a).
    envelope_above : float or None
        Envelope output for channels above this centre frequency (CASP).
    mfc_cf_ratio : float or None
        If set, channels with centre frequency above ``ratio * cf`` are
        zeroed for that CF (CASP uses cf / 4).
    fs_internal : float
        Sampling rate (Hz) of the adaptation loops and filterbank.
    fs_out : float or None
        Sampling rate of the returned 'modfb' output (default 1 kHz).
    block_rows : int
        Rows processed at once.
    post_noise, output_stage :
        See :class:`~cgsim.central.base.CentralBackend`. Internal noise of
        the published model: ``post_noise={'modfb': sd}``.
    '''
    stages = ('an', 'adaptation', 'modfb')
    output_stage = 'modfb'

    #: Defaults that differ between Dau1997 and CASP.
    DEFAULTS = {'expansion': 1.0, 'limit': 10.0, 'mod_lowpass': None,
                'envelope_above': None, 'mfc_cf_ratio': None, 'max_mfc': 150.0}

    def __init__(self, input_ref=1000.0, input_offset=0.0, minlvl=1e-5, ihc_lowpass=1000.0,
                 expansion=None, adapt_tau=ADAPT_TAU, limit=None, adapt_init='first',
                 modfb='filterbank', max_mfc=None, mod_lowpass='default',
                 envelope_above='default', mfc_cf_ratio='default', fs_internal=2000.0,
                 fs_out=1000.0, block_rows=256, post_noise=None, output_stage=None,
                 pre_noise=None):
        d = self.DEFAULTS
        self.input_ref = float(input_ref)
        self.input_offset = float(input_offset)
        self.minlvl = float(minlvl)
        self.ihc_lowpass = None if ihc_lowpass is None else float(ihc_lowpass)
        self.expansion = float(d['expansion'] if expansion is None else expansion)
        self.adapt_tau = [float(t) for t in adapt_tau]
        self.limit = float(d['limit'] if limit is None else limit)
        self.adapt_init = adapt_init
        if modfb not in ('filterbank', 'lowpass8'):
            raise ValueError(f'Unknown modfb {modfb!r}')
        self.modfb = modfb
        self.max_mfc = float(d['max_mfc'] if max_mfc is None else max_mfc)
        self.mod_lowpass = d['mod_lowpass'] if mod_lowpass == 'default' else mod_lowpass
        self.envelope_above = d['envelope_above'] if envelope_above == 'default' else envelope_above
        self.mfc_cf_ratio = d['mfc_cf_ratio'] if mfc_cf_ratio == 'default' else mfc_cf_ratio
        self.fs_internal = float(fs_internal)
        self.fs_out = None if fs_out is None else float(fs_out)
        self.block_rows = int(block_rows)
        if self.modfb == 'filterbank':
            self.mfc = modulation_centres(self.max_mfc)
            self.mbw = modulation_bandwidths(self.mfc)
        else:
            self.mfc = np.array([0.0])
            self.mbw = np.array([0.0])
        super().__init__(post_noise, output_stage, pre_noise)

    def _config(self):
        return {'input_ref': self.input_ref, 'input_offset': self.input_offset,
                'minlvl': self.minlvl, 'ihc_lowpass': self.ihc_lowpass,
                'expansion': self.expansion, 'adapt_tau': self.adapt_tau, 'limit': self.limit,
                'adapt_init': self.adapt_init, 'modfb': self.modfb, 'max_mfc': self.max_mfc,
                'mod_lowpass': self.mod_lowpass, 'envelope_above': self.envelope_above,
                'mfc_cf_ratio': self.mfc_cf_ratio, 'fs_internal': self.fs_internal,
                'fs_out': self.fs_out, 'block_rows': self.block_rows}

    def _condition(self, an, fs):
        '''
        Map AN rate to the non-negative input of the adaptation loops.
        '''
        x = np.clip(an - self.input_offset, 0, None) / self.input_ref
        if self.ihc_lowpass is not None and self.ihc_lowpass < fs / 2:
            b, a = signal.butter(1, self.ihc_lowpass / (fs / 2))
            x = np.clip(signal.lfilter(b, a, x, axis=-1), 0, None)
        if self.expansion != 1:
            x = x ** self.expansion
        return x

    def _modfb(self, x, fs, cf_rows):
        if self.mod_lowpass is not None:
            b, a = signal.butter(1, self.mod_lowpass / (fs / 2))
            x = signal.lfilter(b, a, x, axis=-1)
        if self.modfb == 'lowpass8':
            b, a = signal.butter(1, 8.0 / (fs / 2))
            return signal.lfilter(b, a, x, axis=-1)[:, np.newaxis]
        y = modulation_filterbank(x, fs, self.mfc, self.mbw, self.envelope_above)
        if self.mfc_cf_ratio is not None:
            keep = self.mfc[np.newaxis, :] <= self.mfc_cf_ratio * cf_rows[:, np.newaxis]
            y *= keep[:, :, np.newaxis]
        return y

    def _process(self, x, fs, cf, gains, rng):
        rows, cf_index, lead_shape = as_rows(x)
        n_rows, n_t = rows.shape
        fs_a = min(fs, self.fs_internal)
        n_a = resampled_length(n_t, fs, self.fs_internal)
        fs_m = fs_a if self.fs_out is None else min(fs_a, self.fs_out)
        n_m = resampled_length(n_a, fs_a, self.fs_out)

        an_out = np.empty(rows.shape, dtype=rows.dtype)
        ad_out = np.empty((n_rows, n_a), dtype=np.float32)
        mf_out = np.empty((n_rows, len(self.mfc), n_m), dtype=np.float32)
        for sl in blocks(n_rows, self.block_rows):
            idx = cf_index[sl]
            g = row_gain(gains, 'an', idx)
            an = apply_row_gain(rows[sl].astype(float), g)
            an = self._noise('an', an, rng, row_gain_like(g, an))
            an_out[sl] = an
            u, _ = resample(self._condition(an, fs), fs, self.fs_internal)
            ad = adaptation_loops(u, fs_a, self.adapt_tau, self.minlvl, self.limit,
                                  self.adapt_init)
            g = row_gain(gains, 'adaptation', idx)
            ad = self._noise('adaptation', apply_row_gain(ad, g), rng, row_gain_like(g, ad))
            ad_out[sl] = ad
            mf = self._modfb(ad, fs_a, cf[idx])
            mf, _ = resample(mf, fs_a, self.fs_out)
            g = row_gain(gains, 'modfb', idx)
            mf_out[sl] = self._noise('modfb', apply_row_gain(mf, g), rng, row_gain_like(g, mf))

        n_cf = cf.size
        tc = {'dims': ['cf', 'time'], 'coords': {'cf': cf}}
        mf_info = {'dims': ['bmf', 'cf', 'time'], 'coords': {'bmf': self.mfc.copy(), 'cf': cf},
                   'fs': fs_m, 'bandwidth': self.mbw.tolist()}
        return {
            'an': (from_rows(an_out, lead_shape, n_cf), {**tc, 'fs': fs}),
            'adaptation': (from_rows(ad_out, lead_shape, n_cf), {**tc, 'fs': fs_a}),
            'modfb': (from_rows(mf_out, lead_shape, n_cf), mf_info),
        }
