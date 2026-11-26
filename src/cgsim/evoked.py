'''
Far-field evoked potentials (ABR, MLR, LLR) from population responses.

Evoked-potential generators are swappable backends in the ``EVOKED``
registry. A backend maps trial-averaged population responses of the model
stages to scalp potentials::

    ep = EVOKED.create('unitary_kernels', **params)
    out = ep.potentials({'an': (an, fs), 'cn': (cn, fs), 'ic': (ic, fs, bmf)})

with ``an`` and ``cn`` arrays (cf, time) and ``ic`` (bmf, cf, time), each a
rate in spikes/s summed over the represented fibres/cells, and ``fs`` the
sampling rate of the array. ``out`` maps component names ('abr', 'mlr',
'llr', and the separate ABR waves 'abr_I', 'abr_III', 'abr_V') to arrays in
microvolts on the input time base.

UnitaryKernels
--------------
Phenomenological generators, a starting point until thalamic and cortical
stages exist:

* ABR (after Verhulst et al. 2018): wave I, III and V generators are the
  CF-summed AN, CN and fast-IC (``abr_ic_bmf``) responses, baseline
  subtracted, scaled by M1, M3, M5. The ABR is their sum.
* MLR (Na, Pa) and LLR (P1, N1, P2): the CF- and BMF-summed IC response,
  baseline subtracted, convolved with a unitary response that is a sum of
  Gaussians, one per peak, at lag ``latency - ic_latency`` with width
  ``width`` and weight ``weight``.
* Each component is band-pass filtered like a recording (zero-phase
  Butterworth): ABR 100-3000 Hz, MLR 10-200 Hz, LLR 1-30 Hz.

Weights are free parameters. :meth:`UnitaryKernels.calibrate` solves them so
that a reference condition (normal hearing, a reference level and central
state) reproduces normative peak amplitudes at normative latencies; the
weights are then fixed, so in every other condition amplitudes and peak
latencies follow from the model's population drive.
'''
import copy

import numpy as np
from scipy import signal

from .registry import EVOKED
from .util import hash_params


# Normative click-evoked peaks (latency re click onset in s, amplitude in uV);
# order-of-magnitude adult values at moderate-to-high levels, vertex to
# earlobe/mastoid.
DEFAULT_ABR = {'I': {'latency': 1.6e-3, 'amplitude': 0.3},
               'III': {'latency': 3.8e-3, 'amplitude': 0.25},
               'V': {'latency': 5.7e-3, 'amplitude': 0.5}}
DEFAULT_MLR = {'Na': {'latency': 0.019, 'width': 0.003, 'amplitude': -0.7},
               'Pa': {'latency': 0.030, 'width': 0.005, 'amplitude': 1.0}}
DEFAULT_LLR = {'P1': {'latency': 0.050, 'width': 0.008, 'amplitude': 1.0},
               'N1': {'latency': 0.100, 'width': 0.018, 'amplitude': -3.0},
               'P2': {'latency': 0.180, 'width': 0.030, 'amplitude': 3.0}}
DEFAULT_BANDS = {'abr': (100.0, 3000.0), 'mlr': (10.0, 200.0), 'llr': (1.0, 30.0)}


class EvokedBackend:
    '''
    Base class: maps stage population responses to scalp potentials.
    '''
    registry_name = None
    version = '1'

    def potentials(self, stages, onset=0.0):
        raise NotImplementedError

    def config(self):
        raise NotImplementedError

    @property
    def key(self):
        return hash_params({'backend': self.registry_name, 'version': self.version,
                            **self.config()})


def bandpass(x, fs, band, order=2):
    '''Zero-phase Butterworth band-pass (low edge 0 = low-pass).'''
    lo, hi = band
    hi = min(hi, 0.45 * fs)
    if lo > 0:
        sos = signal.butter(order, [lo, hi], btype='bandpass', fs=fs, output='sos')
    else:
        sos = signal.butter(order, hi, btype='lowpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1)


def _baseline(x, fs, onset):
    n0 = int(round(onset * fs))
    if n0 < 1:
        return x - x[..., :1]
    return x - x[..., :n0].mean(axis=-1, keepdims=True)


@EVOKED.register('unitary_kernels')
class UnitaryKernels(EvokedBackend):
    '''
    ABR from scaled stage sums; MLR/LLR from the IC drive convolved with
    Gaussian unitary responses. See the module docstring.

    Parameters
    ----------
    abr, mlr, llr : dict, optional
        Peaks: {name: {'latency': s, 'amplitude': uV[, 'width': s]}}. Latency
        and amplitude are the normative targets used by :meth:`calibrate`;
        for MLR/LLR the latency and width also place the unitary response.
    ic_latency : float
        Nominal latency (s) of the IC drive re click onset; the unitary
        response for a peak at latency L is centred on lag L - ic_latency.
    abr_ic_bmf : sequence of float
        IC BMFs forming the wave-V generator (fast cells).
    drive_ic_bmf : sequence of float or None
        IC BMFs summed into the MLR/LLR drive (None = all).
    bands : dict
        Recording band (Hz) per component group.
    weights : dict, optional
        Fitted weights ({'abr': {'I': M1, ...}, 'mlr': {'Na': w, ...}, ...}),
        e.g. from a previous :meth:`calibrate`.
    '''

    def __init__(self, abr=None, mlr=None, llr=None, ic_latency=0.007, abr_ic_bmf=(64.0,),
                 drive_ic_bmf=None, bands=None, weights=None):
        self.abr = copy.deepcopy(abr or DEFAULT_ABR)
        self.mlr = copy.deepcopy(mlr or DEFAULT_MLR)
        self.llr = copy.deepcopy(llr or DEFAULT_LLR)
        self.ic_latency = float(ic_latency)
        self.abr_ic_bmf = [float(b) for b in abr_ic_bmf]
        self.drive_ic_bmf = None if drive_ic_bmf is None else [float(b) for b in drive_ic_bmf]
        self.bands = {**DEFAULT_BANDS, **(bands or {})}
        self.weights = copy.deepcopy(weights) if weights else {
            'abr': {k: 1.0 for k in self.abr}, 'mlr': {k: 1.0 for k in self.mlr},
            'llr': {k: 1.0 for k in self.llr}}

    def config(self):
        return {'abr': self.abr, 'mlr': self.mlr, 'llr': self.llr, 'ic_latency': self.ic_latency,
                'abr_ic_bmf': self.abr_ic_bmf, 'drive_ic_bmf': self.drive_ic_bmf,
                'bands': {k: list(v) for k, v in self.bands.items()}, 'weights': self.weights}

    # -- generators ----------------------------------------------------------
    def generators(self, stages, onset):
        '''
        Baseline-subtracted generator signals on a common time base:
        {'I', 'III', 'V' (ABR), 'drive' (MLR/LLR)} and fs.
        '''
        an, fs_an = stages['an'][:2]
        cn, fs_cn = stages['cn'][:2]
        ic, fs_ic, bmf = stages['ic']
        if not (fs_an == fs_cn == fs_ic):
            raise ValueError('stages must share a sampling rate (resample before calling)')
        bmf = [float(b) for b in bmf]
        sel_v = [bmf.index(b) for b in self.abr_ic_bmf]
        sel_d = list(range(len(bmf))) if self.drive_ic_bmf is None else [bmf.index(b) for b in self.drive_ic_bmf]
        g = {'I': an.sum(-2), 'III': cn.sum(-2), 'V': ic[sel_v].sum(axis=(0, 1)),
             'drive': ic[sel_d].sum(axis=(0, 1))}
        return {k: _baseline(np.asarray(v, float), fs_an, onset) for k, v in g.items()}, fs_an

    def _unitary(self, peaks, fs, n):
        '''Unitary-response basis (n_peaks, n): one Gaussian per peak.'''
        lag = np.arange(n) / fs
        return np.stack([np.exp(-0.5 * ((lag - (p['latency'] - self.ic_latency)) / p['width']) ** 2)
                         for p in peaks.values()])

    def _components(self, gens, fs, onset):
        '''Unscaled, filtered basis traces per component group.'''
        n = gens['drive'].shape[-1]
        n0 = int(round(onset * fs))
        out = {'abr': {k: bandpass(gens[k], fs, self.bands['abr']) for k in self.abr}}
        for grp, peaks in (('mlr', self.mlr), ('llr', self.llr)):
            basis = self._unitary(peaks, fs, n)
            d = gens['drive']
            out[grp] = {}
            for name, b in zip(peaks, basis):
                y = signal.fftconvolve(d, b)[:n] / fs          # drive (spikes/s) x kernel, integrated
                out[grp][name] = bandpass(y, fs, self.bands[grp])
        return out

    def potentials(self, stages, onset=0.0):
        '''
        Scalp potentials (uV) per component, on the input time base.
        '''
        gens, fs = self.generators(stages, onset)
        comp = self._components(gens, fs, onset)
        res = {}
        for grp in ('abr', 'mlr', 'llr'):
            parts = {k: self.weights[grp][k] * v for k, v in comp[grp].items()}
            res[grp] = sum(parts.values())
            if grp == 'abr':
                for k, v in parts.items():
                    res[f'abr_{k}'] = v
        res['fs'] = fs
        return res

    # -- calibration ---------------------------------------------------------
    def calibrate(self, stages, onset=0.0):
        '''
        Fit the weights so that ``stages`` (the reference condition) gives
        the normative amplitudes. ABR: each wave's generator is scaled so its
        peak in the reference response equals the target amplitude; the
        model's latency of that peak is stored as ``abr[wave]['model_latency']``
        and used by :meth:`measure`. MLR/LLR:
        the weights solve the linear system "sum of weighted basis traces at
        each target latency = target amplitude" exactly.
        '''
        gens, fs = self.generators(stages, onset)
        comp = self._components(gens, fs, onset)
        w = {'abr': {}, 'mlr': {}, 'llr': {}}
        n0 = int(round(onset * fs))
        for k, p in self.abr.items():
            # The wave's peak in the model's own reference response: the
            # extremum of the target's sign 0.3-12 ms after the click. Model
            # latencies can differ from normative ones (e.g. no acoustic
            # delay), so later measurements search around this latency.
            x = comp['abr'][k][n0 + int(0.3e-3 * fs):n0 + int(12e-3 * fs)]
            i = int(np.argmax(x) if p['amplitude'] > 0 else np.argmin(x))
            pk = float(x[i])
            if pk == 0 or np.sign(pk) != np.sign(p['amplitude']):
                raise ValueError(f'ABR wave {k}: no peak of the target sign')
            p['model_latency'] = (i + int(0.3e-3 * fs)) / fs
            w['abr'][k] = float(p['amplitude'] / pk)
        for grp, peaks in (('mlr', self.mlr), ('llr', self.llr)):
            names = list(peaks)
            idx = [int(round((onset + peaks[k]['latency']) * fs)) for k in names]
            A = np.array([[comp[grp][k][i] for k in names] for i in idx])
            b = np.array([peaks[k]['amplitude'] for k in names])
            w[grp] = dict(zip(names, (float(v) for v in np.linalg.solve(A, b))))
        self.weights = w
        return w

    def measure(self, res, onset=0.0, abr_window=1.5e-3):
        '''
        Peak latency (s) and amplitude (uV) per named peak of ``res`` (from
        :meth:`potentials`). ABR waves are measured on their own generator
        traces, within ``abr_window`` of the latency found at calibration;
        MLR/LLR peaks on the component trace (see :func:`peak_measures`).
        '''
        fs = res['fs']
        out = {}
        for k, p in self.abr.items():
            lat = p.get('model_latency', p['latency'])
            out[k] = peak_measures(res[f'abr_{k}'], fs, onset, {k: {**p, 'latency': lat}},
                                   window=abr_window)[k]
        for grp, peaks in (('mlr', self.mlr), ('llr', self.llr)):
            out.update(peak_measures(res[grp], fs, onset, peaks))
        return out


def peak_measures(trace, fs, onset, peaks, window=None):
    '''
    Latency and amplitude of each named peak: the extremum of the target's
    sign within ``window`` (s, default +/- half the distance to neighbouring
    peaks, at least 1 ms) of the normative latency.

    Returns {name: (latency_s, amplitude_uV)}.
    '''
    names = sorted(peaks, key=lambda k: peaks[k]['latency'])
    lat = np.array([peaks[k]['latency'] for k in names])
    out = {}
    for j, k in enumerate(names):
        if window is None:
            lo_gap = lat[j] - lat[j - 1] if j > 0 else lat[j]
            hi_gap = lat[j + 1] - lat[j] if j + 1 < len(lat) else lat[j]
            lo, hi = lat[j] - max(lo_gap / 2, 1e-3), lat[j] + max(hi_gap / 2, 1e-3)
        else:
            lo, hi = lat[j] - window, lat[j] + window
        i0, i1 = int(round((onset + lo) * fs)), int(round((onset + hi) * fs)) + 1
        seg = trace[max(i0, 0):i1]
        i = int(np.argmax(seg) if peaks[k]['amplitude'] > 0 else np.argmin(seg))
        out[k] = ((max(i0, 0) + i) / fs - onset, float(seg[i]))
    return out
