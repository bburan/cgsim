'''
Feature extractors beyond :class:`~cgsim.observer.base.FeatureSpec`.

All extractors share the FeatureSpec interface (``reduce(da,
default_window)``, ``to_dict()``, ``key``) and return ``(n_trials,
n_features)`` (or ``(n_features,)`` without a trial axis), so any observer can
use them. :func:`make_features` builds one from a config dict; a dict without
``type`` gives a FeatureSpec, so existing configs are unchanged.

:class:`ModulationSpectrumFeatures`
    Envelope modulation spectrum: amplitude (or power or modulation depth)
    of each channel's response at the given modulation rates. Insensitive to
    the modulator's starting phase, which matters when it is randomised
    across trials, and works on any central output (CN, IC, ...).

:class:`FineStructureFeatures`
    Temporal fine-structure readout for FM at the AN level. Each channel's
    response (the population AN rate at its native 20 kHz sampling rate) is
    complex-demodulated at the carrier and low-pass filtered, giving the
    phase-locked component near the carrier. Readouts: the binned complex
    component, the binned instantaneous frequency (IF), the SD of the IF
    over time, or the IF's modulation amplitude at the FM rate. IF is
    computed per time bin as the angle of ``sum z[n+1] * conj(z[n])``, an
    amplitude-weighted estimator that tolerates Poisson noise better than
    differentiating the unwrapped phase.
'''
from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal

from ..util import hash_params
from .base import FeatureSpec


def _select(da, cf_range, window, default_window):
    if cf_range is not None:
        da = da.sel(cf=slice(*cf_range))
    window = window or default_window
    if window is not None:
        da = da.sel(time=slice(*window))
    return da


def _rows(da):
    '''
    Move time last and cf second to last; return (lead_shape, x[..., cf, time]).

    ``lead`` holds the trial axis (if any) first, then any backend feature
    axes, which are kept between trial and cf, as in FeatureSpec.
    '''
    dims = [d for d in da.dims if d not in ('cf', 'time')]
    da = da.transpose(*dims, 'cf', 'time')
    return da


def _pool_and_flatten(x, cf_axis, cf_pool, has_trial):
    '''
    Average groups of ``cf_pool`` adjacent channels, then flatten features.
    '''
    if cf_pool > 1:
        n_cf = (x.shape[cf_axis] // cf_pool) * cf_pool
        x = np.take(x, np.arange(n_cf), axis=cf_axis)
        new_shape = x.shape[:cf_axis] + (n_cf // cf_pool, cf_pool) + x.shape[cf_axis + 1:]
        x = x.reshape(new_shape).mean(axis=cf_axis + 1)
    n_lead = 1 if has_trial else 0
    return x.reshape(x.shape[:n_lead] + (-1,))


class _Spec:
    def to_dict(self):
        d = asdict(self)
        d['type'] = self.type
        return d

    @property
    def key(self):
        return hash_params(self.to_dict())


@dataclass
class ModulationSpectrumFeatures(_Spec):
    '''
    Response modulation at given rates, per channel.

    Parameters
    ----------
    mod_rates : sequence of float
        Modulation rates (Hz) to read out.
    cf_range, cf_pool, window : see :class:`FeatureSpec`.
    envelope : {'none', 'hilbert', 'rectify'}
        Applied to each channel before the modulation analysis.
    output : {'amplitude', 'power', 'log_power', 'depth'}
        ``amplitude`` is the amplitude ``A`` of the response component
        ``A cos(2 pi f t + phi)``; ``power`` is ``A**2``; ``log_power`` is
        ``10 log10(A**2)``; ``depth`` is ``A`` divided by the mean response
        (the modulation index of the response). Amplitude is the default
        because its noise distribution is closest to Gaussian, and the
        observers assume roughly Gaussian features.
    taper : {'hann', 'none'}
        Window applied before projection; Hann reduces leakage from the DC and
        neighbouring rates when the window holds few modulation cycles.
    '''
    mod_rates: tuple = (4.0,)
    cf_range: tuple = None
    cf_pool: int = 1
    window: tuple = None
    envelope: str = 'none'
    output: str = 'amplitude'
    taper: str = 'hann'
    type = 'modspec'

    def reduce(self, da, default_window=None):
        '''
        Reduce ``da`` (..., cf, time) to modulation features (..., n_features).

        Feature order: [lead feature axes], cf, mod_rate (rate fastest).
        '''
        fs = float(da.attrs['fs'])
        has_trial = 'trial' in da.dims
        da = _rows(_select(da, self.cf_range, self.window, default_window))
        x = da.values
        if self.envelope == 'hilbert':
            x = np.abs(signal.hilbert(x, axis=-1))
        elif self.envelope == 'rectify':
            x = np.clip(x, 0, None)
        n_t = x.shape[-1]
        tt = np.arange(n_t) / fs
        w = np.hanning(n_t) if self.taper == 'hann' else np.ones(n_t)
        if self.taper not in ('hann', 'none'):
            raise ValueError(f'Unknown taper {self.taper!r}')
        w = w / w.sum()
        rates = np.atleast_1d(np.asarray(self.mod_rates, dtype=float))
        # Projection onto exp(-i 2 pi f t) with the normalised taper: for
        # A cos(2 pi f t + phi), |X| = A / 2.
        basis = w[:, None] * np.exp(-2j * np.pi * tt[:, None] * rates[None, :])
        amp = 2 * np.abs(x @ basis)                         # (..., cf, n_rate)
        if self.output == 'amplitude':
            feat = amp
        elif self.output == 'power':
            feat = amp ** 2
        elif self.output == 'log_power':
            feat = 10 * np.log10(amp ** 2 + 1e-12)
        elif self.output == 'depth':
            dc = x @ w
            feat = amp / np.maximum(np.abs(dc), 1e-12)[..., None]
        else:
            raise ValueError(f'Unknown output {self.output!r}')
        cf_axis = feat.ndim - 2
        return _pool_and_flatten(feat, cf_axis, self.cf_pool, has_trial)


@dataclass
class FineStructureFeatures(_Spec):
    '''
    Phase-locking / instantaneous-frequency readout near a carrier.

    Parameters
    ----------
    carrier : float or None
        Demodulation frequency (Hz); normally the stimulus carrier (e.g.
        4000 for 4 kHz FM). None demodulates each channel at its own CF,
        which only captures phase locking to components within
        ``bandwidth / 2`` of the CF.
    bandwidth : float
        Two-sided bandwidth (Hz) of the low-pass applied after demodulation.
        Must exceed twice the sum of the FM excursion and the FM rate.
    readout : {'inst_freq', 'inst_freq_sd', 'inst_freq_mod', 'complex'}
        'inst_freq': IF deviation from the carrier (Hz) per time bin.
        'inst_freq_sd': SD of the binned IF over time, per channel.
        'inst_freq_mod': amplitude (Hz) of the binned IF at ``mod_rate``, per
        channel; insensitive to the starting phases of carrier and modulator.
        'complex': real and imaginary parts of the binned demodulated
        component; only useful if the carrier phase is fixed across trials.
    bin_width : float
        Time bin (s) for the IF / complex readouts.
    mod_rate : float
        FM rate (Hz) for 'inst_freq_mod'.
    cf_range, cf_pool, window : see :class:`FeatureSpec`. Channels whose
        demodulation frequency exceeds ``max_carrier_fraction * fs`` are
        dropped (the response has no usable fine structure there).
    filter_order : int
        Butterworth order of the (zero-phase) low-pass.
    '''
    carrier: float = None
    bandwidth: float = 400.0
    readout: str = 'inst_freq'
    bin_width: float = 0.01
    mod_rate: float = 4.0
    cf_range: tuple = None
    cf_pool: int = 1
    window: tuple = None
    filter_order: int = 4
    max_carrier_fraction: float = 0.45
    type = 'finestructure'

    def reduce(self, da, default_window=None):
        '''
        Reduce an AN-rate DataArray (..., cf, time) to fine-structure features.
        '''
        if self.readout not in ('inst_freq', 'inst_freq_sd', 'inst_freq_mod', 'complex'):
            raise ValueError(f'Unknown readout {self.readout!r}')
        fs = float(da.attrs['fs'])
        f_max = self.max_carrier_fraction * fs
        if self.carrier is not None and self.carrier > f_max:
            raise ValueError(f'carrier {self.carrier} Hz is above {f_max:.0f} Hz for fs = {fs:.0f} Hz')
        has_trial = 'trial' in da.dims
        # Filter on the full record, then cut the window, to avoid filter
        # transients inside the analysis window.
        if self.cf_range is not None:
            da = da.sel(cf=slice(*self.cf_range))
        if self.carrier is None:
            da = da.sel(cf=slice(None, f_max))
        da = _rows(da)
        cf = da['cf'].values
        time = da['time'].values
        window = self.window or default_window
        keep = np.ones(time.size, bool) if window is None else (time >= window[0]) & (time <= window[1])
        lead_shape = da.shape[:-1]
        x = da.values.reshape(-1, time.size)
        f0 = np.broadcast_to(cf if self.carrier is None else np.full(cf.size, float(self.carrier)),
                             lead_shape).reshape(-1)
        sos = signal.butter(self.filter_order, 0.5 * self.bandwidth, fs=fs, output='sos')
        n_bin = max(1, int(round(self.bin_width * fs)))
        n_keep = (keep.sum() // n_bin) * n_bin
        idx = np.flatnonzero(keep)[:n_keep]
        n_bins = n_keep // n_bin
        n_out = {'inst_freq': n_bins, 'complex': 2 * n_bins}.get(self.readout, 1)
        out = np.empty((x.shape[0], n_out))
        # Chunk rows so the complex intermediate stays near 64 MB.
        chunk = max(1, int(64e6 // (16 * time.size)))
        tt = np.arange(time.size) / fs
        for s in range(0, x.shape[0], chunk):
            xs = x[s:s + chunk]
            xs = xs - xs.mean(axis=-1, keepdims=True)
            z = xs * np.exp(-2j * np.pi * f0[s:s + chunk, None] * tt[None, :])
            z = signal.sosfiltfilt(sos, z.real, axis=-1) + 1j * signal.sosfiltfilt(sos, z.imag, axis=-1)
            z = z[:, idx]
            if self.readout == 'complex':
                zb = z.reshape(z.shape[0], n_bins, n_bin).mean(-1)
                out[s:s + chunk] = np.concatenate([zb.real, zb.imag], axis=-1)
                continue
            # Lag-one products within each bin; the last sample of a bin
            # pairs with the first of the next, which is still in the window.
            prod = z[:, 1:] * np.conj(z[:, :-1])
            prod = np.concatenate([prod, prod[:, -1:]], axis=-1)
            inst = np.angle(prod.reshape(prod.shape[0], n_bins, n_bin).sum(-1)) * fs / (2 * np.pi)
            if self.readout == 'inst_freq':
                out[s:s + chunk] = inst
            elif self.readout == 'inst_freq_sd':
                out[s:s + chunk, 0] = inst.std(axis=-1, ddof=1) if n_bins > 1 else 0.0
            else:
                tb = (np.arange(n_bins) + 0.5) * n_bin / fs
                w = np.hanning(n_bins) if n_bins > 2 else np.ones(n_bins)
                w = w / w.sum()
                proj = (inst - inst @ w[:, None]) @ (w * np.exp(-2j * np.pi * self.mod_rate * tb))
                out[s:s + chunk, 0] = 2 * np.abs(proj)
        feat = out.reshape(lead_shape + (n_out,))
        cf_axis = feat.ndim - 2
        return _pool_and_flatten(feat, cf_axis, self.cf_pool, has_trial)


FEATURE_TYPES = {
    'binned': FeatureSpec,
    'modspec': ModulationSpectrumFeatures,
    'finestructure': FineStructureFeatures,
}


def make_features(spec=None):
    '''
    Build a feature extractor from a config dict.

    ``spec['type']`` selects 'binned' (default, :class:`FeatureSpec`),
    'modspec' or 'finestructure'; other keys are constructor parameters.
    Extractor instances are returned unchanged.
    '''
    if spec is None:
        return FeatureSpec()
    if hasattr(spec, 'reduce'):
        return spec
    spec = dict(spec)
    kind = spec.pop('type', 'binned')
    if kind not in FEATURE_TYPES:
        raise ValueError(f'Unknown feature type {kind!r}; use {list(FEATURE_TYPES)}')
    return FEATURE_TYPES[kind](**spec)
