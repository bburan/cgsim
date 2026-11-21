'''
Cortical spectrotemporal modulation filterbank (Chi, Ru & Shamma 2005).

The (cf, time) input is resampled onto a uniform log-frequency axis
(``channels_per_octave``) and a low time rate (``fs_internal``), then
filtered in the 2-D Fourier domain by separable rate x scale filters:

Temporal (rate) filter, rate ``w`` (Hz)
    ``h_t(t) = (w t)^2 exp(-3.5 w t) sin(2 pi w t)``, t >= 0, normalised to
    unit peak gain.
Spectral (scale) filter, scale ``s`` (cyc/oct)
    ``H_s(S) = (S / s)^2 exp(1 - (S / s)^2)``, unit gain at ``S = s``
    (Fourier transform of a Gaussian second derivative, as in the NSL
    toolbox).

Direction selectivity uses quadrant-restricted (analytic) filters: only
positive temporal frequencies are kept, together with either negative or
positive spectral frequencies. With this module's convention a ripple
``cos(2 pi (w t - s x))`` (x in octaves), whose peaks move UP in frequency
over time, has energy at (+w, -s) and is passed by the 'up' filter. The
returned 'rate' coordinate is signed: positive = upward, negative =
downward moving ripples. Because the filters are one-sided, the output
magnitude is the Hilbert envelope of the filtered response: for a ripple of
amplitude A it equals ``A |H_t(w)| H_s(s)``.

Stages
------
'input'
    The log-frequency, downsampled input (cf, time). Gain here is
    multiplicative before the (linear) filterbank.
'cortex'
    Magnitude of the filterbank output, dims (rate, scale, cf, time), or
    (rate, scale, cf, 1) with ``reduce='time'``. Internal noise is
    ``post_noise={'cortex': sd}``, added after gain.

Because the filterbank is linear and the magnitude is positively
homogeneous, a pure positive gain on either stage scales the output
exactly.

Upstream representation
-----------------------
By default the filters act on the population AN rate. ``upstream`` runs
another central backend first and uses one of its stages, e.g.
``{'name': 'sfie', 'stage': 'cn'}`` or ``{'name': 'carney_ic', 'stage':
'ic', 'select': {'type': 'BE', 'bmf': 4.0}}`` (``select`` must leave dims
(..., cf, time)). Central gain and noise act only on this backend's stages.

Not included: the NSL early stages (lateral inhibition across channels,
half-wave rectification and the 8 ms leaky integrator); the periphery
supplies the auditory spectrogram here. The anti-alias filter of the
downsampling to ``fs_internal`` smooths the rate instead.
'''
import numpy as np
import xarray as xr
from scipy import fft as sp_fft

from ..registry import CENTRAL
from .base import CentralBackend
from .common import resample


def log_cf_grid(cf, channels_per_octave, cf_range=None):
    '''
    Uniform log2 grid of CFs spanning ``cf_range`` (default: the range of
    ``cf``).
    '''
    lo, hi = cf_range if cf_range is not None else (cf.min(), cf.max())
    lo, hi = max(lo, cf.min()), min(hi, cf.max())
    n = int(np.floor(np.log2(hi / lo) * channels_per_octave)) + 1
    return lo * 2.0 ** (np.arange(n) / channels_per_octave)


def log_cf_weights(cf_in, cf_out):
    '''
    Matrix (n_out, n_in) averaging input channels onto ``cf_out``.

    Triangular weights on the log2 axis, with half-width equal to the
    larger of the output and the local input spacing, so that dense inputs
    are averaged (anti-aliasing across CF) and sparse inputs interpolated.
    '''
    x = np.log2(cf_in)
    y = np.log2(cf_out)
    dy = np.median(np.diff(y)) if y.size > 1 else 1.0
    dx = np.gradient(x) if x.size > 1 else np.array([1.0])
    width = np.maximum(dy, np.interp(y, x, dx))
    w = np.clip(1 - np.abs(x[np.newaxis, :] - y[:, np.newaxis]) / width[:, np.newaxis], 0, None)
    return w / w.sum(1, keepdims=True)


def rate_kernel_response(rate, fs, n_fft):
    '''
    Frequency response (length ``n_fft`` FFT grid) of the temporal filter,
    normalised to unit peak magnitude.
    '''
    t = np.arange(n_fft) / fs
    h = (rate * t) ** 2 * np.exp(-3.5 * rate * t) * np.sin(2 * np.pi * rate * t)
    H = sp_fft.fft(h)
    return H / np.abs(H).max()


def scale_response(f_x, scale):
    '''
    Spectral filter magnitude at spectral frequencies ``f_x`` (cyc/oct).
    '''
    r = np.abs(f_x) / scale
    return r ** 2 * np.exp(1 - r ** 2)


@CENTRAL.register('chi_ru_shamma')
class ChiRuShamma(CentralBackend):
    '''
    Rate x scale cortical filterbank (Chi, Ru & Shamma 2005).

    Parameters
    ----------
    rates : sequence of float
        Temporal modulation rates (Hz, positive).
    scales : sequence of float
        Spectral modulation scales (cyc/oct).
    directions : sequence of {'down', 'up'}
        Directions to compute; the 'rate' coordinate is ``-rate`` for
        'down' and ``+rate`` for 'up'.
    channels_per_octave : float
        Resolution of the log-frequency axis (24, as in NSL, resolves scales
        up to 12 cyc/oct).
    cf_range : (float, float), optional
        CF range (Hz) of the log axis; default the input's range.
    fs_internal : float
        Time rate (Hz) of the filterbank.
    reduce : {'none', 'time'}
        'time' averages the output magnitude over time.
    upstream : dict, optional
        ``{'name', 'params', 'stage', 'select'}`` of an upstream central
        backend whose output is filtered instead of the population.
    block : int
        Leading-index rows (e.g. trials) transformed at once.
    post_noise, output_stage :
        See :class:`~cgsim.central.base.CentralBackend`.
    '''
    stages = ('input', 'cortex')
    output_stage = 'cortex'

    def __init__(self, rates=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
                 scales=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), directions=('down', 'up'),
                 channels_per_octave=24.0, cf_range=None, fs_internal=250.0, reduce='none',
                 upstream=None, block=8, post_noise=None, output_stage=None, pre_noise=None):
        self.rates = [float(r) for r in rates]
        self.scales = [float(s) for s in scales]
        self.directions = list(directions)
        if set(self.directions) - {'up', 'down'} or not self.directions:
            raise ValueError(f'directions must be drawn from up, down; got {directions}')
        self.channels_per_octave = float(channels_per_octave)
        self.cf_range = None if cf_range is None else tuple(float(c) for c in cf_range)
        self.fs_internal = float(fs_internal)
        if reduce not in ('none', 'time'):
            raise ValueError(f'Unknown reduce {reduce!r}')
        self.reduce = reduce
        self.upstream = None if upstream is None else dict(upstream)
        self.block = int(block)
        if max(self.rates) >= self.fs_internal / 2:
            raise ValueError('rates must be below fs_internal / 2')
        if max(self.scales) >= self.channels_per_octave / 2:
            raise ValueError('scales must be below channels_per_octave / 2')
        super().__init__(post_noise, output_stage, pre_noise)
        self._upstream_backend = None
        if self.upstream is not None:
            self._upstream_backend = CENTRAL.create(self.upstream['name'],
                                                    **self.upstream.get('params', {}))

    def _config(self):
        up = None
        if self.upstream is not None:
            up = {**self.upstream, 'config': self._upstream_backend.config()}
        return {'rates': self.rates, 'scales': self.scales, 'directions': self.directions,
                'channels_per_octave': self.channels_per_octave, 'cf_range': self.cf_range,
                'fs_internal': self.fs_internal, 'reduce': self.reduce, 'upstream': up,
                'block': self.block}

    @property
    def signed_rates(self):
        '''
        Values of the 'rate' coordinate (negative = downward).
        '''
        out = []
        for d in self.directions:
            sign = -1.0 if d == 'down' else 1.0
            out.extend(sign * r for r in self.rates)
        return np.array(out)

    def _run_upstream(self, x, fs, cf, rng):
        lead = [f'lead{i}' for i in range(x.ndim - 2)]
        da = xr.DataArray(x, dims=lead + ['cf', 'time'], coords={'cf': cf}, attrs={'fs': fs})
        out = self._upstream_backend.process(da, rng=rng, stages=[self.upstream['stage']])
        if self.upstream.get('select'):
            out = out.sel(**self.upstream['select'])
        if list(out.dims) != lead + ['cf', 'time']:
            raise ValueError(f'Upstream output dims {out.dims} are not (..., cf, time); '
                             "use 'select' to pick one value of each feature axis")
        return out.values, float(out.attrs['fs']), out['cf'].values

    def _log_gain(self, gains, stage, cf_in, cf_log):
        '''
        Gain for ``stage`` on the log axis (per-CF gains are interpolated).
        '''
        g = gains.get(stage, 1.0)
        if np.isscalar(g):
            return float(g)
        return np.interp(np.log2(cf_log), np.log2(cf_in), np.asarray(g, dtype=float))

    def filters(self, n_x, n_t, fs):
        '''
        2-D filters, shape (n_rate, n_scale, n_fft_x, n_fft_t), and the FFT
        sizes.
        '''
        nfx = sp_fft.next_fast_len(2 * n_x)
        nft = sp_fft.next_fast_len(2 * n_t)
        f_x = sp_fft.fftfreq(nfx, 1 / self.channels_per_octave)
        f_t = sp_fft.fftfreq(nft, 1 / fs)
        pos_t = f_t > 0
        H = np.zeros((len(self.signed_rates), len(self.scales), nfx, nft), dtype=complex)
        i = 0
        for d in self.directions:
            # Upward ripples cos(2 pi (w t - s x)) live at (+w, -s).
            mask_x = f_x < 0 if d == 'up' else f_x > 0
            for r in self.rates:
                Ht = rate_kernel_response(r, fs, nft) * pos_t
                for j, s in enumerate(self.scales):
                    Hs = scale_response(f_x, s) * mask_x
                    # A real ripple of amplitude A puts A/2 in each of two
                    # conjugate quadrants; the factor 2 makes |output| =
                    # A x filter gain.
                    H[i, j] = 2 * Hs[:, np.newaxis] * Ht[np.newaxis, :]
                i += 1
        return H, nfx, nft

    def _process(self, x, fs, cf, gains, rng):
        x = np.asarray(x, dtype=float)
        if self._upstream_backend is not None:
            x, fs, cf = self._run_upstream(x, fs, cf, rng)
        lead_shape = x.shape[:-2]
        x, fs_c = resample(x, fs, self.fs_internal)
        cf_log = log_cf_grid(cf, self.channels_per_octave, self.cf_range)
        W = log_cf_weights(cf, cf_log)
        y = np.einsum('ij,...jt->...it', W, x)
        g = self._log_gain(gains, 'input', cf, cf_log)
        g = g if np.isscalar(g) else g[:, np.newaxis]
        y = y * g
        y = self._noise('input', y, rng, g)

        n_x, n_t = y.shape[-2:]
        H, nfx, nft = self.filters(n_x, n_t, fs_c)
        rows = y.reshape((-1, n_x, n_t))
        n_out_t = 1 if self.reduce == 'time' else n_t
        out = np.empty((rows.shape[0],) + H.shape[:2] + (n_x, n_out_t), dtype=np.float32)
        for start in range(0, rows.shape[0], self.block):
            Y = sp_fft.fft2(rows[start:start + self.block], s=(nfx, nft))
            for i in range(H.shape[0]):
                for j in range(H.shape[1]):
                    z = sp_fft.ifft2(Y * H[i, j], axes=(-2, -1))[..., :n_x, :n_t]
                    mag = np.abs(z)
                    if self.reduce == 'time':
                        mag = mag.mean(-1, keepdims=True)
                    out[start:start + self.block, i, j] = mag
        out = out.reshape(lead_shape + out.shape[1:])
        gc = self._log_gain(gains, 'cortex', cf, cf_log)
        gc = gc if np.isscalar(gc) else gc[:, np.newaxis].astype(np.float32)
        out = out * gc
        out = self._noise('cortex', out, rng, gc)

        fs_out = fs_c if self.reduce == 'none' else fs_c / n_t
        return {
            'input': (y, {'dims': ['cf', 'time'], 'coords': {'cf': cf_log}, 'fs': fs_c}),
            'cortex': (out, {'dims': ['rate', 'scale', 'cf', 'time'],
                             'coords': {'rate': self.signed_rates,
                                        'scale': np.array(self.scales), 'cf': cf_log},
                             'fs': fs_out}),
        }
