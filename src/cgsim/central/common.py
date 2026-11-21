'''
Helpers shared by the central backends: resampling, row-wise processing of
(..., cf, time) arrays and per-CF gains.

Backends whose stages run along time only (CarneyIC, Dau1997, CASP) process
the input as a 2-D array of rows (every leading index x CF) in blocks. This
keeps the float64 working arrays of the high-rate stages small: a block of 64
rows of 1 s at 20 kHz needs about 10 MB, whereas 100 trials x 1000 CFs would
need 16 GB.
'''
from fractions import Fraction

import numpy as np
from scipy import signal


def resample_ratio(fs_in, fs_out, max_denominator=1000):
    '''
    Integer up/down factors for resampling from ``fs_in`` to ``fs_out``.

    Raises ValueError if the ratio is not (close to) rational with a small
    denominator, because the output rate would otherwise differ from the
    rate recorded in the output's ``fs``.
    '''
    r = Fraction(fs_out / fs_in).limit_denominator(max_denominator)
    if abs(float(r) * fs_in - fs_out) > 1e-6 * fs_out:
        raise ValueError(f'Cannot resample {fs_in} Hz to {fs_out} Hz with a rational factor')
    return r.numerator, r.denominator


def resample(x, fs_in, fs_out):
    '''
    Resample ``x`` along the last axis (polyphase, with anti-alias filter).

    No-op when ``fs_out`` is None or not below ``fs_in`` (backends only ever
    downsample). The polyphase filter is zero-phase, so it adds no delay but
    smears onsets by a few output samples.

    Returns
    -------
    y : array
    fs : float
        Sampling rate of ``y``.
    '''
    if fs_out is None or fs_out >= fs_in:
        return x, fs_in
    up, down = resample_ratio(fs_in, fs_out)
    return signal.resample_poly(x, up, down, axis=-1), fs_in * up / down


def resampled_length(n, fs_in, fs_out):
    '''
    Number of samples :func:`resample` returns for ``n`` input samples.
    '''
    if fs_out is None or fs_out >= fs_in:
        return n
    up, down = resample_ratio(fs_in, fs_out)
    return int(np.ceil(n * up / down))


def as_rows(x):
    '''
    Reshape (..., cf, time) to (rows, time) and return the CF index per row.

    Returns
    -------
    rows : array, shape (n_rows, n_time)
    cf_index : array of int, shape (n_rows,)
    lead_shape : tuple
        Shape of the leading dims, to restore with :func:`from_rows`.
    '''
    x = np.asarray(x)
    lead_shape = x.shape[:-2]
    n_cf, n_t = x.shape[-2:]
    rows = x.reshape(-1, n_t)
    cf_index = np.tile(np.arange(n_cf), int(np.prod(lead_shape, dtype=int)))
    return rows, cf_index, lead_shape


def from_rows(y, lead_shape, n_cf):
    '''
    Reshape (rows, *feature, time) back to (..., *feature, cf, time).

    Feature axes (e.g. type, bmf) are moved in front of the CF axis to meet
    the data contract (feature axes, then cf, then time).
    '''
    feat = y.shape[1:-1]
    y = y.reshape(lead_shape + (n_cf,) + feat + (y.shape[-1],))
    n_lead = len(lead_shape)
    order = list(range(n_lead)) + list(range(n_lead + 1, n_lead + 1 + len(feat))) + \
        [n_lead, y.ndim - 1]
    return np.transpose(y, order)


def row_gain(gains, stage, cf_index):
    '''
    Gain for ``stage`` per row, as a scalar or (n_rows, 1) column.

    Accepts the same values as :meth:`CentralBackend._gain`: a scalar or an
    array with one gain per CF (e.g., a per-CF homeostatic gain).
    '''
    g = gains.get(stage, 1.0)
    if np.isscalar(g):
        return float(g)
    g = np.asarray(g, dtype=float)
    return g[cf_index][:, np.newaxis]


def apply_row_gain(x, g):
    '''
    Multiply ``x`` (rows, ..., time) by a gain from :func:`row_gain`.
    '''
    if np.isscalar(g):
        return x * g if g != 1.0 else x
    return x * g.reshape(g.shape[:1] + (1,) * (x.ndim - 1))


def row_gain_like(g, x):
    '''
    Gain from :func:`row_gain` reshaped to broadcast against ``x``
    (rows, ..., time), for passing to ``CentralBackend._noise``.
    '''
    if np.isscalar(g):
        return g
    return g.reshape(g.shape[:1] + (1,) * (x.ndim - 1))


def blocks(n_rows, block_rows):
    '''
    Slices covering ``range(n_rows)`` in blocks of ``block_rows``.
    '''
    for start in range(0, n_rows, block_rows):
        yield slice(start, min(start + block_rows, n_rows))
