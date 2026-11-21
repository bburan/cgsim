'''
Data contract shared by all pipeline stages.

Stages exchange :class:`xarray.DataArray` objects with fixed dimension names
so that any periphery can feed any central backend:

AN response (periphery output)
    dims ``('fiber', 'cf', 'time')``. ``fiber`` is ``['LSR', 'MSR', 'HSR']``
    and values are the mean discharge rate of ONE fibre of that class
    (spikes/s). ``cf`` is in Hz, ascending. Attributes: ``fs`` (Hz) and
    ``backend``. A spiking periphery (e.g., Bruce 2018) returns the PSTH
    across its simulated fibres divided by their number, so the contract
    is the same.

Population AN response (deafferentation output)
    dims ``('cf', 'time')`` or ``('trial', 'cf', 'time')``: summed rate
    (spikes/s) across the surviving synapses at each CF, i.e.
    ``sum_k n_k(cf) * rate_k(cf, t)``, matching ``summedAN`` in the canonical
    Verhulst ``ic_cn2018.cochlearNuclei``. With spike-count noise each trial
    holds a Poisson draw converted back to rate.

Central output
    dims ``(..., 'cf', 'time')`` plus any backend-specific feature axes (e.g.,
    ``'stage'`` for CN/IC, ``'bmf'`` for a modulation filterbank, ``'scale'``
    and ``'rate'`` for STRFs). Every feature axis is labelled.
'''
import numpy as np
import xarray as xr


FIBERS = ('LSR', 'MSR', 'HSR')


def make_an_response(rates, cf, fs, backend, **attrs):
    '''
    Package per-fibre-class rates as an AN response DataArray.

    Parameters
    ----------
    rates : array, shape (3, n_cf, n_time)
        Mean rate of one fibre per class, ordered LSR, MSR, HSR.
    cf : array, shape (n_cf,)
        Characteristic frequencies (Hz). Sorted ascending on output.
    fs : float
        Sampling rate of ``rates`` (Hz).
    backend : str
        Name of the periphery backend that produced the rates.
    **attrs
        Extra attributes to store.

    Returns
    -------
    xarray.DataArray
    '''
    rates = np.asarray(rates)
    cf = np.asarray(cf, dtype=float)
    if rates.shape[:2] != (3, cf.size):
        raise ValueError(f'rates must be (3, {cf.size}, n_time), got {rates.shape}')
    order = np.argsort(cf)
    n_time = rates.shape[-1]
    da = xr.DataArray(
        rates[:, order],
        dims=('fiber', 'cf', 'time'),
        coords={'fiber': list(FIBERS), 'cf': cf[order], 'time': np.arange(n_time) / fs},
        name='an_rate',
        attrs={'fs': float(fs), 'backend': backend, 'units': 'spikes/s per fibre', **attrs},
    )
    return da


def get_fs(da):
    '''
    Sampling rate of a DataArray, from ``attrs['fs']`` or the time axis.
    '''
    if 'fs' in da.attrs:
        return float(da.attrs['fs'])
    return float(1 / np.median(np.diff(da['time'].values)))


def validate_an_response(da):
    '''
    Check that ``da`` follows the AN response contract; raise ValueError if not.
    '''
    if tuple(da.dims) != ('fiber', 'cf', 'time'):
        raise ValueError(f'AN response dims must be (fiber, cf, time), got {da.dims}')
    if list(da['fiber'].values) != list(FIBERS):
        raise ValueError(f'fiber coordinate must be {FIBERS}')
    if 'fs' not in da.attrs:
        raise ValueError("AN response needs attrs['fs']")
    if np.any(np.diff(da['cf'].values) <= 0):
        raise ValueError('cf must be strictly ascending')
