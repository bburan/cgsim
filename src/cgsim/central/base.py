'''
Interface for central backends (brainstem/midbrain/cortical stages).
'''
from abc import ABC, abstractmethod

import numpy as np
import xarray as xr

from ..util import hash_params


class CentralBackend(ABC):
    '''
    Transforms a population AN response into a feature representation.

    Subclasses implement :meth:`_process` and declare :attr:`stages` (names
    of the stages a :class:`~cgsim.gain.CentralGain` can scale) and
    :attr:`output_stage` (the stage whose output is returned by default).

    Internal noise
    --------------
    Gaussian noise can be injected at the output of any named stage, either
    before or after that stage's central gain:

    ``pre_noise``
        Added before the gain, so the gain amplifies it along with the
        signal (the SNR at that stage is unchanged by CG). Implemented as
        noise of SD ``sd * |gain|`` added after the gain, which is identical
        for a multiplicative gain.
    ``post_noise``
        Added after the gain, so CG raises the signal relative to it. A
        calibrated post-IC noise is the default place for CG to act.

    Spike-count (Poisson) noise of the AN population is applied upstream of
    every central stage by :func:`cgsim.deafferentation.sample_population`.

    Parameters
    ----------
    post_noise : dict of str -> float, optional
        SD of additive Gaussian noise per stage, applied after gain.
    output_stage : str, optional
        Stage to return; defaults to the class attribute.
    pre_noise : dict of str -> float, optional
        SD of additive Gaussian noise per stage, applied before gain.
    '''

    registry_name = None
    version = '1'
    #: Names of stages that gain and noise can be applied to, in order.
    stages = ()
    #: Stage returned by :meth:`process`.
    output_stage = None

    def __init__(self, post_noise=None, output_stage=None, pre_noise=None):
        self.post_noise = dict(post_noise or {})
        self.pre_noise = dict(pre_noise or {})
        if output_stage is not None:
            self.output_stage = output_stage
        unknown = (set(self.post_noise) | set(self.pre_noise) | {self.output_stage}) \
            - set(self.stages)
        if unknown:
            raise ValueError(f'Unknown stage(s) {unknown}; {type(self).__name__} has {self.stages}')

    def config(self):
        '''
        Dict of every parameter that affects the output.
        '''
        cfg = {'post_noise': self.post_noise, 'output_stage': self.output_stage,
               **self._config()}
        # Only listed when used, so configurations without it keep their keys.
        if self.pre_noise:
            cfg['pre_noise'] = self.pre_noise
        return cfg

    @abstractmethod
    def _config(self):
        '''
        Backend-specific parameters (for cache keys and results tables).
        '''

    @property
    def key(self):
        return hash_params({'backend': self.registry_name, 'version': self.version,
                            'config': self.config()})

    def _gain(self, gains, stage, x):
        '''
        Apply the gain for ``stage`` to ``x`` (..., cf, time).
        '''
        g = gains.get(stage, 1.0)
        if np.isscalar(g):
            return x * g if g != 1.0 else x
        g = np.asarray(g)
        return x * g[:, np.newaxis]

    def _gain_bcast(self, gains, stage):
        '''
        Gain for ``stage`` broadcastable against (..., cf, time).
        '''
        g = gains.get(stage, 1.0)
        return g if np.isscalar(g) else np.asarray(g, dtype=float)[:, np.newaxis]

    def _noise(self, stage, x, rng, gain=1.0):
        '''
        Add internal noise for ``stage`` to ``x``, which already has the
        stage's gain applied.

        Parameters
        ----------
        gain : float or array
            The gain applied to ``x``, broadcastable against ``x``. Pre-gain
            noise of SD ``s`` becomes SD ``s * |gain|`` after the gain.
        '''
        post = self.post_noise.get(stage, 0.0)
        pre = self.pre_noise.get(stage, 0.0)
        if post == 0 and pre == 0:
            return x
        if rng is None:
            raise ValueError('pre_noise/post_noise require an rng')
        sd = np.sqrt(post ** 2 + (pre * np.abs(gain)) ** 2)
        return x + (sd * rng.standard_normal(x.shape)).astype(x.dtype)

    @abstractmethod
    def _process(self, x, fs, cf, gains, rng):
        '''
        Run the stages.

        Parameters
        ----------
        x : array, shape (..., n_cf, n_time)
            Population AN rate.
        fs : float
        cf : array, shape (n_cf,)
        gains : dict of str -> float or array (n_cf,)
        rng : numpy.random.Generator or None

        Returns
        -------
        dict of str -> (array, dict)
            For each computed stage, its output array and a dict with
            ``dims`` (list of the trailing dims after the leading ``...``),
            ``coords`` and ``fs`` (sampling rate of the time axis).
        '''

    def process(self, population, gains=None, rng=None, stages=None):
        '''
        Run the central model on a population AN response.

        Parameters
        ----------
        population : xarray.DataArray
            dims (..., 'cf', 'time').
        gains : dict of str -> float or array, optional
            Resolved gains per stage (see :class:`~cgsim.gain.CentralGain`).
        rng : numpy.random.Generator, optional
            Needed if ``post_noise`` is set.
        stages : list of str, optional
            Stages to return; default ``[self.output_stage]``.

        Returns
        -------
        xarray.DataArray
            If one stage is requested, its output. Otherwise outputs are
            concatenated along a new 'stage' dimension (stages must share
            shape).
        '''
        gains = gains or {}
        stages = stages or [self.output_stage]
        lead_dims = list(population.dims[:-2])
        if list(population.dims[-2:]) != ['cf', 'time']:
            raise ValueError(f'population dims must end in (cf, time), got {population.dims}')
        fs = float(population.attrs['fs'])
        cf = population['cf'].values
        out = self._process(population.values, fs, cf, gains, rng)
        results = []
        for s in stages:
            values, info = out[s]
            coords = {d: population[d] for d in lead_dims if d in population.coords}
            coords.update(info.get('coords', {}))
            # Time axis from the stage's own (possibly downsampled) rate, so
            # analysis windows can be selected in seconds downstream.
            if 'time' in info['dims'] and 'time' not in coords:
                coords['time'] = np.arange(values.shape[-1]) / info['fs']
            da = xr.DataArray(values, dims=lead_dims + list(info['dims']), coords=coords,
                              attrs={'fs': info['fs'], 'stage': s,
                                     'central': self.registry_name})
            results.append(da)
        if len(results) == 1:
            return results[0]
        return xr.concat(results, dim='stage').assign_coords(stage=stages)
