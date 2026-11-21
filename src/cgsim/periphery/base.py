'''
Interface for periphery backends (cochlea + IHC + AN synapse).
'''
from abc import ABC, abstractmethod

from ..util import hash_params, hash_array


class PeripheryBackend(ABC):
    '''
    Converts a pressure waveform into per-fibre AN rates.

    Subclasses implement :meth:`_run` and :meth:`config`. They must return the
    AN response contract in :mod:`cgsim.data`: dims ('fiber', 'cf', 'time'),
    rate of ONE fibre per SR class, CF ascending, ``attrs['fs']``.

    Synapse counts are NOT applied here. They are applied downstream by
    :mod:`cgsim.deafferentation`, so that one expensive periphery run can be
    reused for every synaptogram profile. Backends whose synapse model needs
    the fibre count (e.g., stochastic spiking in Bruce 2018) can override
    :attr:`needs_synaptogram` and accept ``synaptogram`` in :meth:`run`.
    '''

    #: Name in cgsim.registry.PERIPHERY; set by the register decorator.
    registry_name = None
    #: Bump when a code change alters the output, to invalidate caches.
    version = '1'
    #: Sampling rate (Hz) the backend expects for the input waveform.
    input_fs = None
    #: True if the backend's output depends on the synaptogram profile.
    needs_synaptogram = False

    @abstractmethod
    def config(self):
        '''
        Dict of every parameter that affects the output (used in cache keys).
        '''

    @abstractmethod
    def _run(self, waveform, fs, hearing, synaptogram=None):
        '''
        Compute the AN response; see :meth:`run`.
        '''

    def run(self, waveform, fs, hearing, synaptogram=None):
        '''
        Simulate the AN response to ``waveform``.

        Parameters
        ----------
        waveform : array, shape (n_samples,)
            Sound pressure (Pa) at the eardrum.
        fs : float
            Sampling rate of ``waveform`` (Hz). Must equal :attr:`input_fs`
            if that is set; stimuli should be generated at that rate rather
            than resampled here.
        hearing : cgsim.profiles.HearingProfile
            Cochlear-gain loss.
        synaptogram : cgsim.profiles.SynaptogramProfile, optional
            Only used when :attr:`needs_synaptogram` is True.

        Returns
        -------
        xarray.DataArray
            AN response, dims ('fiber', 'cf', 'time').
        '''
        if self.input_fs is not None and fs != self.input_fs:
            raise ValueError(f'{self.registry_name} needs fs={self.input_fs}, got {fs}')
        return self._run(waveform, fs, hearing, synaptogram)

    def cache_key(self, waveform, fs, hearing, synaptogram=None):
        '''
        Key identifying one run: backend, version, config, stimulus, profiles.
        '''
        parts = {
            'backend': self.registry_name,
            'version': self.version,
            'config': self.config(),
            'stimulus': hash_array(waveform),
            'fs': fs,
            'hearing': hearing.to_dict(),
        }
        if self.needs_synaptogram:
            parts['synaptogram'] = synaptogram.to_dict()
        return hash_params(parts)
