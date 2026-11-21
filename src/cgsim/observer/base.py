'''
Interfaces for feature extraction and observers.

Pipeline per trial: central output (..., cf, time) -> :class:`FeatureSpec`
reduction -> feature vector -> :class:`Observer` decision variable (DV).
Paradigms (go/no-go, n-AFC) turn DVs into performance; they live in
:mod:`cgsim.psychometrics`.
'''
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal

from ..util import hash_params


@dataclass
class FeatureSpec:
    '''
    Reduction of a central output to a feature vector.

    Parameters
    ----------
    cf_range : (float, float) or None
        CFs (Hz) to keep, inclusive. None keeps all.
    cf_pool : int
        Average groups of this many adjacent CFs (1 = no pooling).
    window : (float, float) or None
        Time window (s) to keep. None uses the task's analysis window.
    bin_width : float
        Width (s) of the time bins the response is averaged into. Determines
        the highest modulation rate the observer can use (Nyquist
        1 / (2 * bin_width)).
    envelope : {'none', 'hilbert', 'rectify'}
        Applied before binning. 'none' keeps the rate response as is.
    '''
    cf_range: tuple = None
    cf_pool: int = 1
    window: tuple = None
    bin_width: float = 0.005
    envelope: str = 'none'

    def to_dict(self):
        return asdict(self)

    @property
    def key(self):
        return hash_params(self.to_dict())

    def reduce(self, da, default_window=None):
        '''
        Reduce DataArray ``da`` (..., cf, time) to features (..., n_features).

        Feature axis order is cf-major, time-minor. Extra feature axes of a
        backend (e.g. 'bmf') are kept between leading dims and cf.
        '''
        fs = float(da.attrs['fs'])
        if self.cf_range is not None:
            da = da.sel(cf=slice(*self.cf_range))
        window = self.window or default_window
        if window is not None:
            da = da.sel(time=slice(*window))
        x = da.values
        if self.envelope == 'hilbert':
            x = np.abs(signal.hilbert(x, axis=-1))
        elif self.envelope == 'rectify':
            x = np.clip(x, 0, None)
        n_bin = max(1, int(round(self.bin_width * fs)))
        n_t = (x.shape[-1] // n_bin) * n_bin
        x = x[..., :n_t].reshape(x.shape[:-1] + (n_t // n_bin, n_bin)).mean(-1)
        if self.cf_pool > 1:
            cf_axis = da.dims.index('cf')
            n_cf = (x.shape[cf_axis] // self.cf_pool) * self.cf_pool
            x = np.take(x, np.arange(n_cf), axis=cf_axis)
            new_shape = x.shape[:cf_axis] + (n_cf // self.cf_pool, self.cf_pool) + x.shape[cf_axis + 1:]
            x = x.reshape(new_shape).mean(axis=cf_axis + 1)
        n_lead = 1 if 'trial' in da.dims else 0
        return x.reshape(x.shape[:n_lead] + (-1,))


class Observer(ABC):
    '''
    Maps feature vectors to a scalar decision variable (DV).

    Larger DV = more evidence for the target (signal present). Observers are
    trained on reference and target trials that are independent of the trials
    they are tested on.
    '''

    registry_name = None

    @abstractmethod
    def fit(self, reference, target):
        '''
        Train on features of reference and target trials.

        Parameters
        ----------
        reference, target : array, shape (n_trials, n_features)
        '''

    @abstractmethod
    def decision_variable(self, features):
        '''
        DV for each trial in ``features`` (n_trials, n_features).
        '''

    def config(self):
        return {}
