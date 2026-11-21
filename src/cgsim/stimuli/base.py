'''
Interface for psychophysical tasks (stimulus generation).

A task produces a *reference* stimulus (no signal, e.g. unmodulated) and a
*target* stimulus whose difficulty is set by one adaptive variable (e.g.
modulation depth). Stimuli with random components (noise carriers, random
phase) are indexed by an integer ``token``. Each token is a frozen sample:
the same token always gives the same waveform, so cochlear runs can be cached
and reused. Trial-to-trial variability inside the model then comes from the
AN spike-count noise and any central internal noise, plus the choice of
token per trial. Fresh noise per trial corresponds to ``n_tokens`` equal to
the number of trials.

Reference and target for the same token share the carrier sample (e.g. the
same noise), unless the task sets ``independent_reference_tokens=True``.
Sharing is only appropriate when the listener could not exploit the frozen
carrier; for noise carriers the default draws reference and target from
disjoint token sets so that carrier fine structure is not a cue.
'''
from abc import ABC, abstractmethod

import numpy as np

from ..util import hash_params


class DetectionTask(ABC):
    '''
    Base class for detection tasks.

    Parameters common to all tasks
    ------------------------------
    fs : float
        Sampling rate (Hz). Must equal the periphery's ``input_fs``.
    level : float
        Overall level (dB SPL) of the stimulus, before any level roving.
    seed : int
        Base seed; token ``k`` uses a generator seeded from (seed, k, role).
    '''

    registry_name = None
    version = '1'
    #: Name of the adaptive variable, e.g. 'depth_db'.
    variable = None
    #: Units of the adaptive variable, for tables and plots.
    variable_units = None
    #: Larger variable value = easier (True) or harder (False).
    increasing_is_easier = True
    #: Reference and target use different carrier tokens.
    independent_reference_tokens = True

    def __init__(self, fs=100e3, level=60.0, seed=0):
        self.fs = float(fs)
        self.level = float(level)
        self.seed = int(seed)

    def rng(self, token, role):
        '''
        Generator for ``token`` and ``role`` ('reference' or 'target').
        '''
        role_id = {'reference': 0, 'target': 1}[role]
        if not self.independent_reference_tokens:
            role_id = 0
        return np.random.default_rng([self.seed, int(token), role_id])

    def config(self):
        '''
        Dict of every parameter that affects the waveform.
        '''
        return {'fs': self.fs, 'level': self.level, 'seed': self.seed, **self._config()}

    @property
    def key(self):
        return hash_params({'task': self.registry_name, 'version': self.version,
                            'config': self.config()})

    @abstractmethod
    def _config(self):
        '''
        Task-specific parameters.
        '''

    @abstractmethod
    def reference(self, token):
        '''
        Reference (no-signal) waveform in Pa for ``token``.
        '''

    @abstractmethod
    def target(self, value, token):
        '''
        Target waveform in Pa with adaptive variable ``value`` for ``token``.
        '''

    @abstractmethod
    def analysis_window(self):
        '''
        (start, end) in seconds of the part of the response the observer
        uses, e.g. the modulated segment.
        '''

    def default_values(self):
        '''
        Default grid of adaptive-variable values for the method of constant
        stimuli.
        '''
        raise NotImplementedError

    @property
    def duration(self):
        '''
        Total stimulus duration (s).
        '''
        raise NotImplementedError
