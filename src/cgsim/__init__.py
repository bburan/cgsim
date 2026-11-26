'''
cgsim: modular auditory-model framework for predicting psychophysical
thresholds under sensorineural hearing loss and central gain.

Stages (each swappable through :mod:`cgsim.registry`)::

    task (stimulus) -> periphery (AN rates per SR class)
                    -> deafferentation (synapse weighting + spike-count noise)
                    -> central (CN/IC/modulation/STRF stages, with central gain
                                and internal noise)
                    -> features -> observer -> paradigm (go/no-go, n-AFC)
                    -> psychometric fit -> threshold
'''
from .registry import PERIPHERY, CENTRAL, OBSERVER, TASK, EVOKED
from .profiles import HearingProfile, SynaptogramProfile
from .gain import CentralGain

__version__ = '0.1.0'

__all__ = ['PERIPHERY', 'CENTRAL', 'OBSERVER', 'TASK', 'EVOKED', 'HearingProfile',
           'SynaptogramProfile', 'CentralGain']
