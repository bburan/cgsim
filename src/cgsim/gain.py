'''
Central gain settings.

Central gain (CG) multiplies the output of one or more central stages. How
much it matters depends on where noise enters relative to the gain: noise
already present in the input (AN spike-count noise) is amplified along with
the signal, whereas noise added after the gained stage (``post_noise`` in
:class:`cgsim.central.base.CentralBackend`) is not. A purely multiplicative
gain on a linear, noiseless stage cannot change an ideal observer's
threshold.

Modes
-----
'none'
    All gains 1.
'fixed'
    Fixed multipliers per stage, e.g. ``{'cn': 1.5, 'ic': 2.0}``.
'homeostatic'
    Gain chosen so that a reference statistic of the impaired listener's
    output matches the normal-hearing listener's: the mean driven rate to a
    reference stimulus ('driven') or the mean spontaneous rate in silence
    ('spont'). Computed per CF or as one global value, from noiseless
    (expected) responses, and capped at ``max_gain``. The runner supplies
    the NH and impaired statistics; see :meth:`CentralGain.resolve`.
'''
from dataclasses import dataclass, field, asdict

import numpy as np

from .util import hash_params


@dataclass
class CentralGain:
    '''
    Parameters
    ----------
    name : str
        Label used in results tables.
    mode : {'none', 'fixed', 'homeostatic'}
    stages : dict of str -> float
        For 'fixed': multiplier per stage name. Stage names are defined by
        each central backend (SFIE: 'cn', 'ic').
    homeostatic_stage : str
        For 'homeostatic': stage whose output is matched and gained.
    target : {'driven', 'spont'}
        For 'homeostatic': statistic to restore.
    per_cf : bool
        For 'homeostatic': one gain per CF (True) or one global gain.
    max_gain : float
        Upper bound on homeostatic gain.
    '''
    name: str = 'none'
    mode: str = 'none'
    stages: dict = field(default_factory=dict)
    homeostatic_stage: str = 'ic'
    target: str = 'driven'
    per_cf: bool = False
    max_gain: float = 10.0

    def to_dict(self):
        return asdict(self)

    @property
    def key(self):
        return hash_params(self.to_dict())

    def fixed_gains(self):
        '''
        Gains per stage for 'none' and 'fixed' modes.
        '''
        if self.mode == 'none':
            return {}
        if self.mode == 'fixed':
            return dict(self.stages)
        raise ValueError("Homeostatic gain must be resolved with CentralGain.resolve")

    def resolve(self, reference_stat, impaired_stat):
        '''
        Gains per stage for 'homeostatic' mode.

        Parameters
        ----------
        reference_stat, impaired_stat : array, shape (n_cf,)
            Mean output of :attr:`homeostatic_stage` (gain 1) for the
            normal-hearing and impaired listeners.

        Returns
        -------
        dict of str -> float or array
        '''
        if self.mode != 'homeostatic':
            return self.fixed_gains()
        ref = np.asarray(reference_stat, dtype=float)
        imp = np.asarray(impaired_stat, dtype=float)
        if self.per_cf:
            with np.errstate(divide='ignore', invalid='ignore'):
                g = np.where(imp > 0, ref / imp, 1.0)
        else:
            g = ref.mean() / imp.mean() if imp.mean() > 0 else 1.0
        g = np.clip(g, 1.0, self.max_gain)
        return {self.homeostatic_stage: g}
