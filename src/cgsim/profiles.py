'''
Backend-neutral descriptions of a simulated listener.

A listener is two independent profiles:

:class:`HearingProfile`
    Outer-hair-cell (cochlear gain) loss, given as an audiogram (dB HL by
    frequency). Each periphery backend maps the audiogram to its own
    parameters (Verhulst: pole function via
    ``deafferentation_model.poles.compute_poles_audiogram``; Bruce: COHC;
    CoNNear: its hearing-impaired model variant). A backend-specific override
    (e.g., an explicit pole function) can be given in ``params``.

:class:`SynaptogramProfile`
    Number of AN synapses per IHC for each SR class as a function of CF,
    which sets the size of the AN population that drives the CN. Built on
    ``deafferentation_model.synaptogram`` (SR distributions, the parabolic
    synaptogram fitted to Wu et al. temporal bones, and low-SR-first loss).
'''
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import xarray as xr

from .data import FIBERS
from .util import hash_params


###############################################################################
# Hearing (OHC) profiles
###############################################################################
@dataclass
class HearingProfile:
    '''
    Cochlear-gain loss of a simulated listener.

    Parameters
    ----------
    name : str
        Label used in results tables.
    audiogram : dict of float -> float
        Threshold shift (dB HL) at audiometric frequencies (Hz). Values are
        interpolated across CF by each backend. ``{}`` means normal hearing.
    params : dict
        Backend-specific overrides keyed by backend name, e.g.
        ``{'verhulst2018': {'poles': 'path/to/poles.csv'}}``.
    '''
    name: str = 'NH'
    audiogram: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.audiogram = {float(k): float(v) for k, v in self.audiogram.items()}

    @property
    def is_normal(self):
        return all(v <= 0 for v in self.audiogram.values())

    def audiogram_series(self):
        '''
        Audiogram as a pandas Series indexed by frequency (Hz), ascending.
        '''
        if not self.audiogram:
            return pd.Series({250.0: 0.0, 16000.0: 0.0})
        return pd.Series(self.audiogram).sort_index()

    def interp(self, cf):
        '''
        Threshold shift (dB) at each CF, interpolated in log frequency and
        held constant beyond the end points.
        '''
        a = self.audiogram_series()
        return np.interp(np.log(cf), np.log(a.index.values), a.values)

    def to_dict(self):
        return asdict(self)

    @property
    def key(self):
        return hash_params(self.to_dict())

    @classmethod
    def flat(cls, loss_db, name=None):
        '''
        Flat loss of ``loss_db`` dB HL from 250 Hz to 16 kHz.
        '''
        freqs = [250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 16000]
        return cls(name or f'flat{loss_db:g}', {f: loss_db for f in freqs})

    @classmethod
    def sloping(cls, loss_db_at_8k, start_hz=1000, name=None):
        '''
        Loss rising linearly in log frequency from 0 dB at ``start_hz`` to
        ``loss_db_at_8k`` at 8 kHz, constant above.
        '''
        freqs = np.array([250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 16000], float)
        slope = loss_db_at_8k / np.log2(8000 / start_hz)
        loss = np.clip(slope * np.log2(freqs / start_hz), 0, loss_db_at_8k)
        return cls(name or f'slope{loss_db_at_8k:g}', dict(zip(freqs, loss)))


###############################################################################
# Synaptogram profiles
###############################################################################
SR_DISTRIBUTIONS = {
    # Mirrors deafferentation_model.synaptogram.SR_DISTRIBUTIONS (LSR, MSR,
    # HSR). Copied so that cgsim does not need pymc, which that module
    # imports at load time; test_profiles checks the two stay identical.
    'default': (0.12, 0.15, 0.73),
    'liberman1978': (0.16, 0.23, 0.61),
    'verhulst2018': (3 / 19, 3 / 19, 13 / 19),
    'hsr_heavy': (0.05, 0.10, 0.85),
    'lsr_heavy': (0.30, 0.20, 0.50),
}


def get_sr_dist(sr_distribution='default'):
    '''
    SR-class fractions (LSR, MSR, HSR) from a name or three fractions.

    Uses ``deafferentation_model.synaptogram.get_sr_dist`` when it can be
    imported, so that new named distributions added there are picked up.
    '''
    try:
        from deafferentation_model.synaptogram import get_sr_dist as _get
        return _get(sr_distribution)
    except ImportError:
        pass
    if isinstance(sr_distribution, str):
        sr_distribution = SR_DISTRIBUTIONS[sr_distribution]
    dist = np.asarray(sr_distribution, dtype=float)
    if dist.shape != (3,) or (dist < 0).any() or not np.isclose(dist.sum(), 1):
        raise ValueError(f'SR distribution must be 3 non-negative fractions summing to 1, got {sr_distribution}')
    return dist


def inv_greenwood(f):
    '''
    Fractional distance from the apex for frequency ``f`` (Hz); human
    Greenwood map as in ``deafferentation_model.util.inv_greenwood``.
    '''
    f = np.asanyarray(f)
    return np.log10(f / 165.4 + 0.88) / 2.1


def synapse_parabola(cf, theta):
    '''
    Synapses per IHC at ``cf`` (Hz) for parabola parameters ``theta``.

    ``log(n) = -exp(theta[0]) * (x - theta[1])**2 + theta[2]`` with ``x`` the
    Greenwood fractional place, as in
    ``deafferentation_model.synaptogram.parabola``.
    '''
    theta = np.asarray(theta, dtype=float)
    x = inv_greenwood(cf)
    return np.exp(-np.exp(theta[0]) * (x - theta[1]) ** 2 + theta[2])


def theta_for_age(age):
    '''
    Mean synaptogram parameters at ``age`` (years) from the temporal-bone fit.

    Requires ``deafferentation_model`` with ``DEAFFERENTATION_BASE_PATH``
    pointing at the folder holding ``fits/cadaver/wu_synaptogram_priors_age.nc``.
    '''
    from deafferentation_model.synaptogram import load_priors
    return np.asarray(load_priors(age)['theta_mu'])


def _interp_loss(loss, cf):
    '''
    Fractional synapse loss at each CF from a scalar or a {Hz: fraction} map.
    '''
    if np.isscalar(loss):
        return np.full(len(cf), float(loss))
    s = pd.Series({float(k): float(v) for k, v in loss.items()}).sort_index()
    return np.interp(np.log(cf), np.log(s.index.values), s.values)


@dataclass
class SynaptogramProfile:
    '''
    AN synapses per IHC by SR class and CF.

    Parameters
    ----------
    name : str
        Label used in results tables.
    reference : {'verhulst2018', 'age', 'theta'}
        Intact synaptogram before loss.
        'verhulst2018': the model's own 13 HSR, 3 MSR and 3 LSR fibres per
        IHC at every CF (19 total). 'age': parabola at ``age`` from the
        temporal-bone fit. 'theta': parabola with explicit ``theta``.
    age : float, optional
        Age (years) for ``reference='age'``.
    theta : sequence of 3 floats, optional
        Parabola parameters for ``reference='theta'``.
    sr_distribution : str or sequence of 3 floats
        SR-class fractions for parabola references (ignored for
        'verhulst2018', which has its own 3/3/13 split).
    loss : float or dict of float -> float
        Fraction of synapses lost (0 = intact, 1 = none left), either the same
        at all CFs or interpolated from {frequency (Hz): fraction}.
    loss_pattern : {'uniform', 'low_sr_first'}
        'uniform' removes the same fraction from every SR class.
        'low_sr_first' removes LSR synapses first, then MSR, then HSR, as in
        the low-bias loss of deafferentation_model (cumulative_sr_dist).
    '''
    name: str = 'intact'
    reference: str = 'verhulst2018'
    age: float = None
    theta: tuple = None
    sr_distribution: object = 'default'
    loss: object = 0.0
    loss_pattern: str = 'uniform'

    def to_dict(self):
        d = asdict(self)
        if d['theta'] is not None:
            d['theta'] = list(d['theta'])
        return d

    @property
    def key(self):
        return hash_params(self.to_dict())

    def intact_counts(self, cf):
        '''
        Synapse counts (3, n_cf) before loss, ordered LSR, MSR, HSR.
        '''
        cf = np.asarray(cf, dtype=float)
        if self.reference == 'verhulst2018':
            return np.tile(np.array([3.0, 3.0, 13.0])[:, np.newaxis], (1, cf.size))
        if self.reference == 'age':
            if self.age is None:
                raise ValueError("reference='age' needs age")
            theta = theta_for_age(self.age)
        elif self.reference == 'theta':
            if self.theta is None:
                raise ValueError("reference='theta' needs theta")
            theta = self.theta
        else:
            raise ValueError(f'Unknown synaptogram reference {self.reference!r}')
        total = synapse_parabola(cf, theta)
        return get_sr_dist(self.sr_distribution)[:, np.newaxis] * total[np.newaxis]

    def counts(self, cf):
        '''
        Surviving synapses per IHC as a DataArray with dims ('fiber', 'cf').
        '''
        cf = np.asarray(cf, dtype=float)
        intact = self.intact_counts(cf)
        loss = np.clip(_interp_loss(self.loss, cf), 0, 1)
        if self.loss_pattern == 'uniform':
            n = intact * (1 - loss)[np.newaxis]
        elif self.loss_pattern == 'low_sr_first':
            total = intact.sum(axis=0)
            remove = loss * total
            n = intact.copy()
            # Strip LSR, then MSR, then HSR until the requested number is gone.
            for k in range(3):
                take = np.minimum(n[k], remove)
                n[k] -= take
                remove -= take
        else:
            raise ValueError(f'Unknown loss_pattern {self.loss_pattern!r}')
        return xr.DataArray(n, dims=('fiber', 'cf'),
                            coords={'fiber': list(FIBERS), 'cf': cf},
                            name='synapses', attrs={'profile': self.name})


###############################################################################
# Named profile sets (configs/profiles.yaml)
###############################################################################
def default_profiles_path():
    '''
    Path of the named profile library.

    ``CGSIM_PROFILES`` overrides the default, ``configs/profiles.yaml`` at the
    root of the cgsim source tree.
    '''
    import os
    from pathlib import Path
    if 'CGSIM_PROFILES' in os.environ:
        return Path(os.environ['CGSIM_PROFILES'])
    # src/cgsim/src/cgsim/profiles.py -> src/cgsim/configs/profiles.yaml
    return Path(__file__).resolve().parents[2] / 'configs' / 'profiles.yaml'


def hearing_from_spec(name, spec=None):
    '''
    Build a :class:`HearingProfile` from a profile-library entry.

    Parameters
    ----------
    name : str
        Profile name.
    spec : dict, optional
        One of ``{'audiogram': {Hz: dB}}``, ``{'flat': dB}`` or
        ``{'sloping': dB_at_8k, 'start_hz': Hz}``, plus optional ``params``
        (backend overrides). Other keys (e.g. ``description``) are ignored.
    '''
    spec = dict(spec or {})
    params = spec.get('params', {}) or {}
    if 'flat' in spec:
        h = HearingProfile.flat(spec['flat'], name=name)
    elif 'sloping' in spec:
        h = HearingProfile.sloping(spec['sloping'], start_hz=spec.get('start_hz', 1000), name=name)
    else:
        h = HearingProfile(name, spec.get('audiogram', {}) or {})
    h.params = params
    return h


_SYNAPTOGRAM_FIELDS = ('reference', 'age', 'theta', 'sr_distribution', 'loss', 'loss_pattern')


def synaptogram_from_spec(name, spec=None):
    '''
    Build a :class:`SynaptogramProfile` from a profile-library entry.

    ``spec`` holds any :class:`SynaptogramProfile` fields except ``name``;
    other keys (e.g. ``description``, ``requires``) are ignored.
    '''
    spec = dict(spec or {})
    kw = {k: spec[k] for k in _SYNAPTOGRAM_FIELDS if k in spec}
    if isinstance(kw.get('theta'), list):
        kw['theta'] = tuple(kw['theta'])
    return SynaptogramProfile(name=name, **kw)


def load_profile_library(path=None):
    '''
    Read the raw profile library (``profiles.yaml``) as a dict.
    '''
    import yaml
    path = default_profiles_path() if path is None else path
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_profile_sets(path=None):
    '''
    Load the named hearing and synaptogram profiles and their sets.

    Parameters
    ----------
    path : str or Path, optional
        Profile library; defaults to :func:`default_profiles_path`.

    Returns
    -------
    dict
        ``{'hearing': {'profiles': {name: HearingProfile},
        'sets': {set_name: [HearingProfile, ...]}},
        'synaptogram': {... SynaptogramProfile ...}}``.
        Profiles are built lazily from their specs, so age-based synaptograms
        load without ``DEAFFERENTATION_BASE_PATH``; it is only needed when
        their counts are computed.
    '''
    lib = load_profile_library(path)
    builders = {'hearing': hearing_from_spec, 'synaptogram': synaptogram_from_spec}
    out = {}
    for kind, build in builders.items():
        section = lib.get(kind, {}) or {}
        profiles = {n: build(n, s) for n, s in (section.get('profiles', {}) or {}).items()}
        sets = {}
        for set_name, members in (section.get('sets', {}) or {}).items():
            missing = [m for m in members if m not in profiles]
            if missing:
                raise KeyError(f'{kind} set {set_name!r} names unknown profiles {missing}')
            sets[set_name] = [profiles[m] for m in members]
        out[kind] = {'profiles': profiles, 'sets': sets}
    return out


def resolve_profile_list(kind, entries, path=None):
    '''
    Expand an experiment-config profile list into profile dicts.

    Lets experiment YAML refer to the profile library::

        hearing: [NH, flat20, {set: sloping}, {name: custom, audiogram: {4000: 20}}]

    A string names one library profile; ``{set: name}`` expands to every
    profile of that set; any other dict is passed through unchanged (the
    inline form used before the library existed).

    Parameters
    ----------
    kind : {'hearing', 'synaptogram'}
    entries : list
    path : str or Path, optional
        Profile library.

    Returns
    -------
    list of dict
        Keyword arguments for :class:`HearingProfile` or
        :class:`SynaptogramProfile`.
    '''
    if not any(isinstance(e, str) or (isinstance(e, dict) and set(e) == {'set'}) for e in entries):
        return list(entries)
    lib = load_profile_sets(path)[kind]
    out = []
    for e in entries:
        if isinstance(e, str):
            if e not in lib['profiles']:
                raise KeyError(f'Unknown {kind} profile {e!r}; available: {sorted(lib["profiles"])}')
            out.append(lib['profiles'][e].to_dict())
        elif isinstance(e, dict) and set(e) == {'set'}:
            if e['set'] not in lib['sets']:
                raise KeyError(f'Unknown {kind} set {e["set"]!r}; available: {sorted(lib["sets"])}')
            out.extend(p.to_dict() for p in lib['sets'][e['set']])
        else:
            out.append(e)
    # Sets overlap (most include NH); keep the first copy of identical entries
    # so a profile does not run twice.
    unique = []
    for e in out:
        if e not in unique:
            unique.append(e)
    return unique


def age_synaptograms_available():
    '''
    True if the temporal-bone priors needed by ``reference='age'`` exist.

    They live in ``fits/cadaver/wu_synaptogram_priors_age.nc`` under
    ``DEAFFERENTATION_BASE_PATH`` (see ``deafferentation_model``).
    '''
    try:
        from deafferentation_model import BASE_PATH
    except ImportError:
        return False
    return (BASE_PATH / 'fits' / 'cadaver' / 'wu_synaptogram_priors_age.nc').exists()
