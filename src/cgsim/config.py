'''
Experiment configuration.

An experiment is a YAML file (or dict) naming a backend for each stage and the
grid of listeners and parameters to simulate. Example::

    name: am_4hz_baseline
    task: {name: am, params: {fc: 4000, mod_rate: 4, level: 60}}
    values: [-30, -25, -20, -15, -10, -5, 0]      # adaptive variable grid
    periphery: {name: verhulst2018, params: {implementation: fast}}
    central: {name: sfie, params: {post_noise: {ic: 0.0}}}
    features: {cf_range: [2000, 8000], cf_pool: 10, bin_width: 0.01}
    observer: {name: template}
    paradigms:
      - {type: nafc, n: 3, criterion: 0.707}
      - {type: gonogo, criterion_dprime: 1.0}
    noise: {fano: 1.0}
    trials: {n_tokens: 20, n_train: 100, n_test: 200}
    hearing:
      - {name: NH}
      - {name: flat30, audiogram: {250: 30, 8000: 30}}
    synaptogram:
      - {name: intact}
      - {name: loss50, loss: 0.5, loss_pattern: low_sr_first}
    gain:
      - {name: none}
      - {name: x2_ic, mode: fixed, stages: {ic: 2.0}}
    sweep:                       # optional: dotted path -> list of values
      task.params.mod_rate: [2, 4, 8]
    cache_dir: cache
    seed: 1

``expand()`` yields one :class:`Condition` per combination of sweep value,
hearing profile, synaptogram profile and gain.
'''
import copy
import itertools
import os
from dataclasses import dataclass, field
from pathlib import Path

from .gain import CentralGain
from .observer.base import FeatureSpec
# A features dict without 'type' still gives a FeatureSpec with the same key.
from .observer.features import make_features
from .profiles import HearingProfile, SynaptogramProfile, resolve_profile_list
from .util import hash_params


@dataclass
class StageSpec:
    '''
    Backend name and constructor parameters for one stage.
    '''
    name: str
    params: dict = field(default_factory=dict)


@dataclass
class Condition:
    '''
    One fully specified simulation condition.
    '''
    experiment: str
    task: StageSpec
    values: list
    periphery: StageSpec
    central: StageSpec
    observer: StageSpec
    features: FeatureSpec
    paradigms: list
    noise: dict
    trials: dict
    hearing: HearingProfile
    synaptogram: SynaptogramProfile
    gain: CentralGain
    sweep: dict
    seed: int
    run: dict = field(default_factory=dict)

    def labels(self):
        '''
        Flat dict of labels for a results table row.
        '''
        row = {'experiment': self.experiment, 'task': self.task.name,
               'periphery': self.periphery.name, 'central': self.central.name,
               'observer': self.observer.name, 'hearing': self.hearing.name,
               'synaptogram': self.synaptogram.name, 'gain': self.gain.name}
        row.update({f'sweep.{k}': v for k, v in self.sweep.items()})
        return row

    @property
    def key(self):
        return hash_params(self._as_dict())

    def _as_dict(self):
        def conv(x):
            if hasattr(x, 'to_dict'):
                return x.to_dict()
            if isinstance(x, StageSpec):
                return {'name': x.name, 'params': x.params}
            return x
        return {k: conv(getattr(self, k)) for k in (
            'task', 'values', 'periphery', 'central', 'observer', 'features',
            'paradigms', 'noise', 'trials', 'hearing', 'synaptogram', 'gain', 'seed')}


def expand_path(path):
    '''
    Expand ``~`` and environment variables in ``path``; raise if a variable
    is unset (rather than silently creating a folder named ``${...}``).
    '''
    s = os.path.expandvars(os.path.expanduser(str(path)))
    if '$' in s:
        raise ValueError(f'Unset environment variable in path {path!r} (expanded to {s!r}); '
                         f'set it, e.g. CGSIM_DATA, before running')
    return Path(s)


def _set_dotted(d, path, value):
    keys = path.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _stage(spec):
    if isinstance(spec, str):
        return StageSpec(spec)
    return StageSpec(spec['name'], dict(spec.get('params', {})))


@dataclass
class ExperimentConfig:
    '''
    Parsed experiment configuration; see module docstring for the schema.
    '''
    raw: dict

    @classmethod
    def from_yaml(cls, path):
        import yaml
        with open(path) as fh:
            raw = yaml.safe_load(fh)
        raw.setdefault('name', Path(path).stem)
        return cls(raw)

    @classmethod
    def from_dict(cls, d):
        return cls(copy.deepcopy(d))

    @property
    def name(self):
        return self.raw.get('name', 'experiment')

    @property
    def cache_dir(self):
        '''
        Periphery cache directory.

        Environment variables and ``~`` are expanded, so configs can use
        ``${CGSIM_DATA}/cache`` and stay portable across machines. Default:
        ``$CGSIM_DATA/cache`` if ``CGSIM_DATA`` is set, else ``./cache``.
        '''
        default = '${CGSIM_DATA}/cache' if 'CGSIM_DATA' in os.environ else 'cache'
        return expand_path(self.raw.get('cache_dir', default))

    def _sweep_points(self):
        sweep = self.raw.get('sweep', {}) or {}
        if not sweep:
            yield {}
            return
        paths = list(sweep)
        for combo in itertools.product(*(sweep[p] for p in paths)):
            yield dict(zip(paths, combo))

    def expand(self):
        '''
        Yield a :class:`Condition` for every grid point.
        '''
        for point in self._sweep_points():
            raw = copy.deepcopy(self.raw)
            for path, value in point.items():
                _set_dotted(raw, path, value)
            # Entries may name profiles or sets from configs/profiles.yaml
            # (or the library at raw['profiles_path']); dicts are inline.
            lib = raw.get('profiles_path')
            hearing = [HearingProfile(**h) for h in
                       resolve_profile_list('hearing', raw.get('hearing', [{'name': 'NH'}]), lib)]
            synaptogram = [SynaptogramProfile(**s) for s in
                           resolve_profile_list('synaptogram', raw.get('synaptogram', [{'name': 'intact'}]), lib)]
            gains = [CentralGain(**g) for g in raw.get('gain', [{'name': 'none'}])]
            for h, s, g in itertools.product(hearing, synaptogram, gains):
                yield Condition(
                    experiment=raw.get('name', 'experiment'),
                    task=_stage(raw['task']),
                    values=list(raw.get('values', [])),
                    periphery=_stage(raw.get('periphery', 'verhulst2018')),
                    central=_stage(raw.get('central', 'sfie')),
                    observer=_stage(raw.get('observer', 'template')),
                    features=make_features(raw.get('features', {})),
                    paradigms=list(raw.get('paradigms', [{'type': 'nafc', 'n': 3}])),
                    noise=dict(raw.get('noise', {'fano': 1.0})),
                    trials=dict(raw.get('trials', {})),
                    hearing=h, synaptogram=s, gain=g,
                    sweep=point, seed=int(raw.get('seed', 0)),
                    run=dict(raw.get('run', {})),
                )
