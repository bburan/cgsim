'''
Cache of per-trial stage outputs (AN population, CN, IC, ...).

Every noisy trial set is generated once and the full output of each stage is
stored, so readouts (rate/place codes, windows, full time courses, ...) and
decoders can be changed and re-run without simulating upstream stages again.

Layout::

    root/
      <trialset_key>/
        trialset.json                 what determines the trials (see trialset_spec)
        <stage>-<stage_key>/
          meta.json                   dims, coords, fs, dtype, stage config
          chunk_0000.npy              (n_trials_in_chunk, ...) in trial order
          ...

``trialset_key`` hashes everything that determines the noisy trials: the
periphery cache keys of the tokens used, the population spec (synaptogram,
fibre scaling, CF selection), the noise, the trial count, the token pool and
the seed. Identical trial sets (e.g. references shared by conditions that
differ only in the target) are therefore stored once. ``stage_key`` hashes
the configuration of that stage and of the stages before it, so changing,
e.g., IC parameters re-uses the cached CN output.

Chunks are written by independent jobs (atomic rename), so trial sets can be
filled in parallel. A stage is complete when every chunk listed in its
``meta.json`` exists.
'''
import json
import os
from pathlib import Path

import numpy as np

from .util import hash_params


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return str(x)


def _replace(tmp, path):
    '''
    Atomically move ``tmp`` to ``path``. On Windows, replacing a file that
    another process has open fails with PermissionError; the destination then
    already holds the same content (written by a concurrent job for the same
    trial set), so keep it and drop ``tmp``.
    '''
    try:
        os.replace(tmp, path)
    except PermissionError:
        if not Path(path).exists():
            raise
        try:
            Path(tmp).unlink()
        except OSError:
            pass


def trialset_spec(periphery_keys, population, noise, n_trials, seed, tokens=None):
    '''
    Dict that determines a set of noisy trials.

    Parameters
    ----------
    periphery_keys : sequence of str
        Periphery cache keys of the stimuli the trials draw from (in token
        order).
    population : dict
        Population spec (synaptogram, fibre scaling, CF selection, ...).
    noise : dict
        AN trial-noise spec (e.g. ``{'fano': 1.0}``).
    n_trials : int
    seed : int or sequence of int
        Seed of the generator that draws tokens and noise. Use ``None`` with
        ``noise=None`` for noise-free (expected) responses.
    tokens : sequence of int, optional
        Token pool, if trials draw tokens at random from it.
    '''
    return {'periphery_keys': list(periphery_keys), 'population': population,
            'noise': noise, 'n_trials': int(n_trials),
            'seed': None if seed is None else np.atleast_1d(seed).tolist(),
            'tokens': None if tokens is None else [int(t) for t in tokens]}


def stage_key(*configs):
    '''
    Key of a stage from its own config and those of the stages before it.
    '''
    return hash_params({'chain': list(configs)})


class TrialCache:
    '''
    Stage outputs of trial sets, stored as chunked .npy files.
    '''

    def __init__(self, root):
        self.root = Path(root)

    # -- paths ---------------------------------------------------------------
    def trialset_key(self, spec):
        return hash_params(spec)

    def trialset_dir(self, spec):
        return self.root / self.trialset_key(spec)

    def stage_dir(self, spec, stage, skey):
        return self.trialset_dir(spec) / f'{stage}-{skey}'

    def chunk_path(self, spec, stage, skey, chunk):
        return self.stage_dir(spec, stage, skey) / f'chunk_{int(chunk):04d}.npy'

    # -- writing -------------------------------------------------------------
    def prepare(self, spec, stage, skey, meta, n_chunks):
        '''
        Create the trial-set and stage directories and their metadata.
        Safe to call from several processes.
        '''
        d = self.stage_dir(spec, stage, skey)
        d.mkdir(parents=True, exist_ok=True)
        self._write_json(self.trialset_dir(spec) / 'trialset.json', spec)
        self._write_json(d / 'meta.json', {**meta, 'stage': stage, 'stage_key': skey,
                                           'n_chunks': int(n_chunks)})

    def save_chunk(self, spec, stage, skey, chunk, values):
        path = self.chunk_path(spec, stage, skey, chunk)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f'.tmp{os.getpid()}.npy')
        np.save(tmp, values)
        _replace(tmp, path)

    @staticmethod
    def _write_json(path, obj):
        if path.exists():
            return
        tmp = path.with_suffix(f'.tmp{os.getpid()}')
        tmp.write_text(json.dumps(obj, default=_json_default, indent=1))
        _replace(tmp, path)

    # -- reading -------------------------------------------------------------
    def has_chunk(self, spec, stage, skey, chunk):
        return self.chunk_path(spec, stage, skey, chunk).exists()

    def meta(self, spec, stage, skey):
        return json.loads((self.stage_dir(spec, stage, skey) / 'meta.json').read_text())

    def complete(self, spec, stage, skey):
        d = self.stage_dir(spec, stage, skey)
        if not (d / 'meta.json').exists():
            return False
        n = self.meta(spec, stage, skey)['n_chunks']
        return all(self.has_chunk(spec, stage, skey, j) for j in range(n))

    def load(self, spec, stage, skey, mmap=True, index=None):
        '''
        Stage output of a trial set: array (n_trials, ...) concatenated over
        chunks. ``index`` (applied to each chunk after the trial axis, e.g.
        ``(slice(None), 2)``) selects a part of every trial before
        concatenation, which keeps memory low with ``mmap``.
        '''
        if not self.complete(spec, stage, skey):
            raise FileNotFoundError(f'{stage} output of trial set {self.trialset_key(spec)} '
                                    'is missing or incomplete')
        n = self.meta(spec, stage, skey)['n_chunks']
        parts = []
        for j in range(n):
            x = np.load(self.chunk_path(spec, stage, skey, j), mmap_mode='r' if mmap else None)
            parts.append(np.asarray(x[(slice(None),) + tuple(index)] if index is not None else x))
        return np.concatenate(parts, axis=0)
