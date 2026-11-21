'''
Disk cache for periphery runs and synapse-weighted population responses.

The cochlear model dominates run time, so each AN response is stored once,
keyed by backend + backend version + backend config + stimulus hash + hearing
profile (and synaptogram profile for backends whose output depends on it).
Population responses (AN weighted by synapse counts) are cached under the AN
key plus the synaptogram profile key.

Files are compressed ``.npz`` with a JSON sidecar describing the key, so the
cache needs no dependencies beyond numpy. All CFs the backend computes are
stored.
'''
import json
import os
import time
from pathlib import Path

import numpy as np
import xarray as xr
from joblib import Parallel, delayed

from ..util import hash_params


class PeripheryCache:
    '''
    Directory of cached AN and population responses.

    Parameters
    ----------
    path : str or Path
        Cache directory (created if missing).
    dtype : str
        Storage dtype. float32 halves the size relative to float64 and is far
        more precise than the Poisson noise added downstream.
    compress : bool
        Store with ``np.savez_compressed``.
    '''

    def __init__(self, path, dtype='float32', compress=True):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.dtype = dtype
        self.compress = compress

    def _file(self, kind, key):
        return self.path / kind / key[:2] / f'{key}.npz'

    def has(self, kind, key):
        return self._file(kind, key).exists()

    def save(self, kind, key, da, meta=None):
        '''
        Save DataArray ``da`` under ``kind``/``key`` with optional metadata.
        '''
        file = self._file(kind, key)
        file.parent.mkdir(parents=True, exist_ok=True)
        coords = {f'coord_{d}': np.asarray(da[d].values) for d in da.dims if d in da.coords}
        save = np.savez_compressed if self.compress else np.savez
        # Unique temp name per process, then an atomic rename. On Windows the
        # rename can fail briefly while antivirus or the indexer scans the
        # new file (WinError 32), so retry with backoff.
        tmp = file.with_name(f'{file.stem}.{os.getpid()}.tmp.npz')
        save(tmp, values=da.values.astype(self.dtype), **coords)
        for attempt in range(20):
            try:
                tmp.replace(file)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.25 * (attempt + 1))
        sidecar = {
            'dims': list(da.dims),
            'attrs': {k: v for k, v in da.attrs.items() if isinstance(v, (str, int, float, bool))},
            'name': da.name,
            'meta': meta or {},
        }
        file.with_suffix('.json').write_text(json.dumps(sidecar, indent=2, default=str))

    def load(self, kind, key):
        '''
        Load the DataArray stored under ``kind``/``key``.
        '''
        file = self._file(kind, key)
        sidecar = json.loads(file.with_suffix('.json').read_text())
        with np.load(file, allow_pickle=False) as data:
            values = data['values']
            coords = {d: data[f'coord_{d}'] for d in sidecar['dims'] if f'coord_{d}' in data}
        return xr.DataArray(values, dims=sidecar['dims'], coords=coords,
                            name=sidecar['name'], attrs=sidecar['attrs'])


def run_cached(backend, waveform, fs, hearing, cache=None, synaptogram=None, meta=None):
    '''
    Run ``backend`` on one stimulus, reading from / writing to ``cache``.

    Returns
    -------
    xarray.DataArray
        AN response (see :mod:`cgsim.data`).
    '''
    key = backend.cache_key(waveform, fs, hearing, synaptogram)
    if cache is not None and cache.has('an', key):
        return cache.load('an', key)
    an = backend.run(waveform, fs, hearing, synaptogram)
    an.attrs['cache_key'] = key
    if cache is not None:
        info = {'backend': backend.registry_name, 'config': backend.config(),
                'hearing': hearing.to_dict(), **(meta or {})}
        if backend.needs_synaptogram:
            info['synaptogram'] = synaptogram.to_dict()
        cache.save('an', key, an, info)
    return an


def run_many(backend, jobs, cache, n_jobs=1, **parallel_kw):
    '''
    Run (and cache) many periphery simulations in parallel.

    Parameters
    ----------
    backend : PeripheryBackend
    jobs : iterable of dict
        Each with keys ``waveform``, ``fs``, ``hearing`` and optionally
        ``synaptogram`` and ``meta``.
    cache : PeripheryCache
        Required: results are written to disk rather than returned, so that
        many large responses never sit in memory together.
    n_jobs : int
        Worker processes. Each cochlear run needs roughly
        ``n_samples x n_cf x 8 bytes x 3`` of RAM (BM velocity, IHC potential
        and AN rates); size ``n_jobs`` to the free memory.

    Returns
    -------
    list of str
        Cache keys, in the order of ``jobs``.
    '''
    jobs = list(jobs)
    keys = [backend.cache_key(j['waveform'], j['fs'], j['hearing'], j.get('synaptogram'))
            for j in jobs]
    todo = [j for j, k in zip(jobs, keys) if not cache.has('an', k)]

    def _one(job):
        run_cached(backend, job['waveform'], job['fs'], job['hearing'], cache,
                   job.get('synaptogram'), job.get('meta'))
        return None

    if todo:
        Parallel(n_jobs=n_jobs, **parallel_kw)(delayed(_one)(j) for j in todo)
    return keys


def population_key(an_key, synaptogram):
    '''
    Cache key of a synapse-weighted population response.
    '''
    return hash_params({'an': an_key, 'synaptogram': synaptogram.to_dict()})
