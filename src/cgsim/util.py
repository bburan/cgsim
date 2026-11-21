'''
Small helpers: stable hashing for cache keys and locating sibling repos.
'''
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, np.ndarray):
        return {'__ndarray__': hash_array(o)}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, 'to_dict'):
        return o.to_dict()
    raise TypeError(f'Cannot hash object of type {type(o)}')


def hash_array(x):
    '''
    SHA-1 of an array's dtype, shape and bytes (first 16 hex digits).
    '''
    x = np.ascontiguousarray(x)
    h = hashlib.sha1()
    h.update(str(x.dtype).encode())
    h.update(str(x.shape).encode())
    h.update(x.tobytes())
    return h.hexdigest()[:16]


def hash_params(params):
    '''
    Stable hash (16 hex digits) of a JSON-serialisable structure.

    Arrays are hashed by content, and dict keys are sorted, so the same
    configuration always gives the same key.
    '''
    s = json.dumps(params, sort_keys=True, default=_default)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def cg_simulations_root():
    '''
    Root of the cg-simulations checkout (parent of ``src``).

    Override with the ``CGSIM_ROOT`` environment variable.
    '''
    if 'CGSIM_ROOT' in os.environ:
        return Path(os.environ['CGSIM_ROOT'])
    # src/cgsim/src/cgsim/util.py -> cg-simulations
    return Path(__file__).resolve().parents[4]


def verhulst_path():
    '''
    Folder of the canonical Verhulst et al. (2018) model code.

    Override with the ``CGSIM_VERHULST_PATH`` environment variable.
    '''
    if 'CGSIM_VERHULST_PATH' in os.environ:
        return Path(os.environ['CGSIM_VERHULST_PATH'])
    return cg_simulations_root() / 'src' / 'Verhulstetal2018Model'
