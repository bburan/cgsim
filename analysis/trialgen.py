'''
Multi-S trial generation for arbitrary hearing / synaptogram / depth values.

Each class (reference, or target at one depth) is split into chunks of
trials so all workers stay busy; each chunk has its own seed. The periphery
is simulated (or loaded from cache) once per condition in the main process
before the parallel jobs. Output: {name: {(kind, value): (train, test,
expected)}} with features laid out as in p3_inhibition_sweep (S blocks
concatenated in S_list order).
'''
import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_inhibition_sweep as p3  # sets env / DLL path
import numpy as np
from cgsim.experiments import ConditionRunner, _cf_range

HL_CACHE = r'D:\OHSU\cg-simulations\cache'
STM_NH_CACHE = os.path.join(p3.WS, 'cgsim_data', 'cache')


def conditions(hearing='NH', synaptogram='intact', values=None, cache=None):
    '''
    (name, cond, cache_dir) for AM, STM up, STM down. Profiles are library
    names (strings); inline dicts would bypass the profile library.
    '''
    am =p3.load(os.path.join(p3.ROOT, 'src', 'cgsim', 'configs', 'nh_baseline_am.yaml'),
                 cache or r'D:\OHSU\cg-simulations\cache', cf_stride=1, fibres_per_section='greenwood')
    stm = p3.load(os.path.join(p3.WS, 'configs_local', 'nh_stm_mehraei_60.yaml'),
                  cache or STM_NH_CACHE, cf_stride=1, fibres_per_section='greenwood')
    res = []
    for c in (am, stm):
        c.raw['hearing'] = [hearing]
        c.raw['synaptogram'] = [synaptogram]
        if values is not None:
            c.raw['values'] = list(values)
        for cond in c.expand():
            d = cond.labels().get('sweep.task.params.direction')
            res.append(('am' if d is None else 'stm_' + d, cond, c.cache_dir))
    return res


def prepare(cond, cache, r=None, keys=None):
    '''Periphery keys, CF range and gains (slow for STM: synthesises every waveform).'''
    r = r or ConditionRunner(cond, cache, log=lambda m: None)
    keys = keys or r.simulate_periphery()
    cf = r.cache.load('an', keys[('reference', None, 0)]).cf.values
    cfr = _cf_range(r.cond, cf)
    gains, _ = r.resolve_gains(keys, cfr)
    return keys, cfr, gains


def setup(cond, cache, S_list, prep=None):
    keys, cfr, gains = prep if prep is not None else prepare(cond, cache)
    r = ConditionRunner(cond, cache, log=lambda m: None)
    r.central = p3.MultiS(S_list, **dict(cond.central.params))
    return r, keys, cfr, gains


def chunk_job(name, cond, cache, S_list, prep, kind, value, split, n, seed):
    r, keys, cfr, gains = setup(cond, cache, S_list, prep)
    r.rng = np.random.default_rng(seed)
    trt, tet = r.token_sets()
    x = r.class_features(keys, kind, value, n, cfr, gains, trt if split == 'train' else tet)
    # keep complex features (e.g. modulation projections) complex
    return name, kind, value, split, x.astype(np.complex64 if np.iscomplexobj(x) else np.float32)


def expected_job(name, cond, cache, S_list, prep, kind, value):
    r, keys, cfr, gains = setup(cond, cache, S_list, prep)
    trt, _ = r.token_sets()
    e = np.mean([r.expected_features(keys[(kind, value, int(k))], cfr, gains) for k in trt], axis=0)
    return name, kind, value, 'expected', e.astype(np.float32)


def generate(conds, S_list, n_train, n_test, seed_tag, classes=None, chunk=100, n_jobs=22, log=print,
             expected_fn=None, names=None, preps=None):
    '''
    classes : optional {name: [(kind, value), ...]} restricting which classes to generate.
    '''
    from joblib import Parallel, delayed
    jobs = []
    for name, cond, cache in conds:
        # periphery once, in parallel inside run_many
        if preps is not None:
            # periphery already simulated; keys, CF range and gains supplied
            r0 = ConditionRunner(cond, cache, log=log)
            prep = preps[name]
        else:
            cond.run['n_jobs'] = n_jobs
            r0 = ConditionRunner(cond, cache, log=log)
            t0 = time.time(); keys0 = r0.simulate_periphery(); log(f'{name}: periphery ready in {time.time() - t0:.0f} s')
            cond.run['n_jobs'] = 1
            prep = prepare(cond, cache, r0, keys0)
        cls = classes[name] if classes else [('reference', None)] + [('target', v) for v in r0.values]
        for ci, (kind, value) in enumerate(cls):
            vi = -1 if value is None else int(round(value))
            jobs.append((expected_fn or expected_job, (name, cond, cache, S_list, prep, kind, value)))
            for split, n in (('train', n_train), ('test', n_test)):
                for j, s in enumerate(range(0, n, chunk)):
                    seed = [int(cond.seed), seed_tag, vi + 1000, 0 if split == 'train' else 1, j]
                    jobs.append((chunk_job, (name, cond, cache, S_list, prep, kind, value, split, min(chunk, n - s), seed)))
    log(f'{len(jobs)} jobs')
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(f)(*a) for f, a in jobs)
    log(f'generation {(time.time() - t0) / 60:.1f} min')
    D = {}
    parts = {}
    for name, kind, value, split, x in out:  # Parallel preserves job order
        parts.setdefault((name, kind, value), {}).setdefault(split, []).append(x)
    for (name, kind, value), p in parts.items():
        D.setdefault(name, {})[(kind, value)] = (np.concatenate(p['train']), np.concatenate(p['test']),
                                                  p['expected'][0])
    return D


def save(D, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(D, f, protocol=5)


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
