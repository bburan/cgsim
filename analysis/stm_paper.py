'''
Paper-matched STM (Mehraei et al. 2014, 4 kHz, 4 Hz, 0.5-4 c/o), NH vs
Mehraei-HI, Bruce 2018 periphery, multi-S IC (BE cells).

Stages and caches
-----------------
1. Periphery (Bruce 2018), one run per stimulus token: cgsim PeripheryCache
   (config cache_dir). Keys per condition: OUT/periphery_keys.json.
2. Noisy trials: AN population (Poisson; reproducible from the stored seed),
   then the full CN and IC outputs per trial: cgsim TrialCache at
   TRIAL_CACHE. IC holds every S of S_LIST on the 'type' axis (the same
   trials for every S). Noise-free (expected) CN/IC outputs are stored for
   every token. OUT/trial_index.json maps (condition, class, split) to
   trial sets.
3. Readouts (windows, rate/place, full time course, ...) and decoders read
   the cached IC output (stm_paper_eval.py); post-IC noise is added there.

Usage:
    python stm_paper.py generate     # periphery + trial cache (resumable)
'''
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_inhibition_sweep as p3   # sets env / DLL path
# temporal-bone synaptogram priors (profiles with reference: age)
os.environ.setdefault('DEAFFERENTATION_BASE_PATH', r'C:\Users\bburan\projects\OHSU\deafferentation')
import numpy as np
from cgsim.config import ExperimentConfig
from cgsim.trialcache import TrialCache, stage_key, trialset_spec

#: STM_PAPER_VARIANT: '' (original: one IHC per channel, IC at 2 kHz), 'gw' (true fibre count
#: per channel and IC at 200 Hz, as the WIN/vowel runs; stm_mehraei_paper_gw.yaml) or 'full'
#: (gw plus the WIN IC itself: BE and BS, BMF 2-150 Hz, fs_internal 10 kHz, SR channels
#: separate with synapse scaling; NH only, S in S_LIST; stm_mehraei_paper_full.yaml).
#: 'full_<x>' variants use the same bank with stm_mehraei_paper_full_<x>.yaml (e.g. full_age30:
#: NH with the age-30 temporal-bone synaptogram; full_rate: expected-rate periphery, fGn off,
#: age-30 synaptogram for NH and D/HH, S over the WIN range 0.5-1.5).
VARIANT = os.environ.get('STM_PAPER_VARIANT', '')
FULL = VARIANT.startswith('full')
#: S values of the WIN/vowel runs (vowel_paper CGSIM_IC_S); full_rate uses all of them.
S_WIN = [1.5, 1.25, 1.1, 1.0, 0.9, 0.75, 0.5]
S_LIST = (S_WIN if VARIANT == 'full_rate' else [1.5, 1.1, 1.0]) if FULL else p3.S_LIST
#: SR channels of the 'full' variant (as vowel_paper SR_GROUPINGS['separate']).
SR_GROUPS = {'HSR': ['HSR'], 'MSR': ['MSR'], 'LSR': ['LSR']}
CONFIG = os.path.join(p3.ROOT, 'src', 'cgsim', 'configs',
                      'stm_mehraei_paper' + (f'_{VARIANT}' if VARIANT else '') + '.yaml')
OUT = r'D:\OHSU\cg-simulations\results\stm_paper' + (f'_{VARIANT}' if VARIANT else '')
TRIAL_CACHE = r'D:\OHSU\cg-simulations\trial_cache'
N_TRAIN, N_TEST = 200, 200
CHUNK = 50
SEED_TAG = 80
STAGES = ('cn', 'ic')


def conditions():
    cfg = ExperimentConfig.from_yaml(CONFIG)
    out = []
    for cond in cfg.expand():
        tp = cond.task.params
        out.append((f"{cond.hearing.name}_{tp['ripple_density']:g}_{tp['direction']}", cond, cfg.cache_dir))
    return out


def central(cond):
    if FULL:
        return MultiSBank(S_LIST, **dict(cond.central.params))
    return p3.MultiS(p3.S_LIST, **dict(cond.central.params))


class MultiSBank(p3.CarneyIC):
    '''
    BE and BS cells at several BE inhibition strengths S, S-major on the 'type'
    axis ([t_S for S in S_list for t in cell types]). Time constants follow the
    S = 1.5 rule for every S (as p3.MultiS); BS parameters are unchanged, but BS
    is inhibited by the BE output at that S (as CarneyIC with ic S).
    '''
    def __init__(self, S_list, **kw):
        super().__init__(**kw)
        self.base_types = list(self.cell_types)
        self.S_list = [float(s) for s in S_list]
        self.cell_types = [f'{t}_S{s:g}' for s in self.S_list for t in self.base_types]

    def _ic_bank(self, cn, fs):
        from cgsim.central.sfie import bilinear_lowpass
        from scipy import signal
        nt = len(self.base_types)
        out = np.empty((cn.shape[0], len(self.cell_types), len(self.bmf), cn.shape[-1]))
        for j, tau in enumerate(self.tau_ex):
            lp_cn = None
            for i, S in enumerate(self.S_list):
                be = p3.sfie_stage(cn, fs, rectify=self.rectify, **p3.be_stage_params(tau, {**self.ic, 'S': S}))
                if 'BE' in self.base_types:
                    out[:, i * nt + self.base_types.index('BE'), j] = be
                if 'BS' in self.base_types:
                    if lp_cn is None:
                        b_ex, a_ex = bilinear_lowpass(fs, self.bs['tau_ex_ratio'] * tau)
                        lp_cn = signal.lfilter(b_ex, a_ex, cn, axis=-1)
                    b_in, a_in = bilinear_lowpass(fs, self.bs['tau_in_ratio'] * tau)
                    y = self.bs['A'] * (lp_cn - self.bs['S'] * signal.lfilter(b_in, a_in, be, axis=-1))
                    if self.rectify:
                        np.clip(y, 0, None, out=y)
                    out[:, i * nt + self.base_types.index('BS'), j] = y
        return out


def stage_keys(cond):
    '''Stage keys: CN from the CN config only, IC from the full central config.'''
    c = central(cond)
    cfg = c._config()
    cn = {'backend': cond.central.name, 'cn': cfg['cn'], 'rectify': cfg['rectify'],
          'fs_internal': cfg['fs_internal'], 'block_rows': cfg['block_rows'],
          'post_noise': c.config().get('post_noise'), 'pre_noise': c.config().get('pre_noise')}
    ic = {'central': 'carney_ic_multiS', **cfg, 'S_list': p3.S_LIST}
    if FULL:
        cn['sr_channels'] = SR_GROUPS
        ic = {'central': 'carney_ic_multiS_bank', **cfg, 'S_list': S_LIST, 'sr_channels': SR_GROUPS}
    return {'cn': stage_key(cn), 'ic': stage_key(cn, ic)}


# ----------------------------------------------------------------------------
# Stage 1: periphery
# ----------------------------------------------------------------------------
def periphery_job(cond, cache, kind, value, token):
    '''Synthesise one waveform and run (or load) the periphery; returns the cache key.'''
    from cgsim.experiments import ConditionRunner
    from cgsim.periphery.cache import run_cached
    r = ConditionRunner(cond, cache, log=lambda m: None)
    w = r._waveform(kind, value, token)
    key = r.periphery.cache_key(w, r.task.fs, cond.hearing, cond.synaptogram)
    if not r.cache.has('an', key):
        run_cached(r.periphery, w, r.task.fs, cond.hearing, r.cache, cond.synaptogram,
                   meta={'task': r.task.config(), 'kind': kind, 'value': value, 'token': token})
    return key


def periphery_keys(conds, n_jobs=22):
    '''
    {name: {(kind, value, token): key}}. Runs the periphery for missing
    stimuli in parallel (waveform synthesis included); keys are saved to
    OUT/periphery_keys.json so later calls skip synthesis. References do not
    depend on ripple density or direction and are run once per hearing.
    '''
    path = os.path.join(OUT, 'periphery_keys.json')
    if os.path.exists(path):
        saved = json.load(open(path))
        if set(saved) == {c[0] for c in conds}:
            return {n: {(k, None if v is None else float(v), int(t)): key for k, v, t, key in rows}
                    for n, rows in saved.items()}
    from joblib import Parallel, delayed
    jobs, slots, first = [], [], {}
    for name, cond, cache in conds:
        n_tok = int(cond.trials['n_tokens'])
        h = cond.hearing.name
        if h not in first:
            first[h] = name
            for k in range(n_tok):
                jobs.append((cond, cache, 'reference', None, k)); slots.append((h, 'reference', None, k))
        for v in cond.values:
            for k in range(n_tok):
                jobs.append((cond, cache, 'target', v, k)); slots.append((name, 'target', v, k))
    print(f'{len(jobs)} periphery jobs', flush=True)
    t0 = time.time()
    keys = Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(periphery_job)(*j) for j in jobs)
    print(f'periphery {(time.time() - t0) / 60:.1f} min', flush=True)
    found = dict(zip(slots, keys))
    out = {}
    for name, cond, cache in conds:
        n_tok = int(cond.trials['n_tokens'])
        h = cond.hearing.name
        kd = {('reference', None, k): found[(h, 'reference', None, k)] for k in range(n_tok)}
        kd.update({('target', float(v), k): found[(name, 'target', v, k)]
                   for v in cond.values for k in range(n_tok)})
        out[name] = kd
    json.dump({n: [[k[0], k[1], k[2], key] for k, key in kd.items()] for n, kd in out.items()},
              open(path, 'w'))
    return out


# ----------------------------------------------------------------------------
# Stage 2: noisy trials -> CN, IC (trial cache)
# ----------------------------------------------------------------------------
def _sr_runner_class():
    '''
    ConditionRunner whose stage outputs keep the SR groups as separate channels
    (axis 'sr' after the trial axis), as vowel_paper.trial_job: each group is
    sampled with its own fibre count, then scaled by total / group synapses.
    '''
    from cgsim.experiments import ConditionRunner
    from cgsim.deafferentation import ihcs_per_channel, population_rate, sample_population

    class SRRunner(ConditionRunner):
        def stage_outputs(self, key, n_trials, cf_range, gains, stages=('cn', 'ic'), noise=True):
            an = self.cache.load('an', key).sel(cf=slice(*cf_range))
            stride = int(self.cond.run.get('cf_stride', 1))
            if stride > 1:
                an = an.isel(cf=slice(None, None, stride))
            counts = self.cond.synaptogram.counts(an.cf.values)
            fps = self.cond.run.get('fibres_per_section')
            if fps is not None:
                counts = counts * ihcs_per_channel(an.cf.values, fps)
            total = counts.sum('fiber')
            pops = []
            for fibres in SR_GROUPS.values():
                c = counts.sel(fiber=fibres)
                pops.append((population_rate(an.sel(fiber=fibres), c),
                             (total / c.sum('fiber')).values.astype(np.float32)))
            fano = float(self.cond.noise.get('fano', 1.0))
            cf = pops[0][0]['cf'].values
            fs = float(pops[0][0].attrs['fs'])
            if not noise and n_trials != 1:
                raise ValueError('noise=False gives one (expected) trial')
            parts, info = {s: [] for s in stages}, {}
            starts = [0] if not noise else range(0, n_trials, self.batch)
            for start in starts:
                n = 1 if not noise else min(self.batch, n_trials - start)
                per = {s: [] for s in stages}
                for pop, scale in pops:
                    if noise:
                        x = sample_population(pop, self.rng, n_trials=n, fano=fano).values
                        rng = self.rng
                    else:
                        x, rng = pop.values[np.newaxis].astype(np.float32), np.random.default_rng(0)
                    x = x * scale[:, None]
                    out = self.central._process(x, fs, cf, gains, rng)
                    for s in stages:
                        values, inf = out[s]
                        per[s].append(values)
                        info[s] = {'dims': ['sr'] + list(inf['dims']), 'fs': float(inf['fs']),
                                   'coords': {'sr': list(SR_GROUPS),
                                              **{k: np.asarray(v).tolist()
                                                 for k, v in inf.get('coords', {}).items()}}}
                for s in stages:
                    parts[s].append(np.stack(per[s], axis=1))
            return {s: np.concatenate(parts[s], axis=0) for s in stages}, info

    return SRRunner


def runner(cond, cache):
    from cgsim.experiments import ConditionRunner
    r = (_sr_runner_class() if FULL else ConditionRunner)(cond, cache, log=lambda m: None)
    r.central = central(cond)
    return r


def population_spec(cond, cf_range):
    return {'synaptogram': cond.synaptogram.to_dict(), 'cf_range': [float(c) for c in cf_range],
            'cf_stride': int(cond.run.get('cf_stride', 1)),
            'fibres_per_section': cond.run.get('fibres_per_section'),
            **({'sr_channels': SR_GROUPS, 'sr_scale': 'synapses'} if FULL else {})}


def trial_sets(conds, pkeys):
    '''
    Unique trial sets (noisy class x split, and noise-free per token), and an
    index {condition: {class: {'train': key, 'test': key, 'expected': [keys]}}}.
    '''
    from cgsim.experiments import _cf_range
    tc = TrialCache(TRIAL_CACHE)
    sets, index = {}, {}
    for name, cond, cache in conds:
        kd = pkeys[name]
        r = runner(cond, cache)
        cf = r.cache.load('an', kd[('reference', None, 0)]).cf.values
        cfr = _cf_range(cond, cf)
        gains, _ = r.resolve_gains(kd, cfr)
        if gains:
            raise NotImplementedError('trial-set specs do not include central gains yet')
        pop = population_spec(cond, cfr)
        noise = {'fano': float(cond.noise.get('fano', 1.0))}
        trt, tet = r.token_sets()
        index[name] = {}
        for kind, value in [('reference', None)] + [('target', float(v)) for v in cond.values]:
            cls = 'reference' if value is None else f'target_{value:g}'
            entry = index[name][cls] = {}
            vi = -1 if value is None else int(round(value))
            base = {'cond': cond, 'cache': cache, 'cfr': cfr, 'kind': kind, 'value': value, 'keys': kd}
            for split, pool, n in (('train', trt, N_TRAIN), ('test', tet, N_TEST)):
                seed = [int(cond.seed), SEED_TAG, vi + 1000, 0 if split == 'train' else 1]
                spec = trialset_spec([kd[(kind, value, int(k))] for k in pool], pop, noise, n, seed, pool)
                key = tc.trialset_key(spec)
                sets.setdefault(key, {**base, 'spec': spec, 'pool': [int(k) for k in pool], 'n': n,
                                      'seed': seed, 'noise': True})
                entry[split] = key
            entry['expected'] = []
            for k in range(int(cond.trials['n_tokens'])):
                spec = trialset_spec([kd[(kind, value, k)]], pop, None, 1, None)
                key = tc.trialset_key(spec)
                sets.setdefault(key, {**base, 'spec': spec, 'pool': [k], 'n': 1, 'seed': None,
                                      'noise': False})
                entry['expected'].append(key)
    return list(sets.values()), index


def chunk_job(ts, chunk):
    tc = TrialCache(TRIAL_CACHE)
    cond = ts['cond']
    skeys = stage_keys(cond)
    if all(tc.has_chunk(ts['spec'], s, skeys[s], chunk) for s in STAGES):
        return 0
    r = runner(cond, ts['cache'])
    if ts['noise']:
        n = min(CHUNK, ts['n'] - chunk * CHUNK)
        r.rng = np.random.default_rng(ts['seed'] + [chunk])
        vals, info, drawn = r.class_stage_outputs(ts['keys'], ts['kind'], ts['value'], n, ts['cfr'], {},
                                                  tokens=ts['pool'], stages=STAGES)
        n_chunks = -(-ts['n'] // CHUNK)
    else:
        key = ts['keys'][(ts['kind'], ts['value'], ts['pool'][0])]
        vals, info = r.stage_outputs(key, 1, ts['cfr'], {}, stages=STAGES, noise=False)
        drawn = np.array(ts['pool'])
        n_chunks = 1
    for s in STAGES:
        meta = {**info[s], 'dtype': 'float32',
                'central': central(cond).config() if s == 'ic' else None,
                'S_list': S_LIST if s == 'ic' else None}
        tc.prepare(ts['spec'], s, skeys[s], meta, n_chunks)
        tc.save_chunk(ts['spec'], s, skeys[s], chunk, vals[s].astype(np.float32))
    tc.prepare(ts['spec'], 'tokens', skeys['ic'], {'dims': []}, n_chunks)
    tc.save_chunk(ts['spec'], 'tokens', skeys['ic'], chunk, np.asarray(drawn, dtype=np.int16))
    return 1


def generate(n_jobs=16):
    from joblib import Parallel, delayed
    conds = conditions()
    pkeys = periphery_keys(conds)
    sets, index = trial_sets(conds, pkeys)
    json.dump({'trial_cache': TRIAL_CACHE,
               'stage_keys': {name: stage_keys(cond) for name, cond, _ in conds},
               'index': index}, open(os.path.join(OUT, 'trial_index.json'), 'w'), indent=1)
    jobs = [(ts, j) for ts in sets for j in range(-(-ts['n'] // CHUNK) if ts['noise'] else 1)]
    print(f'{len(sets)} trial sets ({sum(ts["noise"] for ts in sets)} noisy), {len(jobs)} chunk jobs',
          flush=True)
    t0 = time.time()
    # Noisy (large) jobs first, so the small noise-free ones fill the tail.
    jobs.sort(key=lambda j: not j[0]['noise'])
    done = Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(chunk_job)(*j) for j in jobs)
    print(f'trial cache: {sum(done)} chunks written in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    {'generate': generate}[sys.argv[1]]()
