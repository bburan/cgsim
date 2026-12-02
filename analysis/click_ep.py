'''
Click-evoked potentials (ABR, MLR, LLR) across the hearing-loss grid and the
IC inhibition-strength (S) sweep.

Grid
  Verhulst 2018: NH, hf4k  x  intact, lowsr50 (synaptograms applied after the periphery)
  Bruce 2018:    NH, mehraei_hi (Mehraei D/HH audiogram), intact
  Clicks: 100 us, 70 and 90 dB peSPL, condensation and rarefaction (averaged).
  Central: CarneyIC BE bank (BMF 2-64 Hz) at every S of S_LIST, CN and IC at 20 kHz.
  Evoked potentials: cgsim.evoked 'unitary_kernels', calibrated per periphery on
  NH / intact / 70 dB / S_REF.

Stages and caches
  1. Periphery: cgsim PeripheryCache (VERHULST_CACHE, BRUCE_CACHE).
  2. Trial means: N_TRIALS Poisson trials per polarity -> mean AN, CN, IC
     (TrialCache at TRIAL_CACHE, stages an_mean / cn_mean / ic_mean).
  3. Evoked potentials and peak measures: OUT (waveforms.npz, peaks.csv).

Usage: python click_ep.py run
'''
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_inhibition_sweep as p3      # env / DLL path, MultiS, S_LIST
import numpy as np
import pandas as pd

from cgsim import EVOKED
from cgsim.registry import PERIPHERY
from cgsim.periphery.cache import PeripheryCache, run_cached
from cgsim.profiles import HearingProfile, SynaptogramProfile, resolve_profile_list
from cgsim.deafferentation import population_rate, sample_population, ihcs_per_channel
from cgsim.stimuli.click import click
from cgsim.trialcache import TrialCache, stage_key, trialset_spec
from cgsim.evoked import peak_measures

OUT = r'D:\OHSU\cg-simulations\results\click_ep'
TRIAL_CACHE = r'D:\OHSU\cg-simulations\trial_cache'
VERHULST_CACHE = r'D:\OHSU\cg-simulations\cache'
BRUCE_CACHE = r'D:\OHSU\cg-simulations\cache_bruce'
LEVELS = [70.0, 90.0]
POLARITIES = ['condensation', 'rarefaction']
N_TRIALS = 25                  # per polarity
DURATION, ONSET, FS_STIM = 0.6, 0.05, 100e3
FS_C = 20000.0                 # CN / IC rate
BMF = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
S_REF = 1.5
SEED = 1

PERIPHERIES = {
    'verhulst2018': {'params': {'implementation': 'fast'}, 'cache': VERHULST_CACHE, 'cf_stride': 4,
                     'grid': [('NH', 'intact'), ('NH', 'lowsr50'), ('hf4k', 'intact'), ('hf4k', 'lowsr50')]},
    'bruce2018': {'params': {'cfs': list(np.round(np.geomspace(125, 16000, 64), 1)), 'min_fibers': 50,
                             'seed': 1, 'ohc_fraction': 2 / 3},
                  'cache': BRUCE_CACHE, 'cf_stride': 1,
                  'grid': [('NH', 'intact'), ('mehraei_hi', 'intact')]},
}


def profiles(h, s):
    hp = HearingProfile(**resolve_profile_list('hearing', [h])[0])
    sp = SynaptogramProfile(**resolve_profile_list('synaptogram', [s])[0])
    return hp, sp


def central():
    return p3.MultiS(p3.S_LIST, bmf=BMF, cell_types=['BE'], fs_internal=FS_C, fs_out=FS_C)


def stage_keys():
    c = central()
    cfg = c._config()
    cn = {'backend': 'carney_ic', 'cn': cfg['cn'], 'rectify': cfg['rectify'],
          'fs_internal': cfg['fs_internal'], 'block_rows': cfg['block_rows']}
    return {'an_mean': stage_key({'population': 'mean'}), 'cn_mean': stage_key(cn),
            'ic_mean': stage_key(cn, {'central': 'carney_ic_multiS', **cfg, 'S_list': p3.S_LIST})}


# ----------------------------------------------------------------------------
def periphery_job(pname, h, s, level, polarity):
    cfg = PERIPHERIES[pname]
    per = PERIPHERY.create(pname, **cfg['params'])
    hp, sp = profiles(h, s)
    w = click(FS_STIM, level, DURATION, ONSET, polarity=polarity)
    an = run_cached(per, w, FS_STIM, hp, PeripheryCache(cfg['cache']), sp,
                    meta={'stimulus': 'click', 'level': level, 'polarity': polarity})
    return per.cache_key(w, FS_STIM, hp, sp)


def mean_job(pname, h, s, level, polarity, key):
    '''Mean AN / CN / IC over N_TRIALS Poisson trials (one trial at a time), cached.'''
    cfg = PERIPHERIES[pname]
    tc = TrialCache(TRIAL_CACHE)
    skeys = stage_keys()
    hp, sp = profiles(h, s)
    pop_spec = {'synaptogram': sp.to_dict(), 'cf_stride': cfg['cf_stride'], 'fibres_per_section': 'greenwood'}
    spec = trialset_spec([key], pop_spec, {'fano': 1.0}, N_TRIALS,
                         [SEED, 97, int(level), POLARITIES.index(polarity)])
    if all(tc.complete(spec, st, skeys[st]) for st in skeys):
        return spec
    an = PeripheryCache(cfg['cache']).load('an', key)
    if cfg['cf_stride'] > 1:
        an = an.isel(cf=slice(None, None, cfg['cf_stride']))
    cf = an.cf.values
    counts = sp.counts(cf) * ihcs_per_channel(cf, 'greenwood')
    pop = population_rate(an, counts)
    fs = float(pop.attrs['fs'])
    c = central()
    rng = np.random.default_rng(spec['seed'])
    acc = {}
    for _ in range(N_TRIALS):
        x = sample_population(pop, rng, n_trials=1).values
        out = c._process(x, fs, cf, {}, rng)
        for st in ('an', 'cn', 'ic'):
            v = out[st][0][0].astype(np.float64)
            acc[st] = v if st not in acc else acc[st] + v
    info = {st: c._process(pop.values[np.newaxis, :, :200].astype(np.float32), fs, cf, {}, rng)[st][1]
            for st in ('an', 'cn', 'ic')}
    for st in ('an', 'cn', 'ic'):
        name = f'{st}_mean'
        meta = {'dims': info[st]['dims'], 'fs': float(info[st]['fs']),
                'coords': {k: np.asarray(v).tolist() for k, v in info[st].get('coords', {}).items()},
                'n_trials': N_TRIALS, 'S_list': p3.S_LIST if st == 'ic' else None}
        tc.prepare(spec, name, skeys[name], meta, 1)
        tc.save_chunk(spec, name, skeys[name], 0, (acc[st] / N_TRIALS)[np.newaxis].astype(np.float32))
    return spec


def load_means(spec):
    tc = TrialCache(TRIAL_CACHE)
    sk = stage_keys()
    out = {}
    for st in ('an', 'cn', 'ic'):
        m = tc.meta(spec, f'{st}_mean', sk[f'{st}_mean'])
        out[st] = (tc.load(spec, f'{st}_mean', sk[f'{st}_mean'], mmap=False)[0], m['fs'], m)
    return out


def ep_stages(means_by_pol, S):
    '''Polarity-averaged stage responses for one S, on the 20-kHz base.'''
    avg = lambda st: np.mean([m[st][0] for m in means_by_pol], axis=0)
    fs = means_by_pol[0]['an'][1]
    assert fs == FS_C, f'AN rate {fs} != {FS_C}'
    i = p3.S_LIST.index(S)
    return {'an': (avg('an'), fs), 'cn': (avg('cn'), fs), 'ic': (avg('ic')[i], fs, BMF)}


def run():
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    grid = [(p, h, s, lv, pol) for p, cfg in PERIPHERIES.items() for h, s in cfg['grid']
            for lv in LEVELS for pol in POLARITIES]
    # periphery runs depend on hearing (and synaptogram for Bruce) only
    uniq = {}
    for p, h, s, lv, pol in grid:
        k = (p, h, s if p == 'bruce2018' else 'intact', lv, pol)
        uniq.setdefault(k, None)
    t0 = time.time()
    keys = Parallel(n_jobs=16, verbose=5)(delayed(periphery_job)(*k) for k in uniq)
    uniq = dict(zip(uniq, keys))
    print(f'periphery: {len(uniq)} runs in {(time.time() - t0) / 60:.1f} min', flush=True)
    t0 = time.time()
    specs = Parallel(n_jobs=12, verbose=5)(
        delayed(mean_job)(p, h, s, lv, pol, uniq[(p, h, s if p == 'bruce2018' else 'intact', lv, pol)])
        for p, h, s, lv, pol in grid)
    specs = dict(zip(grid, specs))
    print(f'trial means: {len(grid)} in {(time.time() - t0) / 60:.1f} min', flush=True)
    json.dump([{'periphery': g[0], 'hearing': g[1], 'synaptogram': g[2], 'level': g[3], 'polarity': g[4],
                'trialset': TrialCache(TRIAL_CACHE).trialset_key(sp)} for g, sp in specs.items()],
              open(os.path.join(OUT, 'trial_index.json'), 'w'), indent=0)

    rows, waves = [], {}
    for p, cfg in PERIPHERIES.items():
        means = {(h, s, lv): [load_means(specs[(p, h, s, lv, pol)]) for pol in POLARITIES]
                 for h, s in cfg['grid'] for lv in LEVELS}
        ep = EVOKED.create('unitary_kernels')
        ref = ep_stages(means[('NH', 'intact', 70.0)], S_REF)
        # place the MLR/LLR unitary responses relative to the model's own IC drive peak
        gens, fs = ep.generators(ref, ONSET)
        n0 = int(round(ONSET * fs))
        ep.ic_latency = float(np.argmax(gens['drive'][n0:n0 + int(0.03 * fs)]) / fs)
        ep.calibrate(ref, onset=ONSET)
        json.dump(ep.config(), open(os.path.join(OUT, f'evoked_config_{p}.json'), 'w'), indent=1)
        for (h, s, lv), m in means.items():
            for S in p3.S_LIST:
                res = ep.potentials(ep_stages(m, S), onset=ONSET)
                fs = res['fs']
                row = {'periphery': p, 'hearing': h, 'synaptogram': s, 'level': lv, 'S': S}
                for k, (lat, amp) in ep.measure(res, onset=ONSET).items():
                    row[f'{k}_lat_ms'] = lat * 1e3
                    row[f'{k}_uV'] = amp
                row['NaPa_uV'] = row['Pa_uV'] - row['Na_uV']
                row['N1P2_uV'] = row['P2_uV'] - row['N1_uV']
                rows.append(row)
                dec = {'abr': 1, 'mlr': 10, 'llr': 40}
                for grp in dec:
                    waves[f'{p}|{h}|{s}|{lv:g}|{S:g}|{grp}'] = res[grp][::dec[grp]].astype(np.float32)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'peaks.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, 'waveforms.npz'), fs=FS_C, onset=ONSET, **waves)
    pd.set_option('display.width', 230)
    cols = ['periphery', 'hearing', 'synaptogram', 'level', 'S', 'I_uV', 'I_lat_ms', 'III_uV', 'V_uV', 'V_lat_ms', 'NaPa_uV', 'Pa_lat_ms', 'N1P2_uV', 'N1_lat_ms']
    print(df[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    {'run': run}[sys.argv[1]]()
