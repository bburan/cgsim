'''
110-Hz SAM envelope-following response (EFR) on the WIN IC configuration.

Front end, IC and output stage as click_mlr_win.py (WIN carney2015 config; tanh output stage with
g applied per IC unit at 20 kHz; expected rates, no noise).
Stimulus: SAM tone, 4 kHz carrier, fm 110 Hz, depths 100/50/25 % (0/-6/-12 dB re 100 %), 80 dB SPL
(RMS of the modulated tone), 0.5 s with 10-ms cos^2 ramps; condensation and inverted polarities
averaged (as in EFR recordings, keeps the envelope response).
EFR measure: magnitude of the 110-Hz component of the CF-summed response (vector sum across CF,
like a far-field potential), over 0.1-0.5 s (44 cycles), per stage:
  AN (HSR rate), CN, IC after the output stage (all 600 units; also BE-only and BS-only).
Results: OUT/efr.csv.

Usage: python efr_win.py run [n_jobs]
'''
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import click_mlr_win as cm              # noqa: E402  (sets carney2015; central_cfg, output_stage, vp, wp)

vp, wp = cm.vp, cm.wp
OUT = r'D:\OHSU\cg-simulations\results\efr_win'
STAGE_CACHE = os.path.join(OUT, 'stage_cache')
HEARING = ['NH', 'mehraei_hi']
FC, FM, LEVEL = 4000.0, 110.0, 80.0
DEPTHS = [1.0, 0.5, 0.25]
POLARITIES = [1, -1]
S_LIST, G_LIST = cm.S_LIST, cm.G_LIST
DUR, RAMP, FS_STIM, FS_C = 0.5, 0.01, 100e3, cm.FS_C
WIN = (0.1, 0.5)


def sam(depth, pol):
    t = np.arange(int(round(DUR * FS_STIM))) / FS_STIM
    x = (1 + depth * np.sin(2 * np.pi * FM * t)) * np.sin(2 * np.pi * FC * t)
    x *= 20e-6 * 10 ** (LEVEL / 20) / np.sqrt(np.mean(x ** 2))
    n = int(RAMP * FS_STIM)
    r = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    x[:n] *= r; x[-n:] *= r[::-1]
    return pol * x


def stage_path(h, depth, pol, S):
    k = cm._key(vp.PERIPHERY, cm.central_cfg(S), h, depth, pol, FC, FM, LEVEL, DUR, RAMP)
    return os.path.join(STAGE_CACHE, f'{h}_m{depth:g}_p{pol}_S{S:g}_{k}.npz')


def job(h, depth, pol, S):
    path = stage_path(h, depth, pol, S)
    if os.path.exists(path):
        return path
    from cgsim.central.carney import CarneyIC
    from cgsim.central.common import resample
    from cgsim.periphery.cache import PeripheryCache, run_cached
    per = vp.periphery()
    hp, sp = vp.profiles(h)
    w = sam(depth, pol)
    cache = PeripheryCache(vp.PCACHE)
    key = per.cache_key(w, FS_STIM, hp, sp)
    if not cache.has('an', key):
        run_cached(per, w, FS_STIM, hp, cache, sp, meta={'stimulus': 'SAM', 'fc': FC, 'fm': FM,
                                                         'depth': depth, 'level': LEVEL, 'polarity': pol})
    an = cache.load('an', key).sel(fiber='HSR')
    fs = float(an.attrs['fs'])
    out = CarneyIC(**cm.central_cfg(S))._process(an.values[np.newaxis].astype(np.float32), fs,
                                                  an.cf.values, {}, np.random.default_rng(0))
    an20, _ = resample(np.asarray(out['an'][0][0], float), fs, FS_C)
    os.makedirs(STAGE_CACHE, exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, an=an20.astype(np.float32), cn=np.asarray(out['cn'][0][0], np.float32),
                        ic=np.asarray(out['ic'][0][0], np.float32))
    os.replace(tmp, path)
    return path


def f_mag(x):
    '''Magnitude of the FM component of the CF-summed trace x (..., cf, time) in the analysis window.'''
    i0, i1 = (int(round(t * FS_C)) for t in WIN)
    y = x[..., i0:i1].sum(-2)
    t = np.arange(i1 - i0) / FS_C
    return np.abs((y * np.exp(-2j * np.pi * FM * t)).mean(-1)) * 2


def run(n_jobs=4):
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    grid = [(h, m, p, S) for h in HEARING for m in DEPTHS for p in POLARITIES for S in S_LIST]
    first = [k for k in grid if k[3] == cm.S_REF]
    rest = [k for k in grid if k[3] != cm.S_REF]
    P, t0 = {}, time.time()
    for part in (first, rest):
        P.update(zip(part, Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(job)(*k) for k in part)))
    print(f'stages: {len(grid)} in {(time.time() - t0) / 60:.1f} min', flush=True)
    rows = []
    for h in HEARING:
        for m in DEPTHS:
            for S in S_LIST:
                d = [np.load(P[(h, m, p, S)]) for p in POLARITIES]
                an = np.mean([x['an'] for x in d], 0)
                cn = np.mean([x['cn'] for x in d], 0)
                for g in G_LIST:
                    ic = np.mean([cm.output_stage(x['ic'], g) for x in d], 0)    # (type, bmf, cf, time)
                    rows.append({'hearing': h, 'depth': m, 'S': S, 'g': g,
                                 'an': f_mag(an), 'cn': f_mag(cn),
                                 'ic': f_mag(ic.sum((0, 1))), 'ic_BE': f_mag(ic[0].sum(0)),
                                 'ic_BS': f_mag(ic[1].sum(0)),
                                 'ic_mean_rate': float(ic[..., int(WIN[0] * FS_C):int(WIN[1] * FS_C)].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'efr.csv'), index=False)
    ref = df[(df.hearing == 'NH') & (df.depth == 1) & (df.S == cm.S_REF) & (df.g == 1)].iloc[0]
    for c in ('an', 'cn', 'ic', 'ic_BE', 'ic_BS'):
        df[c + '_rel'] = df[c] / ref['ic' if c.startswith('ic') else c]
    pd.set_option('display.width', 200)
    print(df[['hearing', 'depth', 'S', 'g', 'an_rel', 'cn_rel', 'ic_rel', 'ic_BE_rel', 'ic_BS_rel', 'ic_mean_rate']]
          .round(3).to_string(index=False))


if __name__ == '__main__':
    {'run': run}[sys.argv[1]](*(int(a) for a in sys.argv[2:]))
