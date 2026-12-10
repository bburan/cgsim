'''
Click-evoked MLR (and ABR / LLR) on the WIN IC configuration.

Same front end and IC as win_paper.py with --pipeline=carney2015:
  BEZ2018 (50 CFs 125 Hz - 8 kHz, human_shera, expected rate), one HSR fibre's rate per CF
  -> Carney 2015 CN -> IC BE and BS at BMFs 8, 16, 32, 64, 100, 150 Hz, tau_ex fixed at the
  S 1.4 values; S varies BE inhibition only.
Output stage as in WIN, applied to every IC unit before summation:
  lambda = R_MAX * tanh(g * [IC]+ / K_type)   (K: BE 227.5, BS 216.7)
  applied at the 20-kHz rate (WIN applies it after resampling to 200 Hz).
No Poisson noise: responses are expected rates (trial means), as in click_ep.py.

Evoked potentials: cgsim.evoked 'unitary_kernels' (as click_ep.py). The MLR/LLR drive is the
sum of all 600 output units (CF x BMF x BE/BS); ABR wave V is the BE 64-Hz units.
Calibrated once on NH, 70 dB peSPL, S 1.4, g 1 to normative amplitudes.

Clicks: 100 us, 70 and 90 dB peSPL, condensation and rarefaction (averaged after the output stage).
CN and IC run at 20 kHz (WIN: 10 kHz) so the ABR band (100-3000 Hz) is representable.

Caches: periphery in vowel_paper.PCACHE; AN / CN / IC per (hearing, level, polarity, S) as npz in
OUT/stage_cache. Results: OUT/peaks.csv, OUT/waveforms.npz, OUT/evoked_config.json.

Usage: python click_mlr_win.py run [n_jobs]
'''
import hashlib
import json
import os
import sys
import time

os.environ['CGSIM_PIPELINE'] = 'carney2015'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import vowel_paper as vp                # noqa: E402  periphery / central settings, profiles, caches
import win_paper as wp                  # noqa: E402  SAT_K, R_MAX

OUT = r'D:\OHSU\cg-simulations\results\click_mlr_win'
STAGE_CACHE = os.path.join(OUT, 'stage_cache')
HEARING = ['NH', 'mehraei_hi']
LEVELS = [70.0, 90.0]
POLARITIES = ['condensation', 'rarefaction']
S_LIST = [0.75, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5]
G_LIST = [1.0, 1.5, 2.0, 3.0, 4.0]
S_REF, G_REF = 1.4, 1.0
DURATION, ONSET, FS_STIM = 0.6, 0.05, 100e3
FS_C = 20000.0


def central_cfg(S):
    c = dict(vp.CENTRAL)
    c['ic'] = {**c['ic'], 'S': float(S)}
    c['fs_internal'] = c['fs_out'] = FS_C
    return c


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stage_path(h, lv, pol, S):
    k = _key(vp.PERIPHERY, central_cfg(S), h, lv, pol, DURATION, ONSET)
    return os.path.join(STAGE_CACHE, f'{h}_{lv:g}_{pol}_S{S:g}_{k}.npz')


def job(h, lv, pol, S):
    '''AN (HSR) / CN / IC expected rates for one click, cached.'''
    path = stage_path(h, lv, pol, S)
    if os.path.exists(path):
        return path
    from cgsim.central.carney import CarneyIC
    from cgsim.periphery.cache import PeripheryCache, run_cached
    from cgsim.stimuli.click import click
    per = vp.periphery()
    hp, sp = vp.profiles(h)
    w = click(FS_STIM, lv, DURATION, ONSET, polarity=pol)
    cache = PeripheryCache(vp.PCACHE)
    key = per.cache_key(w, FS_STIM, hp, sp)
    if not cache.has('an', key):
        run_cached(per, w, FS_STIM, hp, cache, sp, meta={'stimulus': 'click', 'level': lv, 'polarity': pol})
    an = cache.load('an', key).sel(fiber='HSR')
    fs = float(an.attrs['fs'])
    cf = an.cf.values
    c = CarneyIC(**central_cfg(S))
    out = c._process(an.values[np.newaxis].astype(np.float32), fs, cf, {}, np.random.default_rng(0))
    from cgsim.central.common import resample as rs
    an20, _ = rs(np.asarray(out['an'][0][0], float), fs, FS_C)
    cn, cn_info = out['cn']
    ic, ic_info = out['ic']
    os.makedirs(STAGE_CACHE, exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, an=an20.astype(np.float32), cn=np.asarray(cn[0], np.float32),
                        ic=np.asarray(ic[0], np.float32), cf=cf,
                        ic_dims=json.dumps(ic_info['dims']), cn_fs=float(cn_info['fs']), ic_fs=float(ic_info['fs']))
    os.replace(tmp, path)
    return path


def output_stage(ic, g):
    '''ic (type, bmf, cf, time) -> R_MAX tanh(g [ic]+ / K_type).'''
    K = np.array([wp.SAT_K[t] for t in vp.CENTRAL['cell_types']])[:, None, None, None]
    return wp.R_MAX * np.tanh(g * np.maximum(ic, 0) / K)


def stages(paths, g):
    '''Polarity-averaged stage responses after the output stage, for cgsim.evoked.'''
    d = [np.load(p) for p in paths]
    for x in d:
        assert float(x['cn_fs']) == float(x['ic_fs']) == FS_C
    an = np.mean([x['an'] for x in d], 0)
    cn = np.mean([x['cn'] for x in d], 0)
    ic = np.mean([output_stage(x['ic'], g) for x in d], 0)          # (type, bmf, cf, time)
    nt, nb = ic.shape[:2]
    bmf = [float(b) for b in vp.CENTRAL['bmf']]
    # flatten type x bmf; BE units first, so bmf.index(64) picks BE 64 Hz for wave V
    return {'an': (an, FS_C), 'cn': (cn, FS_C), 'ic': (ic.reshape(nt * nb, *ic.shape[2:]), FS_C, bmf * nt)}


def run(n_jobs=4):
    from joblib import Parallel, delayed
    from cgsim import EVOKED
    os.makedirs(OUT, exist_ok=True)
    assert vp.CENTRAL['cell_types'][0] == 'BE'
    grid = [(h, lv, pol, S) for h in HEARING for lv in LEVELS for pol in POLARITIES for S in S_LIST]
    t0 = time.time()
    # S_REF first: one job per click, so no two workers compute the same periphery at once
    first = [k for k in grid if k[3] == S_REF]
    rest = [k for k in grid if k[3] != S_REF]
    P = {}
    for part in (first, rest):
        paths = Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(job)(*k) for k in part)
        P.update(zip(part, paths))
    print(f'stages: {len(grid)} in {(time.time() - t0) / 60:.1f} min', flush=True)

    sel = lambda h, lv, S: [P[(h, lv, pol, S)] for pol in POLARITIES]
    ep = EVOKED.create('unitary_kernels')
    ref = stages(sel('NH', 70.0, S_REF), G_REF)
    gens, fs = ep.generators(ref, ONSET)
    n0 = int(round(ONSET * fs))
    ep.ic_latency = float(np.argmax(gens['drive'][n0:n0 + int(0.03 * fs)]) / fs)
    ep.calibrate(ref, onset=ONSET)
    json.dump(ep.config(), open(os.path.join(OUT, 'evoked_config.json'), 'w'), indent=1)
    rows, waves = [], {}
    for h in HEARING:
        for lv in LEVELS:
            for S in S_LIST:
                for g in G_LIST:
                    st = stages(sel(h, lv, S), g)
                    res = ep.potentials(st, onset=ONSET)
                    row = {'hearing': h, 'level': lv, 'S': S, 'g': g}
                    for k, (lat, amp) in ep.measure(res, onset=ONSET).items():
                        row[f'{k}_lat_ms'] = lat * 1e3
                        row[f'{k}_uV'] = amp
                    row['NaPa_uV'] = row['Pa_uV'] - row['Na_uV']
                    row['N1P2_uV'] = row['P2_uV'] - row['N1_uV']
                    # fraction of the output ceiling reached by the IC drive (saturation check)
                    ic = st['ic'][0]
                    row['peak_out_frac'] = float(ic.max() / wp.R_MAX)
                    rows.append(row)
                    waves[f'{h}|{lv:g}|{S:g}|{g:g}|mlr'] = res['mlr'][::10].astype(np.float32)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'peaks.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, 'waveforms.npz'), fs=FS_C / 10, onset=ONSET, **waves)
    pd.set_option('display.width', 200)
    print(df[['hearing', 'level', 'S', 'g', 'Na_uV', 'Pa_uV', 'NaPa_uV', 'Pa_lat_ms', 'V_uV', 'N1P2_uV',
              'peak_out_frac']].round(3).to_string(index=False))


if __name__ == '__main__':
    {'run': run}[sys.argv[1]](*(int(a) for a in sys.argv[2:]))
