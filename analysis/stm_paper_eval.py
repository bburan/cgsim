'''
Readouts and decoding for the paper-matched STM experiment (stm_paper.py).

Stage 3 (derived cache): IC output of every cached trial set, binned in
BIN-s bins over the whole token (0-0.5 s) and pooled over CF_POOL adjacent
CFs, for every S: OUT/derived/<ic stage key>_bin<ms>_pool<n>/<trialset>.npy,
shape (n_trials, n_S, n_bmf, n_cfgroup, n_bin).

Stage 4 (here): post-IC noise and readouts. Binned values are means of
n_bin x CF_POOL IC samples, so iid post-IC noise N(0, sigma^2) per sample is
added exactly as N(0, sigma^2 / (n_bin * CF_POOL)) per bin. Readouts:

  energy_full  (x - mean reference time course)^2 per bin and channel: the
               full time course, phase-invariant; the decoder weights bins.
  mod4_full    4-Hz amplitude of the residual over the whole token.
  mod4_window  4-Hz amplitude over 0.2-0.45 s (one cycle, detrended).
  rate_place   mean rate per channel over the whole token.

The mean reference time course is estimated from the training reference
trials (noisy), or from the noise-free reference tokens for 'expected'
templates. Decoder: template observer with diagonal normalization, per-value
templates ('per_value') or a noise-free template at the easiest depth
('expected_max'). Thresholds: 2AFC at 79.4% (Mehraei), averaged over
up/down.

Usage:
    python stm_paper_eval.py bin            # build the derived binned cache
    python stm_paper_eval.py grid           # S x sigma grid (no bootstrap), calibration
    python stm_paper_eval.py final READOUT TEMPLATE SIGMA   # bootstrap CIs at sigma, all S
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stm_paper as sp
import p3_inhibition_sweep as p3
import numpy as np
import pandas as pd
from cgsim.trialcache import TrialCache
from cgsim.util import hash_params

BIN = 0.025
CF_POOL = int(os.environ.get('STM_CF_POOL', 3))   # CFs pooled per channel (derived cache is per value)
FS_IC = 2000.0
N_AVG = int(round(BIN * FS_IC)) * CF_POOL
MOD_RATE = 4.0
SUFFIX = '' if CF_POOL == 3 else f'_pool{CF_POOL}'
READOUTS = ('energy_full', 'mod4_full', 'mod4_window', 'rate_place')
TEMPLATES = ('per_value', 'expected_max')
SIGMA_GRID = [0.0] + list(np.round(np.geomspace(10, 30000, 15), 1))

# Mehraei et al. (2014) Fig. 3, 4 kHz, 4 Hz, up/down averaged (digitised +/-0.5 dB)
TARGET_NH = {0.5: -11.5, 1.0: -11.5, 2.0: -10.4, 4.0: -7.8}
TARGET_HI = {0.5: -14.0, 1.0: -12.0, 2.0: -8.8, 4.0: -4.8}


def index():
    return json.load(open(os.path.join(sp.OUT, 'trial_index.json')))


def derived_dir(ic_key):
    return os.path.join(sp.OUT, 'derived', f'{ic_key}_bin{int(BIN * 1000)}_pool{CF_POOL}')


# ----------------------------------------------------------------------------
# Stage 3: binned, pooled IC (derived cache)
# ----------------------------------------------------------------------------
def bin_pool(ic, fs):
    '''(n, S, bmf, cf, time) -> (n, S, bmf, cf // CF_POOL, n_bin) over the whole token.'''
    n_bin = int(round(BIN * fs))
    n_t = ic.shape[-1] // n_bin * n_bin
    x = ic[..., :n_t].reshape(ic.shape[:-1] + (n_t // n_bin, n_bin)).mean(-1)
    n_cf = x.shape[-2] // CF_POOL * CF_POOL
    x = x[..., :n_cf, :]
    x = x.reshape(x.shape[:-2] + (n_cf // CF_POOL, CF_POOL, x.shape[-1])).mean(-2)
    return x.astype(np.float32)


def bin_job(spec, ic_key):
    out = os.path.join(derived_dir(ic_key), TrialCache(sp.TRIAL_CACHE).trialset_key(spec) + '.npy')
    if os.path.exists(out):
        return 0
    tc = TrialCache(sp.TRIAL_CACHE)
    meta = tc.meta(spec, 'ic', ic_key)
    parts = []
    for j in range(meta['n_chunks']):
        x = np.load(tc.chunk_path(spec, 'ic', ic_key, j))
        parts.append(bin_pool(x, meta['fs']))
    tmp = out + f'.tmp{os.getpid()}.npy'
    np.save(tmp, np.concatenate(parts))
    os.replace(tmp, out)
    return 1


def build_bins(n_jobs=8):
    from joblib import Parallel, delayed
    idx = index()
    tc = TrialCache(sp.TRIAL_CACHE)
    # trial-set specs are stored with the cache; collect unique (key, ic stage key)
    todo = {}
    for name, classes in idx['index'].items():
        ic_key = idx['stage_keys'][name]['ic']
        os.makedirs(derived_dir(ic_key), exist_ok=True)
        for cls, entry in classes.items():
            for key in [entry['train'], entry['test']] + entry['expected']:
                todo[(key, ic_key)] = json.load(open(os.path.join(sp.TRIAL_CACHE, key, 'trialset.json')))
    print(f'{len(todo)} trial sets to bin', flush=True)
    done = Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(
        delayed(bin_job)(spec, ic_key) for (key, ic_key), spec in todo.items())
    print(f'binned {sum(done)} new trial sets', flush=True)


def load_binned(key, ic_key):
    return np.load(os.path.join(derived_dir(ic_key), key + '.npy'), mmap_mode='r')


# ----------------------------------------------------------------------------
# Stage 4: noise, readouts, decoding
# ----------------------------------------------------------------------------
def _basis(n_bin, window_bins=None, detrend=False):
    t = (np.arange(n_bin) + 0.5) * BIN
    sel = np.arange(n_bin) if window_bins is None else np.arange(*window_bins)
    b = np.zeros(n_bin, complex)
    ts = t[sel]
    bb = np.exp(-2j * np.pi * MOD_RATE * ts) / sel.size
    if detrend:
        A = np.stack([np.ones(sel.size), ts - ts.mean()], axis=1)
        bb = bb - A @ np.linalg.lstsq(A, bb, rcond=None)[0]
    b[sel] = bb
    return b


def readout(x, ref_mean, kind):
    '''x (n, bmf, cfg, bin) -> features (n, F).'''
    n_bin = x.shape[-1]
    if kind == 'rate_place':
        f = x.mean(-1)
    elif kind == 'energy_full':
        f = (x - ref_mean) ** 2
    elif kind == 'mod4_full':
        f = 2 * np.abs((x - ref_mean) @ _basis(n_bin))
    elif kind == 'mod4_window':
        # 0.2-0.45 s: bins 8..17 (one 4-Hz cycle), detrended
        f = 2 * np.abs((x - ref_mean) @ _basis(n_bin, (int(0.2 / BIN), int(0.45 / BIN)), detrend=True))
    else:
        raise ValueError(kind)
    return f.reshape(f.shape[0], -1)


def evaluate_condition(name, S_values, sigmas, readouts=READOUTS, templates=TEMPLATES, n_boot=0):
    from cgsim.experiments import ConditionRunner, OBSERVER, run_detection, _value_scale
    idx = index()
    cond = [c for c in sp.conditions() if c[0] == name][0][1]
    ic_key = idx['stage_keys'][name]['ic']
    entries = idx['index'][name]
    r = ConditionRunner(cond, sp.conditions()[0][2], log=lambda m: None)
    trt, _ = r.token_sets()
    vals = [float(v) for v in cond.values]
    easiest = max(vals)
    cls_of = lambda v: 'reference' if v is None else f'target_{v:g}'
    classes = [None] + vals
    load = lambda key: np.asarray(load_binned(key, ic_key))
    data = {v: (load(entries[cls_of(v)]['train']), load(entries[cls_of(v)]['test']),
                np.stack([load(k)[0] for k in np.array(entries[cls_of(v)]['expected'])[trt]]))
            for v in classes}
    rows = []
    for i, S in enumerate(p3.S_LIST):
        if S not in S_values:
            continue
        # unit normals per class (paired across sigma, readout, template; seeded by class)
        Z = {}
        for v in classes:
            g = np.random.default_rng([int(cond.seed), 4242, 999 if v is None else int(round(v)) + 1000])
            Z[v] = (g.standard_normal(data[v][0][:, i].shape).astype(np.float32),
                    g.standard_normal(data[v][1][:, i].shape).astype(np.float32))
        for sigma in sigmas:
            sf = sigma / np.sqrt(N_AVG)
            noisy = {v: (data[v][0][:, i] + sf * Z[v][0], data[v][1][:, i] + sf * Z[v][1]) for v in classes}
            exp = {v: data[v][2][:, i] for v in classes}
            ref_mean = noisy[None][0].mean(0)
            ref_mean_e = exp[None].mean(0)
            for kind in readouts:
                F = {v: (readout(noisy[v][0], ref_mean, kind), readout(noisy[v][1], ref_mean, kind))
                     for v in classes}
                Fe = {v: readout(exp[v], ref_mean_e, kind).mean(0) for v in classes}
                for mode in templates:
                    def fit(v):
                        o = OBSERVER.create(cond.observer.name, **cond.observer.params)
                        kw = {'template': Fe[v] - Fe[None]} if mode == 'expected_max' else {}
                        o.fit(F[None][0].astype(float), F[v][0].astype(float), **kw)
                        return o
                    if mode == 'expected_max':
                        obs = fit(easiest)
                    dvr, dvt = {}, {}
                    for v in vals:
                        if mode == 'per_value':
                            obs = fit(v)
                        dvr[v] = obs.decision_variable(F[None][1].astype(float))
                        dvt[v] = obs.decision_variable(F[v][1].astype(float))
                    tp = cond.task.params
                    labels = {'condition': name, 'hearing': cond.hearing.name,
                              'density': tp['ripple_density'], 'direction': tp['direction'],
                              'S': S, 'sigma': sigma, 'readout': kind, 'template': mode}
                    _, thr = run_detection(dvr, dvt, cond.paradigms, value_scale=_value_scale(r.task),
                                           n_boot=n_boot, seed=cond.seed, labels=labels)
                    rows.append(thr)
    return pd.concat(rows)


def evaluate(S_values, sigmas, n_boot=0, n_jobs=16, **kw):
    from joblib import Parallel, delayed
    names = [c[0] for c in sp.conditions()]
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(evaluate_condition)(n, S_values, sigmas, n_boot=n_boot, **kw) for n in names)
    return pd.concat(out)


def two_afc(thr):
    t = thr[(thr.type == 'nafc') & np.isclose(thr.guess, 0.5)]
    return t.groupby(['readout', 'template', 'hearing', 'S', 'sigma', 'density'],
                     as_index=False).threshold.mean()


def calibrate(t):
    rows = []
    for (ro, mode, S, sigma), x in t[t.hearing == 'NH'].groupby(['readout', 'template', 'S', 'sigma']):
        x = x.set_index('density').threshold
        err = np.array([x.get(d, np.nan) - v for d, v in TARGET_NH.items()])
        ok = np.isfinite(err).all()
        rows.append({'readout': ro, 'template': mode, 'S': S, 'sigma': sigma,
                     'rms_err': float(np.sqrt(np.mean(err ** 2))) if ok else np.inf,
                     'mean_err': float(err.mean()) if ok else np.nan})
    return pd.DataFrame(rows).sort_values(['readout', 'template', 'rms_err'])


if __name__ == '__main__':
    cmd = sys.argv[1]
    pd.set_option('display.width', 220)
    if cmd == 'bin':
        build_bins()
    elif cmd == 'grid':
        thr = evaluate(p3.S_LIST, SIGMA_GRID)
        thr.to_csv(os.path.join(sp.OUT, f'grid_thresholds{SUFFIX}.csv'), index=False)
        t = two_afc(thr)
        cal = calibrate(t)
        cal.to_csv(os.path.join(sp.OUT, f'calibration{SUFFIX}.csv'), index=False)
        print(cal.groupby(['readout', 'template']).head(3).round(2).to_string(index=False))
        nf = t[t.sigma == 0].pivot_table(index=['readout', 'template', 'hearing', 'S'],
                                          columns='density', values='threshold')
        print('\nnoise-free 2AFC thresholds (dB)\n', nf.round(1).to_string())
    elif cmd == 'final':
        ro, mode, sig = sys.argv[2], sys.argv[3], float(sys.argv[4])
        thr = evaluate(p3.S_LIST, [sig], n_boot=200, readouts=(ro,), templates=(mode,))
        thr.to_csv(os.path.join(sp.OUT, f'final_{ro}_{mode}_sigma{sig:g}{SUFFIX}.csv'), index=False)
        print(two_afc(thr).pivot_table(index=['hearing', 'S'], columns='density',
                                       values='threshold').round(1).to_string())
