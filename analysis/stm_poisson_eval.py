'''
STM thresholds with the saturating Poisson IC output stage of win_paper.py, on
the reconciliation trial cache (STM_PAPER_VARIANT=gw: true fibre count per
channel, IC at 200 Hz).

Output stage, per IC sample (BE, 200 Hz):
    rate = R_MAX tanh(g max(ic, 0) / K_BE),  K_BE = 1.4e5 x SAT_SCALE (as WIN)
    neurons per channel = nu x IHCs spanned by the channel (Greenwood), so nu is
    neurons per IHC width per BMF, the same unit as win_paper --n-unit=ihc.
Counts are Poisson; summed over 25-ms bins (5 samples) and CF_POOL adjacent CFs
(a sum of Poisson counts is Poisson of the summed rate), then the readouts and
template observer of stm_paper_eval.py.

Usage:
    python stm_poisson_eval.py grid   NUS [S_LIST] [G_LIST] [HEARING] [TAG]
        NUS etc. comma separated; writes OUT/poisson_<TAG>.csv (2AFC thresholds)
Environment: STM_SAT_SCALE (default 1).
'''
import json
import os
import sys

os.environ.setdefault('STM_PAPER_VARIANT', 'gw')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stm_paper as sp            # noqa: E402
import stm_paper_eval as ev       # noqa: E402
import p3_inhibition_sweep as p3  # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from cgsim.trialcache import TrialCache  # noqa: E402

R_MAX = 200.0
SAT_SCALE = float(os.environ.get('STM_SAT_SCALE', '1'))
K_BE = 1.4e5 * SAT_SCALE
#: saturation scale per base cell type (win_paper.SAT_K), for the 'full' variant
SAT_K = {'BE': 1.4e5 * SAT_SCALE, 'BS': 3.25e5 * SAT_SCALE}
BIN = ev.BIN
CF_POOL = ev.CF_POOL


def s_block(i):
    '''Index of S_LIST[i] in a stored IC trial (type axis is S-major in the full variant).'''
    if sp.FULL:
        nt = 2
        return (slice(None), slice(None), slice(i * nt, (i + 1) * nt))
    return (slice(None), slice(i, i + 1))


def load_ic(key, ic_key, sel=None):
    tc = TrialCache(sp.TRIAL_CACHE)
    spec = json.load(open(os.path.join(sp.TRIAL_CACHE, key, 'trialset.json')))
    meta = tc.meta(spec, 'ic', ic_key)
    parts = []
    for j in range(meta['n_chunks']):
        x = np.load(tc.chunk_path(spec, 'ic', ic_key, j), mmap_mode='r')
        parts.append(np.array(x[sel] if sel is not None else x))
    return np.concatenate(parts), float(meta['fs'])


def rate_bins(ic, fs, g, ihc):
    '''
    Expected counts per neuron-unit (nu = 1), channels flattened:
    (n, S=1, bmf, cf, t) or, full variant, (n, sr, type, bmf, cf, t)
    -> (n, channels, cf group, bin). Neurons per channel = nu x IHCs / n_sr.
    '''
    if sp.FULL:
        k = np.array([SAT_K['BE'], SAT_K['BS']], dtype=np.float32).reshape(-1, 1, 1, 1)
        w = ihc / ic.shape[1]
    else:
        k, w = np.float32(K_BE), ihc
    lam = (R_MAX / fs) * np.tanh(np.maximum(ic, 0) * (np.float32(g) / k)) * w[:, None]
    lam = lam.reshape((lam.shape[0], -1) + lam.shape[-2:])
    n_bin = int(round(BIN * fs))
    n_t = lam.shape[-1] // n_bin * n_bin
    lam = lam[..., :n_t].reshape(lam.shape[:-1] + (n_t // n_bin, n_bin)).sum(-1)
    n_cf = lam.shape[-2] // CF_POOL * CF_POOL
    lam = lam[..., :n_cf, :]
    return lam.reshape(lam.shape[:-2] + (n_cf // CF_POOL, CF_POOL, lam.shape[-1])).sum(-2).astype(np.float32)


def evaluate_condition(name, S_values, g_values, nus, readouts=ev.READOUTS, templates=ev.TEMPLATES):
    from cgsim.experiments import ConditionRunner, OBSERVER, run_detection, _value_scale
    from cgsim.deafferentation import ihcs_per_channel
    idx = ev.index()
    cond = [c for c in sp.conditions() if c[0] == name][0][1]
    ic_key = idx['stage_keys'][name]['ic']
    entries = idx['index'][name]
    r = ConditionRunner(cond, sp.conditions()[0][2], log=lambda m: None)
    trt, _ = r.token_sets()
    vals = [float(v) for v in cond.values]
    easiest = max(vals)
    cls_of = lambda v: 'reference' if v is None else f'target_{v:g}'
    classes = [None] + vals
    # every periphery CF lies inside the condition's CF range (asserted by size below)
    cfs = np.array(cond.periphery.params['cfs'])
    ihc = np.asarray(ihcs_per_channel(cfs, 'greenwood'), dtype=np.float32)
    rows = []
    for i, S in enumerate(sp.S_LIST):
        if S not in S_values:
            continue
        raw = {}
        for v in classes:
            e = entries[cls_of(v)]
            tr, fs = load_ic(e['train'], ic_key, s_block(i))
            te, _ = load_ic(e['test'], ic_key, s_block(i))
            ex = np.concatenate([load_ic(k, ic_key, s_block(i))[0] for k in np.array(e['expected'])[trt]])
            raw[v] = (tr, te, ex)
        assert ihc.size == raw[None][0].shape[-2], (ihc.size, raw[None][0].shape)
        for g in g_values:
            lam = {v: tuple(rate_bins(a, fs, g, ihc) for a in raw[v]) for v in classes}
            for nu in nus:
                noisy = {}
                for v in classes:
                    rng = np.random.default_rng([int(cond.seed), 777, 999 if v is None else int(round(v)) + 1000,
                                                 int(round(S * 100)), int(round(g * 100)), int(round(nu * 1e6))])
                    noisy[v] = (rng.poisson(nu * lam[v][0]).astype(np.float32),
                                rng.poisson(nu * lam[v][1]).astype(np.float32))
                exp = {v: nu * lam[v][2] for v in classes}
                ref_mean = noisy[None][0].mean(0)
                ref_mean_e = exp[None].mean(0)
                for kind in readouts:
                    F = {v: (ev.readout(noisy[v][0], ref_mean, kind), ev.readout(noisy[v][1], ref_mean, kind))
                         for v in classes}
                    Fe = {v: ev.readout(exp[v], ref_mean_e, kind).mean(0) for v in classes}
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
                                  'S': S, 'g': g, 'nu': nu, 'sat_scale': SAT_SCALE,
                                  'readout': kind, 'template': mode}
                        _, thr = run_detection(dvr, dvt, cond.paradigms, value_scale=_value_scale(r.task),
                                               n_boot=0, seed=cond.seed, labels=labels)
                        rows.append(thr)
    return pd.concat(rows)


def two_afc(thr):
    t = thr[(thr.type == 'nafc') & np.isclose(thr.guess, 0.5)]
    return t.groupby(['readout', 'template', 'hearing', 'S', 'g', 'nu', 'density'], as_index=False).threshold.mean()


def grid(nus, S_values, g_values, hearing, n_jobs=3 if sp.FULL else 8):
    from joblib import Parallel, delayed
    names = [c[0] for c in sp.conditions() if hearing in (None, c[1].hearing.name)]
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(evaluate_condition)(n, S_values, g_values, nus) for n in names)
    return pd.concat(out)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'grid':
        fl = lambda s: [float(x) for x in s.split(',')]
        nus = fl(sys.argv[2])
        S_values = fl(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != 'all' else sp.S_LIST
        g_values = fl(sys.argv[4]) if len(sys.argv) > 4 else [1.0]
        hearing = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != 'all' else None
        tag = sys.argv[6] if len(sys.argv) > 6 else 'grid'
        thr = grid(nus, S_values, g_values, hearing)
        t = two_afc(thr)
        t.to_csv(os.path.join(sp.OUT, f'poisson_{tag}{"" if SAT_SCALE == 1 else f"_sat{SAT_SCALE:g}"}.csv'),
                 index=False)
        pd.set_option('display.width', 220)
        print(t.pivot_table(index=['readout', 'template', 'hearing', 'S', 'g', 'nu'], columns='density',
                            values='threshold').round(1).to_string())
    else:
        raise SystemExit(f'unknown command {cmd}')
