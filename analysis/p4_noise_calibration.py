'''
P4: calibrate a post-IC internal noise on the saved P3 trials (all S values).

Binned features are means over n_bin time samples x cf_pool CFs of the IC
output, and CarneyIC adds iid Gaussian post_noise to every IC output sample
(after resampling to fs_out). So post_noise {'ic': sigma} is distributed
exactly as adding iid N(0, sigma^2 / (n_bin * cf_pool)) to each feature. Noise
draws (unit normals) are shared across S and sigma (paired comparisons).

Usage:
    python p4_noise_calibration.py grid    # coarse grid, no bootstrap
    python p4_noise_calibration.py final SIGMA [SIGMA ...]   # S sweep at fixed sigma, bootstrap CIs
'''
import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_inhibition_sweep as p3  # sets env / DLL path
import numpy as np
import pandas as pd
from cgsim.experiments import ConditionRunner, OBSERVER, run_detection, _value_scale

OUT = r'D:\OHSU\cg-simulations\results\p4_noise_calibration'
SIGMA_GRID = [0.0] + list(np.round(np.geomspace(100, 30000, 16), 1))  # per-sample sd, spikes/s
TARGETS = {'am': -20.0, 'stm': -10.4}


def n_avg(cond):
    '''Samples averaged into one feature: n_bin (at fs_out) x cf_pool.'''
    c = p3.CarneyIC(**dict(cond.central.params))
    n_bin = max(1, int(round(cond.features.bin_width * c.fs_out)))
    return n_bin * cond.features.cf_pool


def load_trials():
    with open(os.path.join(p3.OUT, 'p3_trials.pkl'), 'rb') as f:
        trials = pickle.load(f)
    D = {}
    for name, kind, value, a, b, e in trials:
        D.setdefault(name, {})[(kind, value)] = (a, b, e)
    return D


def evaluate(D, sigmas, modes, n_boot, train=400, S_subset=None, conds=None):
    nS = len(p3.S_LIST)
    rows = []
    for name, cond, cache in (conds or p3.conditions()):
        r = ConditionRunner(cond, cache, log=lambda m: None)
        d = D[name]; vals = r.values
        easiest = max(vals) if r.task.increasing_is_easier else min(vals)
        k = 1.0 / np.sqrt(n_avg(cond))
        # unit normals per class, shared across S and sigma
        rng = np.random.default_rng([int(cond.seed), 4242])
        nf = d[('reference', None)][0].shape[1] // nS
        Z = {c: (rng.standard_normal((train, nf)).astype(np.float32),
                 rng.standard_normal((d[c][1].shape[0], nf)).astype(np.float32)) for c in d}
        for i, S in enumerate(p3.S_LIST):
            if S_subset is not None and S not in S_subset:
                continue
            blk = {c: tuple(np.split(z, nS, axis=-1)[i].astype(float) for z in (v[0][:train], v[1], v[2]))
                   for c, v in d.items()}
            for sigma in sigmas:
                sf = sigma * k
                X = {c: (blk[c][0] + sf * Z[c][0], blk[c][1] + sf * Z[c][1], blk[c][2]) for c in d}
                ra, rb, re_ = X[('reference', None)]
                for mode in modes:
                    def fit(v):
                        o = OBSERVER.create(cond.observer.name, **cond.observer.params)
                        kw = {'template': X[('target', v)][2] - re_} if mode == 'expected_max' else {}
                        o.fit(ra, X[('target', v)][0], **kw)
                        return o
                    dvr, dvt = {}, {}
                    if mode == 'expected_max':
                        obs = fit(easiest)
                    for v in vals:
                        if mode == 'per_value':
                            obs = fit(v)
                        dvr[v] = obs.decision_variable(rb)
                        dvt[v] = obs.decision_variable(X[('target', v)][1])
                    labels = {'condition': name, 'S': S, 'sigma': sigma, 'sigma_feature': sf,
                              'template': mode, 'n_train': train}
                    perf, thr = run_detection(dvr, dvt, cond.paradigms, value_scale=_value_scale(r.task),
                                              n_boot=n_boot, seed=cond.seed, labels=labels)
                    rows.append(thr)
            print(f'{name} S={S} done', flush=True)
    return pd.concat(rows)


def summarize(thr):
    t = thr[thr.paradigm == '3afc'].copy()
    t['task'] = np.where(t.condition == 'am', 'am', 'stm')
    # STM target is the up/down average (Mehraei 2014)
    g = t.groupby(['task', 'template', 'S', 'sigma'], as_index=False).threshold.mean()
    out = []
    for (task, mode, S), x in g.groupby(['task', 'template', 'S']):
        x = x.sort_values('sigma')
        y = x.threshold.values; s = x.sigma.values; tgt = TARGETS[task]
        cross = np.nan
        for j in range(1, len(s)):
            if s[j - 1] > 0 and y[j - 1] <= tgt < y[j]:
                f = (tgt - y[j - 1]) / (y[j] - y[j - 1])
                cross = float(np.exp(np.log(s[j - 1]) + f * (np.log(s[j]) - np.log(s[j - 1]))))
                break
        out.append({'task': task, 'template': mode, 'S': S, 'thr_noise_free': y[0], 'sigma_at_target': cross})
    return pd.DataFrame(out)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    D = load_trials()
    if sys.argv[1] == 'grid':
        thr = evaluate(D, SIGMA_GRID, ('expected_max', 'per_value'), n_boot=0)
        thr.to_csv(os.path.join(OUT, 'p4_grid_thresholds.csv'), index=False)
        s = summarize(thr)
        s.to_csv(os.path.join(OUT, 'p4_sigma_at_target.csv'), index=False)
        print(s.pivot_table(index=['template', 'S'], columns='task', values=['thr_noise_free', 'sigma_at_target']).round(1).to_string())
    elif sys.argv[1] == 'refine':
        # refine sigma for candidate calibrations: A = S 1.5 (fit STM), B = S 1.25 (fit AM)
        rows = []
        for S, sig in ((1.5, [0, 10, 20, 30, 45, 60, 80, 100, 125, 150]),
                       (1.25, [200, 250, 300, 330, 360, 400, 450, 500])):
            rows.append(evaluate(D, sig, ('expected_max', 'per_value'), n_boot=200, S_subset=[S]))
        thr = pd.concat(rows); thr.to_csv(os.path.join(OUT, 'p4_refine_thresholds.csv'), index=False)
        t = thr[thr.paradigm == '3afc']
        print(t.pivot_table(index=['template', 'S', 'sigma'], columns='condition', values='threshold').round(2).to_string())
    elif sys.argv[1] == 'final':
        sig = [float(x) for x in sys.argv[2:]]
        thr = evaluate(D, sig, ('expected_max', 'per_value'), n_boot=200)
        thr.to_csv(os.path.join(OUT, 'p4_final_thresholds.csv'), index=False)
        t = thr[thr.paradigm == '3afc']
        print(t.pivot_table(index=['template', 'sigma', 'condition'], columns='S', values='threshold').round(2).to_string())
