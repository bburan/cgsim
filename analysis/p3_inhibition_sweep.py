'''
P3: BE inhibition-strength (S) sweep for carney_ic, paired across S.

Each noisy trial (Poisson AN -> CN) is generated once and passed through the
IC BE bank at every S in S_LIST with the S = 1.5 time constants held fixed
(weaker inhibitory synapse on the same cell, not a retuned cell). The feature
vector of a trial is the per-S feature blocks concatenated, in S_LIST order.

Usage (from the cg venv):
    python p3_inhibition_sweep.py check     # equivalence check only
    python p3_inhibition_sweep.py run       # generate trials + evaluate
    python p3_inhibition_sweep.py evaluate  # re-evaluate saved trials
'''
import os
import sys
import time
import pickle

WS = r'C:\Users\bburan\.claude-science\orgs\0a8ddc4b-19aa-4b4e-9e89-b567025e6fc4\workspaces\17e7ed0c-db20-4124-b76c-6bec777249c5'
ROOT = r'C:\Users\bburan\Documents\Claude\cg-simulations'
OUT = r'D:\OHSU\cg-simulations\results\p3_inhibition_sweep'
os.environ.update(CGSIM_DATA=os.path.join(WS, 'cgsim_data'), CGSIM_ROOT=ROOT,
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  TF_CPP_MIN_LOG_LEVEL='2')
# The venv's base interpreter is the Claude Science conda env 'cg'. Without its
# Library\bin on PATH, scipy's L-BFGS-B loads a foreign BLAS/LAPACK DLL and the
# process dies with 0xC06D007F (delay-load procedure not found).
_CONDA = r'C:\Users\bburan\.claude-science\conda\envs\cg'
os.environ['PATH'] = os.pathsep.join([os.path.join(_CONDA, 'Library', 'bin'), _CONDA, os.environ['PATH']])
os.add_dll_directory(os.path.join(_CONDA, 'Library', 'bin'))

import numpy as np
import pandas as pd
from cgsim.config import ExperimentConfig
from cgsim.experiments import ConditionRunner, _cf_range, OBSERVER, run_detection, _value_scale
from cgsim.central.carney import CarneyIC, be_stage_params
from cgsim.central.sfie import sfie_stage

S_LIST = [1.5, 1.25, 1.1, 1.0, 0.9, 0.75, 0.5]
N_TRAIN, N_TEST = 400, 200
TRAIN_SIZES = (100, 400)
MODES = ('per_value', 'expected_max')
SEED_TAG = 3  # P2 used 2


class MultiS(CarneyIC):
    '''
    BE cells evaluated at several inhibition strengths; S on the 'type' axis.
    Time constants are those of the base model (S = 1.5 rule), for all S.
    '''
    def __init__(self, S_list, **kw):
        super().__init__(**kw)
        if self.cell_types != ['BE']:
            raise ValueError(f'MultiS expects cell_types [BE], got {self.cell_types}')
        self.S_list = [float(s) for s in S_list]
        self.cell_types = [f'BE_S{s:g}' for s in self.S_list]

    def _ic_bank(self, cn, fs):
        out = np.empty((cn.shape[0], len(self.S_list), len(self.bmf), cn.shape[-1]))
        for j, tau in enumerate(self.tau_ex):
            for i, S in enumerate(self.S_list):
                out[:, i, j] = sfie_stage(cn, fs, rectify=self.rectify,
                                          **be_stage_params(tau, {**self.ic, 'S': S}))
        return out


def load(path, cache, **run):
    c = ExperimentConfig.from_yaml(path)
    c.raw['cache_dir'] = cache
    c.raw.setdefault('run', {}).update(run)
    return c


def conditions():
    am = load(os.path.join(ROOT, 'src', 'cgsim', 'configs', 'nh_baseline_am.yaml'),
              r'D:\OHSU\cg-simulations\cache', cf_stride=1, fibres_per_section='greenwood')
    stm = load(os.path.join(WS, 'configs_local', 'nh_stm_mehraei_60.yaml'),
               os.path.join(WS, 'cgsim_data', 'cache'), cf_stride=1, fibres_per_section='greenwood')
    return ([('am', next(iter(am.expand())), am.cache_dir)]
            + [('stm_' + c.labels().get('sweep.task.params.direction'), c, stm.cache_dir)
               for c in stm.expand()])


def setup(cond, cache):
    r = ConditionRunner(cond, cache, log=lambda m: None)
    keys = r.simulate_periphery()
    cf = r.cache.load('an', keys[('reference', None, 0)]).cf.values
    cfr = _cf_range(r.cond, cf)
    gains, _ = r.resolve_gains(keys, cfr)
    base = r.central
    r.central = MultiS(S_LIST, **dict(cond.central.params))
    return r, keys, cfr, gains, base


def check():
    '''Each S block of MultiS == CarneyIC(S, same tau_ex), noise-free and on one noisy trial.'''
    ok = True
    for name, cond, cache in conditions():
        r, keys, cfr, gains, base = setup(cond, cache)
        assert np.allclose(r.central.tau_ex, base.tau_ex)
        key = keys[('target', r.values[-1] if not r.task.increasing_is_easier else max(r.values), 0)]
        multi = np.split(r.expected_features(key, cfr, gains), len(S_LIST))
        r.rng = np.random.default_rng(0)
        noisy = np.split(r.features_for(key, 2, cfr, gains), len(S_LIST), axis=1)
        params = dict(cond.central.params)
        for i, S in enumerate(S_LIST):
            ref = CarneyIC(**{**params, 'ic': {**params.get('ic', {}), 'S': S}, 'tau_ex': base.tau_ex})
            r.central = ref
            e = r.expected_features(key, cfr, gains)
            r.rng = np.random.default_rng(0)
            n = r.features_for(key, 2, cfr, gains)
            d1 = float(np.abs(e - multi[i]).max()); d2 = float(np.abs(n - noisy[i]).max())
            ok &= d1 <= 1e-3 * max(1, float(np.abs(e).max())) and d2 <= 1e-3 * max(1, float(np.abs(n).max()))
            print(f'{name} S={S}: n_feat {e.size}, expected diff {d1:.3g}, noisy diff {d2:.3g}, '
                  f'max {float(e.max()):.1f}, active frac {float((e > 0).mean()):.3f}', flush=True)
            r.central = MultiS(S_LIST, **params)
    print('CHECK', 'PASSED' if ok else 'FAILED', flush=True)
    return ok


def class_job(name, cond, cache, kind, value, idx):
    r, keys, cfr, gains, _ = setup(cond, cache)
    r.rng = np.random.default_rng([int(cond.seed), idx, SEED_TAG])
    trt, tet = r.token_sets()
    a = r.class_features(keys, kind, value, N_TRAIN, cfr, gains, trt).astype(np.float32)
    b = r.class_features(keys, kind, value, N_TEST, cfr, gains, tet).astype(np.float32)
    e = np.mean([r.expected_features(keys[(kind, value, int(k))], cfr, gains) for k in trt], axis=0)
    return name, kind, value, a, b, e


def generate():
    from joblib import Parallel, delayed
    jobs = []
    for name, cond, cache in conditions():
        r0 = ConditionRunner(cond, cache, log=lambda m: None)
        jobs.append((name, cond, cache, 'reference', None, 0))
        jobs += [(name, cond, cache, 'target', v, i + 1) for i, v in enumerate(r0.values)]
    print(len(jobs), 'class jobs', flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=min(22, len(jobs)), verbose=5)(delayed(class_job)(*j) for j in jobs)
    print(f'generation {(time.time() - t0) / 60:.1f} min', flush=True)
    with open(os.path.join(OUT, 'p3_trials.pkl'), 'wb') as f:
        pickle.dump(out, f, protocol=5)
    return out


def evaluate(trials):
    D = {}
    for name, kind, value, a, b, e in trials:
        D.setdefault(name, {})[(kind, value)] = (a, b, e)
    nS = len(S_LIST)
    rows_perf, rows_thr, rows_act = [], [], []
    for name, cond, cache in conditions():
        r = ConditionRunner(cond, cache, log=lambda m: None)
        d = D[name]; vals = r.values
        easiest = max(vals) if r.task.increasing_is_easier else min(vals)
        for i, S in enumerate(S_LIST):
            def blk(x):
                return np.split(x, nS, axis=-1)[i].astype(float)
            ra, rb, re_ = (blk(z) for z in d[('reference', None)])
            for (kind, v), (a, b, e) in d.items():
                rows_act.append({'condition': name, 'S': S, 'kind': kind, 'value': v,
                                 'active_expected': float((blk(e) > 0).mean()),
                                 'active_trials': float((blk(b) > 0).mean())})
            for mode in MODES:
                for ntr in TRAIN_SIZES:
                    def fit(v):
                        o = OBSERVER.create(cond.observer.name, **cond.observer.params)
                        kw = {'template': blk(d[('target', v)][2]) - re_} if mode.startswith('expected') else {}
                        o.fit(ra[:ntr], blk(d[('target', v)][0])[:ntr], **kw)
                        return o
                    dvr, dvt = {}, {}
                    if mode in ('max_value', 'expected_max'):
                        obs = fit(easiest)
                    for v in vals:
                        if mode in ('per_value', 'expected'):
                            obs = fit(v)
                        dvr[v] = obs.decision_variable(rb)
                        dvt[v] = obs.decision_variable(blk(d[('target', v)][1]))
                    labels = {**cond.labels(), 'condition': name, 'S': S, 'template': mode, 'n_train': ntr}
                    perf, thr = run_detection(dvr, dvt, cond.paradigms, value_scale=_value_scale(r.task),
                                              n_boot=200, seed=cond.seed, labels=labels)
                    rows_perf.append(perf); rows_thr.append(thr)
            print(f'evaluated {name} S={S}', flush=True)
    perf = pd.concat(rows_perf); thr = pd.concat(rows_thr); act = pd.DataFrame(rows_act)
    perf.to_csv(os.path.join(OUT, 'p3_performance.csv'), index=False)
    thr.to_csv(os.path.join(OUT, 'p3_thresholds.csv'), index=False)
    act.to_csv(os.path.join(OUT, 'p3_active_fraction.csv'), index=False)
    t3 = thr[thr.paradigm == '3afc'].pivot_table(index=['condition', 'template', 'n_train'],
                                                  columns='S', values='threshold')
    print(t3[sorted(t3.columns, reverse=True)].round(2).to_string(), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'check'
    os.makedirs(OUT, exist_ok=True)
    if mode == 'check':
        sys.exit(0 if check() else 1)
    elif mode == 'run':
        if not check():
            sys.exit('equivalence check failed; not launching')
        evaluate(generate())
    elif mode == 'run_nocheck':
        evaluate(generate())
    elif mode == 'evaluate':
        with open(os.path.join(OUT, 'p3_trials.pkl'), 'rb') as f:
            evaluate(pickle.load(f))
