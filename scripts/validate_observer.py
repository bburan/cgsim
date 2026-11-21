'''
Validate the observers and psychometric machinery on synthetic data.

Experiments (each writes a CSV to ``--out``):

A. ``recovery.csv``: threshold recovery and bootstrap CI coverage. DVs are
   drawn directly from equal-variance Gaussians with
   ``d'(x) = 10**(beta * (x - T) / 20)`` (beta = 1: d' proportional to
   amplitude; beta = 2: proportional to power), so the true threshold of
   every paradigm is known: T for go/no-go at d' = 1 (also for the hit rate
   at FA = 0.1 with the matched criterion) and
   ``T + 20 / beta * log10(d'_707)`` for 3-AFC at 70.7%.
B. ``sdt.csv``: n-AFC proportion correct (exact and sampled) and go/no-go d'
   estimators against signal detection theory, for finite trial counts.
C. ``trials.csv``: bias and SD of the threshold vs. number of test trials
   (DV level) and vs. number of training = test trials when a template
   observer is retrained on Gaussian features at every value.
D. ``observers.csv``: test-set (and training-set) d' of every observer option
   vs. number of training trials, for 50 and 1000 features, with independent
   heteroscedastic noise or correlated (AR(1), rho = 0.8) noise, against the
   ideal-observer d' of 2.

Usage::

    python scripts/validate_observer.py --out validation_observer --jobs 6
'''
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cgsim import psychometrics as P
from cgsim.observer.linear import LinearObserver
from cgsim.observer.template import TemplateObserver


T_TRUE = -6.0
VALUES = np.arange(-21, 10, 3.0)

# Parallel settings, set from the command line. Sharding lets independent
# processes split the work where process pools are unavailable.
RUN = {'jobs': 1, 'backend': 'loky', 'shard': 0, 'n_shards': 1}


def _parallel(tasks):
    tasks = tasks[RUN['shard']::RUN['n_shards']]
    if RUN['jobs'] == 1:
        return [f(*a, **kw) for f, a, kw in tasks]
    return Parallel(n_jobs=RUN['jobs'], backend=RUN['backend'])(tasks)


def true_thresholds(beta):
    d707 = P.dprime_from_pc_nafc(0.707, 3)
    return {'3afc': T_TRUE + 20 / beta * np.log10(d707), 'gonogo': T_TRUE}


def dprime_curve(beta, values=VALUES):
    return {float(v): 10 ** (beta * (v - T_TRUE) / 20) for v in values}


################################################################################
# A. Threshold recovery and CI coverage
################################################################################
PARADIGMS_A = {
    '3afc': {'type': 'nafc', 'n': 3},
    '3afc_sample': {'type': 'nafc', 'n': 3, 'method': 'sample', 'label': '3afc_sample'},
    'gonogo_auc': {'type': 'gonogo', 'dprime': 'auc', 'label': 'gonogo_auc'},
    'gonogo_gauss': {'type': 'gonogo', 'dprime': 'gauss', 'label': 'gonogo_gauss'},
    'gonogo_fa10': {'type': 'gonogo', 'fa_rate': 0.1, 'label': 'gonogo_fa10'},
}


def _rep_recovery(rep, beta, n_test, n_boot, boot_paradigms, seed):
    rng = np.random.default_rng([seed, rep, int(beta * 10), n_test])
    ref, tgt = P.dvs_by_value_from_dprime(dprime_curve(beta), n_test, n_test, rng)
    truth = true_thresholds(beta)
    rows = []
    for family in ('dprime', 'logistic', 'weibull'):
        _, thr = P.run_detection(ref, tgt, list(PARADIGMS_A.values()), family=family, seed=rng)
        for _, r in thr.iterrows():
            rows.append({'rep': rep, 'beta': beta, 'n_test': n_test, 'family': family,
                         'paradigm': r.paradigm, 'boot': 'none', 'threshold': r.threshold,
                         'flag': r.flag, 'true': truth['3afc' if r.type == 'nafc' else 'gonogo']})
    if n_boot:
        for name in boot_paradigms:
            for boot in ('dv', 'parametric', 'nonparametric'):
                _, thr = P.run_detection(ref, tgt, [PARADIGMS_A[name]], family='dprime',
                                         n_boot=n_boot, bootstrap=boot, seed=rng)
                r = thr.iloc[0]
                rows.append({'rep': rep, 'beta': beta, 'n_test': n_test, 'family': 'dprime',
                             'paradigm': r.paradigm, 'boot': boot, 'threshold': r.threshold,
                             'flag': r.flag, 'ci_low': r.ci_low, 'ci_high': r.ci_high,
                             'true': truth['3afc' if r.type == 'nafc' else 'gonogo']})
    return rows


def run_recovery(n_rep, n_boot, jobs, seed, n_test=200):
    tasks = []
    for beta in (1.0, 2.0):
        # CIs only for beta = 1 to bound run time.
        nb = n_boot if beta == 1.0 else 0
        tasks += [delayed(_rep_recovery)(i, beta, n_test, nb, ('3afc', 'gonogo_auc'), seed)
                  for i in range(n_rep)]
    rows = _parallel(tasks)
    return pd.DataFrame([r for rr in rows for r in rr])


################################################################################
# B. SDT agreement
################################################################################
def _rep_sdt(rep, n_trials, seed):
    rng = np.random.default_rng([seed, rep, n_trials, 7])
    rows = []
    for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        ref, tgt = rng.standard_normal(n_trials), rng.standard_normal(n_trials) + d
        g = P.gonogo_stats(ref, tgt)
        row = {'rep': rep, 'n_trials': n_trials, 'dprime': d,
               'dprime_auc': g['dprime_auc'], 'dprime_gauss': g['dprime_gauss'],
               'dprime_rates': g['dprime_rates'], 'c': g['c']}
        for n in (2, 3, 4):
            row[f'pc{n}_exact'] = P.nafc_pc(ref, tgt, n, 'exact')
            row[f'pc{n}_sample'] = P.nafc_pc(ref, tgt, n, 'sample', rng=rng)
            row[f'pc{n}_theory'] = P.pc_nafc_from_dprime(d, n)
        rows.append(row)
    return rows


def run_sdt(n_rep, jobs, seed):
    tasks = [delayed(_rep_sdt)(i, n, seed) for n in (50, 200, 1000) for i in range(n_rep)]
    rows = _parallel(tasks)
    return pd.DataFrame([r for rr in rows for r in rr])


################################################################################
# Synthetic features for the observer experiments
################################################################################
def make_problem(p, noise, d_ideal=2.0, seed=0):
    '''
    Signal vector, noise SDs and correlation structure with ideal d' = d_ideal.

    The signal is a smooth positive bump over features (like a response
    change spread over neighbouring CFs/time bins); noise SDs vary 0.5-3
    across features (heteroscedastic, as for Poisson-like rate noise).
    'ar1' adds correlation rho**|i - j| between features.
    '''
    rng = np.random.default_rng([seed, p])
    j = np.arange(p)
    mu = np.exp(-0.5 * ((j - p / 2) / (p / 6)) ** 2) * rng.uniform(0.5, 1.5, p)
    sigma = rng.uniform(0.5, 3.0, p)
    rho = 0.8 if noise == 'ar1' else 0.0
    # Ideal d'^2 = mu' Sigma^-1 mu, with Sigma = D R D and the AR(1) R; use
    # the tridiagonal closed form of R^-1 so p = 1000 is cheap.
    u = mu / sigma
    if rho == 0:
        d2 = u @ u
    else:
        ru = u.copy()
        ru[1:-1] = (1 + rho ** 2) * u[1:-1] - rho * (u[:-2] + u[2:])
        ru[0] = u[0] - rho * u[1]
        ru[-1] = u[-1] - rho * u[-2]
        d2 = u @ ru / (1 - rho ** 2)
    mu *= d_ideal / np.sqrt(d2)
    return {'mu': mu, 'sigma': sigma, 'rho': rho, 'p': p}


def draw(prob, n, scale, rng):
    '''
    n trials with mean ``scale * mu``.
    '''
    z = rng.standard_normal((n, prob['p']))
    rho = prob['rho']
    if rho:
        # AR(1) across features with unit marginal variance.
        e = z
        z = np.empty_like(e)
        z[:, 0] = e[:, 0]
        c = np.sqrt(1 - rho ** 2)
        for k in range(1, prob['p']):
            z[:, k] = rho * z[:, k - 1] + c * e[:, k]
    return z * prob['sigma'] + scale * prob['mu']


LDA_CV_REPS_HIGH_P = 3

OBSERVERS = {
    'template_none': lambda: TemplateObserver('none'),
    'template_diagonal': lambda: TemplateObserver('diagonal'),
    'template_shrinkage': lambda: TemplateObserver('shrinkage'),
    'lda_cv': lambda: LinearObserver('lda'),
    'lda_auto': lambda: LinearObserver('lda', shrinkage='auto'),
    'logistic_cv': lambda: LinearObserver('logistic'),
}


################################################################################
# C. Trials needed
################################################################################
def _rep_trials_dv(rep, n_test, seed):
    rng = np.random.default_rng([seed, rep, n_test, 11])
    ref, tgt = P.dvs_by_value_from_dprime(dprime_curve(1.0), n_test, n_test, rng)
    _, thr = P.run_detection(ref, tgt, [PARADIGMS_A['3afc'], PARADIGMS_A['gonogo_auc']], seed=rng)
    truth = true_thresholds(1.0)
    return [{'level': 'dv', 'rep': rep, 'n': n_test, 'paradigm': r.paradigm, 'threshold': r.threshold,
             'flag': r.flag, 'true': truth['3afc' if r.type == 'nafc' else 'gonogo']}
            for _, r in thr.iterrows()]


def _rep_trials_template(rep, n, seed, p=50):
    # Template retrained at every value on n training trials per class and
    # tested on n independent trials per class, as in the pipeline. The ideal
    # d' at each value follows the same curve as the DV-level experiment.
    rng = np.random.default_rng([seed, rep, n, 13])
    prob = make_problem(p, 'independent', d_ideal=1.0, seed=seed)
    ref_dv, tgt_dv = {}, {}
    for v, d in dprime_curve(1.0).items():
        obs = TemplateObserver('diagonal')
        obs.fit(draw(prob, n, 0, rng), draw(prob, n, d, rng))
        ref_dv[v] = obs.decision_variable(draw(prob, n, 0, rng))
        tgt_dv[v] = obs.decision_variable(draw(prob, n, d, rng))
    _, thr = P.run_detection(ref_dv, tgt_dv, [PARADIGMS_A['3afc'], PARADIGMS_A['gonogo_auc']], seed=rng)
    truth = true_thresholds(1.0)
    return [{'level': f'template_p{p}', 'rep': rep, 'n': n, 'paradigm': r.paradigm,
             'threshold': r.threshold, 'flag': r.flag, 'true': truth['3afc' if r.type == 'nafc' else 'gonogo']}
            for _, r in thr.iterrows()]


def run_trials(n_rep, jobs, seed):
    ns = (25, 50, 100, 200, 400, 800)
    tasks = [delayed(_rep_trials_dv)(i, n, seed) for n in ns for i in range(n_rep)]
    tasks += [delayed(_rep_trials_template)(i, n, seed) for n in ns for i in range(n_rep)]
    rows = _parallel(tasks)
    return pd.DataFrame([r for rr in rows for r in rr])


################################################################################
# D. Observer efficiency and overfitting
################################################################################
def _dprime(dr, dt):
    return P.gonogo_stats(dr, dt)['dprime_gauss']


def _rep_observers(rep, p, noise, n_train, names, seed, n_test=2000):
    rng = np.random.default_rng([seed, rep, p, n_train, 17 if noise == 'ar1' else 19])
    prob = make_problem(p, noise, seed=seed)
    tr_r, tr_t = draw(prob, n_train, 0, rng), draw(prob, n_train, 1, rng)
    te_r, te_t = draw(prob, n_test, 0, rng), draw(prob, n_test, 1, rng)
    rows = []
    for name in names:
        obs = OBSERVERS[name]()
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            obs.fit(tr_r, tr_t)
        dt = time.perf_counter() - t0
        rows.append({'rep': rep, 'p': p, 'noise': noise, 'n_train': n_train, 'observer': name,
                     'dprime_test': _dprime(obs.decision_variable(te_r), obs.decision_variable(te_t)),
                     'dprime_train': _dprime(obs.decision_variable(tr_r), obs.decision_variable(tr_t)),
                     'fit_seconds': dt,
                     'hyper': json.dumps({k: float(v) for k, v in (getattr(obs, 'best_params_', None) or {}).items()}
                                         | ({'shrinkage': obs.shrinkage_} if getattr(obs, 'shrinkage_', None) is not None else {}))})
    return rows


def run_observers(n_rep, jobs, seed):
    tasks = []
    for p in (50, 1000):
        for noise in ('independent', 'ar1'):
            for n_train in (10, 20, 50, 100, 200, 500, 1000):
                # Cross-validated LDA refits a dense p-by-p model 50 times
                # (~1 min per fit at p = 1000), so it gets fewer replicates.
                for i in range(n_rep):
                    names = [k for k in OBSERVERS if not (k == 'lda_cv' and p > 100 and i >= LDA_CV_REPS_HIGH_P)]
                    tasks.append(delayed(_rep_observers)(i, p, noise, n_train, names, seed))
    rows = _parallel(tasks)
    return pd.DataFrame([r for rr in rows for r in rr])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='validation_observer')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261118)
    ap.add_argument('--experiments', default='A,B,C,D')
    ap.add_argument('--n-rep-recovery', type=int, default=300)
    ap.add_argument('--n-boot', type=int, default=200)
    ap.add_argument('--n-rep-sdt', type=int, default=300)
    ap.add_argument('--n-rep-trials', type=int, default=200)
    ap.add_argument('--n-rep-observers', type=int, default=10)
    ap.add_argument('--backend', default='loky', help='joblib backend when --jobs > 1')
    ap.add_argument('--shard', default='0/1', help='K/N: run every N-th task starting at K')
    args = ap.parse_args()
    k, n = (int(s) for s in args.shard.split('/'))
    RUN.update(jobs=args.jobs, backend=args.backend, shard=k, n_shards=n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exps = set(args.experiments.split(','))
    suffix = '' if n == 1 else f'_shard{k}of{n}'
    timing = {}
    for key, fn, fname in [
            ('A', lambda: run_recovery(args.n_rep_recovery, args.n_boot, args.jobs, args.seed), 'recovery.csv'),
            ('B', lambda: run_sdt(args.n_rep_sdt, args.jobs, args.seed), 'sdt.csv'),
            ('C', lambda: run_trials(args.n_rep_trials, args.jobs, args.seed), 'trials.csv'),
            ('D', lambda: run_observers(args.n_rep_observers, args.jobs, args.seed), 'observers.csv')]:
        if key not in exps:
            continue
        t0 = time.time()
        fname = fname.replace('.csv', f'{suffix}.csv')
        fn().to_csv(out / fname, index=False)
        timing[key] = time.time() - t0
        print(f'{key}: {fname} in {timing[key]:.0f} s', flush=True)
    (out / f'run_info_{"".join(sorted(exps))}{suffix}.json').write_text(
        json.dumps({'args': vars(args), 'seconds': timing}, indent=2))


if __name__ == '__main__':
    main()
