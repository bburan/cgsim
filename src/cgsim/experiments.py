'''
Run experiment conditions end to end: stimuli -> periphery (cached) ->
synapse weighting -> trial-by-trial noise -> central (with CG) -> features ->
observer -> paradigms -> thresholds.

Trial structure
---------------
For each stimulus class (the reference, and the target at each value) the
runner draws ``n_train + n_test`` trials. Each trial picks one of
``n_tokens`` frozen carrier tokens at random, so each token needs only one
periphery run. It then draws AN spike counts (Poisson, ``noise.fano``),
runs the central backend (which adds any ``post_noise``) and reduces the
output to features. Trials are generated token by token in batches, so only
one token's population response and a batch of central outputs are in
memory at a time. The observer is trained on the training trials and
evaluated on independent test trials.

``run`` options (experiment YAML ``run:`` block)
------------------------------------------------
cf_range : (float, float), optional
    CFs (Hz) passed to the central stage. Default: the feature
    ``cf_range`` widened by ``cf_margin_oct`` octaves on each side, or all
    CFs. Restricting is exact for channel-independent backends (sfie,
    carney_ic, dau1997, casp). For chi_ru_shamma it removes across-CF
    context outside the range.
cf_margin_oct : float
    Default 0.5.
cf_stride : int
    Keep every k-th CF (within ``cf_range``) before the central stage.
    The Verhulst grid has ~100 CFs per octave, far denser than auditory
    filters, so a stride of 4-5 loses little information and speeds up the
    trial stage proportionally (it costs ~0.85 s per trial with all ~300
    CFs over 3 octaves through carney_ic). Default 1.
fibres_per_section : 'greenwood', float or dict, optional
    Scale the per-IHC synaptogram counts by the number of IHCs each channel
    spans (:func:`cgsim.deafferentation.ihcs_per_channel`), so the
    population has its true fibre count. Default: no scaling (one IHC per
    channel).
batch : int
    Trials per central batch (memory). Default 8.
observer_training : {'per_value', 'max_value', 'expected', 'expected_max'}
    Retrain the observer at every value (default; the observer knows the
    target), or train once at the easiest value and apply it everywhere.
    'expected' and 'expected_max' build the template from the noise-free
    response (expected population rate through the central stage, averaged
    over training tokens), per value or once at the easiest value, as in
    Dau et al.'s optimal detector; training trials then only set the noise
    weighting.
n_boot : int
    Bootstrap samples for threshold CIs (default 200).
n_jobs : int
    Parallel periphery runs (default 1; each run needs ~1 GB per second of
    stimulus).
homeostatic_reference : dict
    Hearing and synaptogram used as the normal reference for homeostatic
    gain, e.g. ``{'hearing': {'name': 'NH'}, 'synaptogram': {'name':
    'intact'}}`` (default).
'''
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import expand_path
from .deafferentation import ihcs_per_channel, population_rate, sample_population
from .gain import CentralGain
from .periphery.cache import PeripheryCache, run_cached, run_many
from .profiles import HearingProfile, SynaptogramProfile
from .psychometrics import run_detection
from .registry import CENTRAL, OBSERVER, PERIPHERY, TASK
from .util import hash_params


def _value_scale(task):
    units = (task.variable_units or '').lower()
    return 'db' if units.startswith('db') else 'linear'


def _cf_range(cond, cf):
    rng = cond.run.get('cf_range')
    if rng is not None:
        return tuple(rng)
    fr = getattr(cond.features, 'cf_range', None)
    if fr is None:
        return (cf.min(), cf.max())
    m = 2 ** float(cond.run.get('cf_margin_oct', 0.5))
    return (fr[0] / m, fr[1] * m)


class ConditionRunner:
    '''
    Runs one :class:`~cgsim.config.Condition`.

    Parameters
    ----------
    cond : cgsim.config.Condition
    cache_dir : str or Path
        Periphery cache directory (shared across conditions and experiments).
    log : callable
        Progress messages.
    '''

    def __init__(self, cond, cache_dir, log=print):
        self.cond = cond
        self.log = log
        self.cache = PeripheryCache(cache_dir)
        self.task = TASK.create(cond.task.name, **cond.task.params)
        self.periphery = PERIPHERY.create(cond.periphery.name, **cond.periphery.params)
        self.central = CENTRAL.create(cond.central.name, **cond.central.params)
        if self.periphery.input_fs is not None and self.task.fs != self.periphery.input_fs:
            raise ValueError(f'Task fs {self.task.fs} != periphery fs {self.periphery.input_fs}')
        self.values = list(cond.values) if cond.values else list(self.task.default_values())
        tr = cond.trials
        self.n_tokens = int(tr.get('n_tokens', 10))
        self.n_train = int(tr.get('n_train', 50))
        self.n_test = int(tr.get('n_test', 100))
        self.batch = int(cond.run.get('batch', 8))
        self.rng = np.random.default_rng([cond.seed, 7919])

    # ------------------------------------------------------------------
    # Stimuli and periphery
    # ------------------------------------------------------------------
    def null_value(self):
        '''
        Adaptive-variable value that gives no signal (m = 0 or zero deviation).
        '''
        return -np.inf if _value_scale(self.task) == 'db' else 0.0

    def _waveform(self, kind, value, token):
        '''
        Waveform for one stimulus.

        With ``run.shared_carriers`` (default True) the reference for token
        ``k`` is the target for token ``k`` at zero modulation, so reference
        and target classes contain exactly the same frozen carriers. Otherwise
        a small set of frozen tokens gives each class a different sample of
        carrier fluctuations, which acts as a fixed, value-independent cue
        (performance above or below chance at zero modulation).
        '''
        if kind == 'reference':
            if self.cond.run.get('shared_carriers', True):
                return self.task.target(self.null_value(), token)
            return self.task.reference(token)
        return self.task.target(value, token)

    def periphery_jobs(self, hearing=None, synaptogram=None):
        '''
        Stimulus labels and periphery job dicts for every stimulus of the
        condition (see :func:`cgsim.periphery.cache.run_many`).
        '''
        hearing = hearing or self.cond.hearing
        synaptogram = synaptogram or self.cond.synaptogram
        stims = [('reference', None, k) for k in range(self.n_tokens)]
        stims += [('target', v, k) for v in self.values for k in range(self.n_tokens)]
        jobs = [{'waveform': self._waveform(*s), 'fs': self.task.fs, 'hearing': hearing,
                 'synaptogram': synaptogram,
                 'meta': {'task': self.task.config(), 'kind': s[0], 'value': s[1], 'token': s[2]}}
                for s in stims]
        return stims, jobs

    def simulate_periphery(self, hearing=None, synaptogram=None):
        '''
        Run (or load from cache) every stimulus the condition needs.

        Returns
        -------
        dict
            {('reference', None, token) or ('target', value, token): cache key}
        '''
        hearing = hearing or self.cond.hearing
        synaptogram = synaptogram or self.cond.synaptogram
        stims, jobs = self.periphery_jobs(hearing, synaptogram)
        t0 = time.time()
        n_todo = sum(not self.cache.has('an', self.periphery.cache_key(j['waveform'], j['fs'], hearing, synaptogram))
                     for j in jobs)
        self.log(f'periphery: {len(jobs)} stimuli, {n_todo} to simulate ({hearing.name})')
        keys = run_many(self.periphery, jobs, self.cache, n_jobs=int(self.cond.run.get('n_jobs', 1)))
        self.log(f'periphery done in {time.time() - t0:.0f} s')
        return dict(zip(stims, keys))

    def _population(self, key, synaptogram, cf_range):
        an = self.cache.load('an', key)
        an = an.sel(cf=slice(*cf_range))
        stride = int(self.cond.run.get('cf_stride', 1))
        if stride > 1:
            an = an.isel(cf=slice(None, None, stride))
        counts = synaptogram.counts(an.cf.values)
        fps = self.cond.run.get('fibres_per_section')
        if fps is not None:
            # Synaptogram counts are per IHC; scale to the IHCs each channel spans.
            counts = counts * ihcs_per_channel(an.cf.values, fps)
        return population_rate(an, counts)

    # ------------------------------------------------------------------
    # Central gain
    # ------------------------------------------------------------------
    def _stage_mean(self, pop, stage):
        out = self.central.process(pop, gains={}, stages=[stage])
        win = self.task.analysis_window()
        out = out.sel(time=slice(*win))
        dims = [d for d in out.dims if d != 'cf']
        return out.mean(dims).values

    def resolve_gains(self, keys, cf_range):
        '''
        Gains per stage for the condition (resolving homeostatic gain).
        '''
        gain = self.cond.gain
        if gain.mode != 'homeostatic':
            return gain.fixed_gains(), {}
        ref = self.cond.run.get('homeostatic_reference', {})
        ref_h = HearingProfile(**ref.get('hearing', {'name': 'NH'}))
        ref_s = SynaptogramProfile(**ref.get('synaptogram', {'name': 'intact'}))
        if gain.target == 'spont':
            silence = np.zeros_like(self._waveform('reference', None, 0))
            k_imp = run_cached(self.periphery, silence, self.task.fs, self.cond.hearing, self.cache,
                               self.cond.synaptogram)
            k_ref = run_cached(self.periphery, silence, self.task.fs, ref_h, self.cache, ref_s)
            pop_imp = self._population(k_imp.attrs['cache_key'], self.cond.synaptogram, cf_range)
            pop_ref = self._population(k_ref.attrs['cache_key'], ref_s, cf_range)
        else:
            k_imp = keys[('reference', None, 0)]
            k_ref = run_cached(self.periphery, self._waveform('reference', None, 0), self.task.fs,
                               ref_h, self.cache, ref_s).attrs['cache_key']
            pop_imp = self._population(k_imp, self.cond.synaptogram, cf_range)
            pop_ref = self._population(k_ref, ref_s, cf_range)
        stat_ref = self._stage_mean(pop_ref, gain.homeostatic_stage)
        stat_imp = self._stage_mean(pop_imp, gain.homeostatic_stage)
        gains = gain.resolve(stat_ref, stat_imp)
        g = np.atleast_1d(gains[gain.homeostatic_stage])
        info = {'homeostatic_gain_mean': float(g.mean()), 'homeostatic_gain_max': float(g.max())}
        self.log(f'homeostatic gain on {gain.homeostatic_stage}: mean {g.mean():.2f}, max {g.max():.2f}')
        return gains, info

    # ------------------------------------------------------------------
    # Trials
    # ------------------------------------------------------------------
    def features_for(self, key, n_trials, cf_range, gains):
        '''
        Features of ``n_trials`` noisy trials of one cached stimulus.
        '''
        pop = self._population(key, self.cond.synaptogram, cf_range)
        fano = float(self.cond.noise.get('fano', 1.0))
        feats = []
        for start in range(0, n_trials, self.batch):
            n = min(self.batch, n_trials - start)
            noisy = sample_population(pop, self.rng, n_trials=n, fano=fano)
            out = self.central.process(noisy, gains=gains, rng=self.rng)
            feats.append(self.cond.features.reduce(out, default_window=self.task.analysis_window()))
        return np.concatenate(feats, axis=0) if feats else np.empty((0, 0))

    def expected_features(self, key, cf_range, gains):
        '''
        Features of the noise-free (expected) population response of one
        cached stimulus: the population rate goes through the central stage
        without Poisson sampling. Used for Dau-style templates.
        '''
        pop = self._population(key, self.cond.synaptogram, cf_range)
        x = pop.expand_dims(trial=[0]).astype(np.float32)
        x.attrs.update(pop.attrs)
        out = self.central.process(x, gains=gains, rng=np.random.default_rng(0))
        return self.cond.features.reduce(out, default_window=self.task.analysis_window())[0]

    def token_sets(self):
        '''
        Tokens available to training and to test trials.

        With ``run.token_split='disjoint'`` (default) the first half of the
        tokens is used only for training and the rest only for testing, so
        the observer cannot learn the identity of frozen carrier samples
        (which would otherwise give above-chance performance with no
        modulation). 'shared' uses all tokens for both.
        '''
        split = self.cond.run.get('token_split', 'disjoint')
        tokens = np.arange(self.n_tokens)
        if split == 'shared':
            return tokens, tokens
        if self.n_tokens < 2:
            raise ValueError("token_split='disjoint' needs n_tokens >= 2")
        n_train = int(self.cond.run.get('n_train_tokens', self.n_tokens // 2))
        return tokens[:n_train], tokens[n_train:]

    def class_features(self, keys, kind, value, n_trials, cf_range, gains, tokens=None):
        '''
        Features for ``n_trials`` trials of one class, each using a token
        drawn at random from ``tokens`` (default: all tokens).
        '''
        pool = np.arange(self.n_tokens) if tokens is None else np.asarray(tokens)
        tokens = self.rng.choice(pool, size=n_trials)
        parts, order = [], []
        for k in np.unique(tokens):
            idx = np.flatnonzero(tokens == k)
            parts.append(self.features_for(keys[(kind, value, int(k))], idx.size, cf_range, gains))
            order.append(idx)
        x = np.concatenate(parts)
        out = np.empty_like(x)
        out[np.concatenate(order)] = x
        return out

    def stage_outputs(self, key, n_trials, cf_range, gains, stages=('cn', 'ic'), noise=True):
        '''
        Full outputs of central ``stages`` for ``n_trials`` trials of one
        cached stimulus (no feature reduction), for :mod:`cgsim.trialcache`.

        With ``noise=False`` the expected population rate goes through the
        central stage once (``n_trials`` must be 1), as in
        :meth:`expected_features`.

        Returns
        -------
        values : dict of stage -> array (n_trials, ...)
        info : dict of stage -> {'dims', 'coords', 'fs'} (dims after the trial axis)
        '''
        pop = self._population(key, self.cond.synaptogram, cf_range)
        fano = float(self.cond.noise.get('fano', 1.0))
        cf = pop['cf'].values
        fs = float(pop.attrs['fs'])
        if not noise and n_trials != 1:
            raise ValueError('noise=False gives one (expected) trial')

        def batches():
            if not noise:
                yield pop.values[np.newaxis].astype(np.float32), np.random.default_rng(0)
                return
            for start in range(0, n_trials, self.batch):
                n = min(self.batch, n_trials - start)
                yield sample_population(pop, self.rng, n_trials=n, fano=fano).values, self.rng

        parts = {s: [] for s in stages}
        info = {}
        for x, rng in batches():
            out = self.central._process(x, fs, cf, gains, rng)
            for s in stages:
                values, inf = out[s]
                parts[s].append(values)
                info[s] = {'dims': list(inf['dims']), 'fs': float(inf['fs']),
                           'coords': {k: np.asarray(v).tolist() for k, v in inf.get('coords', {}).items()}}
        return {s: np.concatenate(parts[s], axis=0) for s in stages}, info

    def class_stage_outputs(self, keys, kind, value, n_trials, cf_range, gains, tokens=None,
                            stages=('cn', 'ic')):
        '''
        :meth:`stage_outputs` for ``n_trials`` trials of one class, each using
        a token drawn at random from ``tokens`` (as :meth:`class_features`).
        Also returns the token of every trial.
        '''
        pool = np.arange(self.n_tokens) if tokens is None else np.asarray(tokens)
        drawn = self.rng.choice(pool, size=n_trials)
        out, order, info = {s: [] for s in stages}, [], None
        for k in np.unique(drawn):
            idx = np.flatnonzero(drawn == k)
            v, info = self.stage_outputs(keys[(kind, value, int(k))], idx.size, cf_range, gains, stages)
            for s in stages:
                out[s].append(v[s])
            order.append(idx)
        order = np.concatenate(order)
        result = {}
        for s in stages:
            x = np.concatenate(out[s])
            y = np.empty_like(x)
            y[order] = x
            result[s] = y
        return result, info, drawn

    def run(self):
        '''
        Simulate the condition.

        Returns
        -------
        performance, thresholds : pandas.DataFrame
        info : dict
        '''
        t0 = time.time()
        keys = self.simulate_periphery()
        cf = self.cache.load('an', keys[('reference', None, 0)]).cf.values
        cf_range = _cf_range(self.cond, cf)
        gains, info = self.resolve_gains(keys, cf_range)
        n = self.n_train + self.n_test
        train_tokens, test_tokens = self.token_sets()

        def both(kind, value):
            a = self.class_features(keys, kind, value, self.n_train, cf_range, gains, train_tokens)
            b = self.class_features(keys, kind, value, self.n_test, cf_range, gains, test_tokens)
            return np.concatenate([a, b])

        ref = both('reference', None)
        tgt = {v: both('target', v) for v in self.values}
        tr, te = slice(0, self.n_train), slice(self.n_train, n)
        mode = self.cond.run.get('observer_training', 'per_value')
        if mode not in ('per_value', 'max_value', 'expected', 'expected_max'):
            raise ValueError(f'Unknown observer_training {mode!r}')
        easiest = max(self.values) if self.task.increasing_is_easier else min(self.values)
        templates = {}
        if mode in ('expected', 'expected_max'):
            # Noise-free template, averaged over the training tokens only.
            def expected_mean(kind, value):
                return np.mean([self.expected_features(keys[(kind, value, int(k))], cf_range, gains)
                                for k in train_tokens], axis=0)
            e_ref = expected_mean('reference', None)
            for v in ([easiest] if mode == 'expected_max' else self.values):
                templates[v] = expected_mean('target', v) - e_ref
        dv_ref, dv_tgt = {}, {}
        if mode in ('max_value', 'expected_max'):
            obs = OBSERVER.create(self.cond.observer.name, **self.cond.observer.params)
            obs.fit(ref[tr], tgt[easiest][tr], **({'template': templates[easiest]} if templates else {}))
        for v in self.values:
            if mode in ('per_value', 'expected'):
                obs = OBSERVER.create(self.cond.observer.name, **self.cond.observer.params)
                obs.fit(ref[tr], tgt[v][tr], **({'template': templates[v]} if templates else {}))
            dv_ref[v] = obs.decision_variable(ref[te])
            dv_tgt[v] = obs.decision_variable(tgt[v][te])
        labels = {**self.cond.labels(), 'condition_key': self.cond.key}
        perf, thr = run_detection(dv_ref, dv_tgt, self.cond.paradigms,
                                  value_scale=_value_scale(self.task),
                                  n_boot=int(self.cond.run.get('n_boot', 200)),
                                  seed=self.cond.seed, labels=labels)
        info.update({'n_features': int(ref.shape[1]), 'cf_range': list(map(float, cf_range)),
                     'elapsed_s': time.time() - t0})
        for k, v in info.items():
            if np.isscalar(v):
                thr[k] = v
        return perf, thr, info


def default_results_dir(name):
    '''
    ``$CGSIM_DATA/results/<name>`` if ``CGSIM_DATA`` is set, else
    ``results/<name>``.
    '''
    if 'CGSIM_DATA' in os.environ:
        return expand_path('${CGSIM_DATA}/results') / name
    return Path('results') / name


def simulate_all_periphery(conditions, cache_dir, n_jobs=1, log=print):
    '''
    Fill the periphery cache for many conditions at once.

    Jobs from all conditions are pooled and de-duplicated (conditions that
    differ only in synaptogram, gain, central stage or observer share the
    same cochlear runs), then run in parallel. Each worker needs about
    2 x n_samples x n_cf x 8 bytes (about 1.5 GB for 0.75 s at 100 kHz and
    1000 CFs), so size ``n_jobs`` to the free RAM.
    '''
    groups = {}
    for cond in conditions:
        runner = ConditionRunner(cond, cache_dir, log=lambda *a: None)
        _, jobs = runner.periphery_jobs()
        pkey = (cond.periphery.name, hash_params(runner.periphery.config()))
        backend, pending = groups.setdefault(pkey, (runner.periphery, {}))
        for job in jobs:
            key = backend.cache_key(job['waveform'], job['fs'], job['hearing'], job.get('synaptogram'))
            if key not in pending and not runner.cache.has('an', key):
                pending[key] = job
    cache = PeripheryCache(cache_dir)
    for (name, _), (backend, pending) in groups.items():
        if not pending:
            continue
        t0 = time.time()
        log(f'periphery ({name}): {len(pending)} runs on {n_jobs} worker(s)')
        run_many(backend, list(pending.values()), cache, n_jobs=n_jobs, verbose=5)
        log(f'periphery ({name}) done in {time.time() - t0:.0f} s')


def _run_condition(cond, cache_dir, results_dir):
    '''
    Worker: run one condition (periphery already cached) and write its tables.
    '''
    perf, thr, _ = ConditionRunner(cond, cache_dir, log=lambda *a: None).run()
    perf.to_csv(results_dir / f'{cond.key}_performance.csv', index=False)
    thr.to_csv(results_dir / f'{cond.key}_thresholds.csv', index=False)
    return cond.key


def run_experiment(config, results_dir=None, log=print, skip_existing=True, n_jobs=1):
    '''
    Run every condition of an experiment and write tidy result tables.

    Parameters
    ----------
    config : cgsim.config.ExperimentConfig
    results_dir : str or Path, optional
        Default :func:`default_results_dir`. Each condition writes
        ``<key>_performance.csv`` and ``<key>_thresholds.csv``; combined
        tables are written as ``performance.csv`` and ``thresholds.csv``.
    skip_existing : bool
        Reuse condition results already on disk.
    n_jobs : int
        Worker processes. Periphery runs for all pending conditions are
        pooled and run in parallel first; then conditions run in parallel
        (each condition's trial stage needs well under 1 GB).

    Returns
    -------
    performance, thresholds : pandas.DataFrame
    '''
    results_dir = Path(results_dir) if results_dir else default_results_dir(config.name)
    results_dir.mkdir(parents=True, exist_ok=True)
    conditions = list(config.expand())

    def done(cond):
        return (skip_existing and (results_dir / f'{cond.key}_performance.csv').exists()
                and (results_dir / f'{cond.key}_thresholds.csv').exists())

    todo = [c for c in conditions if not done(c)]
    log(f'{config.name}: {len(conditions)} conditions, {len(conditions) - len(todo)} cached')
    if todo:
        simulate_all_periphery(todo, config.cache_dir, n_jobs=n_jobs, log=log)
        if n_jobs > 1 and len(todo) > 1:
            Parallel(n_jobs=min(n_jobs, len(todo)), verbose=5)(
                delayed(_run_condition)(c, config.cache_dir, results_dir) for c in todo)
        else:
            for i, cond in enumerate(todo):
                label = ', '.join(f'{k}={v}' for k, v in cond.labels().items() if k != 'experiment')
                log(f'[{i + 1}/{len(todo)}] {label}')
                _run_condition(cond, config.cache_dir, results_dir)

    perf = pd.concat([pd.read_csv(results_dir / f'{c.key}_performance.csv') for c in conditions],
                     ignore_index=True)
    thr = pd.concat([pd.read_csv(results_dir / f'{c.key}_thresholds.csv') for c in conditions],
                    ignore_index=True)
    perf.to_csv(results_dir / 'performance.csv', index=False)
    thr.to_csv(results_dir / 'thresholds.csv', index=False)
    return perf, thr
