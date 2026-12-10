'''
Go/no-go psychophysics at 4 kHz on the Carney 2015 pipeline: AM detection
(octave noise), FM detection (tone) and tone-in-noise detection, to test
central gain (IC inhibition S, output gain g).

Stimuli: cgsim.stimuli.gonogo4k (psiaudio carriers, calibration, ramps).
    am     SAM of one-octave noise at 4 kHz, 70 dB SPL, 4 Hz; value = 20 log10 m
    fm     sinusoidal FM of a 4-kHz tone, 70 dB SPL, 4 Hz; value = peak deviation (Hz)
    tin60  4-kHz tone (300 ms) in 20 Hz-20 kHz noise at 60 dB SPL overall; value = tone dB SPL
    tin30  the same at 30 dB SPL overall
Pipeline (vowel_paper / win_paper, carney2015): BEZ2018 HSR expected rate -> CN ->
BE/BS IC (6 BMFs, 50 CFs) -> output stage 200 tanh(g IC / K) with Poisson counts of
nu neurons per IHC (OUT_TRIALS per stimulus); nu = inf: expected rate (no output noise).
With --an-noise=a the AN input carries Poisson noise (noise before the gain).

Observer (go/no-go): features are 50-ms means of the output counts over the
analysis window (+5 ms latency). Per value, a diagonal-LDA template
(mu_go - mu_nogo) / pooled variance is trained on half the noise tokens (go and
no-go tokens are independent) and applied to the other half; d' of the test
projections, averaged over the two folds. Threshold: the value where d' first
reaches D_CRIT (linear interpolation; FM on log deviation).

NH targets (user-confirmed 2026-12-08; partly from memory of the literature):
    am  -22 dB (octave noise at 4 kHz, low rates: Viemeister 1979; Zahorik et al. 2012)
    fm  0.7 % of 4 kHz = 28 Hz peak deviation (Moore & Sek 1995/1996)
    tin60  critical ratio 22 dB + spectrum level 17.0 dB = 39.0 dB SPL (Hawkins & Stevens 1950)

Usage (cg venv; always with the carney2015 settings below, set by default here):
    python psy4k.py tokens TASK [hearing] [--S=1.4] [--an-noise=a]   periphery + IC
    python psy4k.py dprime TASK [hearing] nu1,nu2,... [--gains=1,1.5] [--S=..]   d' curves + thresholds
    python psy4k.py fit TASK [hearing] nu1,nu2,...                   nu at the NH target (S 1.4, g 1)
Results: OUT_BASE/<TASK>_<task key><run tag>/.
'''
import json
import os
import sys
import time

for k, v in {'CGSIM_PIPELINE': 'carney2015', 'CGSIM_WIN_OUTPUT': 'poisson', 'CGSIM_WIN_N_UNIT': 'ihc'}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CGSIM_WIN', r'D:\OHSU\cg-simulations\stimuli_download\va_cds\win_extracted')
import vowel_paper as vp     # noqa: E402  periphery/central settings, caches, IC trials
import win_paper as wp       # noqa: E402  output stage constants (SAT_K, R_MAX, neurons_per_channel)
import numpy as np           # noqa: E402

OUT_BASE = r'D:\OHSU\cg-simulations\results\psy4k'
TASK = os.environ.get('CGSIM_PSY_TASK', 'am')
N_TOK = int(os.environ.get('CGSIM_PSY_NTOK', '40'))   # noise tokens per value (go and no-go each)
LATENCY = 0.005
SEG = 0.05
D_CRIT = 1.0
GAINS = [float(g) for g in os.environ.get('CGSIM_PSY_GAINS', '1').split(',')]
SEED = int(os.environ.get('CGSIM_PSY_SEED', '0'))
N_JOBS = vp.N_JOBS

VALUES = {'am': np.arange(-39.0, 0.5, 3.0),
          'fm': np.round(2.5 * 2 ** (np.arange(15) / 2), 3),
          'tin60': np.arange(-15.0, 85.0, 3.0),
          'tin30': np.arange(-15.0, 85.0, 3.0)}
LOG_VALUE = {'am': False, 'fm': True, 'tin60': False, 'tin30': False}
TARGET = {'am': -22.0, 'fm': 28.0, 'tin60': 60.0 - 10 * np.log10(20000 - 20) + 22.0}

_cache = {}


def _this():
    import importlib
    return importlib.import_module('psy4k')


def task():
    if 'task' not in _cache:
        from cgsim.stimuli.gonogo4k import SAMNoise, FMTone, ToneInNoise
        _cache['task'] = {'am': lambda: SAMNoise(), 'fm': lambda: FMTone(),
                          'tin60': lambda: ToneInNoise(noise_level=60.0),
                          'tin30': lambda: ToneInNoise(noise_level=30.0)}[TASK]()
    return _cache['task']


def out_dir():
    d = os.path.join(OUT_BASE, f'{TASK}_{task().key}{vp.RUN_TAG}')
    os.makedirs(d, exist_ok=True)
    cfg = os.path.join(d, 'task.json')
    if not os.path.exists(cfg):
        json.dump(task().config(), open(cfg, 'w'), indent=1)
    return d


def stim_id(value, token):
    return f'{TASK}|{"nogo" if value is None else f"{value:g}"}|{int(token)}'


def all_stimuli():
    return [(None, k) for k in range(N_TOK)] + [(float(v), k) for v in VALUES[TASK] for k in range(N_TOK)]


# ----------------------------------------------------------------------------
# Periphery and IC
# ----------------------------------------------------------------------------
def periphery_job(value, token, hearing):
    from cgsim.periphery.cache import PeripheryCache, run_cached
    t, per = task(), vp.periphery()
    h, s = vp.profiles(hearing)
    w = t.stimulus(value, token)
    key = per.cache_key(w, t.fs, h, s)
    cache = PeripheryCache(vp.PCACHE)
    if not cache.has('an', key):
        run_cached(per, w, t.fs, h, cache, s,
                   meta={'task': t.config(), 'value': value, 'token': int(token)})
    return key


def run_periphery(hearing):
    from joblib import Parallel, delayed
    stims = all_stimuli()
    path = os.path.join(out_dir(), f'periphery_keys_{hearing}.json')
    keys = json.load(open(path)) if os.path.exists(path) else {}
    todo = [s for s in stims if stim_id(*s) not in keys]
    print(f'periphery: {len(stims)} stimuli, {len(todo)} to run ({hearing})', flush=True)
    if todo:
        t0 = time.time()
        found = Parallel(n_jobs=N_JOBS, verbose=2, batch_size=1)(
            delayed(_this().periphery_job)(*s, hearing) for s in todo)
        print(f'periphery {(time.time() - t0) / 60:.1f} min', flush=True)
        keys.update({stim_id(*s): k for s, k in zip(todo, found)})
        json.dump(keys, open(path, 'w'), indent=0)
    return {stim_id(*s): keys[stim_id(*s)] for s in stims}


def run_trials(pkeys, hearing):
    from joblib import Parallel, delayed
    t0 = time.time()
    done = Parallel(n_jobs=N_JOBS, verbose=2, batch_size=4)(
        delayed(vp.trial_job)(k, sid, hearing) for sid, k in pkeys.items())
    print(f'IC: {sum(done)} written in {(time.time() - t0) / 60:.1f} min', flush=True)
    json.dump({'ic_stage_key': vp.ic_stage_key(), 'task': task().config(), 'periphery': vp.PERIPHERY,
               'central': vp.CENTRAL, 'an_noise': vp.AN_NOISE, 'n_tok': N_TOK, 'values': VALUES[TASK].tolist()},
              open(os.path.join(out_dir(), f'pipeline{vp._sr_suffix()}.json'), 'w'), indent=1)


# ----------------------------------------------------------------------------
# Output stage, features, observer
# ----------------------------------------------------------------------------
def window_bins(fs, n_time):
    w0, w1 = task().analysis_window()
    w0, w1 = w0 + LATENCY, w1 + LATENCY
    n = max(int(round((w1 - w0) / SEG)), 1)
    centres = (np.arange(n_time) + 0.5) / fs
    edges = np.linspace(w0, w1, n + 1)
    return [np.flatnonzero((centres >= a) & (centres < b)) for a, b in zip(edges[:-1], edges[1:])]


def load_window(pkeys, hearing):
    '''
    {stim id: IC (trial, type, bmf, cf, bin) cropped to the analysis window bins}.
    '''
    fs = vp.CENTRAL['fs_out']
    out, segs = {}, None
    for sid, k in pkeys.items():
        x = vp.load_ic(k, sid, hearing)
        if segs is None:
            segs = window_bins(fs, x.shape[-1])
            lo, hi = segs[0][0], segs[-1][-1] + 1
        out[sid] = np.asarray(x[..., lo:hi], dtype=np.float32)
    rel = [s - lo for s in segs]
    return out, rel


def output_features(ic, segs, nu, g, rng):
    '''
    Segment means (trial, features) of 200 tanh(g IC / K) with Poisson counts of nu neurons per IHC.
    '''
    fs = vp.CENTRAL['fs_out']
    if ic.shape[0] == 1:
        ic = np.broadcast_to(ic, (wp.OUT_TRIALS,) + ic.shape[1:])
    k = np.array([wp.SAT_K[t] for t in vp.CENTRAL['cell_types']], dtype=np.float32).reshape((-1, 1, 1, 1))
    rate = (wp.R_MAX / fs) * np.tanh(np.maximum(ic, 0) * np.float32(g) / k)
    if np.isinf(nu):
        x = rate
    else:
        x = rng.poisson(rate * wp.neurons_per_channel(nu, ic.ndim)).astype(np.float32)
    f = np.stack([x[..., s].mean(-1) for s in segs], axis=-1)
    return f.reshape(f.shape[0], -1)


def dprime(go, nogo):
    '''
    Two-fold diagonal-LDA d' between go and no-go feature sets {token: (trial, n)}.
    '''
    ds = []
    for fold in (0, 1):
        tr = [k for k in range(N_TOK) if k % 2 != fold]
        te = [k for k in range(N_TOK) if k % 2 == fold]
        g_tr, n_tr = np.concatenate([go[k] for k in tr]), np.concatenate([nogo[k] for k in tr])
        var = 0.5 * (g_tr.var(0) + n_tr.var(0))
        var = np.maximum(var, 1e-6 * max(var.max(), 1e-12))
        w = (g_tr.mean(0) - n_tr.mean(0)) / var
        pg = np.concatenate([go[k] for k in te]) @ w
        pn = np.concatenate([nogo[k] for k in te]) @ w
        ds.append((pg.mean() - pn.mean()) / np.sqrt(0.5 * (pg.var() + pn.var()) + 1e-30))
    return float(np.mean(ds))


def threshold(values, d):
    '''
    First crossing of D_CRIT, interpolated (log values where LOG_VALUE); None if never reached.
    '''
    x = np.log(values) if LOG_VALUE[TASK] else np.asarray(values, float)
    d = np.asarray(d)
    above = np.flatnonzero(d >= D_CRIT)
    if not above.size:
        return None
    i = above[0]
    if i == 0:
        return float(values[0])
    t = x[i - 1] + (D_CRIT - d[i - 1]) / (d[i] - d[i - 1]) * (x[i] - x[i - 1])
    return float(np.exp(t) if LOG_VALUE[TASK] else t)


def evaluate(hearing, nus, gains):
    '''
    d' at every value and threshold, for each nu x g. Returns a list of result dicts.
    '''
    pkeys = json.load(open(os.path.join(out_dir(), f'periphery_keys_{hearing}.json')))
    t0 = time.time()
    ics, segs = load_window(pkeys, hearing)
    print(f'loaded {len(ics)} IC sets in {time.time() - t0:.0f} s', flush=True)
    vals = VALUES[TASK]
    res = []
    for nu in nus:
        for g in gains:
            rng = np.random.default_rng([SEED, 7, int(1e6 * (0 if np.isinf(nu) else nu)), int(100 * g)])
            nogo = {k: output_features(ics[stim_id(None, k)], segs, nu, g, rng) for k in range(N_TOK)}
            d = []
            for v in vals:
                go = {k: output_features(ics[stim_id(float(v), k)], segs, nu, g, rng) for k in range(N_TOK)}
                d.append(dprime(go, nogo))
            thr = threshold(vals, d)
            res.append({'task': TASK, 'hearing': hearing, 'S': vp.IC_S, 'an_noise': vp.AN_NOISE, 'nu': nu,
                        'g': g, 'values': vals.tolist(), 'dprime': d, 'threshold': thr})
            print(f'{TASK} {hearing} S {vp.IC_S:g} nu {nu:g} g {g:g}: threshold '
                  f'{"none" if thr is None else f"{thr:.2f}"}  ({time.time() - t0:.0f} s)', flush=True)
    return res


def tag():
    return vp._sr_suffix() + ('' if N_TOK == 10 else f'_tok{N_TOK}') + ('' if SEED == 0 else f'_seed{SEED}')


def save(res, name):
    path = os.path.join(out_dir(), f'{name}_{res[0]["hearing"]}{tag()}.json')
    old = json.load(open(path)) if os.path.exists(path) else []
    keep = {(r['nu'], r['g']) for r in res}
    old = [r for r in old if (r['nu'], r['g']) not in keep]
    json.dump(old + res, open(path, 'w'), indent=0)
    return path


def fit(hearing, nus):
    res = evaluate(hearing, nus, [1.0])
    save(res, 'dprime')
    nu = np.array([r['nu'] for r in res])
    thr = np.array([np.nan if r['threshold'] is None else r['threshold'] for r in res])
    ok = np.isfinite(thr) & np.isfinite(nu)
    target = TARGET[TASK]
    y = np.log(thr[ok]) if LOG_VALUE[TASK] else thr[ok]
    yt = np.log(target) if LOG_VALUE[TASK] else target
    x = np.log(nu[ok])
    o = np.argsort(y)
    est = float(np.exp(np.interp(yt, y[o], x[o]))) if ok.sum() >= 2 and y.min() <= yt <= y.max() else None
    out = {'task': TASK, 'hearing': hearing, 'S': vp.IC_S, 'target': target, 'nus': nu.tolist(),
           'thresholds': [None if not np.isfinite(t) else float(t) for t in thr], 'nu_at_target': est}
    json.dump(out, open(os.path.join(out_dir(), f'nu_fit_{hearing}{tag()}.json'), 'w'), indent=1)
    print(f'{TASK}: nu at target {target:.2f}: {est}', flush=True)
    return out


if __name__ == '__main__':
    flags = {'--S': 'CGSIM_IC_S', '--an-noise': 'CGSIM_AN_NOISE', '--jobs': 'CGSIM_N_JOBS',
             '--gains': 'CGSIM_PSY_GAINS', '--seed': 'CGSIM_PSY_SEED', '--task': 'CGSIM_PSY_TASK',
             '--ntok': 'CGSIM_PSY_NTOK'}
    args = []
    for a in sys.argv[1:]:
        k, _, v = a.partition('=')
        if k in flags:
            os.environ[flags[k]] = v
        else:
            args.append(a)
    cmd = args[0]
    if len(args) > 1 and args[1] in VALUES:
        os.environ['CGSIM_PSY_TASK'] = args.pop(1)
    if os.environ.get('_PSY4K_CHILD') != '1':
        # re-exec so module-level settings (vowel_paper, win_paper, this file) see the env
        import subprocess
        os.environ['_PSY4K_CHILD'] = '1'
        raise SystemExit(subprocess.call([sys.executable, '-I', os.path.abspath(__file__)] + args))
    hearing = args[1] if len(args) > 1 else 'NH'
    print(f'{TASK}: {task().config()}; S {vp.IC_S:g}; AN noise {vp.AN_NOISE}; jobs {N_JOBS}', flush=True)
    if cmd == 'tokens':
        run_trials(run_periphery(hearing), hearing)
    elif cmd == 'dprime':
        nus = [float(x) for x in args[2].split(',')]
        print('saved', save(evaluate(hearing, nus, GAINS), 'dprime'), flush=True)
    elif cmd == 'fit':
        fit(hearing, [float(x) for x in args[2].split(',')])
    else:
        raise SystemExit(f'unknown command {cmd}')
