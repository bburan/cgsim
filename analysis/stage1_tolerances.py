'''
Refine the stage-1 level checks (stage1_stimuli.py) after the first run:

1. Exact expected levels for each token. The nominal expectation assumes the
   ripple averages out, i.e. a target-band power factor of 1 + m^2/2. With
   0.5 c/o (half a cycle across the octave) or 4 Hz (two cycles in the
   window) the drawn ripple phase phi shifts it. F = mean over the target
   tones and the 40-460 ms plateau of a(x, t)^2, computed from the formula
   (no cross terms between tones), replaces it:
       level    = 86 + rove + 10 log10(p_t F + 1 - p_t)
       band     = 15 + 10 log10(F)
2. Bias test over tokens. A frozen random-phase token has a random
   short-term level (the tones beat; more for narrow bands and for modulated
   tokens), so one token cannot separate a generation error from that
   variability. For every condition, N_TGT independent target tokens (and
   N_TOK reference tokens per carrier) give the mean and SD of
   (measured - exact expected) level and band difference. Graded check:
   |mean| < 3 SE (floor 0.05 dB). Token 0 is shown against mean +/- 3 SD.
3. Depth-scaling tolerance: carrier-by-ripple cross terms in the spectrogram
   scale with m and are not removed by subtracting the m = 0 projection, so
   the 0 to -18 dB comparison carries estimation noise; the tolerance is 1.5 dB.

Updates stim/index.json and the checks of every stim/t_*.json in place.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage1_stimuli as s1
import numpy as np

N_TOK = 32
N_TGT = 8
DEPTH_TOL = 1.5
P_T = 1.0 / (1 + 10 ** (-15 / 10) * 3)


def env_power(task, m, token, role):
    comp = task.components()
    x = comp['x'][comp['band'] == 0]
    t = np.arange(int(s1.PLATEAU[0] * task.fs), int(s1.PLATEAU[1] * task.fs), 10) / task.fs
    if m == 0:
        return 1.0
    phi = task.ripple_start_phase(token, role)
    a = 1 + m * np.sin(2 * np.pi * (task.mod_rate * t[None, :] - task.ripple_sign() * task.ripple_density * x[:, None]) + phi)
    return float(np.mean(a ** 2))


def _unused_tol_job(kw, fc):
    task = s1.make_task(kw, fc, 4, 2, 'up')
    dl, db = [], []
    for tok in range(1000, 1000 + N_TOK):
        w = task.reference(tok)
        _, rove = task.tone_phases(tok, 'reference')
        dl.append(s1.level_db(w, task.fs) - (task.level + rove))
        db.append(s1.band_diff(w, task) - 15.0)
    return fc, {'level_sd': float(np.std(dl, ddof=1)), 'band_sd': float(np.std(db, ddof=1)),
                'level_mean': float(np.mean(dl)), 'band_mean': float(np.mean(db))}


def token_dev(task, tok, role):
    w = task.target(0.0, tok) if role == 'target' else task.reference(tok)
    _, rove = task.tone_phases(tok, role)
    F = env_power(task, 1.0, tok, 'target') if role == 'target' else 1.0
    lv = s1.level_db(w, task.fs) - (task.level + rove + 10 * np.log10(P_T * F + 1 - P_T))
    bd = s1.band_diff(w, task) - (15 + 10 * np.log10(F))
    return lv, bd


def stats(devs):
    d = np.asarray(devs)
    n = len(d)
    m, sd = d.mean(0), d.std(0, ddof=1)
    return {'n': n, 'level_mean': float(m[0]), 'level_sd': float(sd[0]), 'band_mean': float(m[1]), 'band_sd': float(sd[1])}


def cond_job(kw, key):
    if key.startswith('ref_'):
        fc = int(key[6:])
        task = s1.make_task(kw, fc, 4, 2, 'up')
        return key, stats([token_dev(task, t, 'reference') for t in range(1000, 1000 + N_TOK)])
    _, sfc, sr, sd, di = key.split('_')
    task = s1.make_task(kw, int(sfc[2:]), float(sr[1:]), float(sd[1:]), di)
    return key, stats([token_dev(task, t, 'target') for t in range(1000, 1000 + N_TGT)])


def graded_levels(c):
    T = c['token_stats']
    se = lambda sd: max(0.05, 3 * sd / np.sqrt(T['n']))
    return abs(T['level_mean']) < se(T['level_sd']), abs(T['band_mean']) < se(T['band_sd'])


def main():
    from joblib import Parallel, delayed
    kw, _ = s1.base_kwargs()
    ip = os.path.join(s1.OUT, 'index.json')
    index = json.load(open(ip))
    keys = list(index['checks'])
    res = dict(Parallel(n_jobs=16, verbose=5)(delayed(cond_job)(kw, k) for k in keys))
    index.pop('tolerance', None)
    index['depth_tol'] = DEPTH_TOL
    index['n_tokens'] = {'target': N_TGT, 'reference': N_TOK}
    for key, c in index['checks'].items():
        if key.startswith('t_'):
            _, sfc, sr, sd, di = key.split('_')
            task = s1.make_task(kw, int(sfc[2:]), float(sr[1:]), float(sd[1:]), di)
            F = env_power(task, 1.0, s1.TOKEN, 'target')
            c['env_power_factor'] = round(F, 4)
            c['level_expected_db'] = round(task.level + c['rove_db'] + 10 * np.log10(P_T * F + 1 - P_T), 2)
            c['band_diff_expected_db'] = round(15 + 10 * np.log10(F), 2)
            c['depth_tol'] = DEPTH_TOL
        c.pop('level_tol', None)
        c.pop('band_tol', None)
        c['token_stats'] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[key].items()}
        fp = os.path.join(s1.OUT, key + '.json')
        d = json.load(open(fp))
        d['checks'] = c
        with open(fp, 'w') as fh:
            json.dump(d, fh, separators=(',', ':'))
    with open(ip, 'w') as fh:
        json.dump(index, fh, separators=(',', ':'))
    bad = []
    for key, c in index['checks'].items():
        ok = list(graded_levels(c))
        if key.startswith('t_'):
            dep = max(abs(x['rel_db'] - x['ideal_rel_db']) for x in c['depth'] if x['depth'] >= -18)
            ok += [c['resynth_plateau_rel'] < 1e-9, c['ripple_amp'] > 2 * c['ripple_amp_other_dir'],
                   abs(c['ripple_phase_error_deg']) < 20, dep < DEPTH_TOL]
        if not all(ok):
            bad.append((key, ok, c['token_stats']))
    lm = [c['token_stats']['level_mean'] for c in index['checks'].values()]
    bm = [c['token_stats']['band_mean'] for c in index['checks'].values()]
    print('mean level bias over conditions', round(float(np.mean(lm)), 3), 'band', round(float(np.mean(bm)), 3))
    print(len(bad), 'failing')
    for b in bad:
        print(b)


if __name__ == '__main__':
    main()
