'''
Steps 1-3 analysis: thresholds for NH and hearing-loss conditions at every
S, with post-IC noise fixed at a calibrated sigma (feature-level noise, see
p4_noise_calibration). Calibrations:
    B (primary): S_NH = 1.25, sigma = 330  (AM matched to -20 dB)
    A (check):   S_NH = 1.5,  sigma = 22   (STM mean matched to -10.4 dB)
Also reports the homeostatic S: the S at which each condition's mean IC
output to the reference (noise-free, analysis window) equals NH at S_NH.
'''
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trialgen as tg
import p3_inhibition_sweep as p3
import p4_noise_calibration as p4
import p6_hearing_loss as p6
import numpy as np
import pandas as pd

OUT = r'D:\OHSU\cg-simulations\results\p7_analysis'
CALIB = {'B': (1.25, 330.0), 'A': (1.5, 22.0)}
TRAIN = 200


def nh_trials():
    D = p4.load_trials()
    ext = tg.load(os.path.join(p3.OUT, 'p5_nh_ext_trials.pkl'))
    for name in D:
        D[name].update(ext[name])
    return D


def all_conditions():
    yield 'NH', 'intact', nh_trials(), tg.conditions('NH', 'intact', values=p6.VALUES)
    for h, s in p6.PROFILES:
        path = os.path.join(p6.OUT, f'trials_{h}_{s}.pkl')
        if os.path.exists(path):
            yield h, s, tg.load(path), tg.conditions(h, s, values=p6.VALUES,
                                                     cache=None if h == 'NH' else tg.HL_CACHE)
        else:
            print('missing', path, flush=True)


def mean_output(D):
    '''Mean noise-free reference output per S and condition (task).'''
    nS = len(p3.S_LIST)
    return {name: [float(b.mean()) for b in np.split(d[('reference', None)][2], nS)] for name, d in D.items()}


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows, outs = [], []
    for h, s, D, conds in all_conditions():
        for name, m in mean_output(D).items():
            outs += [{'hearing': h, 'synaptogram': s, 'condition': name, 'S': S, 'mean_ref_output': v}
                     for S, v in zip(p3.S_LIST, m)]
        sigmas = sorted({sig for _, sig in CALIB.values()})
        thr = p4.evaluate(D, sigmas, ('expected_max', 'per_value'), n_boot=200, train=TRAIN, conds=conds)
        thr['hearing'] = h; thr['synaptogram'] = s
        rows.append(thr)
        print(f'{h}/{s} evaluated', flush=True)
    thr = pd.concat(rows); thr.to_csv(os.path.join(OUT, 'p7_thresholds.csv'), index=False)
    mo = pd.DataFrame(outs); mo.to_csv(os.path.join(OUT, 'p7_mean_output.csv'), index=False)

    t = thr[thr.paradigm == '3afc']
    for cal, (S0, sig) in CALIB.items():
        x = t[t.sigma == sig]
        print(f'\n=== Calibration {cal}: S_NH={S0}, sigma={sig} ===', flush=True)
        print(x.pivot_table(index=['template', 'condition', 'hearing', 'synaptogram'], columns='S',
                            values='threshold').round(1).to_string(), flush=True)
        # homeostatic S: mean reference output restored to NH at S0
        for (cond, h, s), m in mo.groupby(['condition', 'hearing', 'synaptogram']):
            nh = mo[(mo.condition == cond) & (mo.hearing == 'NH') & (mo.synaptogram == 'intact') & (mo.S == S0)].mean_ref_output.iloc[0]
            m = m.sort_values('S')
            Sh = float(np.interp(nh, m.mean_ref_output.values[::-1], m.S.values[::-1])) \
                if m.mean_ref_output.min() <= nh <= m.mean_ref_output.max() else np.nan
            print(f'  {cond:9s} {h}/{s}: homeostatic S = {Sh:.3f}', flush=True)
