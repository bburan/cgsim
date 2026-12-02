'''
Data for the click evoked-potential page (artifacts/click_ep/data.json):
cropped waveforms per condition and S (plus waveforms interpolated at the
homeostatic S), peak measures, homeostatic table and IC activity.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import click_ep as ce
import p3_inhibition_sweep as p3
import numpy as np
import pandas as pd

PAGE = os.path.join(p3.ROOT, 'artifacts', 'click_ep')
# group: (decimation used in waveforms.npz, extra decimation, crop start s, crop end s) re click
CROP = {'abr': (1, 2, -0.001, 0.012), 'mlr': (10, 1, -0.01, 0.08), 'llr': (40, 1, -0.05, 0.5)}


def rnd(x, d=4):
    return [round(float(v), d) for v in x]


def main():
    W = np.load(os.path.join(ce.OUT, 'waveforms.npz'))
    peaks = pd.read_csv(os.path.join(ce.OUT, 'peaks.csv'))
    homeo = pd.read_csv(os.path.join(ce.OUT, 'homeostatic.csv'))
    act = pd.read_csv(os.path.join(ce.OUT, 'ic_activity.csv'))
    fs = float(W['fs'])
    conds = sorted({tuple(k.split('|')[:4]) for k in W.files if '|' in k})
    waves, axes = {}, {}
    for grp, (dec0, dec1, t0, t1) in CROP.items():
        f = fs / dec0 / dec1
        i0 = int(round((ce.ONSET + t0) * fs / dec0))
        i1 = int(round((ce.ONSET + t1) * fs / dec0))
        axes[grp] = {'t0': t0, 'dt': 1 / f, 'n': len(range(i0, i1, dec1))}
        for p, h, s, lv in conds:
            for S in p3.S_LIST:
                x = W[f'{p}|{h}|{s}|{lv}|{S:g}|{grp}'][i0:i1:dec1]
                waves[f'{p}|{h}|{s}|{lv}|{S:g}|{grp}'] = rnd(x)
            # homeostatic: linear interpolation between neighbouring S traces
            for rule in ('spont', 'evoked'):
                r = homeo[(homeo.periphery == p) & (homeo.hearing == h) & (homeo.synaptogram == s) &
                          (homeo.level == float(lv)) & (homeo.rule == rule)].iloc[0]
                Ss = sorted(p3.S_LIST)
                j = int(np.clip(np.searchsorted(Ss, r.S_h) - 1, 0, len(Ss) - 2))
                a, b = Ss[j], Ss[j + 1]
                u = (r.S_h - a) / (b - a)
                xa = np.asarray(W[f'{p}|{h}|{s}|{lv}|{a:g}|{grp}'][i0:i1:dec1])
                xb = np.asarray(W[f'{p}|{h}|{s}|{lv}|{b:g}|{grp}'][i0:i1:dec1])
                waves[f'{p}|{h}|{s}|{lv}|h_{rule}|{grp}'] = rnd((1 - u) * xa + u * xb)
    cfg = {p: json.load(open(os.path.join(ce.OUT, f'evoked_config_{p}.json'))) for p in ce.PERIPHERIES}
    data = {
        'S_list': p3.S_LIST, 'levels': ce.LEVELS, 'S_ref': ce.S_REF, 'axes': axes, 'waves': waves,
        'conditions': {p: [list(c) for c in v['grid']] for p, v in ce.PERIPHERIES.items()},
        'peaks': json.loads(peaks.round(4).to_json(orient='records')),
        'homeostatic': json.loads(homeo.round(4).to_json(orient='records')),
        'activity': json.loads(act.round(3).to_json(orient='records')),
        'evoked_config': {p: {k: cfg[p][k] for k in ('abr', 'mlr', 'llr', 'ic_latency', 'bands')} for p in cfg},
        'n_trials': 2 * ce.N_TRIALS,
    }
    os.makedirs(PAGE, exist_ok=True)
    with open(os.path.join(PAGE, 'data.json'), 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))
    print('wrote', os.path.getsize(os.path.join(PAGE, 'data.json')) // 1024, 'KB')


if __name__ == '__main__':
    main()
