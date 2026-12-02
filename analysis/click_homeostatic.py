'''
Homeostatic central state for the click-evoked potentials (click_ep.py).

For every hearing condition and level, find the IC inhibition strength S_h
(within the simulated 0.5-1.5) that restores the normal-hearing IC activity
of the same periphery and level at S_REF:
  spont   mean IC output (all BMFs, CFs) in the pre-click baseline
  evoked  RMS deviation of the IC output from baseline 0-100 ms after the
          click (a signed mean is not usable: BE cells dip below baseline
          after the onset)
Then interpolate the EP peak measures (peaks.csv) linearly in S at S_h.
S_h outside the simulated range is clipped and flagged.

Writes OUT/homeostatic.csv and OUT/ic_activity.csv.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import click_ep as ce
import p3_inhibition_sweep as p3
import numpy as np
import pandas as pd

MEASURES = ['I_uV', 'III_uV', 'V_uV', 'V_lat_ms', 'Na_uV', 'Pa_uV', 'NaPa_uV', 'Pa_lat_ms',
            'P1_uV', 'N1_uV', 'P2_uV', 'N1P2_uV', 'N1_lat_ms']


def ic_activity():
    idx = json.load(open(os.path.join(ce.OUT, 'trial_index.json')))
    groups = {}
    for r in idx:
        groups.setdefault((r['periphery'], r['hearing'], r['synaptogram'], r['level']), []).append(r)
    rows = []
    for (p, h, s, lv), rs in groups.items():
        specs = [json.load(open(os.path.join(ce.TRIAL_CACHE, r['trialset'], 'trialset.json'))) for r in rs]
        ic = np.mean([ce.load_means(sp)['ic'][0] for sp in specs], axis=0)      # (S, bmf, cf, t)
        fs = ce.FS_C
        n0 = int(round(ce.ONSET * fs))
        tot = ic.sum(axis=(1, 2))                                               # (S, t) summed over BMF, CF
        base = tot[:, int(0.005 * fs):n0 - int(0.005 * fs)].mean(-1)
        ev = np.sqrt(((tot[:, n0:n0 + int(0.1 * fs)] - base[:, None]) ** 2).mean(-1))
        n_ch = ic.shape[1] * ic.shape[2]
        for i, S in enumerate(p3.S_LIST):
            rows.append({'periphery': p, 'hearing': h, 'synaptogram': s, 'level': lv, 'S': S,
                         'spont': base[i] / n_ch, 'evoked': ev[i] / n_ch})
    return pd.DataFrame(rows)


def solve_S(act, target):
    '''S at which the activity curve (vs S) equals target; activity falls as S rises.'''
    a = act.sort_values('S')
    S, y = a.S.values, a.iloc[:, -1].values
    if target > y.max() * 1.01:
        return S.min(), 'clipped_low'          # needs S below the simulated range
    if target < y.min() * 0.99:
        return S.max(), 'clipped_high'         # needs S above the simulated range
    target = min(max(target, y.min()), y.max())
    order = np.argsort(y)
    return float(np.interp(target, y[order], S[order])), 'ok'


def main():
    act = ic_activity()
    act.to_csv(os.path.join(ce.OUT, 'ic_activity.csv'), index=False)
    peaks = pd.read_csv(os.path.join(ce.OUT, 'peaks.csv'))
    rows = []
    for (p, h, s, lv), x in act.groupby(['periphery', 'hearing', 'synaptogram', 'level']):
        ref = act[(act.periphery == p) & (act.hearing == 'NH') & (act.synaptogram == 'intact') &
                  (act.level == lv) & (act.S == ce.S_REF)].iloc[0]
        pk = peaks[(peaks.periphery == p) & (peaks.hearing == h) & (peaks.synaptogram == s) &
                   (peaks.level == lv)].sort_values('S')
        for rule in ('spont', 'evoked'):
            S_h, flag = solve_S(x[['S', rule]], ref[rule])
            row = {'periphery': p, 'hearing': h, 'synaptogram': s, 'level': lv, 'rule': rule,
                   'S_h': S_h, 'flag': flag,
                   'activity_at_Sref_pct_NH': 100 * float(x[x.S == ce.S_REF][rule].iloc[0]) / ref[rule]}
            for m in MEASURES:
                row[m] = float(np.interp(S_h, pk.S.values, pk[m].values))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ce.OUT, 'homeostatic.csv'), index=False)
    pd.set_option('display.width', 220)
    nh = peaks[(peaks.hearing == 'NH') & (peaks.synaptogram == 'intact') & (peaks.S == ce.S_REF)]
    out = df.merge(nh[['periphery', 'level', 'I_uV', 'V_uV', 'NaPa_uV', 'N1P2_uV']], on=['periphery', 'level'],
                   suffixes=('', '_NH'))
    for m in ('I_uV', 'V_uV', 'NaPa_uV', 'N1P2_uV'):
        out[m.replace('_uV', '%NH')] = (100 * out[m] / out[m + '_NH']).round(0)
    print(out[['periphery', 'hearing', 'synaptogram', 'level', 'rule', 'activity_at_Sref_pct_NH', 'S_h', 'flag',
               'I%NH', 'V%NH', 'NaPa%NH', 'N1P2%NH']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
