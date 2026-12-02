'''
Results summary for the overview page (artifacts/stm_pipeline/results.json):
bootstrap CIs of the calibrated STM predictions, CF pooling (3 vs 1), the
D/HH-specific central-change analysis, click EP amplitudes vs S and the
homeostatic tables, and the earlier P3 / P7 threshold tables.

The rate_place readout (mean rate per channel over the whole token) is
excluded: time-averaging removes the 4-Hz modulation, so it cannot detect a
moving ripple except through mean-power side effects.
'''
import ast
import json
import os

import numpy as np
import pandas as pd

R = r'D:\OHSU\cg-simulations\results'
STM = os.path.join(R, 'stm_paper')
CLK = os.path.join(R, 'click_ep')
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts', 'stm_pipeline',
                   'results.json')
DENS = [0.5, 1.0, 2.0, 4.0]
EXCLUDE = 'rate_place'
TARGET_NH = [-11.5, -11.5, -10.4, -7.8]
TARGET_DHH = [-14.0, -12.0, -8.8, -4.8]


def r(x, d=2):
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return [r(v, d) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, d)


def bootstrap():
    out = {}
    for fn, key in [('final_energy_full_per_value_sigma970.3.csv', 'energy_full|per_value')]:
        df = pd.read_csv(os.path.join(STM, fn))
        df = df[df.paradigm == '2afc']
        byS = {}
        for S, x in df.groupby('S'):
            rec = {}
            for h, y in x.groupby('hearing'):
                thr, se = [], []
                for d in DENS:
                    z = y[y.density == d]
                    thr.append(z.threshold.mean() if len(z) == 2 and z.threshold.notna().all() else np.nan)
                    se.append(np.sqrt((z.boot_se ** 2).sum()) / 2)
                rec[h] = {'thr': r(thr), 'ci': r(1.96 * np.array(se))}
            rec['diff'] = r(np.array(rec['mehraei_hi']['thr'], float) - np.array(rec['NH']['thr'], float), 2)
            rec['diff_ci'] = r(1.96 * np.sqrt((np.array(rec['NH']['ci'], float) / 1.96) ** 2 +
                                              (np.array(rec['mehraei_hi']['ci'], float) / 1.96) ** 2))
            byS[f'{S:g}'] = rec
        out[key] = {'sigma': 970.3, 'byS': byS, 'S_cal': 0.75 if key.startswith('energy') else 1.1}
    return out


def calibrated(grid_csv, cal_csv):
    g = pd.read_csv(os.path.join(STM, grid_csv))
    g = g[g.paradigm == '2afc']
    cal = pd.read_csv(os.path.join(STM, cal_csv))
    rows = []
    for (ro, tp), c in cal.groupby(['readout', 'template']):
        if ro == EXCLUDE:
            continue
        b = c.loc[c.rms_err.idxmin()]
        x = g[(g.readout == ro) & (g.template == tp) & (g.S == b.S) & np.isclose(g.sigma, b.sigma)]
        th = {h: [x[(x.hearing == h) & (x.density == d)].threshold.mean() for d in DENS]
              for h in ('NH', 'mehraei_hi')}
        diff = np.array(th['mehraei_hi']) - np.array(th['NH'])
        ok = np.isfinite(diff)
        slope = np.polyfit(np.log2(np.array(DENS)[ok]), diff[ok], 1)[0] if ok.sum() > 1 else np.nan
        rows.append({'fit': f'{ro}|{tp}', 'S': float(b.S), 'sigma': r(b.sigma, 1), 'rms_NH': r(b.rms_err),
                     'nh': r(th['NH'], 1), 'dhh': r(th['mehraei_hi'], 1), 'slope': r(slope)})
    return rows


def dhh_central():
    df = pd.read_csv(os.path.join(STM, 'dhh_central.csv'))
    lst = lambda s: r([np.nan if v is None else float(v) for v in ast.literal_eval(s.replace('np.float64', '').replace('nan', 'None'))], 1) if isinstance(s, str) else None
    rows = []
    for _, x in df.iterrows():
        if x.readout == EXCLUDE:
            continue
        row = {'fit': f'{x.readout}|{x.template}', 'S0': float(x.S0), 'sigma0': r(x.sigma0, 1),
               'nh_model': lst(x.nh_model), 'dhh_pred': lst(x.dhh_pred),
               'rms_vs_nh': r(x.rms_dhh_vs_nh_at_cal), 'rms_vs_data': r(x.rms_dhh_vs_data_at_cal)}
        for goal in ('restore', 'explain'):
            for v in ('S+g', 'S', 'g'):
                row[f'{goal}_{v}'] = {'rms': r(x[f'{goal}_{v}_rms']), 'S': r(x[f'{goal}_{v}_S']),
                                      'g': r(x[f'{goal}_{v}_g']), 'thr': lst(x[f'{goal}_{v}_thr'])}
        for v in ('S', 'g'):
            row[f'homeo_{v}'] = {'val': r(x[f'homeo_{v}'], 2), 'thr': lst(x[f'homeo_{v}_thr']),
                                 'rms_vs_nh': r(x[f'homeo_{v}_rms_vs_nh']), 'rms_vs_data': r(x[f'homeo_{v}_rms_vs_data'])}
        rows.append(row)
    return rows


def dhh_sg():
    '''D/HH thresholds as S is lowered (g = 1) and as g is raised (S = S0), per readout.
    g is a gain on the IC output before the fixed post-IC noise sigma0, i.e. noise sigma0 / g.'''
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stm_paper_eval as ev
    t = ev.two_afc(pd.read_csv(os.path.join(STM, 'grid_thresholds.csv')))
    cal = pd.read_csv(os.path.join(STM, 'calibration.csv'))
    out = []
    for (ro, tm), c in cal.groupby(['readout', 'template'], sort=False):
        if ro == EXCLUDE:
            continue
        S0, s0 = float(c.iloc[0].S), float(c.iloc[0].sigma)
        x = t[(t.readout == ro) & (t.template == tm)]
        G = {h: x[x.hearing == h].pivot_table(index=['S', 'sigma'], columns='density', values='threshold')[DENS]
             for h in ('NH', 'mehraei_hi')}
        D = G['mehraei_hi']
        sigs = np.array(sorted(set(D.index.get_level_values(1))))
        a = D.xs(s0, level='sigma').sort_index()
        b = D.xs(S0, level='S').sort_index(ascending=False)
        b = b[b.index > 0]
        gs = s0 / b.index.values
        keep = (gs >= 0.3) & (gs <= 20)

        def at(S, g):
            s = sigs[np.argmin(np.abs(np.log(np.maximum(sigs, 1e-9)) - np.log(s0 / g)))]
            return D.loc[(S, s)].values
        base = at(S0, 1.0)
        combos = [(Sx, gx) for Sx in (0.75, 0.9, 1.0) for gx in (1.0, 1.77, 3.14) if Sx <= S0]
        out.append({'fit': f'{ro}|{tm}', 'S0': S0, 'sigma0': r(s0, 1),
                    'nh': r(G['NH'].loc[(S0, s0)].values, 1), 'base': r(base, 1),
                    'S': [float(v) for v in a.index], 'byS': [r(a[d].values, 1) for d in DENS],
                    'g': r(gs[keep], 2), 'byG': [r(b[d].values[keep], 1) for d in DENS],
                    'combo': [{'S': Sx, 'g': gx, 'delta': r(at(Sx, gx) - base, 1)} for Sx, gx in combos]})
    return out


def click():
    pk = pd.read_csv(os.path.join(CLK, 'peaks.csv'))
    ho = pd.read_csv(os.path.join(CLK, 'homeostatic.csv'))
    act = pd.read_csv(os.path.join(CLK, 'ic_activity.csv'))
    meas = ['I_uV', 'V_uV', 'NaPa_uV', 'N1P2_uV']
    out = {'curves': [], 'homeo': [], 'activity': []}
    for (p, h, s, lv), x in pk.groupby(['periphery', 'hearing', 'synaptogram', 'level']):
        nh = pk[(pk.periphery == p) & (pk.hearing == 'NH') & (pk.synaptogram == 'intact') & (pk.level == lv) &
                (pk.S == 1.5)].iloc[0]
        x = x.sort_values('S')
        rec = {'periphery': p, 'hearing': h, 'synaptogram': s, 'level': lv, 'S': x.S.tolist()}
        for m in meas:
            rec[m] = r(100 * x[m] / nh[m], 1)
        rec['VI'] = r(x.V_uV / x.I_uV, 2)
        out['curves'].append(rec)
    for _, x in ho.iterrows():
        nh = pk[(pk.periphery == x.periphery) & (pk.hearing == 'NH') & (pk.synaptogram == 'intact') &
                (pk.level == x.level) & (pk.S == 1.5)].iloc[0]
        out['homeo'].append({'periphery': x.periphery, 'hearing': x.hearing, 'synaptogram': x.synaptogram,
                             'level': x.level, 'rule': x.rule, 'S_h': r(x.S_h), 'flag': x.flag,
                             'act': r(x.activity_at_Sref_pct_NH, 0),
                             **{m: r(100 * x[m] / nh[m], 0) for m in meas}})
    return out


def main():
    data = {'density': DENS, 'target_nh': TARGET_NH, 'target_dhh': TARGET_DHH,
            'bootstrap': bootstrap(),
            'pool': {'pool3': calibrated('grid_thresholds.csv', 'calibration.csv'),
                     'pool1': calibrated('grid_thresholds_pool1.csv', 'calibration_pool1.csv')},
            'dhh_central': dhh_central(), 'dhh_sg': dhh_sg(), 'click': click()}
    with open(OUT, 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))
    print('wrote', os.path.getsize(OUT) // 1024, 'KB')
    b = data['bootstrap']['energy_full|per_value']['byS']['0.75']
    print('energy S0.75 diff', b['diff'], '+/-', b['diff_ci'])
    for k in ('pool3', 'pool1'):
        for x in data['pool'][k]:
            print(k, x['fit'], x['S'], x['sigma'], x['rms_NH'], x['nh'], x['slope'])
    for x in data['click']['homeo']:
        if x['rule'] == 'spont':
            print(x)


if __name__ == '__main__':
    main()
