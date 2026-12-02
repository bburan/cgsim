'''
Step 3: can a central change selected for D/HH restore or explain the D/HH
STM thresholds? NH keeps its calibrated (S0, sigma0); D/HH may take its own
inhibition strength S and central gain g. A gain g on the IC output before a
fixed post-IC noise sigma0 is equivalent to noise sigma0 / g, so the S x sigma
grid covers (S, g) exactly at the grid points: g = sigma0 / sigma.

For each readout / template:
  restore  argmin over (S, g) of RMS(D/HH model - NH model at (S0, sigma0))
  explain  argmin over (S, g) of RMS(D/HH model - Mehraei D/HH data)
  each also with S only (g = 1) and g only (S = S0).
  homeostatic  S_h (g = 1) and g_h (S = S0) restoring the NH mean IC output
               to the reference stimulus (noise-free, all channels, all bins).

Usage: python stm_dhh_central.py [hearing]   (D/HH profile, default mehraei_hi)
Writes OUT/dhh_central.csv (mehraei_hi) or OUT/dhh_central_<hearing>.csv and
prints a summary. The 'explain' fits always use the Mehraei D/HH data.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stm_paper as sp
import stm_paper_eval as ev
import p3_inhibition_sweep as p3
import numpy as np
import pandas as pd

DENS = [0.5, 1.0, 2.0, 4.0]


def mean_ref_output():
    '''Mean noise-free IC output to the reference, per hearing and S (all BMFs, CFs, bins, tokens).'''
    idx = ev.index()
    out = {}
    for name, classes in idx['index'].items():
        h = name.rsplit('_', 2)[0]           # condition name: <hearing>_<density>_<direction>
        if h in out:
            continue
        ic_key = idx['stage_keys'][name]['ic']
        e = np.stack([np.asarray(ev.load_binned(k, ic_key))[0] for k in classes['reference']['expected']])
        out[h] = e.mean(axis=(0, 2, 3, 4))       # (S,)
    return out


def rms(a, b):
    d = np.asarray(a) - np.asarray(b)
    return float(np.sqrt(np.mean(d ** 2))) if np.isfinite(d).all() else np.inf


def main(dhh='mehraei_hi'):
    thr = pd.read_csv(os.path.join(sp.OUT, f'grid_thresholds{ev.SUFFIX}.csv'))
    t = ev.two_afc(thr)
    cal = pd.read_csv(os.path.join(sp.OUT, f'calibration{ev.SUFFIX}.csv'))
    target = np.array([ev.TARGET_HI[d] for d in DENS])
    mo = mean_ref_output()
    S_arr = np.array(p3.S_LIST)
    rows = []
    for (ro, tm), c in cal.groupby(['readout', 'template'], sort=False):
        S0, sig0 = float(c.iloc[0].S), float(c.iloc[0].sigma)
        x = t[(t.readout == ro) & (t.template == tm)]
        grid = {h: x[x.hearing == h].pivot_table(index=['S', 'sigma'], columns='density', values='threshold')[DENS]
                for h in ('NH', dhh)}
        nh = grid['NH'].loc[(S0, sig0)].values
        D = grid[dhh]
        pred = D.loc[(S0, sig0)].values

        def best(goal, mask):
            cand = [(rms(D.loc[k].values, goal), k) for k in D.index if mask(*k)]
            e, (S, sig) = min(cand)
            g = np.inf if sig == 0 else sig0 / sig
            return e, S, sig, g, D.loc[(S, sig)].values

        row = {'readout': ro, 'template': tm, 'S0': S0, 'sigma0': sig0,
               'rms_dhh_vs_nh_at_cal': rms(pred, nh), 'rms_dhh_vs_data_at_cal': rms(pred, target)}
        for goal_name, goal in (('restore', nh), ('explain', target)):
            for var, mask in (('S+g', lambda S, s: True), ('S', lambda S, s: s == sig0),
                              ('g', lambda S, s: S == S0)):
                e, S, sig, g, th = best(goal, mask)
                row.update({f'{goal_name}_{var}_rms': e, f'{goal_name}_{var}_S': S,
                            f'{goal_name}_{var}_g': g, f'{goal_name}_{var}_thr': [round(v, 1) for v in th]})
        # homeostatic: S_h with g = 1; g_h with S = S0
        o = np.argsort(S_arr)                       # np.interp needs ascending x
        Sa, nm, dm = S_arr[o], mo['NH'][o], mo[dhh][o]   # output falls as S rises
        target_mean = float(np.interp(S0, Sa, nm))
        # D/HH S giving the NH output: dm is decreasing in S, so interpolate on reversed arrays
        S_h = float(np.interp(target_mean, dm[::-1], Sa[::-1])) if dm.min() <= target_mean <= dm.max() else np.nan
        g_h = float(target_mean / np.interp(S0, Sa, dm))
        # thresholds at S_h (linear in S between grid points, sigma0) and at g_h (log-sigma interpolation, S0)
        at_s = D.xs(sig0, level='sigma').sort_index()
        th_Sh = [float(np.interp(S_h, at_s.index.values, at_s[d].values)) for d in DENS] if np.isfinite(S_h) else [np.nan] * 4
        at_g = D.xs(S0, level='S').sort_index()
        sig_h = sig0 / g_h
        pos = at_g[at_g.index > 0]
        th_gh = [float(np.interp(np.log(sig_h), np.log(pos.index.values), pos[d].values)) for d in DENS]
        row.update({'homeo_S': S_h, 'homeo_S_thr': [round(v, 1) for v in th_Sh],
                    'homeo_S_rms_vs_nh': rms(th_Sh, nh), 'homeo_S_rms_vs_data': rms(th_Sh, target),
                    'homeo_g': g_h, 'homeo_g_thr': [round(v, 1) for v in th_gh],
                    'homeo_g_rms_vs_nh': rms(th_gh, nh), 'homeo_g_rms_vs_data': rms(th_gh, target),
                    'nh_model': [round(v, 1) for v in nh], 'dhh_pred': [round(v, 1) for v in pred]})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(sp.OUT, f'dhh_central{"" if dhh == "mehraei_hi" else "_" + dhh}{ev.SUFFIX}.csv'), index=False)
    print('mean noise-free IC output to reference, by S', dict(zip(p3.S_LIST, np.round(mo['NH'], 1))),
          f'\n  {dhh}', dict(zip(p3.S_LIST, np.round(mo[dhh], 1))))
    pd.set_option('display.width', 250)
    for r in rows:
        print(f"\n{r['readout']} / {r['template']}  (S0 {r['S0']}, sigma0 {r['sigma0']:g})")
        print(f"  NH model {r['nh_model']}  D/HH predicted {r['dhh_pred']}  data {list(target)}")
        print(f"  at calibration: RMS D/HH-NH model {r['rms_dhh_vs_nh_at_cal']:.2f}, vs D/HH data {r['rms_dhh_vs_data_at_cal']:.2f}")
        for goal in ('restore', 'explain'):
            for var in ('S+g', 'S', 'g'):
                print(f"  {goal:7s} {var:4s}: RMS {r[f'{goal}_{var}_rms']:.2f}  S {r[f'{goal}_{var}_S']}  g {r[f'{goal}_{var}_g']:.2f}  thr {r[f'{goal}_{var}_thr']}")
        print(f"  homeostatic S_h {r['homeo_S']:.3f}: thr {r['homeo_S_thr']}  RMS vs NH {r['homeo_S_rms_vs_nh']:.2f}, vs data {r['homeo_S_rms_vs_data']:.2f}")
        print(f"  homeostatic g_h {r['homeo_g']:.2f}: thr {r['homeo_g_thr']}  RMS vs NH {r['homeo_g_rms_vs_nh']:.2f}, vs data {r['homeo_g_rms_vs_data']:.2f}")


if __name__ == '__main__':
    main(*sys.argv[1:2])
