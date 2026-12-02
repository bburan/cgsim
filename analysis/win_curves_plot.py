'''WIN model results: % correct vs S/B per hearing profile at the NH-fitted sigma, and the NH sigma fit.'''
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = r'D:\OHSU\cg-simulations\results\win_paper\431aa4441fae19f2'
TAG = '_separate_train-split_clf-centroid_seg50ms'
SIGMA = int(sys.argv[1]) if len(sys.argv) > 1 else 130000
GROUPS = [('NH', 'Normal hearing', '#2a78d6'),
          ('mehraei_minus10', 'D/HH (Mehraei − 10 dB)', '#d08a1f'),
          ('mehraei_hi', 'D/HH (Mehraei)', '#e34948')]

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True,
                           gridspec_kw={'width_ratios': [1.6, 1]})
for h, label, c in GROUPS:
    r = json.load(open(fr'{D}\curve_{h}{TAG}_sigma{SIGMA}.json'))
    conds, acc = r['conditions'], np.array(r['acc']) * 100
    snr = np.array([float(x) for x in conds[1:]])
    a.plot(snr, acc[1:], '-o', color=c, lw=2, ms=6)
    a.plot([28], [acc[0]], 'D', color=c, ms=7)
    a.annotate(f'{label}\n50% at {r["win50"]:.1f} dB', (snr[-3], acc[-3]), xytext=(6, -4),
               textcoords='offset points', color='#1a1a19', fontsize=9, va='top')
a.axhline(50, color='#b5b3ad', lw=0.8, ls=':')
a.axvline(4.7, color='#b5b3ad', lw=0.8, ls='--')
a.text(4.9, 3, 'NH target 4.7 dB', fontsize=8, color='#6b6a66')
a.set_xticks([0, 4, 8, 12, 16, 20, 24, 28], ['0', '4', '8', '12', '16', '20', '24', 'quiet'])
a.set_xlabel('S/B (dB, WIN scale)')
a.set_ylabel('% correct (70-way)')
a.set_ylim(0, 102)
a.set_title(f'WIN model at σ = {SIGMA:.3g} (fitted to NH 50% point)', fontsize=10)

f = json.load(open(fr'{D}\sigma_fit_NH{TAG}.json'))
b.plot(np.array(f['sigmas']) / 1e3, f['win50'], '-o', color='#2a78d6', lw=2, ms=5)
b.axhline(4.7, color='#b5b3ad', lw=0.8, ls='--')
b.axvline(SIGMA / 1e3, color='#b5b3ad', lw=0.8, ls=':')
b.set_xlabel('Internal noise σ (×10³ per 5-ms bin)')
b.set_ylabel('NH WIN 50% point (dB S/B)')
b.set_title('NH calibration', fontsize=10)
for ax in (a, b):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
for ext in ('png', 'svg'):
    fig.savefig(fr'{D}\win_curves_sigma{SIGMA}.{ext}', dpi=150)
