'''Heat maps of the WIN S x g grid (sigma fitted to the NH 50% point), relative to S = 1.5, g = 1.

Rows: change in the WIN 50% point (dB S/B; negative = better) and change in mean % correct
over the seven S/B. One column per hearing profile; each profile is read on its own.
'''
import json
import sys
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = r'D:\OHSU\cg-simulations\results\win_paper'
OUT = fr'{R}\431aa4441fae19f2'
SNRS = ['24', '20', '16', '12', '8', '4', '0']
S_LIST = ['1.5', '1.25', '1.1', '1.0', '0.9', '0.75', '0.5']
G_LIST = ['1', '1.25', '1.5', '2', '3', '4']
#: variant: '' (Gaussian noise after gain, sigma 1.3e5) or 'poisson' (saturating Poisson output, N 0.43)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else ''
LOG = f'run_grid_{VARIANT}_' if VARIANT else 'run_grid_'
NOISE = {'': 'Gaussian noise after gain, σ = 1.3×10⁵', 'poisson': 'saturating Poisson output, N = 0.43'}[VARIANT]
GROUPS = {'mehraei_hi': 'D/HH (Mehraei)', 'mehraei_minus10': 'D/HH (Mehraei − 10 dB)', 'NH': 'Normal hearing'}
SUFFIX = f"_{VARIANT}" if VARIANT else ""


def load(h):
    lines = [l for l in open(fr'{R}\{LOG}{h}.log').read().split('\n') if l.strip()]
    res = {}
    for a, b in zip(lines[0::2], lines[1::2]):
        S, g = re.findall(r'S=(\S+) g=(\S+)', a)[0]
        acc = {k: float(x) for k, x in re.findall(r'(-?\d+|quiet):(\d\.\d+)', b)}
        res[S, g] = (float(re.findall(r'WIN 50% (-?\d+\.\d+) dB', b)[0]), 100 * np.mean([acc[k] for k in SNRS]))
    w50 = np.array([[res[S, g][0] for g in G_LIST] for S in S_LIST])
    pc = np.array([[res[S, g][1] for g in G_LIST] for S in S_LIST])
    return {'win50': (w50, w50 - w50[0, 0]), 'mean': (pc, pc - pc[0, 0])}


METRICS = {'win50': ('WIN 50% point', 'dB', -1), 'mean': ('Mean % correct, 24 to 0 dB S/B', 'points', 1)}
data = {h: load(h) for h in GROUPS}
cmap = LinearSegmentedColormap.from_list('div', ['#e34948', '#f0efec', '#2a78d6'])

fig, axes = plt.subplots(2, len(GROUPS), figsize=(5 * len(GROUPS), 8.8), constrained_layout=True)
for i, (m, (mlabel, unit, sign)) in enumerate(METRICS.items()):
    # blue = better: a lower 50% point, a higher % correct
    vals = np.concatenate([sign * data[h][m][1].ravel() for h in GROUPS])
    lo, hi = min(vals.min(), -0.1), max(vals.max(), 0.1)
    norm = TwoSlopeNorm(0, lo, hi)
    for j, (h, title) in enumerate(GROUPS.items()):
        ax = axes[i, j]
        A, d = data[h][m]
        im = ax.imshow(sign * d, cmap=cmap, norm=norm, aspect='auto')
        for r in range(d.shape[0]):
            for c in range(d.shape[1]):
                v = sign * d[r, c]
                ax.text(c, r, f'{d[r, c]:+.1f}', ha='center', va='center', fontsize=9,
                        color='#1a1a19' if (v / (hi if v > 0 else -lo)) < 0.6 else 'white')
        ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec='#1a1a19', lw=1.5))
        ax.set_xticks(range(len(G_LIST)), G_LIST)
        ax.set_yticks(range(len(S_LIST)), S_LIST)
        ax.set_xlabel('IC output gain g (noise after gain)')
        ax.set_ylabel('BE inhibition strength S')
        base = f'{A[0, 0]:.1f} dB' if m == 'win50' else f'{A[0, 0]:.1f}%'
        ax.set_title(f'{title}: {mlabel}\nbaseline (S 1.5, g 1) = {base}', fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes[i, :], shrink=0.8,
                 label=('Improvement (dB drop in 50% point)' if m == 'win50' else 'Improvement (points)')
                 + '\nvs S 1.5, g 1; arms scaled separately')
fig.suptitle(f'Words in noise (WIN): change with central gain ({NOISE}, fitted to the NH 50% point)', fontsize=11)
for ext in ('png', 'svg'):
    fig.savefig(fr'{OUT}\win_grid_heatmap{SUFFIX}.{ext}', dpi=150)
json.dump({h: {m: {'value': data[h][m][0].tolist(), 'change': data[h][m][1].tolist()} for m in METRICS}
           for h in GROUPS} | {'S': S_LIST, 'g': G_LIST, 'variant': VARIANT or 'gauss'},
          open(fr'{OUT}\win_grid_heatmap{SUFFIX}.json', 'w'), indent=1)
