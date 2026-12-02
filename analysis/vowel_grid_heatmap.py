'''Heat maps of the change in vowel accuracy over the S x g grid, relative to S = 1.5, g = 1.'''
import re, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = r'D:\OHSU\cg-simulations\results\vowel_paper'
SNRS = ['-15', '-12', '-9', '-6', '-3', '0']
S_LIST = ['1.5', '1.25', '1.1', '1.0', '0.9', '0.75', '0.5']
G_LIST = ['1', '1.25', '1.5', '2', '3', '4']
GROUPS = {'mehraei_hi': 'D/HH (Mehraei)', 'mehraei_minus10': 'D/HH (Mehraei − 10 dB)', 'NH': 'Normal hearing'}
METRICS = {'mean': 'Mean over SNRs −15 to 0 dB', '-6': '−6 dB SNR'}


def load(h):
    lines = open(fr'{R}\run_grid_{h}.log').read().split('\n')
    acc = {}
    for a, b in zip(lines[0::2], lines[1::2]):
        S, g = re.findall(r'S=(\S+) g=(\S+)', a)[0]
        acc[S, g] = {k: float(x) for k, x in re.findall(r'(-?\d+):(\d\.\d+)', b)}
    out = {}
    for m in METRICS:
        f = (lambda v: np.mean([v[k] for k in SNRS])) if m == 'mean' else (lambda v, m=m: v[m])
        A = np.array([[f(acc[S, g]) for g in G_LIST] for S in S_LIST])
        out[m] = (A, 100 * (A - A[0, 0]))      # accuracy, change in points
    return out


data = {h: load(h) for h in GROUPS}
# Separate ranges for each side of zero (gains are much smaller than losses).
lo = np.floor(min(d[m][1].min() for d in data.values() for m in METRICS))
hi = np.ceil(max(d[m][1].max() for d in data.values() for m in METRICS))
lim = max(-lo, hi)
cmap = LinearSegmentedColormap.from_list('div', ['#e34948', '#f0efec', '#2a78d6'])
norm = TwoSlopeNorm(0, lo, hi)

fig, axes = plt.subplots(2, len(GROUPS), figsize=(5 * len(GROUPS), 8.6), constrained_layout=True)
for j, (h, title) in enumerate(GROUPS.items()):
    for i, (m, mlabel) in enumerate(METRICS.items()):
        ax = axes[i, j]
        A, d = data[h][m]
        im = ax.imshow(d, cmap=cmap, norm=norm, aspect='auto')
        for r in range(d.shape[0]):
            for c in range(d.shape[1]):
                ax.text(c, r, f'{d[r, c]:+.1f}', ha='center', va='center', fontsize=9,
                        color='#1a1a19' if (d[r, c] / (hi if d[r, c] > 0 else -lo)) < 0.6 else 'white')
        ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec='#1a1a19', lw=1.5))
        ax.set_xticks(range(len(G_LIST)), G_LIST)
        ax.set_yticks(range(len(S_LIST)), S_LIST)
        ax.set_xlabel('IC output gain g (noise after gain)')
        ax.set_ylabel('BE inhibition strength S')
        ax.set_title(f'{title}: {mlabel}\nbaseline (S 1.5, g 1) = {100 * A[0, 0]:.1f}%', fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.6, label='Change in % correct vs S = 1.5, g = 1 (points)\n(blue and red arms scaled separately)')
cb.set_ticks(list(range(-5 * int(-lo // 5), 0, 5)) + list(range(0, int(hi) + 1)))
fig.suptitle('Vowel identification in noise: change with central gain (σ = 1.5×10⁴, same-talker, nearest-mean)',
             fontsize=11)
for ext in ('png', 'svg'):
    fig.savefig(fr'{R}\grid_heatmap.{ext}', dpi=150)
json.dump({h: {m: {'accuracy': data[h][m][0].tolist(), 'change_points': data[h][m][1].tolist()}
               for m in METRICS} for h in GROUPS} | {'S': S_LIST, 'g': G_LIST},
          open(fr'{R}\grid_heatmap.json', 'w'), indent=1)
print('lim', lim)
