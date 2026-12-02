'''Overnight checks of the saturating Poisson WIN results (2026-11-27).

1. seeds:  output-noise seeds 1-4 at S {1.5, 1.1, 1.0, 0.75} x g {1, 2, 4}, N 0.43 (seed 0 is the main grid).
2. sat:    saturation scale K x 0.5 and x 2; refit N to NH 4.7 dB at S 1.5, g 1; S x g grid at that N.
3. refit:  K x 1; refit N to NH 4.7 dB at S 1.1, g 1; full S x g grid at that N.

Logs (D:\\OHSU\\cg-simulations\\results\\win_paper): run_seeds_poisson_<H>.log,
run_grid_poisson-sat<k>_<H>.log, run_grid_poisson-S1.1_<H>.log, run_overnight_fits.log.
Grid logs use the run_grid format read by win_grid_heatmap.py.
'''
import re
import subprocess
import sys
import time

PY = sys.executable
W = r'D:\OHSU\cg-simulations\results\win_paper'
H_ALL = ['NH', 'mehraei_hi', 'mehraei_minus10']
S_ALL = ['1.5', '1.25', '1.1', '1.0', '0.9', '0.75', '0.5']
G_ALL = ['1', '1.25', '1.5', '2', '3', '4']
N_GRID = '0.1,0.15,0.2,0.3,0.4,0.5,0.75,1,1.5'
STEPS = sys.argv[1:] or ['seeds', 'sat', 'refit']


def run(args):
    p = subprocess.run([PY, '-I', 'win_paper.py'] + args, capture_output=True, text=True)
    return p.stdout + p.stderr


def curve(log, h, n, S, g, extra=(), label=''):
    out = run(['curve', h, f'{n:g}', '--output=poisson', f'--S={S}', f'--gain={g}', *extra])
    res = [l for l in out.splitlines() if 'WIN 50%' in l]
    log.write(f'== {h} S={S} g={g}{label}\n' + (res[0] if res else 'ERROR ' + out[-2000:].replace('\n', ' | ')) + '\n')
    log.flush()


def fit(S, extra=()):
    out = run(['fit', 'NH', N_GRID, '--output=poisson', f'--S={S}', '--gain=1', *extra])
    with open(fr'{W}\run_overnight_fits.log', 'a') as f:
        f.write(f'== fit S={S} {" ".join(extra)} {time.ctime()}\n{out}\n')
    m = re.search(r'best sigma on grid (\S+); interpolated at \S+ dB: (\S+)', out)
    if not m:
        raise SystemExit(f'fit failed: {out[-2000:]}')
    return float(m.group(2)) if m.group(2) != 'None' else float(m.group(1))


def grid(tag, n, S_list, extra=()):
    for h in H_ALL:
        with open(fr'{W}\run_grid_{tag}_{h}.log', 'w') as log:
            for S in S_list:
                for g in G_ALL:
                    curve(log, h, n, S, g, extra)
        print(f'{tag} {h} done {time.ctime()}', flush=True)


if 'seeds' in STEPS:
    for h in H_ALL:
        with open(fr'{W}\run_seeds_poisson_{h}.log', 'w') as log:
            for seed in (1, 2, 3, 4):
                for S in ('1.5', '1.1', '1.0', '0.75'):
                    for g in ('1', '2', '4'):
                        curve(log, h, 0.43, S, g, [f'--seed={seed}'], f' seed={seed}')
        print(f'seeds {h} done {time.ctime()}', flush=True)

if 'sat' in STEPS:
    for k in ('0.5', '2'):
        n = round(fit('1.5', [f'--sat-scale={k}']), 3)
        print(f'sat x{k}: N = {n} {time.ctime()}', flush=True)
        grid(f'poisson-sat{k}', n, ['1.5', '1.25', '1.1', '1.0', '0.75', '0.5'], [f'--sat-scale={k}'])

if 'refit' in STEPS:
    n = round(fit('1.1'), 3)
    print(f'refit at S 1.1: N = {n} {time.ctime()}', flush=True)
    grid('poisson-S1.1', n, S_ALL)

print('overnight done', time.ctime(), flush=True)
