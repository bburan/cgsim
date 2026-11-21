'''
Run one or more experiment configs.

    python scripts/run_experiment.py configs/nh_baseline_am.yaml [more.yaml ...]
        [--n-jobs N] [--results-dir DIR] [--periphery-only]

Set CGSIM_DATA first; configs put the cache in ${CGSIM_DATA}/cache and
results go to ${CGSIM_DATA}/results/<experiment name> by default.

--n-jobs runs cochlear simulations, then conditions, in parallel. Each
cochlear worker needs ~1.5 GB for a 0.75 s stimulus (1000 CFs, 100 kHz), so
on a 128 GB machine about 60 workers fit; use at most the number of cores.
--periphery-only fills the periphery cache without running observers.
'''
import argparse
import time
from pathlib import Path

from cgsim.config import ExperimentConfig
from cgsim.experiments import run_experiment, simulate_all_periphery


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('configs', nargs='+')
    p.add_argument('--n-jobs', type=int, default=1)
    p.add_argument('--results-dir', default=None,
                   help='parent folder; each experiment writes to <dir>/<name>')
    p.add_argument('--periphery-only', action='store_true')
    args = p.parse_args()
    for path in args.configs:
        cfg = ExperimentConfig.from_yaml(path)
        log(f'=== {cfg.name} ({path})')
        if args.periphery_only:
            simulate_all_periphery(list(cfg.expand()), cfg.cache_dir, n_jobs=args.n_jobs, log=log)
            continue
        out = Path(args.results_dir) / cfg.name if args.results_dir else None
        _, thr = run_experiment(cfg, results_dir=out, log=log, n_jobs=args.n_jobs)
        cols = [c for c in ('task', 'hearing', 'synaptogram', 'gain', 'paradigm', 'threshold',
                            'ci_low', 'ci_high', 'flag') if c in thr]
        log('\n' + thr[cols].to_string(index=False))


if __name__ == '__main__':
    main()
