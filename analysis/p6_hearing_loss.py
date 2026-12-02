'''
Step 3: hearing-loss trials at every S (multi-S, paired across S).

Conditions (library profile names):
    NH   + lowsr50  synaptopathy only (reuses the NH periphery cache)
    hf4k + intact   OHC loss only (30 dB HL at 4 kHz, within Verhulst limits)
    hf4k + lowsr50  combined
Depths -40..0 dB. Post-IC noise is added later at the feature level
(p4_noise_calibration), so these trials serve any (S, sigma) calibration.
One pickle per condition in OUT; existing pickles are skipped.
'''
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trialgen as tg
import p3_inhibition_sweep as p3

OUT = r'D:\OHSU\cg-simulations\results\p6_hearing_loss'
VALUES = [-40, -35, -30, -25, -20, -15, -10, -5, 0]
N_TRAIN, N_TEST = 200, 200
PROFILES = [('hf4k', 'intact'), ('hf4k', 'lowsr50'), ('NH', 'lowsr50')]

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for i, (h, s) in enumerate(PROFILES):
        path = os.path.join(OUT, f'trials_{h}_{s}.pkl')
        if os.path.exists(path):
            print('skip', path, flush=True); continue
        cache = None if h == 'NH' else tg.HL_CACHE
        conds = tg.conditions(h, s, values=VALUES, cache=cache)
        for name, c, _ in conds:
            assert c.hearing.name == h and c.synaptogram.name == s
        D = tg.generate(conds, p3.S_LIST, N_TRAIN, N_TEST, seed_tag=60 + i, n_jobs=16,
                        log=lambda m: print(f'[{h}/{s}] {m}', flush=True))
        tg.save(D, path)
        print('saved', path, flush=True)
