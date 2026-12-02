'''
Step 2: extend the NH (intact) depth range to -40 dB for all S in P3.

Generates only the new target classes (-40, -35 dB); reference and
-30..0 dB classes are reused from p3_trials.pkl. Output: p5_nh_ext_trials.pkl
in the P3 results folder, same layout as trialgen.generate().
'''
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trialgen as tg
import p3_inhibition_sweep as p3

NEW = [-40, -35]
VALUES = NEW + [-30, -25, -20, -15, -10, -5, 0]

if __name__ == '__main__':
    conds = tg.conditions('NH', 'intact', values=VALUES)
    classes = {name: [('target', v) for v in NEW] for name, _, _ in conds}
    D = tg.generate(conds, p3.S_LIST, p3.N_TRAIN, p3.N_TEST, seed_tag=5, classes=classes, n_jobs=21,
                    log=lambda m: print(m, flush=True))
    tg.save(D, os.path.join(p3.OUT, 'p5_nh_ext_trials.pkl'))
    print('saved', flush=True)
