'''
Check a cgsim installation and run the fast-vs-canonical Verhulst comparison.

    python scripts/verify_install.py [--skip-canonical] [--skip-backends]

Prints one line per check (OK / FAIL / SKIP) and a summary. The canonical
comparison runs a 4 kHz tone at 40 and 70 dB SPL (60 ms) through both
cochlea implementations and compares BM velocity and AN rates at all CFs.
dpgram-nn reports emissions within ~0.05% of the canonical code and BM
velocity within ~10% at 110 dB SPL; this check documents the AN-level
agreement used by cgsim.
'''
import argparse
import importlib
import os
import sys
import time
import traceback

import numpy as np

RESULTS = []


def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        RESULTS.append(('OK', name))
        print(f'OK    {name}: {msg} ({time.time() - t0:.1f} s)', flush=True)
        return True
    except SkipCheck as e:
        RESULTS.append(('SKIP', name))
        print(f'SKIP  {name}: {e}', flush=True)
    except Exception as e:
        RESULTS.append(('FAIL', name))
        print(f'FAIL  {name}: {type(e).__name__}: {e}', flush=True)
        traceback.print_exc(limit=2)
    return False


class SkipCheck(Exception):
    pass


def imports():
    mods = ['numpy', 'scipy', 'xarray', 'pandas', 'joblib', 'yaml', 'sklearn', 'numba',
            'pymc', 'psiaudio', 'dpgram_nn', 'deafferentation_model', 'cgsim']
    vers = []
    for m in mods:
        mod = importlib.import_module(m)
        vers.append(f'{m} {getattr(mod, "__version__", "?")}')
    return f'Python {sys.version.split()[0]}; ' + ', '.join(vers)


def dpgram_kernel():
    from dpgram_nn import fast_cochlea
    return os.path.basename(fast_cochlea.__file__)


def synaptogram():
    from deafferentation_model import synaptogram as s
    return f"SR distributions: {sorted(s.SR_DISTRIBUTIONS)}"


def cgsim_data():
    if 'CGSIM_DATA' not in os.environ:
        raise RuntimeError('CGSIM_DATA is not set (configs write the cache to ${CGSIM_DATA}/cache)')
    return os.environ['CGSIM_DATA']


def age_priors():
    from cgsim.profiles import age_synaptograms_available
    if not age_synaptograms_available():
        raise SkipCheck('DEAFFERENTATION_BASE_PATH not set or priors file missing; '
                        'age-based synaptogram profiles unavailable')
    return 'age-based synaptogram priors found'


def tone(level, dur=0.06, fs=100e3):
    from psiaudio import stim
    from psiaudio.calibration import FlatCalibration
    w = stim.tone(fs, 4000, level, duration=dur, calibration=FlatCalibration.from_spl(94))
    return np.concatenate([w, np.zeros(int(0.01 * fs))]), fs


def canonical_vs_fast():
    from cgsim import HearingProfile
    from cgsim.periphery.verhulst2018 import Verhulst2018, nh_poles
    lines = []
    for level in (40, 70):
        w, fs = tone(level)
        out = {}
        for impl in ('fast', 'canonical'):
            b = Verhulst2018(implementation=impl)
            v, cf = b.bm_velocity(w, nh_poles())
            r, _ = b.an_rates(v)
            out[impl] = (v, r)
        (vf, rf), (vc, rc) = out['fast'], out['canonical']
        rel_v = np.abs(vf - vc).max() / np.abs(vc).max()
        # AN rates during the tone, per fibre class, relative to the peak rate.
        rel_r = [np.abs(rf[k] - rc[k]).max() / rc[k].max() for k in range(3)]
        i4k = np.argmin(np.abs(cf - 4000))
        lines.append(f'{level} dB: max|dV|/max|V| = {rel_v:.3g}; AN max rel diff '
                     f'LSR/MSR/HSR = {rel_r[0]:.3g}/{rel_r[1]:.3g}/{rel_r[2]:.3g}; '
                     f'HSR mean at 4 kHz fast {rf[2, i4k].mean():.1f} vs canonical {rc[2, i4k].mean():.1f} sp/s')
    return ' | '.join(lines)


def connear_runs():
    from cgsim import PERIPHERY, HearingProfile
    w, fs = tone(60, dur=0.05)
    b = PERIPHERY.create('connear')
    if getattr(b, 'input_fs', None) and b.input_fs != fs:
        from scipy.signal import resample_poly
        w = resample_poly(w, int(b.input_fs), int(fs))
        fs = b.input_fs
    an = b.run(w, fs, HearingProfile())
    return f'AN {dict(an.sizes)}'


def tensorflow_available():
    tf = importlib.import_module('tensorflow')
    return f'tensorflow {tf.__version__}'


def bruce_runs():
    try:
        importlib.import_module('brucezilany')
    except ImportError:
        raise SkipCheck('brucezilany not installed')
    from cgsim import PERIPHERY, HearingProfile, SynaptogramProfile
    w, fs = tone(60, dur=0.05)
    b = PERIPHERY.create('bruce2018')
    if getattr(b, 'input_fs', None) and b.input_fs != fs:
        from scipy.signal import resample_poly
        w = resample_poly(w, int(b.input_fs), int(fs))
        fs = b.input_fs
    an = b.run(w, fs, HearingProfile(), SynaptogramProfile())
    return f'AN {dict(an.sizes)}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip-canonical', action='store_true')
    p.add_argument('--skip-backends', action='store_true')
    args = p.parse_args()
    check('imports', imports)
    check('dpgram-nn compiled kernel', dpgram_kernel)
    check('deafferentation_model.synaptogram', synaptogram)
    check('CGSIM_DATA', cgsim_data)
    check('age-based synaptogram priors', age_priors)
    if not args.skip_canonical:
        check('canonical vs fast Verhulst (BM velocity, AN rates)', canonical_vs_fast)
    if not args.skip_backends:
        check('tensorflow', tensorflow_available)
        check('CoNNear backend run', connear_runs)
        check('Bruce 2018 backend run', bruce_runs)
    n_fail = sum(s == 'FAIL' for s, _ in RESULTS)
    print(f'\n{len(RESULTS)} checks: {sum(s == "OK" for s, _ in RESULTS)} OK, '
          f'{sum(s == "SKIP" for s, _ in RESULTS)} skipped, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
