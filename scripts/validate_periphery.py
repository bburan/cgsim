'''
Compare periphery backends against verhulst2018 at the AN.

Checks (normal hearing, one simulation at a time to bound memory):

1. Rate-level function at the 4 kHz CF: 4 kHz tone, 50 ms (2.5 ms cos^2
   ramps) after 20 ms of silence, 0-90 dB SPL in 10 dB steps. Spontaneous
   rate is the mean over 5-20 ms; driven rate the mean over 30-65 ms.
2. Tuning: iso-level response across CF to a 4 kHz tone at 40 and 70 dB SPL
   (BM excitation pattern and HSR rate pattern), with the CF of the peak and
   the -10 dB bandwidth (octaves) of the BM pattern.
3. AM transfer at the 4 kHz CF: 4 kHz carrier, 4 Hz SAM, m = 0.5, 0.5 s
   (25 ms ramps), 40 and 70 dB SPL. Modulation gain = 20 log10(response
   modulation depth / m), with the depth from the 4 Hz Fourier component
   over the two full modulation cycles.

Usage::

    python validate_periphery.py OUT_DIR [--backends verhulst2018 connear bruce2018] [--quick]

Writes ``OUT_DIR/periphery_validation.json`` and ``.npz``. Backends that are
not available are recorded as skipped with the reason.
'''
import argparse
import json
import time
from pathlib import Path

import numpy as np

from cgsim import HearingProfile, SynaptogramProfile


FS = 100e3
CF_TARGET = 4000.0
LEVELS = np.arange(0, 91, 10)
TUNING_LEVELS = (40, 70)
AM_LEVELS = (40, 70)
AM_DEPTH = 0.5
AM_RATE = 4.0


def _ramp(n, n_ramp):
    w = np.ones(n)
    r = np.sin(np.linspace(0, np.pi / 2, n_ramp)) ** 2
    w[:n_ramp] = r
    w[-n_ramp:] = r[::-1]
    return w


def tone(level, freq=CF_TARGET, dur=0.05, pre=0.02, post=0.01, ramp=0.0025):
    '''
    Tone burst (Pa) with silence before and after.
    '''
    n = int(round(dur * FS))
    t = np.arange(n) / FS
    x = np.sqrt(2) * 20e-6 * 10 ** (level / 20) * np.sin(2 * np.pi * freq * t)
    x *= _ramp(n, int(round(ramp * FS)))
    return np.concatenate([np.zeros(int(pre * FS)), x, np.zeros(int(post * FS))])


def sam(level, dur=0.5, ramp=0.025):
    '''
    SAM tone (Pa); ``level`` is the rms level of the modulated signal.
    '''
    n = int(round(dur * FS))
    t = np.arange(n) / FS
    x = (1 + AM_DEPTH * np.sin(2 * np.pi * AM_RATE * t - np.pi / 2)) * np.sin(2 * np.pi * CF_TARGET * t)
    x *= 20e-6 * 10 ** (level / 20) / np.sqrt(np.mean(x ** 2))
    return x * _ramp(n, int(round(ramp * FS)))


def mod_depth(r, fs, f=AM_RATE):
    '''
    Modulation depth of ``r`` (..., time) at ``f`` over whole cycles.
    '''
    n = int(np.floor(r.shape[-1] / fs * f) * fs / f)
    r = r[..., :n]
    t = np.arange(n) / fs
    c = 2 * np.abs(np.mean(r * np.exp(-2j * np.pi * f * t), axis=-1))
    return c / np.mean(r, axis=-1)


###############################################################################
# Backend adapters. Each returns (rates (3, n_cf, n_t), cf, fs_an, extra) for
# selected CFs, plus a BM excitation pattern when asked.
###############################################################################
class VerhulstAdapter:
    name = 'verhulst2018'

    def __init__(self):
        from cgsim.periphery.verhulst2018 import Verhulst2018, nh_poles
        self.model = Verhulst2018()
        self.poles = nh_poles()

    def run(self, x, cf_select=None, need_bm=False):
        v, cf = self.model.bm_velocity(x, self.poles)
        bm = None
        if need_bm:
            n0 = int(0.02 * FS)
            bm = np.sqrt(np.mean(v[n0:n0 + int(0.05 * FS)] ** 2, axis=0))
        if cf_select is not None:
            idx = np.array([np.argmin(np.abs(cf - c)) for c in np.atleast_1d(cf_select)])
            v, cf = v[:, idx], cf[idx]
        rates, fs_an = self.model.an_rates(v)
        del v
        return rates, cf, fs_an, bm, None


class ConnearAdapter:
    name = 'connear'

    def __init__(self):
        from cgsim.periphery.connear import CoNNear, connear_available, connear_cf, FS as FSC
        if not connear_available():
            raise RuntimeError('CoNNear model files or h5py missing')
        self.model = CoNNear()
        self.cf_all = connear_cf()
        self.fs_an = FSC

    def run(self, x, cf_select=None, need_bm=False):
        ch = None
        if cf_select is not None:
            ch = np.array([np.argmin(np.abs(self.cf_all - c)) for c in np.atleast_1d(cf_select)])
        out = self.model.stages(x, FS, 'NH', channels=ch)
        bm = None
        if need_bm:
            n0 = int(0.02 * self.fs_an)
            vbm = out['vbm'][n0:n0 + int(0.05 * self.fs_an)]
            bm = np.sqrt(np.mean(vbm ** 2, axis=0))
        return out['an'], self.cf_all[out['channels']], self.fs_an, bm, None


class BruceAdapter:
    name = 'bruce2018'

    def __init__(self):
        from cgsim.periphery.bruce2018 import Bruce2018, run_job, brucezilany_available
        import os
        if not (brucezilany_available() or os.environ.get('CGSIM_BEZ2018_PYTHON')):
            from cgsim.periphery.bruce2018 import INSTALL_HINT
            raise RuntimeError(INSTALL_HINT)
        self.cls = Bruce2018
        # Many fibres per class give a smooth per-fibre rate estimate.
        self.syn = SynaptogramProfile('dense', reference='theta', theta=(-50, 0.5, np.log(60)),
                                      sr_distribution=(1 / 3, 1 / 3, 1 / 3))

    def run(self, x, cf_select=None, need_bm=False):
        cfs = np.geomspace(250, 16000, 50) if cf_select is None else np.atleast_1d(cf_select)
        model = self.cls(cfs=cfs)
        an = model.run(x, FS, HearingProfile(), self.syn)
        return an.values, an.cf.values, an.attrs['fs'], None, None


ADAPTERS = {'verhulst2018': VerhulstAdapter, 'connear': ConnearAdapter, 'bruce2018': BruceAdapter}


###############################################################################
# Checks
###############################################################################
def rate_level(adapter, levels):
    spont, driven = [], []
    for level in levels:
        rates, cf, fs_an, _, _ = adapter.run(tone(level), cf_select=CF_TARGET)
        r = rates[:, 0]
        spont.append(r[:, int(0.005 * fs_an):int(0.02 * fs_an)].mean(axis=-1))
        driven.append(r[:, int(0.03 * fs_an):int(0.065 * fs_an)].mean(axis=-1))
    return {'cf': float(cf[0]), 'levels': [float(l) for l in levels],
            'spont': np.array(spont).tolist(), 'driven': np.array(driven).tolist()}


def _bandwidth_oct(cf, pattern, drop_db=10):
    o = np.argsort(cf)
    cf, p = cf[o], 20 * np.log10(pattern[o] / pattern[o].max())
    i = int(np.argmax(p))
    above = p >= -drop_db
    lo = i
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = i
    while hi < cf.size - 1 and above[hi + 1]:
        hi += 1
    return float(cf[i]), float(np.log2(cf[hi] / cf[lo]))


def tuning(adapter, levels):
    out = {}
    for level in levels:
        rates, cf, fs_an, bm, _ = adapter.run(tone(level), need_bm=True)
        hsr = rates[2, :, int(0.03 * fs_an):int(0.065 * fs_an)].mean(axis=-1)
        entry = {'cf': cf.tolist(), 'hsr_rate': hsr.tolist()}
        if bm is not None:
            peak, bw = _bandwidth_oct(cf, bm)
            entry.update({'bm_rms': bm.tolist(), 'bm_peak_cf': peak, 'bm_bw10_oct': bw})
        # Rate pattern width: CFs where the HSR rate exceeds spont + half of
        # the driven increase at the peak.
        o = np.argsort(cf)
        h = hsr[o]
        base = np.min(h)
        above = cf[o][h >= base + 0.5 * (h.max() - base)]
        entry['hsr_halfmax_range_hz'] = [float(above.min()), float(above.max())]
        out[str(level)] = entry
    return out


def am_transfer(adapter, levels):
    out = {}
    for level in levels:
        rates, cf, fs_an, _, _ = adapter.run(sam(level), cf_select=CF_TARGET)
        r = rates[:, 0]
        depth = mod_depth(r, fs_an)
        out[str(level)] = {'cf': float(cf[0]), 'mean_rate': r.mean(axis=-1).tolist(),
                           'depth': depth.tolist(),
                           'gain_db': (20 * np.log10(depth / AM_DEPTH)).tolist()}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('out_dir')
    p.add_argument('--backends', nargs='+', default=['verhulst2018', 'connear', 'bruce2018'])
    p.add_argument('--checks', nargs='+', default=['rate_level', 'tuning', 'am'])
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / 'periphery_validation.json'
    results = json.loads(result_file.read_text()) if result_file.exists() else {}
    for name in args.backends:
        entry = results.setdefault(name, {})
        try:
            adapter = ADAPTERS[name]()
        except Exception as exc:
            entry['skipped'] = str(exc)
            print(f'{name}: skipped ({exc})')
            result_file.write_text(json.dumps(results, indent=1))
            continue
        entry.pop('skipped', None)
        for check in args.checks:
            t0 = time.time()
            if check == 'rate_level':
                entry['rate_level'] = rate_level(adapter, LEVELS)
            elif check == 'tuning':
                entry['tuning'] = tuning(adapter, TUNING_LEVELS)
            elif check == 'am':
                entry['am'] = am_transfer(adapter, AM_LEVELS)
            entry.setdefault('seconds', {})[check] = round(time.time() - t0, 1)
            print(f'{name} {check}: {time.time() - t0:.0f} s', flush=True)
            result_file.write_text(json.dumps(results, indent=1))
    return results


if __name__ == '__main__':
    main()
