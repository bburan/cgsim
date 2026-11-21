'''
Quick end-to-end check of the reference pipeline pieces.

Run from the cgsim environment:  python scripts/smoke_test.py
'''
import sys
import time

import numpy as np
import xarray as xr

import cgsim
from cgsim import PERIPHERY, CENTRAL, HearingProfile, SynaptogramProfile
from cgsim.deafferentation import population_rate, sample_population
from cgsim.util import verhulst_path


def check_sfie():
    if str(verhulst_path()) not in sys.path:
        sys.path.append(str(verhulst_path()))
    import ic_cn2018 as canon
    rng = np.random.default_rng(0)
    fs = 20e3
    an = rng.random((3, 40, 2000)) * 200   # LSR, MSR, HSR x cf x time
    n = (3, 3, 13)
    cn_c, summed = canon.cochlearNuclei(an[2].T, an[1].T, an[0].T, n[2], n[1], n[0], fs)
    ic_c = canon.inferiorColliculus(cn_c, fs)
    pop = xr.DataArray(summed.T, dims=('cf', 'time'),
                       coords={'cf': np.arange(40.0), 'time': np.arange(2000) / fs},
                       attrs={'fs': fs})
    out = CENTRAL.create('sfie').process(pop, stages=['cn', 'ic'])
    err_cn = np.abs(out.sel(stage='cn').values - cn_c.T).max() / np.abs(cn_c).max()
    err_ic = np.abs(out.sel(stage='ic').values - ic_c.T).max() / np.abs(ic_c).max()
    print(f'SFIE vs canonical ic_cn2018: max rel err CN {err_cn:.2e}, IC {err_ic:.2e}')


def tone(fs=100e3, dur=0.05, level=60, pad=0.02):
    from psiaudio import stim
    from psiaudio.calibration import FlatCalibration
    cal = FlatCalibration.from_spl(94)
    w = stim.tone(fs, 4000, level, duration=dur, calibration=cal)
    return np.concatenate([w, np.zeros(int(pad * fs))]), fs


def summarize(an, label):
    i4k = int(np.argmin(np.abs(an.cf.values - 4000)))
    on = an.isel(cf=i4k).sel(time=slice(0.01, 0.05)).mean('time').values
    off = an.isel(cf=i4k).sel(time=slice(0.055, 0.07)).mean('time').values
    print(f'  {label}: rate at CF {an.cf.values[i4k]:.0f} Hz during tone (LSR, MSR, HSR) '
          f'{np.round(on, 1)}; after offset {np.round(off, 1)}')


if __name__ == '__main__':
    print('cgsim', cgsim.__version__, '| periphery:', PERIPHERY.available(),
          '| central:', CENTRAL.available())
    check_sfie()

    w, fs = tone()
    backend = PERIPHERY.create('verhulst2018')
    t0 = time.time()
    an_nh = backend.run(w, fs, HearingProfile())
    print(f'Verhulst NH 70 ms stimulus: {time.time() - t0:.1f} s; AN {dict(an_nh.sizes)} '
          f'@ {an_nh.attrs["fs"]:.0f} Hz; CF {an_nh.cf.values[0]:.0f}-{an_nh.cf.values[-1]:.0f} Hz')
    summarize(an_nh, 'NH    ')

    from cgsim.periphery.verhulst2018 import poles_for_hearing, nh_poles
    flat30 = HearingProfile.flat(30)
    p, p0 = poles_for_hearing(flat30), nh_poles()
    print(f'Poles: NH median {np.median(p0):.3f}; flat30 median {np.median(p):.3f} (n={p.size})')
    an_hi = backend.run(w, fs, flat30)
    summarize(an_hi, 'flat30')

    intact = SynaptogramProfile()
    loss = SynaptogramProfile(name='loss50', loss=0.5, loss_pattern='low_sr_first')
    for name, a in (('NH', an_nh), ('flat30', an_hi)):
        for s in (intact, loss):
            pop = population_rate(a, s.counts(a.cf.values))
            i4k = int(np.argmin(np.abs(pop.cf.values - 4000)))
            r = pop.isel(cf=i4k).sel(time=slice(0.01, 0.05)).mean().item()
            print(f'  {name:7s} {s.name:7s}: summed rate at 4 kHz {r:8.0f} spikes/s')
    pop = population_rate(an_nh, intact.counts(an_nh.cf.values)).sel(cf=slice(3000, 5000))
    noisy = sample_population(pop, np.random.default_rng(1), n_trials=4)
    print(f'  noisy population {dict(noisy.sizes)}: mean {float(noisy.mean()):.1f} vs expected {float(pop.mean()):.1f}')
