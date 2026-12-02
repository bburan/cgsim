'''
Example outputs of every stage of the paper-matched STM pipeline, for the
pipeline schematic page (artifacts/stm_pipeline/). One token, 2 c/o upward,
fully modulated target (0 dB) and reference, NH and Mehraei-HI.

Writes artifacts/stm_pipeline/data.json.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stm_paper as sp
import p3_inhibition_sweep as p3
import numpy as np
from scipy import signal
from cgsim.experiments import ConditionRunner, _cf_range
from cgsim.deafferentation import sample_population
from cgsim.periphery.bruce2018 import impairment_for_hearing

OUT = os.path.join(p3.ROOT, 'artifacts', 'stm_pipeline')
TOKEN = 0
S_SHOW = [1.5, 1.0, 0.5]


def rnd(x, sig=3):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = np.where(x == 0, 0, np.floor(np.log10(np.abs(x))))
    dec = np.clip(sig - 1 - mag, 0, 6).astype(int)
    return [round(float(v), int(d)) for v, d in zip(x.ravel(), dec.ravel())]


def bins(x, fs, width):
    n = int(round(width * fs))
    m = x.shape[-1] // n * n
    return x[..., :m].reshape(x.shape[:-1] + (m // n, n)).mean(-1)


def heat(x, fs, width, cf):
    b = bins(x, fs, width)
    return {'cf': rnd(cf, 4), 'dt': width, 'z': [rnd(row) for row in b]}


def stimulus_panels(r):
    fs = r.task.fs
    tgt = r._waveform('target', 0.0, TOKEN)
    ref = r._waveform('reference', None, TOKEN)
    out = {}
    for name, w in (('target', tgt), ('reference', ref)):
        # spectrogram: 20-ms Hann, 5-ms hop, 1/12-octave bands 300-8000 Hz
        f, t, Z = signal.stft(w, fs, nperseg=2000, noverlap=1500, boundary=None, padded=False)
        P = np.abs(Z) ** 2
        edges = 300 * 2 ** (np.arange(0, np.log2(8000 / 300) + 1e-9, 1 / 12))
        centers = np.sqrt(edges[:-1] * edges[1:])
        bands = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(edges[:-1], edges[1:])])
        spec_db = 10 * np.log10(bands + 1e-30)
        spec_db -= spec_db.max()
        # long-term spectrum level per 1/24 octave (dB re max)
        ff, pxx = signal.welch(w, fs, nperseg=2 ** 15)
        e2 = 250 * 2 ** (np.arange(0, np.log2(9000 / 250) + 1e-9, 1 / 24))
        c2 = np.sqrt(e2[:-1] * e2[1:])
        lt = np.array([pxx[(ff >= lo) & (ff < hi)].mean() for lo, hi in zip(e2[:-1], e2[1:])])
        lt_db = 10 * np.log10(lt / np.nanmax(lt))
        # waveform: min/max envelope in 1-ms bins
        wb = w[: len(w) // 100 * 100].reshape(-1, 100)
        out[name] = {
            'spectrogram': {'f': rnd(centers, 4), 't': rnd(t, 3), 'z': [rnd(np.maximum(row, -40), 3) for row in spec_db]},
            'spectrum': {'f': rnd(c2, 4), 'db': rnd(np.maximum(lt_db, -60), 3)},
            'wave': {'dt': 0.001, 'lo': rnd(wb.min(1), 3), 'hi': rnd(wb.max(1), 3)},
            'rms_db_spl': float(20 * np.log10(np.sqrt(np.mean(w[2000:-2000] ** 2)) / 20e-6)),
        }
    return out


def model_panels(name, cond, cache):
    r = ConditionRunner(cond, cache, log=lambda m: None)
    r.central = p3.MultiS(p3.S_LIST, **dict(cond.central.params))
    res = {}
    for cls, kind, value in (('target', 'target', 0.0), ('reference', 'reference', None)):
        w = r._waveform(kind, value, TOKEN)
        key = r.periphery.cache_key(w, r.task.fs, cond.hearing, cond.synaptogram)
        if not r.cache.has('an', key):
            raise RuntimeError(f'periphery not cached for {name} {cls}')
        an = r.cache.load('an', key)
        cfr = _cf_range(cond, an.cf.values)
        pop = r._population(key, cond.synaptogram, cfr)
        fs_an = float(pop.attrs['fs'])
        cf = pop.cf.values
        rng = np.random.default_rng(12)
        noisy = sample_population(pop, rng, n_trials=1).values
        out = r.central._process(noisy, fs_an, cf, {}, rng)
        out_e = r.central._process(pop.values[np.newaxis].astype(np.float32), fs_an, cf, {},
                                   np.random.default_rng(0))
        cn, cn_info = out['cn']
        ic, ic_info = out['ic']
        ic_e = out_e['ic'][0]
        fs_ic = ic_info['fs']
        # fibres per CF (population size) for the AN panel note
        d = {
            'an_expected': heat(pop.values, fs_an, 0.002, cf),
            'an_trial': heat(noisy[0], fs_an, 0.002, cf),
            'cn': heat(cn[0], cn_info['fs'], 0.002, cf),
            'ic': {f'{S:g}': {f'{b:g}': heat(ic[0, p3.S_LIST.index(S), j], fs_ic, 0.005, cf)
                              for j, b in enumerate(r.central.bmf)} for S in S_SHOW},
            'ic_binned_trial': bins(ic[0], fs_ic, 0.025),     # (S, bmf, cf, 20) before pooling
            'ic_binned_expected': bins(ic_e[0], fs_ic, 0.025),
        }
        res[cls] = d
    # Stage 3/4 example: CF-pooled 25-ms bins at S = 1.0, BMF 4 Hz; energy readout
    i, j = p3.S_LIST.index(1.0), r.central.bmf.index(4.0)
    pool = lambda x: x[..., : x.shape[-2] // 3 * 3, :].reshape(x.shape[:-2] + (-1, 3, x.shape[-1])).mean(-2)
    cfg = cf[: len(cf) // 3 * 3].reshape(-1, 3).mean(1)
    tb = pool(res['target']['ic_binned_trial'][i, j])
    rb_e = pool(res['reference']['ic_binned_expected'][i, j])
    rb = pool(res['reference']['ic_binned_trial'][i, j])
    readouts = {
        'cf': rnd(cfg, 4), 'dt': 0.025,
        'binned_target': [rnd(row) for row in tb],
        'ref_mean': [rnd(row) for row in rb_e],
        'energy_target': [rnd(row) for row in (tb - rb_e) ** 2],
        'energy_reference': [rnd(row) for row in (rb - rb_e) ** 2],
        'rate_place_target': rnd(tb.mean(-1)), 'rate_place_reference': rnd(rb.mean(-1)),
    }
    for cls in res:
        del res[cls]['ic_binned_trial'], res[cls]['ic_binned_expected']
    imp = impairment_for_hearing(cond.hearing, r.periphery.cf, r.periphery.ohc_fraction, r.periphery.species)
    return res, readouts, {'cf': rnd(r.periphery.cf, 4), 'cohc': rnd(imp['cohc']), 'cihc': rnd(imp['cihc'])}


def main():
    conds = {n: (c, k) for n, c, k in sp.conditions()}
    data = {'token': TOKEN, 'density': 2.0, 'direction': 'up', 'S_show': S_SHOW, 'bmf': [2, 4, 8]}
    cond, cache = conds['NH_2_up']
    r = ConditionRunner(cond, cache, log=lambda m: None)
    data['stimulus'] = stimulus_panels(r)
    data['task'] = {k: (v if not isinstance(v, tuple) else list(v)) for k, v in cond.task.params.items()}
    data['audiogram_hi'] = cond.hearing.to_dict() if cond.hearing.name != 'NH' else None
    data['hearing'] = {}
    for name in ('NH_2_up', 'mehraei_hi_2_up'):
        c, k = conds[name]
        res, ro, imp = model_panels(name, c, k)
        data['hearing'][c.hearing.name] = {'stages': res, 'readouts': ro, 'impairment': imp,
                                           'audiogram': c.hearing.to_dict()}
        print(name, 'done', flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'data.json'), 'w') as f:
        json.dump(data, f, separators=(',', ':'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print('wrote', os.path.join(OUT, 'data.json'), os.path.getsize(os.path.join(OUT, 'data.json')) // 1024, 'KB')


def model_job(name):
    conds = {n: (c, k) for n, c, k in sp.conditions()}
    c, k = conds[name]
    res, ro, _ = model_panels(name, c, k)
    return name, {'stages': res, 'readouts': ro}


def main_conditions():
    '''Stages 3-8 for every density x direction (4 kHz, 4 Hz), one file per condition:
    model/d<density>_<direction>.json with NH and mehraei_hi. data.json keeps the shared parts.'''
    from joblib import Parallel, delayed
    names = [n for n, c, k in sp.conditions()]
    out = Parallel(n_jobs=6, verbose=5)(delayed(model_job)(n) for n in names)
    os.makedirs(os.path.join(OUT, 'model'), exist_ok=True)
    by = {}
    for name, d in out:
        h, dens, di = name.rsplit('_', 2)
        by.setdefault(f'd{dens}_{di}', {})[h] = d
    for key, v in by.items():
        p = os.path.join(OUT, 'model', key + '.json')
        with open(p, 'w') as f:
            json.dump(v, f, separators=(',', ':'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        print(p, os.path.getsize(p) // 1024, 'KB', flush=True)
    # strip per-condition parts from data.json
    p = os.path.join(OUT, 'data.json')
    data = json.load(open(p))
    data.pop('stimulus', None)
    for h in data['hearing'].values():
        h.pop('stages', None)
        h.pop('readouts', None)
    data['model_conditions'] = sorted(by)
    with open(p, 'w') as f:
        json.dump(data, f, separators=(',', ':'))
    print('data.json', os.path.getsize(p) // 1024, 'KB')


if __name__ == '__main__':
    main_conditions() if sys.argv[1:] == ['conditions'] else main()
