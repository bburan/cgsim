'''
Vowel identification in noise (Hillenbrand vowels, Jin & Liu 2014 format),
BEZ2018 periphery -> SFIE CN -> Carney IC bank (BE + BS), 12-way LDA.

Stages and caches
-----------------
1. Periphery (BEZ2018), one run per stimulus (vowel token, SNR, masker
   token): cgsim PeripheryCache at PCACHE. Keys: OUT_BASE/<task key>/periphery_keys_<hearing>.json.
2. Noisy trials: AN population (Poisson; reproducible from the stored seed)
   -> CN -> IC, N_TRIALS per stimulus: cgsim TrialCache at TRIAL_CACHE. The
   IC output is stored at 200 Hz (5-ms bins), dims (trial, type, bmf, cf, time).
   OUT_BASE/<task key>/trial_index_<hearing>.json maps stimuli to trial sets.
3. Features (segment-mean rates over the vowel) and the classifier read the
   cached IC output; any post-IC noise is added there.

Talker split
------------
Standard ('talker', as in Jin & Liu 2014, who used one talker): each of a
fixed random sample of 6 men and 6 women is classified on its own vowels;
training and test trials differ in masker token (leave one of 5 out), AN
Poisson draw and internal noise. Option 'cross': train on other talkers
(men + other women) and test an unseen woman; the quiet check uses this.

Usage (from the cg venv):
    python vowel_paper.py periphery [hearing]   # quiet adult stimuli
    python vowel_paper.py trials [hearing]      # noisy IC trials for them
    python vowel_paper.py quiet [hearing]       # quiet check (sigma = 0)
    python vowel_paper.py noise [hearing]       # periphery + IC trials, all adults at all SNRs
    python vowel_paper.py tokens [hearing]      # sampled 6 men + 6 women, all SNRs, 5 masker tokens
    python vowel_paper.py fit [hearing] [s1,s2,...]   # accuracy vs SNR per sigma; fit to Jin & Liu
Options (also env, so joblib workers see them):
    --sr=pooled|separate|hsr_vs_low   CGSIM_SR_CHANNELS (default separate)
    --sr-scale=synapses|none          CGSIM_SR_SCALE (default synapses)
    --masker=jin_liu_2019|corpus      CGSIM_VOWEL_MASKER (default jin_liu_2019)
    --lowpass=6100|none               CGSIM_VOWEL_LOWPASS (default 6100)
    --norm=quiet|same|none            CGSIM_TALKER_NORM (default none): per-talker
                                      z-scoring with the talker's quiet statistics
    --fps=greenwood|none              CGSIM_FIBRES_PER_SECTION (default greenwood)
    --train=split|all|quiet|matched   CGSIM_VOWEL_TRAIN (default split: one classifier for
                                      quiet, one for all SNRs pooled; all: quiet + SNRs pooled)
    --nseg=3                          CGSIM_VOWEL_NSEG: time segments per vowel
    --floor=0.1                       CGSIM_NORM_FLOOR: talker-norm SD floor (x median SD)
    --split=talker|cross              CGSIM_VOWEL_SPLIT (default talker)
    --jobs=22                         CGSIM_N_JOBS: parallel periphery/trial jobs
    --clf=lda|centroid                CGSIM_VOWEL_CLF (default centroid)
    --S=1.5                           CGSIM_IC_S: BE inhibition strength (central gain by
                                      disinhibition); tau_ex stays at the S = 1.5 values,
                                      BS cells unchanged. New CN/IC trials per S.
    --gain=1                          CGSIM_IC_GAIN: gain g on the IC output (features only)
    --noise=post|pre                  CGSIM_NOISE_PLACE (default post): internal noise sigma
                                      added after g (g raises signal over noise) or before g
                                      (g scales both). With no noise between the AN Poisson
                                      draw and the IC, a gain at the CN is equivalent.
Results go to OUT_BASE/<task key>/, one folder per stimulus configuration.
'''
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_inhibition_sweep as p3   # sets env / DLL path  # noqa: F401
import numpy as np

from cgsim.stimuli.speech import VOWELS, VowelInNoise

OUT_BASE = r'D:\OHSU\cg-simulations\results\vowel_paper'
PCACHE = r'D:\OHSU\cg-simulations\cache_bruce'
TRIAL_CACHE = r'D:\OHSU\cg-simulations\trial_cache'

# Stimulus. Masker options: spectrum 'jin_liu_2019' (Jin & Liu's LTSS, Liu & Jin
# 2019 Fig. 1) or 'corpus' (long-term spectrum of the adult Hillenbrand nuclei).
# LOWPASS caps the whole stimulus (vowel and masker); 6100 Hz = the 12.2-kHz
# rate of Jin & Liu's LPC analysis; None = full corpus bandwidth (8 kHz).
MASKERS = {'jin_liu_2019': {'type': 'ssn', 'spectrum': 'jin_liu_2019'},
           'corpus': {'type': 'ssn', 'spectrum': 'corpus', 'groups': 'mw'}}
MASKER = os.environ.get('CGSIM_VOWEL_MASKER', 'jin_liu_2019')
LOWPASS = os.environ.get('CGSIM_VOWEL_LOWPASS', '6100')
LOWPASS = None if LOWPASS.lower() == 'none' else float(LOWPASS)
TASK = {'level': 70.0, 'duration': 0.17, 'masker_duration': 0.4, 'ramp': 0.01,
        'masker': MASKERS.get(MASKER), 'lowpass': LOWPASS, 'seed': 1}
PERIPHERY = {'cfs': [round(float(f), 2) for f in np.geomspace(125, 8000, 50)], 'min_fibers': 20,
             'seed': 1, 'ohc_fraction': 2 / 3, 'species': 'human_shera'}
# AN output (2026-12-01). 'rate' (default): BEZ2018's analytic expected discharge rate per
# SR class x CF (meanrate, averaged over the simulated fibres), fractional-Gaussian noise off;
# spike-count noise then comes only from the population Poisson stage. 'spikes': the earlier
# runs (20 simulated spike trains per class, fGn on).
AN_OUTPUT = os.environ.get('CGSIM_AN_OUTPUT', 'rate')
if AN_OUTPUT == 'rate':
    PERIPHERY = {**PERIPHERY, 'noise': 'ONES', 'output': 'rate'}
elif AN_OUTPUT != 'spikes':
    raise ValueError(f'CGSIM_AN_OUTPUT must be rate or spikes, got {AN_OUTPUT!r}')
# Synapses per IHC: temporal-bone parabola at age 30 for every hearing profile (hearing loss
# changes only cochlear gain; age 0 vs 30 controls synaptopathy). 'intact' = the earlier flat
# 13/3/3 runs.
SYNAPTOGRAM = os.environ.get('CGSIM_SYNAPTOGRAM', 'age30')
os.environ.setdefault('DEAFFERENTATION_BASE_PATH', r'C:\Users\bburan\projects\OHSU\deafferentation')
#: Results sub-folder tag: '' for the earlier spike/intact runs, so their periphery keys
#: and results stay separate from the new ones.
RUN_TAG = '' if (AN_OUTPUT, SYNAPTOGRAM) == ('spikes', 'intact') else f'_an-{AN_OUTPUT}_syn-{SYNAPTOGRAM}'
CENTRAL = {'bmf': [8.0, 16.0, 32.0, 64.0, 100.0, 150.0], 'cell_types': ['BE', 'BS'],
           'fs_internal': 10000.0, 'fs_out': 200.0}
# How AN fibre types feed the CN/IC. 'pooled': one synapse-weighted sum per CF
# (canonical model). Otherwise each group is summed, made noisy and run through
# CN -> IC on its own, and the IC output gains a leading 'sr' axis.
SR_GROUPINGS = {'pooled': {'all': ['LSR', 'MSR', 'HSR']},
                'separate': {'HSR': ['HSR'], 'MSR': ['MSR'], 'LSR': ['LSR']},
                'hsr_vs_low': {'HSR': ['HSR'], 'LMSR': ['LSR', 'MSR']}}
SR_CHANNELS = os.environ.get('CGSIM_SR_CHANNELS', 'separate')   # env so joblib workers see it
# Input scaling of separate SR channels. 'synapses': after the Poisson draw,
# each group's summed rate is multiplied by (all synapses / synapses in the
# group) at each CF, so the CN/IC (tuned for the pooled input) sees an input
# as large as if all synapses were of that type, while the group keeps its own
# Poisson noise (its true fibre count). 'none': raw group sums.
SR_SCALE = os.environ.get('CGSIM_SR_SCALE', 'synapses')
# Talker normalization of classifier features (see condition_features):
# 'quiet' (standard), 'same' or 'none'.
TALKER_NORM = os.environ.get('CGSIM_TALKER_NORM', 'none')
# Fibres per CF channel for the Poisson noise: 'greenwood' scales the per-IHC
# synapse counts by the IHCs each of the 50 channels spans (as in the STM runs);
# 'none' = one IHC per channel. The CN/IC chain is positively homogeneous, so
# this changes only the relative AN noise.
FIBRES_PER_SECTION = os.environ.get('CGSIM_FIBRES_PER_SECTION', 'greenwood')
FIBRES_PER_SECTION = None if FIBRES_PER_SECTION.lower() == 'none' else FIBRES_PER_SECTION
# Classifier training conditions: 'all' (quiet + every SNR pooled, standard),
# 'quiet' (quiet only) or 'matched' (one classifier per test condition).
TRAIN = os.environ.get('CGSIM_VOWEL_TRAIN', 'split')
# Talker-normalization SD floor, as a fraction of that talker's median feature SD.
# Units silent in quiet have zero quiet SD; without a floor their noisy values
# become z-scores of ~1e9 and swamp the classifier.
NORM_FLOOR = float(os.environ.get('CGSIM_NORM_FLOOR', '0.1'))
N_TRIALS = 4
SEED_TAG = 90
SNRS = [-15, -12, -9, -6, -3, 0]
N_SEGMENTS = int(os.environ.get('CGSIM_VOWEL_NSEG', '3'))
LATENCY = 0.005          # s; feature window = vowel window shifted by this
N_JOBS = int(os.environ.get('CGSIM_N_JOBS', '22'))
# Classifier split: 'talker' (standard; Jin & Liu used one talker) trains and tests
# on the same talker, leaving one masker token out; 'cross' trains on other
# talkers and tests an unseen one.
SPLIT = os.environ.get('CGSIM_VOWEL_SPLIT', 'talker')
# Classifier: 'lda' (shrinkage LDA) or 'centroid' (nearest class mean of
# z-scored features, z-scoring fitted on the training set).
CLASSIFIER = os.environ.get('CGSIM_VOWEL_CLF', 'centroid')
N_MASKER_TOKENS = 5
# Central gain. IC_S: BE inhibition strength (CarneyIC default 1.5); the BE time
# constants are held at their S = 1.5 values so only the inhibition changes.
#: Front end. 'population': age-30 synapse-scaled SR channels with Poisson AN trials before
#: the CN (runs up to 2026-12-02). 'carney2015': Carney, Li and McDonough (2015, eNeuro
#: 2:e0004-15): one HSR fibre's expected rate per CF drives the CN/IC directly (no fibre
#: scaling, no MSR/LSR, no AN noise); CN as their Table 1; BP (BE) cell of their Fig. 3B
#: (tau_in = tau_ex, delay 2 tau_ex, Aex 3, Ainh/Aex = S, 1.4 in the paper) with tau_ex per BMF
#: from the linear-chain rule at S 1.4; LPBR (BS) cell of Fig. 3B (excitation from the CN with
#: the BP tau_ex, Aex 1; BP inhibition, Ainh 2, 5-ms alpha, 0.7-ms delay). The IC response is
#: one noise-free array per stimulus; all noise is in the IC output stage.
PIPELINE = os.environ.get('CGSIM_PIPELINE', 'population')
CARNEY_S_REF = 1.4
if PIPELINE == 'carney2015':
    from cgsim.central.carney import tau_for_bmf as _tau_for_bmf
    IC_S = float(os.environ.get('CGSIM_IC_S', str(CARNEY_S_REF)))
    _bp = {'A': 3.0, 'S': CARNEY_S_REF, 'tau_in_ratio': 1.0, 'delay_ratio': 2.0}
    CENTRAL = {**CENTRAL, 'ic': {**_bp, 'S': IC_S},
               'tau_ex': [round(_tau_for_bmf(b, _bp), 9) for b in CENTRAL['bmf']],
               'bs': {'A': 1.0, 'S': 2.0, 'tau_ex_ratio': 1.0, 'tau_in_ratio': 1.5,
                      'tau_in': 5e-3, 'inh_delay': 0.7e-3}}
    RUN_TAG += '_carney2015'
elif PIPELINE == 'population':
    IC_S = float(os.environ.get('CGSIM_IC_S', '1.5'))
    if IC_S != 1.5:
        from cgsim.central.carney import tau_for_bmf as _tau_for_bmf
        CENTRAL = {**CENTRAL, 'ic': {'S': IC_S}, 'tau_ex': [_tau_for_bmf(b) for b in CENTRAL['bmf']]}
else:
    raise ValueError(f'CGSIM_PIPELINE must be population or carney2015, got {PIPELINE!r}')
#: carney2015 only: AN noise before the CN. 'off' (default): the HSR expected rate drives the
#: CN/IC (noise-free IC). A number a: each trial draws Poisson counts of n = a x (age-30 HSR
#: synapses per IHC) x (IHCs per channel) fibres from the HSR rate and divides by n, so the
#: CN/IC input keeps its single-fibre scale but carries the Poisson noise of n fibres
#: (a = 1: 107-489 fibres per channel). The IC is then computed and cached per trial.
AN_NOISE = os.environ.get('CGSIM_AN_NOISE', 'off')
AN_NOISE = None if AN_NOISE.lower() == 'off' else float(AN_NOISE)
AN_NOISE_TRIALS = int(os.environ.get('CGSIM_WIN_OUT_TRIALS', '20'))
# IC_GAIN: gain g on the IC output, applied with the internal noise in features();
# NOISE_PLACE: noise added after g ('post') or before it ('pre').
IC_GAIN = float(os.environ.get('CGSIM_IC_GAIN', '1'))
#: IC output stage: 'gauss' (Gaussian noise sigma) or 'poisson' (win_paper.poisson_output; sigma = N).
#: Shares the env names of win_paper (CGSIM_WIN_OUTPUT, CGSIM_WIN_N_UNIT, CGSIM_WIN_SAT_SCALE).
OUTPUT = os.environ.get('CGSIM_WIN_OUTPUT', 'gauss')
NOISE_PLACE = os.environ.get('CGSIM_NOISE_PLACE', 'post')
SAMPLE_SEED = 2026         # fixed random sample of talkers for the 'talker' split
N_SAMPLE = 6               # men and women each

_cache = {}


def out_dir():
    '''
    Results folder of the current stimulus configuration (task key) and periphery (RUN_TAG).
    '''
    d = os.path.join(OUT_BASE, task().key + RUN_TAG)
    os.makedirs(d, exist_ok=True)
    cfg = os.path.join(d, 'task.json')
    if not os.path.exists(cfg):
        json.dump(task().config(), open(cfg, 'w'), indent=1)
    return d


def task():
    if 'task' not in _cache:
        _cache['task'] = VowelInNoise(**TASK)
    return _cache['task']


def periphery():
    from cgsim.registry import PERIPHERY as REG
    if 'per' not in _cache:
        _cache['per'] = REG.create('bruce2018', **PERIPHERY)
    return _cache['per']


def central():
    from cgsim.central.carney import CarneyIC
    if 'central' not in _cache:
        _cache['central'] = CarneyIC(**CENTRAL)
    return _cache['central']


def profiles(hearing):
    from cgsim.profiles import load_profile_sets
    P = load_profile_sets()
    return P['hearing']['profiles'][hearing], P['synaptogram']['profiles'][SYNAPTOGRAM]


def stim_id(name, snr, token):
    return f'{name}|{"quiet" if snr is None else f"{snr:g}"}|{int(token)}'


def adult_tokens():
    c = task().corpus
    return c.tokens(c.talkers('mw'))


def sample_talkers():
    '''
    Fixed random sample of N_SAMPLE men and N_SAMPLE women (the 'talker' split).
    '''
    c = task().corpus
    rng = np.random.default_rng(SAMPLE_SEED)
    out = []
    for g in 'mw':
        t = sorted(c.talkers(g))
        out += sorted(rng.choice(t, N_SAMPLE, replace=False).tolist())
    return out


def test_tokens():
    '''
    Tokens of the default test talkers (adult women).
    '''
    c = task().corpus
    return c.tokens(c.talkers('w'))


# ----------------------------------------------------------------------------
# Stage 1: periphery
# ----------------------------------------------------------------------------
def periphery_job(name, snr, token, hearing):
    from cgsim.periphery.cache import PeripheryCache, run_cached
    t, per = task(), periphery()
    h, s = profiles(hearing)
    w = t.stimulus(name, snr, token)
    key = per.cache_key(w, t.fs, h, s)
    cache = PeripheryCache(PCACHE)
    if not cache.has('an', key):
        run_cached(per, w, t.fs, h, cache, s,
                   meta={'task': t.config(), 'name': name, 'snr': snr, 'token': int(token)})
    return key


def run_periphery(stims, hearing):
    '''
    Run (or load) the periphery for ``stims`` [(name, snr, token)]; returns {stim_id: key}.
    '''
    from joblib import Parallel, delayed
    path = os.path.join(out_dir(), f'periphery_keys_{hearing}.json')
    keys = json.load(open(path)) if os.path.exists(path) else {}
    todo = [s for s in stims if stim_id(*s) not in keys]
    print(f'periphery: {len(stims)} stimuli, {len(todo)} without a stored key ({hearing})', flush=True)
    if todo:
        t0 = time.time()
        found = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=1)(
            delayed(periphery_job)(*s, hearing) for s in todo)
        print(f'periphery {(time.time() - t0) / 60:.1f} min', flush=True)
        keys.update({stim_id(*s): k for s, k in zip(todo, found)})
        json.dump(keys, open(path, 'w'), indent=0)
    return {stim_id(*s): keys[stim_id(*s)] for s in stims}


# ----------------------------------------------------------------------------
# Stage 2: noisy trials -> IC (trial cache)
# ----------------------------------------------------------------------------
def ic_stage_key():
    c = central()
    cfg = {'central': 'carney_ic', **c._config(), 'post_noise': c.config().get('post_noise'),
           'pre_noise': c.config().get('pre_noise')}
    if PIPELINE == 'carney2015':
        cfg['pipeline'] = PIPELINE
    elif SR_CHANNELS != 'pooled':          # pooled keeps the original key (existing cache)
        cfg['sr_channels'] = SR_GROUPINGS[SR_CHANNELS]
        cfg['sr_scale'] = SR_SCALE
    return __import__('cgsim.trialcache', fromlist=['stage_key']).stage_key(cfg)


def trial_spec(pkey, sid, hearing, n_trials=None, part=0):
    '''
    Trial set of one stimulus. ``part`` > 0 is a supplementary set with its own
    seed (part 0 keeps the original key), e.g. extra quiet trials for WIN.
    '''
    from cgsim.trialcache import trialset_spec
    if PIPELINE == 'carney2015' and AN_NOISE is None:
        # one noise-free response per stimulus, from the HSR expected rate
        return trialset_spec([pkey], {'an_input': 'HSR expected rate, one fibre'}, None, 1, None)
    _, s = profiles(hearing)
    if PIPELINE == 'carney2015':
        # HSR rate with the Poisson noise of AN_NOISE x the age-30 HSR fibre count per channel
        pop = {'an_input': 'HSR rate, Poisson of n fibres / n', 'synaptogram': s.to_dict(),
               'cf_range': [PERIPHERY['cfs'][0], PERIPHERY['cfs'][-1]], 'fibres_per_section': 'greenwood',
               'an_noise_scale': AN_NOISE}
        tag = int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16)
        return trialset_spec([pkey], pop, {'fano': 1.0}, AN_NOISE_TRIALS, [1, SEED_TAG, tag, 77])
    pop = {'synaptogram': s.to_dict(), 'cf_range': [PERIPHERY['cfs'][0], PERIPHERY['cfs'][-1]],
           'cf_stride': 1, 'fibres_per_section': FIBRES_PER_SECTION}
    tag = int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16)
    seed = [1, SEED_TAG, tag] + ([int(part)] if part else [])
    return trialset_spec([pkey], pop, {'fano': 1.0}, N_TRIALS if n_trials is None else n_trials, seed)


def trial_job(pkey, sid, hearing, n_trials=None, part=0):
    from cgsim.deafferentation import population_rate, sample_population
    from cgsim.periphery.cache import PeripheryCache
    from cgsim.trialcache import TrialCache
    tc = TrialCache(TRIAL_CACHE)
    spec = trial_spec(pkey, sid, hearing, n_trials, part)
    skey = ic_stage_key()
    if tc.has_chunk(spec, 'ic', skey, 0):
        return 0
    if PIPELINE == 'carney2015':
        an = PeripheryCache(PCACHE).load('an', pkey).sel(fiber='HSR')    # spikes/s, (cf, time)
        if AN_NOISE is None:
            out = central().process(an.expand_dims(trial=[0]))          # (trial=1, type, bmf, cf, time)
        else:
            from cgsim.deafferentation import ihcs_per_channel
            _, s = profiles(hearing)
            n = (s.counts(an.cf.values).sel(fiber='HSR').values
                 * np.asarray(ihcs_per_channel(an.cf.values, 'greenwood')) * AN_NOISE)[:, None]
            rng = np.random.default_rng(spec['seed'])
            expected = an * n
            expected.attrs = dict(an.attrs)                             # arithmetic drops attrs (fs)
            noisy = sample_population(expected, rng, n_trials=spec['n_trials'])
            noisy = noisy.copy(data=noisy.values / n.astype(noisy.dtype))   # keeps attrs
            out = central().process(noisy)                              # (trial, type, bmf, cf, time)
        meta = {'dims': list(out.dims[1:]), 'fs': float(out.attrs['fs']), 'dtype': 'float32',
                'coords': {d: np.asarray(out[d].values).tolist() for d in out.dims[1:] if d != 'time'},
                'central': central().config(), 'pipeline': PIPELINE, 'stimulus': sid,
                'an_noise_scale': AN_NOISE}
        tc.prepare(spec, 'ic', skey, meta, 1)
        tc.save_chunk(spec, 'ic', skey, 0, out.values.astype(np.float32))
        return 1
    _, s = profiles(hearing)
    import xarray as xr
    from cgsim.deafferentation import ihcs_per_channel
    an = PeripheryCache(PCACHE).load('an', pkey)
    counts = s.counts(an.cf.values)
    if FIBRES_PER_SECTION is not None:
        counts = counts * ihcs_per_channel(an.cf.values, FIBRES_PER_SECTION)
    rng = np.random.default_rng(spec['seed'])
    groups = SR_GROUPINGS[SR_CHANNELS]
    outs = []
    total = counts.sum('fiber')
    for fibres in groups.values():
        pop = population_rate(an.sel(fiber=fibres), counts.sel(fiber=fibres))
        noisy = sample_population(pop, rng, n_trials=spec['n_trials'])
        if SR_CHANNELS != 'pooled' and SR_SCALE == 'synapses':
            gain = (total / counts.sel(fiber=fibres).sum('fiber')).interp(cf=noisy.cf.values)
            noisy = noisy * gain.values[:, None].astype(noisy.dtype)
        elif SR_CHANNELS != 'pooled' and SR_SCALE != 'none':
            raise ValueError(f'unknown SR_SCALE {SR_SCALE!r}')
        outs.append(central().process(noisy, rng=rng))
    if SR_CHANNELS == 'pooled':
        out = outs[0]
    else:
        out = xr.concat(outs, dim=xr.DataArray(list(groups), dims='sr', name='sr'))
        out = out.transpose('trial', 'sr', ...)
        out.attrs = dict(outs[0].attrs)
    meta = {'dims': list(out.dims[1:]), 'fs': float(out.attrs['fs']), 'dtype': 'float32',
            'coords': {d: np.asarray(out[d].values).tolist() for d in out.dims[1:] if d != 'time'},
            'central': central().config(), 'sr_channels': SR_CHANNELS, 'sr_scale': SR_SCALE,
            'stimulus': sid}
    tc.prepare(spec, 'ic', skey, meta, 1)
    tc.save_chunk(spec, 'ic', skey, 0, out.values.astype(np.float32))
    return 1


def _sr_suffix():
    '''
    File-name tag of the trial-generation options (SR channels, fibre count).
    '''
    if PIPELINE == 'carney2015':
        return ('_hsr' + ('' if AN_NOISE is None else f'_an{AN_NOISE:g}')
                + ('' if IC_S == CARNEY_S_REF else f'_S{IC_S:g}'))
    tag = '' if SR_CHANNELS == 'pooled' else f'_{SR_CHANNELS}' + (
        '' if SR_SCALE == 'synapses' else f'_scale-{SR_SCALE}')
    if FIBRES_PER_SECTION != 'greenwood':
        tag += f'_fps-{FIBRES_PER_SECTION}'.replace('None', 'none')
    if IC_S != 1.5:
        tag += f'_S{IC_S:g}'
    return tag


def run_trials(pkeys, hearing):
    from joblib import Parallel, delayed
    from cgsim.trialcache import TrialCache
    tc = TrialCache(TRIAL_CACHE)
    index = {sid: tc.trialset_key(trial_spec(k, sid, hearing)) for sid, k in pkeys.items()}
    t0 = time.time()
    done = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=4)(
        delayed(trial_job)(k, sid, hearing) for sid, k in pkeys.items())
    print(f'trials: {sum(done)} written in {(time.time() - t0) / 60:.1f} min', flush=True)
    path = os.path.join(out_dir(), f'trial_index_{hearing}{_sr_suffix()}.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(index)
    json.dump({**old}, open(path, 'w'), indent=0)
    json.dump({'trial_cache': TRIAL_CACHE, 'ic_stage_key': ic_stage_key(), 'task': task().config(),
               'periphery': PERIPHERY, 'central': CENTRAL, 'n_trials': N_TRIALS,
               'sr_channels': SR_CHANNELS, 'sr_groups': SR_GROUPINGS[SR_CHANNELS], 'sr_scale': SR_SCALE},
              open(os.path.join(out_dir(), f'pipeline{_sr_suffix()}.json'), 'w'), indent=1)
    return index


# ----------------------------------------------------------------------------
# Stage 3: features and classifier
# ----------------------------------------------------------------------------
def load_ic(pkey, sid, hearing, n_trials=None, part=0):
    from cgsim.trialcache import TrialCache
    return TrialCache(TRIAL_CACHE).load(trial_spec(pkey, sid, hearing, n_trials, part), 'ic', ic_stage_key(),
                                        mmap=False)


def segment_bins(fs, n_time):
    '''
    Bin indices of each of N_SEGMENTS equal parts of the (latency-shifted) vowel window.
    '''
    w0, w1 = task().analysis_window()
    w0, w1 = w0 + LATENCY, w1 + LATENCY
    centres = (np.arange(n_time) + 0.5) / fs
    edges = np.linspace(w0, w1, N_SEGMENTS + 1)
    return [np.flatnonzero((centres >= a) & (centres < b)) for a, b in zip(edges[:-1], edges[1:])]


def features(ic, fs, sigma=0.0, rng=None):
    '''
    Segment-mean rates (trial, [sr *] type * bmf * cf * segment) of IC output
    (trial, [sr,] type, bmf, cf, time). ``sigma`` adds Gaussian post-IC noise per
    5-ms bin before averaging.
    '''
    if OUTPUT == 'poisson':
        # Saturating Poisson output stage shared with win_paper.py (sigma = N, unit CGSIM_WIN_N_UNIT).
        import win_paper
        x = win_paper.poisson_output(ic, fs, sigma, rng)
    else:
        x = ic if IC_GAIN == 1 else ic * np.float32(IC_GAIN)
        sd = sigma * (abs(IC_GAIN) if NOISE_PLACE == 'pre' else 1.0)
        if sd > 0:
            x = x + sd * rng.standard_normal(x.shape).astype(np.float32)
    segs = segment_bins(fs, x.shape[-1])
    f = np.stack([x[..., s].mean(-1) for s in segs], axis=-1)
    return f.reshape(f.shape[0], -1)


def load_features(pkeys, hearing, names, snr, sigma=0.0, seed=0):
    '''
    Features, labels and talkers of all trials of tokens ``names`` at ``snr`` (masker token 0).
    '''
    X, y, who = [], [], []
    rng = np.random.default_rng([seed, 17])
    fs = CENTRAL['fs_out']
    for n in names:
        sid = stim_id(n, snr, 0)
        f = features(load_ic(pkeys[sid], sid, hearing), fs, sigma, rng)
        X.append(f)
        y += [VOWELS.index(n[3:5])] * len(f)
        who += [n[:3]] * len(f)
    return np.concatenate(X), np.array(y), np.array(who)


def talker_stats(X, who):
    '''
    Per-talker feature mean and SD over all that talker's trials (all vowels).
    '''
    out = {}
    for t in np.unique(who):
        sd = X[who == t].std(0)
        floor = max(NORM_FLOOR * float(np.median(sd)), 1e-6)
        out[t] = (X[who == t].mean(0), np.maximum(sd, floor))
    return out


def apply_talker_norm(X, who, stats):
    '''
    z-score each talker's features with ``stats`` ({talker: (mean, sd)}).
    '''
    X = X.copy()
    for t in np.unique(who):
        m = who == t
        mu, sd = stats[t]
        X[m] = (X[m] - mu) / sd
    return X


_quiet_stats = {}


def condition_features(pkeys, hearing, names, snr, sigma=0.0, seed=0, norm=None):
    '''
    Features of ``names`` at ``snr`` with talker normalization ``norm``
    (default TALKER_NORM):
      'quiet' - each talker's features are z-scored with that talker's mean
                and SD over their quiet trials (all vowels, same sigma). The
                listener knows the voice but does not adapt to the noise.
      'same'  - statistics from the talker's trials in the same condition.
      'none'  - raw features.
    '''
    norm = TALKER_NORM if norm is None else norm
    X, y, who = load_features(pkeys, hearing, names, snr, sigma, seed)
    if norm == 'none':
        return X, y, who
    if norm == 'same' or (norm == 'quiet' and snr is None):
        stats = talker_stats(X, who)
        if snr is None:
            _quiet_stats[(hearing, tuple(names), float(sigma), seed, SR_CHANNELS)] = stats
    elif norm == 'quiet':
        key = (hearing, tuple(names), float(sigma), seed, SR_CHANNELS)
        if key not in _quiet_stats:
            condition_features(pkeys, hearing, names, None, sigma, seed, 'quiet')
        stats = _quiet_stats[key]
    else:
        raise ValueError(f'unknown talker normalization {norm!r}')
    return apply_talker_norm(X, who, stats), y, who


def classify(Xtr, ytr, Xte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)


def evaluate(X, y, who, train_talkers, test_talkers):
    '''
    Train on ``train_talkers``, test on ``test_talkers`` (lists of talker ids).
    Returns (accuracy, confusion counts 12 x 12, true labels, predictions).
    '''
    overlap = set(train_talkers) & set(test_talkers)
    if overlap:
        raise ValueError(f'test talkers also in training: {sorted(overlap)}')
    tr, te = np.isin(who, train_talkers), np.isin(who, test_talkers)
    pred = classify(X[tr], y[tr], X[te])
    conf = np.zeros((len(VOWELS), len(VOWELS)), int)
    np.add.at(conf, (y[te], pred), 1)
    return float(np.mean(pred == y[te])), conf


def quiet_check(hearing='NH'):
    pkeys = json.load(open(os.path.join(out_dir(), f'periphery_keys_{hearing}.json')))
    names = adult_tokens()
    X, y, who = condition_features(pkeys, hearing, names, None)
    c = task().corpus
    men, women = c.talkers('m'), c.talkers('w')
    rows, conf = [], np.zeros((12, 12), int)
    for w in women:
        train = men + [v for v in women if v != w]
        acc, cm = evaluate(X, y, who, train, [w])
        rows.append((w, acc))
        conf += cm
        print(f'{w}: {acc:.3f}', flush=True)
    accs = np.array([a for _, a in rows])
    res = {'hearing': hearing, 'task': task().config(), 'sr_channels': SR_CHANNELS,
           'sr_scale': SR_SCALE if SR_CHANNELS != 'pooled' else None,
           'talker_norm': TALKER_NORM, 'sigma': 0.0, 'mean': float(accs.mean()), 'sd': float(accs.std(ddof=1)),
           'min': float(accs.min()), 'max': float(accs.max()),
           'per_talker': dict(rows), 'confusion': conf.tolist(), 'vowels': list(VOWELS),
           'n_trials_per_token': N_TRIALS, 'n_features': int(X.shape[1])}
    json.dump(res, open(os.path.join(out_dir(), f'quiet_check_{hearing}{_sr_suffix()}_norm-{TALKER_NORM}-floor{NORM_FLOOR:g}.json'), 'w'), indent=1)
    print(f'quiet, held-out women: mean {res["mean"]:.3f} (SD {res["sd"]:.3f}, '
          f'range {res["min"]:.2f}-{res["max"]:.2f}); target 0.88', flush=True)
    per_vowel = np.diag(conf) / conf.sum(1)
    print('per vowel:', dict(zip(VOWELS, np.round(per_vowel, 2))), flush=True)
    return res


# ----------------------------------------------------------------------------
# Stage 4: accuracy vs SNR and the internal-noise fit
# ----------------------------------------------------------------------------
JL_TARGET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'literature',
                         'jin_liu_2014_fig1_EN.csv')


def jin_liu_target(masker='LTSSN'):
    '''
    Jin & Liu (2014) EN percent correct as {condition: proportion}; condition 'quiet' or SNR (int).
    '''
    out = {}
    for line in open(JL_TARGET):
        if line.startswith('#') or line.startswith('masker'):
            continue
        m, snr, pct, _ = line.strip().split(',')
        if m == masker:
            out['quiet' if snr == 'quiet' else int(snr)] = float(pct) / 100
    return out


def _fit_predict(Xtr, ytr, Xtests):
    if CLASSIFIER == 'centroid':
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        z = (Xtr - mu) / sd
        classes = np.unique(ytr)
        cent = np.stack([z[ytr == k].mean(0) for k in classes])
        out = []
        for X in Xtests:
            zt = (X - mu) / sd
            d = (zt ** 2).sum(1)[:, None] - 2 * zt @ cent.T + (cent ** 2).sum(1)[None]
            out.append(classes[np.argmin(d, 1)])
        return out
    if CLASSIFIER != 'lda':
        raise ValueError(f'unknown classifier {CLASSIFIER!r}')
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(Xtr, ytr)
    return [clf.predict(X) for X in Xtests]


def _feature_tag():
    if SPLIT == 'talker':
        return (f'{_sr_suffix()}_split-talker_train-{TRAIN}' + ('' if CLASSIFIER == 'lda' else f'_clf-{CLASSIFIER}')
                + ('' if N_SEGMENTS == 3 else f'_nseg-{N_SEGMENTS}')
                + ('' if OUTPUT == 'gauss' else f'_out-{OUTPUT}'
                   + ('' if os.environ.get('CGSIM_WIN_N_UNIT', 'channel') == 'channel' else '_nihc'))
                + ('' if IC_GAIN == 1 else f'_g{IC_GAIN:g}' + ('' if OUTPUT == 'poisson' else f'-{NOISE_PLACE}')))
    return (f'{_sr_suffix()}_norm-{TALKER_NORM}' + ('' if TALKER_NORM == 'none' else f'-floor{NORM_FLOOR:g}')
            + f'_train-{TRAIN}') + ('' if N_SEGMENTS == 3 else f'_nseg-{N_SEGMENTS}')


def snr_curve(sigma, hearing='NH', seed=0, train_talkers=None, test_talkers=None, n_jobs=8):
    '''
    Accuracy of each test talker in quiet and at each SNR, internal noise ``sigma``.

    For each test talker the classifier is trained on ``train_talkers`` minus
    that talker (default: men + the other women). TRAIN sets the training
    conditions: 'all' pools quiet and every SNR into one classifier, 'quiet'
    uses quiet only, 'matched' fits one classifier per test condition.
    Talker normalization follows TALKER_NORM ('quiet': every condition is
    z-scored with the talker's quiet statistics). Post-IC noise is drawn
    independently per condition.

    Returns {'talkers', 'conditions', 'acc' (talker x condition), 'confusion'
    {condition: 12 x 12 counts}}.
    '''
    if TRAIN == 'split':
        raise ValueError("--train=split is implemented for --split=talker only")
    from joblib import Parallel, delayed
    c = task().corpus
    men, women = c.talkers('m'), c.talkers('w')
    train_talkers = men + women if train_talkers is None else list(train_talkers)
    test_talkers = women if test_talkers is None else list(test_talkers)
    if TALKER_NORM not in ('quiet', 'same', 'none'):
        raise ValueError(f'unknown talker normalization {TALKER_NORM!r}')
    pkeys = json.load(open(os.path.join(out_dir(), f'periphery_keys_{hearing}.json')))
    talkers = sorted(set(train_talkers) | set(test_talkers))
    names = c.tokens(talkers)
    snr_names = names if TRAIN != 'quiet' else c.tokens(test_talkers)
    conds = ['quiet'] + list(SNRS)
    data = {}
    Xq, yq, wq = load_features(pkeys, hearing, names, None, sigma, seed)
    qstats = talker_stats(Xq, wq)
    data['quiet'] = (Xq if TALKER_NORM == 'none' else apply_talker_norm(Xq, wq, qstats), yq, wq)
    for k, snr in enumerate(SNRS):
        X, y, w = load_features(pkeys, hearing, snr_names, snr, sigma, seed * 100 + k + 1)
        if TALKER_NORM == 'quiet':
            X = apply_talker_norm(X, w, qstats)
        elif TALKER_NORM == 'same':
            X = apply_talker_norm(X, w, talker_stats(X, w))
        data[snr] = (X.astype(np.float32), y, w)

    def job(t):
        train = [v for v in train_talkers if v != t]
        tests = [data[cnd][0][data[cnd][2] == t] for cnd in conds]
        truth = [data[cnd][1][data[cnd][2] == t] for cnd in conds]
        if TRAIN == 'matched':
            preds = []
            for cnd, Xt in zip(conds, tests):
                X, y, w = data[cnd]
                m = np.isin(w, train)
                preds += _fit_predict(X[m], y[m], [Xt])
        else:
            use = conds if TRAIN == 'all' else ['quiet']
            Xtr = np.concatenate([data[cnd][0][np.isin(data[cnd][2], train)] for cnd in use])
            ytr = np.concatenate([data[cnd][1][np.isin(data[cnd][2], train)] for cnd in use])
            preds = _fit_predict(Xtr, ytr, tests)
        return list(zip(truth, preds))

    res = Parallel(n_jobs=n_jobs)(delayed(job)(t) for t in test_talkers)
    acc = np.array([[float(np.mean(p == y)) for y, p in r] for r in res])
    conf = {}
    for j, cnd in enumerate(conds):
        m = np.zeros((12, 12), int)
        for r in res:
            np.add.at(m, (r[j][0], r[j][1]), 1)
        conf[str(cnd)] = m.tolist()
    return {'talkers': list(test_talkers), 'conditions': [str(x) for x in conds], 'acc': acc.tolist(),
            'confusion': conf}


def talker_curve(sigma, hearing='NH', seed=0, talkers=None, n_jobs=12):
    '''
    Same-talker accuracy in quiet and at each SNR, internal noise ``sigma``.

    For each talker (default: sample_talkers()) and each fold k of
    N_MASKER_TOKENS, the classifier is trained on that talker's trials with
    the other masker tokens and tested on masker token k. Quiet has no masker,
    so quiet fold k tests Poisson trial k % N_TRIALS and trains on the others.
    TRAIN: 'split' (standard) trains quiet and the pooled SNRs separately, 'all' pools quiet and every SNR, 'quiet' trains on quiet only,
    'matched' fits one classifier per condition. No talker normalization.

    Returns {'talkers', 'conditions', 'acc' (talker x condition), 'confusion'}.
    '''
    from joblib import Parallel, delayed
    c = task().corpus
    talkers = sample_talkers() if talkers is None else list(talkers)
    pkeys = json.load(open(os.path.join(out_dir(), f'periphery_keys_{hearing}.json')))
    conds = ['quiet'] + list(SNRS)
    fs = CENTRAL['fs_out']

    def job(i, t):
        rng = np.random.default_rng([seed, 23, i])
        names = c.tokens([t])
        def feats(snr, tok):
            X = [features(load_ic(pkeys[stim_id(n, snr, tok)], stim_id(n, snr, tok), hearing), fs, sigma, rng)
                 for n in names]
            y = np.concatenate([[VOWELS.index(n[3:5])] * len(x) for n, x in zip(names, X)])
            return np.concatenate(X), y
        Xq, yq = feats(None, 0)
        trial = np.tile(np.arange(N_TRIALS), len(names))
        noisy = {(snr, k): feats(snr, k) for snr in SNRS for k in range(N_MASKER_TOKENS)}
        correct = np.zeros(len(conds))
        count = np.zeros(len(conds))
        conf = np.zeros((len(conds), 12, 12), int)
        for k in range(N_MASKER_TOKENS):
            qtest = trial == k % N_TRIALS
            tr = {'quiet': (Xq[~qtest], yq[~qtest])}
            te = {'quiet': (Xq[qtest], yq[qtest])}
            for snr in SNRS:
                tr[snr] = (np.concatenate([noisy[(snr, j)][0] for j in range(N_MASKER_TOKENS) if j != k]),
                           np.concatenate([noisy[(snr, j)][1] for j in range(N_MASKER_TOKENS) if j != k]))
                te[snr] = noisy[(snr, k)]
            if TRAIN == 'matched':
                preds = [_fit_predict(*tr[cnd], [te[cnd][0]])[0] for cnd in conds]
            elif TRAIN == 'split':
                # Quiet has its own classifier; the SNRs share one pooled classifier.
                preds = (_fit_predict(*tr['quiet'], [te['quiet'][0]])
                         + _fit_predict(np.concatenate([tr[c][0] for c in SNRS]),
                                        np.concatenate([tr[c][1] for c in SNRS]), [te[c][0] for c in SNRS]))
            else:
                use = conds if TRAIN == 'all' else ['quiet']
                preds = _fit_predict(np.concatenate([tr[cnd][0] for cnd in use]),
                                     np.concatenate([tr[cnd][1] for cnd in use]), [te[cnd][0] for cnd in conds])
            for j, (cnd, p) in enumerate(zip(conds, preds)):
                yt = te[cnd][1]
                correct[j] += np.sum(p == yt)
                count[j] += len(yt)
                np.add.at(conf[j], (yt, p), 1)
        return correct / count, conf

    res = Parallel(n_jobs=n_jobs)(delayed(job)(i, t) for i, t in enumerate(talkers))
    acc = np.array([r[0] for r in res])
    conf = {str(cnd): sum(r[1][j] for r in res).tolist() for j, cnd in enumerate(conds)}
    return {'talkers': talkers, 'conditions': [str(x) for x in conds], 'acc': acc.tolist(), 'confusion': conf}


def fit_sigma(hearing='NH', sigmas=None, seed=0):
    '''
    Grid search of post-IC noise sigma (spikes/s per 5-ms bin) for the best
    least-squares match of mean accuracy to Jin & Liu (2014) EN / LTSSN over
    quiet and the six SNRs. Writes sigma_fit_<hearing>.json with every curve.
    '''
    target = jin_liu_target()
    conds = ['quiet'] + list(SNRS)
    tgt = np.array([target[c] for c in conds])
    # With its own classifier, quiet tests the same recording it was trained on
    # (only the neural noise differs) and sits at ceiling for any usable sigma,
    # so the fit uses the six SNRs only.
    fit = np.array([not (TRAIN == 'split' and c == 'quiet') for c in conds])
    sigmas = [0, 25, 50, 100, 150, 200, 300, 400, 600, 800] if sigmas is None else sigmas
    curves = {}
    path = os.path.join(out_dir(), f'sigma_fit_{hearing}{_feature_tag()}.json')
    for s in sigmas:
        t0 = time.time()
        r = talker_curve(float(s), hearing, seed) if SPLIT == 'talker' else snr_curve(float(s), hearing, seed)
        mean = np.mean(r['acc'], 0)
        r['mean'] = mean.tolist()
        r['sse'] = float(np.sum((mean - tgt)[fit] ** 2))
        curves[str(s)] = r
        print(f'sigma {s:6g}: ' + ' '.join(f'{c}:{m:.3f}' for c, m in zip(conds, mean))
              + f'  rmse {np.sqrt(r["sse"] / fit.sum()):.3f}  ({time.time() - t0:.0f} s)', flush=True)
    best = min(curves, key=lambda k: curves[k]['sse'])
    out = {'hearing': hearing, 'task': task().config(), 'sr_channels': SR_CHANNELS, 'talker_norm': TALKER_NORM,
           'fibres_per_section': FIBRES_PER_SECTION, 'train': TRAIN, 'n_segments': N_SEGMENTS, 'split': SPLIT,
           'classifier': CLASSIFIER, 'ic_S': IC_S, 'ic_gain': IC_GAIN, 'noise_place': NOISE_PLACE, 'talkers': sample_talkers() if SPLIT == 'talker' else None, 'n_masker_tokens': N_MASKER_TOKENS,
           'target': {str(c): target[c] for c in conds}, 'conditions': [str(c) for c in conds],
           'fit_conditions': [str(c) for c, f in zip(conds, fit) if f], 'sigmas': [float(s) for s in sigmas], 'best_sigma': float(best), 'curves': curves}
    json.dump(out, open(path, 'w'))
    print(f'best sigma {best} (target ' + ' '.join(f'{c}:{t:.2f}' for c, t in zip(conds, tgt)) + ')', flush=True)
    return out


if __name__ == '__main__':
    flags = {'--sr': 'CGSIM_SR_CHANNELS', '--sr-scale': 'CGSIM_SR_SCALE', '--norm': 'CGSIM_TALKER_NORM',
             '--masker': 'CGSIM_VOWEL_MASKER', '--lowpass': 'CGSIM_VOWEL_LOWPASS',
             '--fps': 'CGSIM_FIBRES_PER_SECTION', '--floor': 'CGSIM_NORM_FLOOR', '--train': 'CGSIM_VOWEL_TRAIN', '--nseg': 'CGSIM_VOWEL_NSEG',
             '--split': 'CGSIM_VOWEL_SPLIT', '--jobs': 'CGSIM_N_JOBS', '--clf': 'CGSIM_VOWEL_CLF',
             '--S': 'CGSIM_IC_S', '--gain': 'CGSIM_IC_GAIN', '--noise': 'CGSIM_NOISE_PLACE',
             '--output': 'CGSIM_WIN_OUTPUT', '--n-unit': 'CGSIM_WIN_N_UNIT'}
    args = []
    for a in sys.argv[1:]:
        k, _, v = a.partition('=')
        if k in flags:
            os.environ[flags[k]] = v
        else:
            args.append(a)
    if len(args) < len(sys.argv) - 1:
        # Restart so the module-level options are read from the environment.
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, '-I', os.path.abspath(__file__)] + args))
    if (SR_CHANNELS not in SR_GROUPINGS or SR_SCALE not in ('synapses', 'none') or MASKER not in MASKERS
            or TALKER_NORM not in ('quiet', 'same', 'none') or TRAIN not in ('split', 'all', 'quiet', 'matched') or SPLIT not in ('talker', 'cross')
            or CLASSIFIER not in ('lda', 'centroid') or NOISE_PLACE not in ('post', 'pre')):
        raise SystemExit(f'bad option: sr={SR_CHANNELS} sr_scale={SR_SCALE} masker={MASKER} '
                         f'norm={TALKER_NORM}')
    print(f'task {task().key}: masker {MASKER}, lowpass {LOWPASS}; sr {SR_CHANNELS} '
          f'(scale {SR_SCALE}); fibres {FIBRES_PER_SECTION}; norm {TALKER_NORM} (floor {NORM_FLOOR:g}); train {TRAIN}; '
          f'segments {N_SEGMENTS}; split {SPLIT}; classifier {CLASSIFIER}; S {IC_S:g}; gain {IC_GAIN:g} (noise {NOISE_PLACE}); jobs {N_JOBS}', flush=True)
    cmd = args[0]
    hearing = args[1] if len(args) > 1 else 'NH'
    stims = [(n, None, 0) for n in adult_tokens()]
    if cmd == 'periphery':
        run_periphery(stims, hearing)
    elif cmd == 'trials':
        run_trials(run_periphery(stims, hearing), hearing)
    elif cmd == 'quiet':
        quiet_check(hearing)
    elif cmd == 'noise':
        # Every adult talker at every SNR (masker token 0): training pools all SNRs.
        noisy = [(n, snr, 0) for n in adult_tokens() for snr in SNRS]
        run_trials(run_periphery(noisy, hearing), hearing)
    elif cmd == 'tokens':
        # Sampled talkers, every SNR, masker tokens 0..N_MASKER_TOKENS-1 (the 'talker' split).
        sample = sample_talkers()
        print('talkers: ' + ' '.join(sample), flush=True)
        names = task().corpus.tokens(sample)
        noisy = [(n, snr, k) for n in names for snr in SNRS for k in range(N_MASKER_TOKENS)]
        run_trials(run_periphery([(n, None, 0) for n in names] + noisy, hearing), hearing)
    elif cmd == 'fit':
        sig = [float(x) for x in args[2].split(',')] if len(args) > 2 else None
        fit_sigma(hearing, sig)
    else:
        raise SystemExit(f'unknown command {cmd}')
