'''
Words-in-Noise (WIN) identification: the 70 WIN words (VA Disc 4.0, one
female talker) in the WIN multitalker babble, BEZ2018 -> SFIE CN -> Carney IC
bank (BE + BS), 70-way nearest-class-mean classifier.

Carries over the settings the Hillenbrand vowel work settled on
(vowel_paper.py): AN SR types as separate channels (synapse-scaled),
Greenwood fibre counts, same-talker classification (WIN has one talker), 5
masker tokens per word and SNR with one left out for testing, centroid
classifier on z-scored features, and split training (quiet has its own
classifier; the SNRs share one pooled classifier). Quiet then sits at ceiling,
so the internal noise is fitted on the SNRs only.

Stimulus (cgsim.stimuli.win.WordsInNoise): the target word without the
carrier phrase (the carrier recordings differ between items and would let the
classifier identify the item), in a fixed 0.715-s window, 0.25 s of babble
before it and 0.05 s after (1.015 s). S/B on the WIN scale (the disc's own
word-to-babble scaling; nominal 24 to 0 dB in 4-dB steps); babble fixed at
80 dB SPL as in Wilson's protocol, words 104 to 80 dB SPL. Quiet: the word at
its 0-dB S/B level, no babble. Masker tokens are random segments of the
WIN babble (both lists, words removed).

Features: IC output (5-ms bins) plus Gaussian internal noise sigma per bin,
averaged in SEG-s segments over the word window (shifted by a 5-ms latency).

Score: % correct at each S/B and the WIN 50% point (Spearman-Kaerber, as in
the clinic: 26 - 4 x sum over the seven S/B of the proportion correct).
Calibration target: NH 50% point 4.7 dB S/B (mean of List 1, 4.4 dB, and
List 2, 5.0 dB; Wilson & Burks 2005, J Rehabil Res Dev 42:839). Listeners
with hearing loss typically need > 12 dB.

Usage (from the cg venv):
    python win_paper.py tokens [hearing]                # periphery + IC trials (quiet + 7 S/B x 5 tokens)
    python win_paper.py fit [hearing] [s1,s2,...]       # accuracy vs S/B per sigma; fit to the NH 50% point
    python win_paper.py curve [hearing] sigma           # one curve (e.g. D/HH at the NH sigma)
Options (also env, so joblib workers see them):
    --sr, --sr-scale, --fps, --S, --gain, --noise   as in vowel_paper.py (shared env names)
    --train=split|all|matched|quiet|snr24  CGSIM_WIN_TRAIN (default split; quiet / snr24: templates
                                 from quiet / from 24 dB SNR only, tested at every condition)
    --clf=centroid|lda|poisson   CGSIM_WIN_CLF (default centroid; poisson: Poisson maximum-likelihood
                                 decoder on the raw counts, no z-scoring; see _fit_predict)
    --seg=0.05                   CGSIM_WIN_SEG: feature segment length (s)
    --level=80                   CGSIM_WIN_LEVEL: babble level (dB SPL)
    --words=all|1|2              CGSIM_WIN_WORDS: both lists (70 words) or one list (35)
    --jobs=22                    CGSIM_N_JOBS
    --output=gauss|poisson       CGSIM_WIN_OUTPUT: IC output stage (poisson: sigma = neurons per channel)
    --sat-scale=1                CGSIM_WIN_SAT_SCALE: multiplies the Poisson saturation scale SAT_K
    --seed=0                     CGSIM_WIN_SEED: seed of the output-stage noise
    --n-unit=channel|ihc         CGSIM_WIN_N_UNIT: N per IC channel or per IHC width (see neurons_per_channel)
    --quiet-trials=20            CGSIM_WIN_QUIET_TRIALS: quiet trials per word (4 = main trial set only)
    --pipeline=population|carney2015  CGSIM_PIPELINE: front end (see vowel_paper.PIPELINE)
    --out-trials=20              CGSIM_WIN_OUT_TRIALS: carney2015 output-stage trials per stimulus
    --an-noise=off               CGSIM_AN_NOISE: carney2015 AN Poisson noise before the CN, as a
                                 multiple of the age-30 HSR fibre count (1 = 107-489 per channel);
                                 the IC is then cached per trial. sigma 'inf' = no output noise.
Results go to OUT_BASE/<task key>/.
'''
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CGSIM_WIN', r'D:\OHSU\cg-simulations\stimuli_download\va_cds\win_extracted')
import vowel_paper as vp     # periphery/central settings, caches, trial generation  # noqa: E402
import numpy as np           # noqa: E402

OUT_BASE = r'D:\OHSU\cg-simulations\results\win_paper'
SNRS = [24, 20, 16, 12, 8, 4, 0]
N_MASKER_TOKENS = 5
LATENCY = 0.005
TRAIN = os.environ.get('CGSIM_WIN_TRAIN', 'split')
CLASSIFIER = os.environ.get('CGSIM_WIN_CLF', 'centroid')
SEG = float(os.environ.get('CGSIM_WIN_SEG', '0.05'))
LEVEL = float(os.environ.get('CGSIM_WIN_LEVEL', '80'))
WORDS = os.environ.get('CGSIM_WIN_WORDS', 'all')
N_JOBS = vp.N_JOBS
#: IC output stage: 'gauss' (gain, then Gaussian noise sigma per bin) or 'poisson'
#: (gain, tanh saturation at fixed scale SAT_K, Poisson counts of n neurons; the
#: 'sigma' argument of curve/fit is then the number of neurons per channel).
OUTPUT = os.environ.get('CGSIM_WIN_OUTPUT', 'gauss')
#: Saturation scale per cell type: 2 x the 99th percentile of NH IC output at S 1.5
#: (BE 69.6e3, BS 162.6e3; 120 WIN stimuli), i.e. p99 sits at tanh(0.5) = 46% of R_MAX.
SAT_SCALE = float(os.environ.get('CGSIM_WIN_SAT_SCALE', '1'))
SAT_K = {'BE': 1.4e5 * SAT_SCALE, 'BS': 3.25e5 * SAT_SCALE}
#: carney2015 front end: noise-free IC per stimulus, so the output stage draws OUT_TRIALS
#: Poisson trials of every stimulus (quiet and SNR alike); K by the same rule (2 x NH p99 over
#: 120 WIN stimuli at S 1.4: BE 113.7, BS 108.3 spikes/s).
OUT_TRIALS = int(os.environ.get('CGSIM_WIN_OUT_TRIALS', '20'))
CARNEY = vp.PIPELINE == 'carney2015'
SAT_K_CARNEY_BE, SAT_K_CARNEY_BS = (float(x) for x in os.environ.get('CGSIM_WIN_SAT_K_CARNEY', '227.5,216.7').split(','))
if CARNEY:
    SAT_K = {'BE': SAT_K_CARNEY_BE * SAT_SCALE, 'BS': SAT_K_CARNEY_BS * SAT_SCALE}
SEED = int(os.environ.get('CGSIM_WIN_SEED', '0'))
#: Unit of N for the Poisson output: 'channel' (neurons per IC channel) or 'ihc'
#: (neurons per IHC width of cochlea, per cell type and BMF; see neurons_per_channel).
N_UNIT = os.environ.get('CGSIM_WIN_N_UNIT', 'channel')
R_MAX = 200.0   # spikes/s; only R_MAX x n_neurons matters
TASK = {'level': LEVEL, 'carrier': False, 'lead': 0.25, 'tail': 0.05, 'ramp': 0.01, 'seed': 1}
#: NH calibration target: WIN 50% point (dB S/B), Wilson & Burks (2005), mean of Lists 1 and 2.
NH_TARGET_50 = 4.7
#: Quiet trials per word: the N_TRIALS of the main trial set plus a supplementary
#: set (part 1, own seed) so the quiet classifier is not limited to 3 training trials.
QUIET_TRIALS = int(os.environ.get('CGSIM_WIN_QUIET_TRIALS', '20'))

_cache = {}


def task():
    if 'task' not in _cache:
        from cgsim.stimuli.win import WordsInNoise
        _cache['task'] = WordsInNoise(**TASK)
    return _cache['task']


def _this():
    '''
    This module imported by name. Run as a script, its functions live in
    __main__, which joblib pickles by value together with their globals: every
    task then ships a fresh copy of the task object to the worker.
    '''
    import importlib
    return importlib.import_module('win_paper')


def out_dir():
    d = os.path.join(OUT_BASE, task().key + vp.RUN_TAG)
    os.makedirs(d, exist_ok=True)
    cfg = os.path.join(d, 'task.json')
    if not os.path.exists(cfg):
        json.dump(task().config(), open(cfg, 'w'), indent=1)
    return d


def words():
    t = task()
    return t.words if WORDS == 'all' else t.corpus.list_words(int(WORDS))


def stim_id(word, snr, token):
    return f'{word}|{"quiet" if snr is None else f"{snr:g}"}|{int(token)}'


def all_stimuli(names=None):
    names = words() if names is None else names
    return ([(w, None, 0) for w in names]
            + [(w, s, k) for w in names for s in SNRS for k in range(N_MASKER_TOKENS)])


# ----------------------------------------------------------------------------
# Stages 1-2: periphery, noisy trials -> IC (shared caches with the vowel work)
# ----------------------------------------------------------------------------
def periphery_job(word, snr, token, hearing):
    from cgsim.periphery.cache import PeripheryCache, run_cached
    t, per = task(), vp.periphery()
    h, s = vp.profiles(hearing)
    w = t.stimulus(word, snr, token)
    key = per.cache_key(w, t.fs, h, s)
    cache = PeripheryCache(vp.PCACHE)
    if not cache.has('an', key):
        run_cached(per, w, t.fs, h, cache, s,
                   meta={'task': t.config(), 'word': word, 'snr': snr, 'token': int(token)})
    return key


def run_periphery(stims, hearing):
    from joblib import Parallel, delayed
    path = os.path.join(out_dir(), f'periphery_keys_{hearing}.json')
    keys = json.load(open(path)) if os.path.exists(path) else {}
    todo = [s for s in stims if stim_id(*s) not in keys]
    print(f'periphery: {len(stims)} stimuli, {len(todo)} without a stored key ({hearing})', flush=True)
    if todo:
        t0 = time.time()
        found = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=1)(
            delayed(_this().periphery_job)(*s, hearing) for s in todo)
        print(f'periphery {(time.time() - t0) / 60:.1f} min', flush=True)
        keys.update({stim_id(*s): k for s, k in zip(todo, found)})
        json.dump(keys, open(path, 'w'), indent=0)
    return {stim_id(*s): keys[stim_id(*s)] for s in stims}


def run_trials(pkeys, hearing):
    from joblib import Parallel, delayed
    from cgsim.trialcache import TrialCache
    tc = TrialCache(vp.TRIAL_CACHE)
    t0 = time.time()
    done = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=4)(
        delayed(vp.trial_job)(k, sid, hearing) for sid, k in pkeys.items())
    print(f'trials: {sum(done)} written in {(time.time() - t0) / 60:.1f} min', flush=True)
    quiet = {sid: k for sid, k in pkeys.items() if sid.split('|')[1] == 'quiet'}
    if QUIET_TRIALS > vp.N_TRIALS and quiet and not CARNEY:
        t0 = time.time()
        done = Parallel(n_jobs=N_JOBS, verbose=5, batch_size=1)(
            delayed(vp.trial_job)(k, sid, hearing, QUIET_TRIALS - vp.N_TRIALS, 1) for sid, k in quiet.items())
        print(f'extra quiet trials: {sum(done)} sets of {QUIET_TRIALS - vp.N_TRIALS} written in '
              f'{(time.time() - t0) / 60:.1f} min', flush=True)
    index = {sid: tc.trialset_key(vp.trial_spec(k, sid, hearing)) for sid, k in pkeys.items()}
    path = os.path.join(out_dir(), f'trial_index_{hearing}{vp._sr_suffix()}.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(index)
    json.dump(old, open(path, 'w'), indent=0)
    json.dump({'trial_cache': vp.TRIAL_CACHE, 'ic_stage_key': vp.ic_stage_key(), 'task': task().config(),
               'periphery': vp.PERIPHERY, 'central': vp.CENTRAL, 'n_trials': vp.N_TRIALS,
               'sr_channels': vp.SR_CHANNELS, 'sr_groups': vp.SR_GROUPINGS[vp.SR_CHANNELS],
               'sr_scale': vp.SR_SCALE, 'fibres_per_section': vp.FIBRES_PER_SECTION},
              open(os.path.join(out_dir(), f'pipeline{vp._sr_suffix()}.json'), 'w'), indent=1)
    return index


# ----------------------------------------------------------------------------
# Stage 3: features and classifier
# ----------------------------------------------------------------------------
def segment_bins(fs, n_time):
    '''
    Bin indices of each SEG-s segment of the (latency-shifted) word window.
    '''
    w0, w1 = task().analysis_window()
    w0, w1 = w0 + LATENCY, w1 + LATENCY
    n = max(int(round((w1 - w0) / SEG)), 1)
    centres = (np.arange(n_time) + 0.5) / fs
    edges = np.linspace(w0, w1, n + 1)
    return [np.flatnonzero((centres >= a) & (centres < b)) for a, b in zip(edges[:-1], edges[1:])]


def neurons_per_channel(n, ndim):
    '''
    Neurons per IC channel, broadcastable over (..., cf, time). N_UNIT 'channel':
    n per channel. 'ihc': n per inner hair cell of cochlear extent, per cell type
    and BMF, shared by the SR channels at that place (so the count does not
    depend on the CF sampling or SR split; comparable with the STM model).
    '''
    if N_UNIT == 'channel':
        return np.float32(n)
    from cgsim.deafferentation import ihcs_per_channel
    n_sr = len(vp.SR_GROUPINGS[vp.SR_CHANNELS]) if ndim == 6 else 1
    ihc = np.asarray(ihcs_per_channel(np.array(vp.PERIPHERY['cfs']), 'greenwood'), dtype=np.float32)
    return (np.float32(n) * ihc / n_sr)[:, None]


def poisson_output(ic, fs, n_neurons, rng):
    '''
    Spike counts per bin of a saturating, Poisson-spiking IC output stage.

    rate = R_MAX tanh(g max(ic, 0) / K[cell type]); counts ~ Poisson(n_neurons
    rate dt). K is fixed (2 x the NH 99th percentile at S 1.5), so the gain g
    trades Poisson noise against saturation instead of rescaling the noise;
    R_MAX only enters as R_MAX x n_neurons.
    '''
    k = np.array([SAT_K[t] for t in vp.CENTRAL['cell_types']], dtype=np.float32)
    k = k.reshape((-1,) + (1,) * 3)          # type axis is 4th from the end: (type, bmf, cf, time)
    drive = np.maximum(ic, 0) * np.float32(vp.IC_GAIN) / k
    if np.isinf(n_neurons):
        # no output noise: the expected rate (scale is irrelevant after z-scoring)
        return ((R_MAX / fs) * np.tanh(drive)).astype(np.float32)
    lam = (R_MAX / fs) * np.tanh(drive) * neurons_per_channel(n_neurons, ic.ndim)
    return rng.poisson(lam).astype(np.float32)


def features(ic, fs, sigma, rng):
    '''
    Segment means (trial, features) of IC output (trial, [sr,] type, bmf, cf, time)
    with gain IC_GAIN and Gaussian internal noise ``sigma`` per 5-ms bin.
    '''
    if OUTPUT == 'poisson':
        x = poisson_output(ic, fs, sigma, rng)
    else:
        x = ic if vp.IC_GAIN == 1 else ic * np.float32(vp.IC_GAIN)
        sd = sigma * (abs(vp.IC_GAIN) if vp.NOISE_PLACE == 'pre' else 1.0)
        if sd > 0:
            x = x + sd * rng.standard_normal(x.shape).astype(np.float32)
    f = np.stack([x[..., s].mean(-1) for s in segment_bins(fs, x.shape[-1])], axis=-1)
    return f.reshape(f.shape[0], -1)


def word_features(word, pkeys, hearing, sigma, seed):
    '''
    {condition: {token: features (trial, n)}} for one word; condition 'quiet' or S/B.
    '''
    wtag = int.from_bytes(word.encode(), 'little') % (2 ** 31)
    rng = np.random.default_rng([seed, 29, wtag])
    fs = vp.CENTRAL['fs_out']
    sid = stim_id(word, None, 0)
    if CARNEY:
        # noise-free IC (1, ...): OUT_TRIALS output-stage trials of each stimulus;
        # with AN noise the IC already has OUT_TRIALS noisy trials
        def load(i):
            x = vp.load_ic(pkeys[i], i, hearing)
            if x.shape[0] == OUT_TRIALS:
                return x
            assert x.shape[0] == 1, f'IC has {x.shape[0]} trials, expected 1 or {OUT_TRIALS}'
            return np.broadcast_to(x, (OUT_TRIALS,) + x.shape[1:])
        out = {'quiet': {0: features(load(sid), fs, sigma, rng)}}
        for s in SNRS:
            out[s] = {k: features(load(stim_id(word, s, k)), fs, sigma, rng) for k in range(N_MASKER_TOKENS)}
        return out
    out = {'quiet': {0: features(vp.load_ic(pkeys[sid], sid, hearing), fs, sigma, rng)}}
    for s in SNRS:
        out[s] = {k: features(vp.load_ic(pkeys[stim_id(word, s, k)], stim_id(word, s, k), hearing), fs, sigma, rng)
                  for k in range(N_MASKER_TOKENS)}
    if QUIET_TRIALS > vp.N_TRIALS:
        # own generator, so the S/B features are the same as without the extra quiet trials
        extra = vp.load_ic(pkeys[sid], sid, hearing, QUIET_TRIALS - vp.N_TRIALS, 1)
        out['quiet'][0] = np.concatenate(
            [out['quiet'][0], features(extra, fs, sigma, np.random.default_rng([seed, 29, wtag, 1]))])
    return out


def _fit_predict(Xtr, ytr, Xtests):
    if CLASSIFIER == 'centroid':
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        classes = np.unique(ytr)
        cent = np.stack([((Xtr[ytr == k] - mu) / sd).mean(0) for k in classes])
        c2 = (cent ** 2).sum(1)[None]
        out = []
        for X in Xtests:
            z = (X - mu) / sd
            out.append(classes[np.argmin(c2 - 2 * z @ cent.T, 1)])
        return out
    if CLASSIFIER == 'poisson':
        # Poisson maximum likelihood: word k's template is its mean count per feature, lam_k;
        # answer = argmax_k sum_f [x_f log lam_kf - lam_kf]. Features are segment means of 5-ms
        # counts (10-11 bins each), so this is the Poisson log likelihood up to a near-uniform
        # scale. lam is floored at 1e-3 x its overall mean so log 0 cannot occur.
        classes = np.unique(ytr)
        lam = np.stack([Xtr[ytr == k].mean(0) for k in classes]).astype(np.float64)
        lam = np.maximum(lam, 1e-3 * max(float(lam.mean()), 1e-12))
        w, b = np.log(lam).T, lam.sum(1)[None]
        return [classes[np.argmax(X.astype(np.float64) @ w - b, 1)] for X in Xtests]
    if CLASSIFIER != 'lda':
        raise ValueError(f'unknown classifier {CLASSIFIER!r}')
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(Xtr, ytr)
    return [clf.predict(X) for X in Xtests]


def spearman_karber(p):
    '''
    WIN 50% point (dB S/B) from the proportions correct at 24, 20, ..., 0 dB.
    '''
    return 26.0 - 4.0 * float(np.sum(p))


def curve(sigma, hearing='NH', seed=None, n_jobs=None):
    '''
    Accuracy in quiet and at each S/B with internal noise ``sigma``.

    Fold k of N_MASKER_TOKENS tests masker token k and trains on the others;
    quiet fold k tests the quiet trials i with i % N_MASKER_TOKENS == k (with
    fewer quiet trials than folds, trial k % QUIET_TRIALS). TRAIN: 'split' (quiet has its
    own classifier, the S/Bs share one), 'all' (one pooled classifier),
    'matched' (one per condition), 'quiet' (one classifier trained on the quiet
    training draws only) or 'snr24' (trained on the 24 dB training tokens only); the
    last two are tested at every condition, so the templates never see the lower SNRs.
    Returns {'conditions', 'acc', 'per_word' {condition: per-word proportion correct}, 'win50'}.
    '''
    from joblib import Parallel, delayed
    seed = SEED if seed is None else seed
    names = words()
    pkeys = json.load(open(os.path.join(out_dir(), f'periphery_keys_{hearing}.json')))
    F = Parallel(n_jobs=n_jobs or min(N_JOBS, 12))(
        delayed(_this().word_features)(w, pkeys, hearing, float(sigma), seed) for w in names)
    conds = ['quiet'] + SNRS
    n_tr = OUT_TRIALS if CARNEY else vp.N_TRIALS
    n_q = n_tr if CARNEY else max(QUIET_TRIALS, n_tr)
    labels = np.arange(len(names))
    correct, count = np.zeros(len(conds)), np.zeros(len(conds))
    per_word = np.zeros((len(conds), len(names)))
    for k in range(N_MASKER_TOKENS):
        q = np.concatenate([f['quiet'][0] for f in F])
        yq = np.repeat(labels, n_q)
        qi = np.tile(np.arange(n_q), len(names))
        qtest = (qi % N_MASKER_TOKENS == k) if n_q >= N_MASKER_TOKENS else (qi == k % n_q)
        tr = {'quiet': (q[~qtest], yq[~qtest])}
        te = {'quiet': (q[qtest], yq[qtest])}
        for s in SNRS:
            tr[s] = (np.concatenate([f[s][j] for f in F for j in range(N_MASKER_TOKENS) if j != k]),
                     np.concatenate([[i] * len(f[s][j]) for i, f in enumerate(F)
                                     for j in range(N_MASKER_TOKENS) if j != k]))
            te[s] = (np.concatenate([f[s][k] for f in F]), np.repeat(labels, n_tr))
        if TRAIN == 'split':
            preds = (_fit_predict(*tr['quiet'], [te['quiet'][0]])
                     + _fit_predict(np.concatenate([tr[s][0] for s in SNRS]),
                                    np.concatenate([tr[s][1] for s in SNRS]), [te[s][0] for s in SNRS]))
        elif TRAIN == 'all':
            preds = _fit_predict(np.concatenate([tr[c][0] for c in conds]),
                                 np.concatenate([tr[c][1] for c in conds]), [te[c][0] for c in conds])
        elif TRAIN == 'matched':
            preds = [_fit_predict(*tr[c], [te[c][0]])[0] for c in conds]
        elif TRAIN in ('quiet', 'snr24'):
            preds = _fit_predict(*tr['quiet' if TRAIN == 'quiet' else 24], [te[c][0] for c in conds])
        else:
            raise ValueError(f'unknown TRAIN {TRAIN!r}')
        for j, (c, p) in enumerate(zip(conds, preds)):
            y = te[c][1]
            correct[j] += np.sum(p == y)
            count[j] += len(y)
            np.add.at(per_word[j], y, p == y)
    acc = correct / count
    return {'conditions': [str(c) for c in conds], 'acc': acc.tolist(),
            'per_word': {str(c): dict(zip(names, (per_word[j] / (count[j] / len(names))).round(3).tolist()))
                         for j, c in enumerate(conds)},
            'win50': spearman_karber(acc[1:])}


def feature_tag():
    return (f'{vp._sr_suffix()}_train-{TRAIN}_clf-{CLASSIFIER}_seg{SEG * 1000:g}ms'
            + ('' if WORDS == 'all' else f'_list{WORDS}')
            + ('' if OUTPUT == 'gauss' else f'_out-{OUTPUT}')
            + ('' if OUTPUT == 'gauss' or SAT_SCALE == 1 else f'_sat{SAT_SCALE:g}')
            + ('' if SEED == 0 else f'_seed{SEED}')
            + (('' if OUT_TRIALS == 20 else f'_t{OUT_TRIALS}') if CARNEY
               else '' if QUIET_TRIALS <= vp.N_TRIALS else f'_q{QUIET_TRIALS}')
            + ('' if OUTPUT == 'gauss' or N_UNIT == 'channel' else f'_n{N_UNIT}')
            + ('' if vp.IC_GAIN == 1 else f'_g{vp.IC_GAIN:g}' + ('' if OUTPUT == 'poisson' else f'-{vp.NOISE_PLACE}')))


def report(r, label):
    print(f'{label}: ' + ' '.join(f'{c}:{a:.3f}' for c, a in zip(r['conditions'], r['acc']))
          + f'  WIN 50% {r["win50"]:.1f} dB', flush=True)


def fit_sigma(hearing='NH', sigmas=None, seed=None):
    '''
    Grid of internal noise sigma; best match of the WIN 50% point to NH_TARGET_50.
    '''
    sigmas = [0, 5e3, 1e4, 1.5e4, 2e4, 3e4, 4e4] if sigmas is None else sigmas
    curves = {}
    for s in sigmas:
        t0 = time.time()
        r = curve(float(s), hearing, seed)
        curves[str(s)] = r
        report(r, f'sigma {s:8g} ({time.time() - t0:.0f} s)')
    sig = np.array([float(s) for s in sigmas])
    w50 = np.array([curves[str(s)]['win50'] for s in sigmas])
    best = float(sig[np.argmin(np.abs(w50 - NH_TARGET_50))])
    # interpolated sigma at the target (50% point rises with sigma)
    o = np.argsort(w50)
    interp = float(np.interp(NH_TARGET_50, w50[o], sig[o])) if w50.min() <= NH_TARGET_50 <= w50.max() else None
    out = {'hearing': hearing, 'task': task().config(), 'snrs': SNRS, 'train': TRAIN, 'classifier': CLASSIFIER,
           'seg': SEG, 'words': WORDS, 'sr_channels': vp.SR_CHANNELS, 'ic_S': vp.IC_S, 'ic_gain': vp.IC_GAIN,
           'noise_place': vp.NOISE_PLACE, 'n_masker_tokens': N_MASKER_TOKENS, 'output': OUTPUT, 'seed': SEED, 'n_unit': N_UNIT,
           'sat_k': SAT_K if OUTPUT == 'poisson' else None, 'r_max': R_MAX if OUTPUT == 'poisson' else None,
           'target_win50': NH_TARGET_50, 'sigmas': sig.tolist(), 'win50': w50.tolist(),
           'best_sigma_grid': best, 'sigma_at_target': interp, 'curves': curves}
    json.dump(out, open(os.path.join(out_dir(), f'sigma_fit_{hearing}{feature_tag()}.json'), 'w'))
    print(f'best sigma on grid {best:g}; interpolated at {NH_TARGET_50} dB: {interp}', flush=True)
    return out


if __name__ == '__main__':
    flags = {'--sr': 'CGSIM_SR_CHANNELS', '--sr-scale': 'CGSIM_SR_SCALE', '--fps': 'CGSIM_FIBRES_PER_SECTION',
             '--S': 'CGSIM_IC_S', '--gain': 'CGSIM_IC_GAIN', '--noise': 'CGSIM_NOISE_PLACE',
             '--train': 'CGSIM_WIN_TRAIN', '--clf': 'CGSIM_WIN_CLF', '--seg': 'CGSIM_WIN_SEG',
             '--level': 'CGSIM_WIN_LEVEL', '--words': 'CGSIM_WIN_WORDS', '--jobs': 'CGSIM_N_JOBS',
             '--output': 'CGSIM_WIN_OUTPUT', '--sat-scale': 'CGSIM_WIN_SAT_SCALE', '--seed': 'CGSIM_WIN_SEED',
             '--n-unit': 'CGSIM_WIN_N_UNIT', '--quiet-trials': 'CGSIM_WIN_QUIET_TRIALS',
             '--pipeline': 'CGSIM_PIPELINE', '--out-trials': 'CGSIM_WIN_OUT_TRIALS',
             '--an-noise': 'CGSIM_AN_NOISE'}
    args = []
    for a in sys.argv[1:]:
        k, _, v = a.partition('=')
        if k in flags:
            os.environ[flags[k]] = v
        else:
            args.append(a)
    if len(args) < len(sys.argv) - 1:
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, '-I', os.path.abspath(__file__)] + args))
    if (TRAIN not in ('split', 'all', 'matched', 'quiet', 'snr24') or CLASSIFIER not in ('centroid', 'lda', 'poisson')
            or WORDS not in ('all', '1', '2') or vp.SR_CHANNELS not in vp.SR_GROUPINGS
            or OUTPUT not in ('gauss', 'poisson') or N_UNIT not in ('channel', 'ihc')):
        raise SystemExit(f'bad option: train={TRAIN} clf={CLASSIFIER} words={WORDS} sr={vp.SR_CHANNELS}')
    print(f'task {task().key}: level {LEVEL:g}, window {task().window:.3f} s; sr {vp.SR_CHANNELS}; '
          f'fibres {vp.FIBRES_PER_SECTION}; train {TRAIN}; classifier {CLASSIFIER}; seg {SEG:g} s; '
          f'words {WORDS}; S {vp.IC_S:g}; gain {vp.IC_GAIN:g} (noise {vp.NOISE_PLACE}); jobs {N_JOBS}', flush=True)
    cmd = args[0]
    hearing = args[1] if len(args) > 1 else 'NH'
    if cmd == 'tokens':
        run_trials(run_periphery(all_stimuli(), hearing), hearing)
    elif cmd == 'fit':
        fit_sigma(hearing, [float(x) for x in args[2].split(',')] if len(args) > 2 else None)
    elif cmd == 'curve':
        r = curve(float(args[2]), hearing)
        report(r, f'{hearing} sigma {float(args[2]):g}')
        json.dump(r, open(os.path.join(out_dir(), f'curve_{hearing}{feature_tag()}_sigma{float(args[2]):g}.json'), 'w'))
    else:
        raise SystemExit(f'unknown command {cmd}')
