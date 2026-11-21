'''
Detection paradigms, signal detection theory and psychometric functions.

Observers produce one scalar decision variable (DV) per trial; larger DVs
favour the target. This module turns DVs of independent reference and target
test trials into performance for two paradigms and fits psychometric functions
to performance as a function of the stimulus value (e.g., modulation depth in
dB) to extract thresholds.

Go/no-go (1-interval yes/no)
    Hit and false-alarm (FA) rates at a criterion, d' (from a Gaussian fit to
    the DVs, from ROC area via ``d' = sqrt(2) * Phi^-1(AUC)`` and from the
    hit/FA z-scores) and criterion ``c``. Thresholds are taken at a fixed d'
    (default 1) or at a fixed hit rate with the criterion set to give a fixed
    FA rate.

n-AFC (default 3-AFC)
    One target and n-1 reference DVs per trial, each drawn from independent
    trials; the observer picks the interval with the largest DV. Proportion
    correct is computed either by sampling trials or exactly, as the
    expectation over all draws (lower variance, same mean).

Psychometric functions
    ``psi(x) = gamma + (1 - gamma - lapse) * F(x)`` with ``F`` logistic in the
    stimulus value, Weibull in its linear amplitude (a Gumbel function when
    the value is in dB), or the SDT form (default in :func:`run_detection`):
    d' a power of the linear amplitude, mapped to performance by the
    paradigm's own link (n-AFC Pc(d'), ROC area, yes/no Pc, hit rate).
    Fitted by maximum likelihood with binomial counts. On synthetic data
    with power-law d', logistic and Weibull fits bias the 3-AFC threshold by
    -0.2 to -1.1 dB (misspecification); with the SDT form the mean error was
    within 0.08 dB for every paradigm except go/no-go at a fixed FA rate of
    0.1 (-0.17 dB with d' proportional to amplitude; 200 test trials per
    class, see ``scripts/validate_observer.py``).
'''
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, ndtr, ndtri


DEFAULT_LAPSE_MAX = 0.06


################################################################################
# Signal detection theory
################################################################################
def _as_1d(x):
    x = np.asarray(x, dtype=float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError('decision variables must be finite')
    return x


def _win_probability(target, reference, n):
    '''
    Probability that each target DV beats n-1 independent reference DVs.

    Reference DVs are drawn with replacement from the empirical distribution
    of ``reference``. Ties are broken at random, so a target tied with k
    references wins with probability 1 / (k + 1). With ``F`` the fraction of
    references below the target and ``q`` the fraction equal to it, summing
    the binomial over k gives ``((F + q)**n - F**n) / (n * q)``.
    '''
    ref = np.sort(reference)
    lo = np.searchsorted(ref, target, side='left') / ref.size
    hi = np.searchsorted(ref, target, side='right') / ref.size
    q = hi - lo
    with np.errstate(invalid='ignore', divide='ignore'):
        p = np.where(q > 0, (hi ** n - lo ** n) / (n * np.where(q > 0, q, 1)), lo ** (n - 1))
    return p


def roc_auc(dv_reference, dv_target):
    '''
    Area under the ROC curve, P(target DV > reference DV) with ties as 1/2.
    '''
    return float(_win_probability(_as_1d(dv_target), _as_1d(dv_reference), 2).mean())


def dprime_from_auc(auc, n_reference=None, n_target=None):
    '''
    d' of an equal-variance Gaussian observer with ROC area ``auc``.

    ``d' = sqrt(2) * Phi^-1(AUC)``. If trial counts are given, AUC is clipped
    to ``[1 / (2 N), 1 - 1 / (2 N)]`` with ``N = min(n_reference, n_target)``
    so that perfect separation gives a large but finite d'.
    '''
    auc = np.asarray(auc, dtype=float)
    if n_reference is not None and n_target is not None:
        eps = 1 / (2 * min(n_reference, n_target))
        auc = np.clip(auc, eps, 1 - eps)
    return np.sqrt(2) * ndtri(auc)


def corrected_rate(k, n):
    '''
    Log-linear corrected rate (k + 0.5) / (n + 1), finite for k = 0 or n.
    '''
    return (np.asarray(k, dtype=float) + 0.5) / (np.asarray(n, dtype=float) + 1)


def gonogo_stats(dv_reference, dv_target, criterion=None, fa_rate=None):
    '''
    Go/no-go performance from DVs of independent reference and target trials.

    Parameters
    ----------
    dv_reference, dv_target : array
        DVs of reference (signal absent) and target (signal present) test
        trials.
    criterion : float, optional
        Respond "target" when DV > criterion. Default: the midpoint of the two
        DV means (an unbiased observer, c = 0) unless ``fa_rate`` is given.
    fa_rate : float, optional
        Place the criterion at the (1 - fa_rate) quantile of the reference
        DVs, giving this false-alarm rate.

    Returns
    -------
    dict
        ``hit``, ``fa`` (raw rates), ``dprime_rates`` and ``c`` (from
        log-linear corrected rates), ``dprime_gauss`` (difference of means
        over the RMS standard deviation), ``auc``, ``dprime_auc``,
        ``criterion``, ``n_reference``, ``n_target``.
    '''
    r = _as_1d(dv_reference)
    t = _as_1d(dv_target)
    if criterion is not None and fa_rate is not None:
        raise ValueError('give criterion or fa_rate, not both')
    if fa_rate is not None:
        criterion = float(np.quantile(r, 1 - fa_rate))
    elif criterion is None:
        criterion = 0.5 * (r.mean() + t.mean())
    k_hit = np.sum(t > criterion)
    k_fa = np.sum(r > criterion)
    zh = ndtri(corrected_rate(k_hit, t.size))
    zf = ndtri(corrected_rate(k_fa, r.size))
    sd = np.sqrt(0.5 * (r.var(ddof=1) + t.var(ddof=1)))
    auc = roc_auc(r, t)
    return {
        'hit': k_hit / t.size,
        'fa': k_fa / r.size,
        'dprime_rates': float(zh - zf),
        'c': float(-0.5 * (zh + zf)),
        'dprime_gauss': float((t.mean() - r.mean()) / sd) if sd > 0 else np.inf * np.sign(t.mean() - r.mean()),
        'auc': auc,
        'dprime_auc': float(dprime_from_auc(auc, r.size, t.size)),
        'criterion': float(criterion),
        'n_reference': r.size,
        'n_target': t.size,
    }


def pc_nafc_from_dprime(dprime, n=3):
    '''
    Proportion correct of an unbiased n-AFC observer with sensitivity d'.

    ``Pc = integral phi(x - d') * Phi(x)**(n - 1) dx`` for an equal-variance
    Gaussian observer that picks the interval with the largest DV. Computed
    by numerical integration on a dense grid (accurate to ~1e-10).

    Parameters
    ----------
    dprime : float or array
    n : int
        Number of intervals.
    '''
    d = np.atleast_1d(np.asarray(dprime, dtype=float))
    x = np.linspace(-12, 12, 4801)
    # Integrate over u = x - d' so one grid serves every d'.
    integrand = _PHI_PDF_GRID[None, :] * ndtr(x[None, :] + d[:, None]) ** (n - 1)
    pc = np.trapezoid(integrand, x, axis=-1)
    return pc if np.ndim(dprime) else float(pc[0])


_PHI_PDF_GRID = np.exp(-0.5 * np.linspace(-12, 12, 4801) ** 2) / np.sqrt(2 * np.pi)


@lru_cache(maxsize=16)
def _pc_table(n):
    # Pc(d') is strictly increasing, so a dense table inverts it by
    # interpolation (error < 1e-6 in d' for d' <= 8) far faster than root
    # finding inside bootstrap loops.
    d = np.linspace(0, 8, 8001)
    # Chunked so the integration grid stays ~20 MB.
    pc = np.concatenate([pc_nafc_from_dprime(d[i:i + 500], n) for i in range(0, d.size, 500)])
    return d, pc


def dprime_from_pc_nafc(pc, n=3):
    '''
    Inverse of :func:`pc_nafc_from_dprime` for 0 <= d' <= 8.

    Returns NaN for Pc below chance (1/n) and 8 for Pc at or above the Pc of
    d' = 8 (which is indistinguishable from 1 in practice).
    '''
    scalar = np.ndim(pc) == 0
    pc = np.atleast_1d(np.asarray(pc, dtype=float))
    d, p = _pc_table(int(n))
    out = np.interp(pc, p, d)
    out[pc < 1 / n] = np.nan
    return float(out[0]) if scalar else out


def nafc_pc(dv_reference, dv_target, n=3, method='exact', n_trials=None, rng=None):
    '''
    n-AFC proportion correct from DVs of independent test trials.

    Parameters
    ----------
    dv_reference, dv_target : array
        DVs of independent reference and target trials.
    n : int
        Number of intervals (one target, n - 1 references).
    method : {'exact', 'sample'}
        'sample' simulates ``n_trials`` trials, drawing one target and n - 1
        reference DVs with replacement and picking the largest (ties at
        random). 'exact' returns the expectation of that procedure over all
        draws, which has the same mean and less variance.
    n_trials : int, optional
        Number of simulated trials for 'sample' (default: number of target
        DVs).
    rng : numpy.random.Generator, optional
        Needed for 'sample'.

    Returns
    -------
    float
    '''
    r = _as_1d(dv_reference)
    t = _as_1d(dv_target)
    if method == 'exact':
        return float(_win_probability(t, r, n).mean())
    if method != 'sample':
        raise ValueError(f'Unknown method {method!r}')
    if rng is None:
        raise ValueError("method='sample' needs rng")
    n_trials = n_trials or t.size
    tt = rng.choice(t, n_trials)
    rr = rng.choice(r, (n_trials, n - 1))
    best = rr.max(axis=1)
    n_tied = (rr == tt[:, None]).sum(axis=1)
    win = (tt > best).astype(float)
    tie = (tt == best)
    win[tie] = 1 / (n_tied[tie] + 1)
    # A tied trial is right with probability 1 / (ties + 1); draw it.
    if np.any(tie):
        win[tie] = rng.random(tie.sum()) < win[tie]
    return float(win.mean())


################################################################################
# Psychometric functions
################################################################################
_CORE = {
    'logistic': expit,
    # Weibull in linear amplitude = Gumbel (log-Weibull) in log amplitude.
    'weibull': lambda z: -np.expm1(-np.exp(np.clip(z, -50, 50))),
}

_CORE_INV = {
    'logistic': lambda f: np.log(f / (1 - f)),
    'weibull': lambda f: np.log(-np.log1p(-f)),
}


def link_function(link):
    '''
    Performance as a function of d' for a paradigm (vectorised callable).

    Parameters
    ----------
    link : tuple
        ``('nafc', n)``: unbiased n-AFC Pc; ``('yn',)``: unbiased yes/no Pc,
        ``Phi(d' / 2)``; ``('auc',)``: ROC area = 2AFC Pc, ``Phi(d' / sqrt(2))``;
        ``('hit', fa)``: hit rate with the criterion set for FA rate ``fa``,
        ``Phi(d' - z(1 - fa))``.
    '''
    kind = link[0]
    if kind == 'nafc':
        d_tab, p_tab = _pc_table(int(link[1]))
        return lambda d: np.interp(d, d_tab, p_tab)
    if kind == 'yn':
        return lambda d: ndtr(np.asarray(d) / 2)
    if kind == 'auc':
        return lambda d: ndtr(np.asarray(d) / np.sqrt(2))
    if kind == 'hit':
        z = ndtri(1 - float(link[1]))
        return lambda d: ndtr(np.asarray(d) - z)
    raise ValueError(f'Unknown link {link!r}')


class PsychometricFunction:
    '''
    Psychometric function of the stimulus value x.

    Classical families: ``psi(x) = guess + (1 - guess - lapse) * F(slope *
    (t(x) - location))``. SDT family ('dprime'): ``psi(x) = guess + (1 -
    guess - lapse) * (L(d'(x)) - guess) / (1 - guess)`` with
    ``d'(x) = exp(slope * (t(x) - location))`` and the paradigm's link ``L``
    (performance as a function of d'; see :func:`link_function`).

    Parameters
    ----------
    family : {'dprime', 'logistic', 'weibull'}
        'dprime' assumes d' grows as a power of the linear amplitude
        (``d' = (a / alpha)**beta``; ``slope`` = beta, ``location`` = ln
        alpha, where d' = 1) and maps it to performance with the
        paradigm's link, so it fits any paradigm with the same two
        parameters and is exact for an equal-variance Gaussian observer with
        power-law sensitivity. 'logistic' is logistic in x. 'weibull' is
        ``1 - exp(-(a / alpha)**beta)`` in the linear amplitude ``a``, i.e.
        ``F(z) = 1 - exp(-exp(z))`` with ``t = ln(a)``.
    value_scale : {'db', 'linear'}
        How x maps to linear amplitude for 'weibull' and 'dprime':
        ``a = 10**(x / 20)`` for 'db' (x may be negative), ``a = x`` for
        'linear' (x > 0). Ignored by 'logistic'.
    guess : float
        Lower asymptote (1/n for n-AFC).
    link : tuple, optional
        Link for 'dprime' (see :func:`link_function`); required for it.
    '''

    def __init__(self, family='logistic', value_scale='db', guess=0.0, link=None):
        if family not in _CORE and family != 'dprime':
            raise ValueError(f"Unknown family {family!r}; use {list(_CORE) + ['dprime']}")
        if value_scale not in ('db', 'linear'):
            raise ValueError("value_scale must be 'db' or 'linear'")
        if family == 'dprime':
            if link is None:
                raise ValueError("family='dprime' needs a link")
            self._link = link_function(link)
            # Dense table to invert the link (monotone in d').
            self._d_grid = np.concatenate([np.linspace(0, 8, 4001), np.linspace(8.01, 40, 200)])
            self._p_grid = self._link(self._d_grid)
        self.family = family
        self.value_scale = value_scale
        self.guess = float(guess)
        self.link = link

    def transform(self, x):
        '''
        Stimulus value -> axis on which F is location/scale (t).
        '''
        x = np.asarray(x, dtype=float)
        if self.family == 'logistic':
            return x
        if self.value_scale == 'db':
            return x * np.log(10) / 20
        if np.any(x <= 0):
            raise ValueError(f"{self.family} with value_scale='linear' needs positive values")
        return np.log(x)

    def inverse_transform(self, t):
        t = np.asarray(t, dtype=float)
        if self.family == 'logistic':
            return t
        if self.value_scale == 'db':
            return t * 20 / np.log(10)
        return np.exp(t)

    def __call__(self, x, location, slope, lapse=0.0):
        '''
        Evaluate psi at x. ``location`` is on the transformed axis.
        '''
        z = slope * (self.transform(x) - location)
        if self.family == 'dprime':
            f = (self._link(np.exp(np.clip(z, -50, 5))) - self.guess) / (1 - self.guess)
        else:
            f = _CORE[self.family](z)
        return self.guess + (1 - self.guess - lapse) * f

    def threshold(self, p, location, slope, lapse=0.0):
        '''
        Stimulus value at which psi = p (NaN if p is outside the range).
        '''
        f = (p - self.guess) / (1 - self.guess - lapse)
        if not 0 < f < 1:
            return np.nan
        if self.family == 'dprime':
            target = self.guess + f * (1 - self.guess)
            if target >= self._p_grid[-1] or target <= self._p_grid[0]:
                return np.nan
            d = np.interp(target, self._p_grid, self._d_grid)
            return float(self.inverse_transform(location + np.log(d) / slope))
        return float(self.inverse_transform(location + _CORE_INV[self.family](f) / slope))


def _neg_log_lik(p, k, n):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.sum(k * np.log(p) + (n - k) * np.log1p(-p))


def _range_flag(p_obs, criterion):
    if np.all(p_obs < criterion):
        return 'above_range'
    if np.all(p_obs > criterion):
        return 'below_range'
    return 'ok'


def _fit_once(psi, t, x, k, n, lapse, lapse_max, starts):
    span = max(np.ptp(t), 1e-6)
    bounds = [(t.min() - 3 * span, t.max() + 3 * span), (np.log(0.05 / span), np.log(200 / span))]
    if lapse:
        bounds.append((0.0, lapse_max))

    def nll(theta):
        lam = theta[2] if lapse else 0.0
        return _neg_log_lik(psi(x, theta[0], np.exp(theta[1]), lam), k, n)

    best = None
    for s in starts:
        res = optimize.minimize(nll, s, method='L-BFGS-B', bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best


def _starts(t, lapse, n_grid=5):
    span = max(np.ptp(t), 1e-6)
    locs = np.linspace(t.min(), t.max(), n_grid)
    slopes = np.log(np.array([2.0, 8.0]) / span)
    starts = []
    for a in locs:
        for s in slopes:
            starts.append([a, s] + ([0.01] if lapse else []))
    return starts


def fit_psychometric(x, k, n, criterion, guess=0.0, family='logistic', value_scale='db',
                     lapse=False, lapse_max=DEFAULT_LAPSE_MAX, n_boot=0, bootstrap='parametric',
                     ci=0.95, rng=None, link=None):
    '''
    Maximum-likelihood psychometric fit and threshold at ``criterion``.

    Parameters
    ----------
    x : array
        Stimulus values (the adaptive variable, e.g. depth in dB).
    k, n : array
        Number correct (may be non-integer, e.g. Pc * n from an exact n-AFC
        estimate) and number of trials at each value.
    criterion : float
        Performance level that defines threshold (e.g. 0.707).
    guess : float
        Lower asymptote of psi (1/n for n-AFC).
    family, value_scale : str
        See :class:`PsychometricFunction`.
    link : tuple, optional
        Paradigm link, required for ``family='dprime'`` (see
        :func:`link_function`).
    lapse : bool
        Fit a lapse rate in [0, lapse_max]; otherwise lapse = 0.
    n_boot : int
        Number of bootstrap fits for the threshold CI (0 = none).
    bootstrap : {'parametric', 'nonparametric'}
        Resample counts from the fitted psi ('parametric') or from the
        observed proportions ('nonparametric'), as binomial draws.
    ci : float
        Coverage of the percentile CI.
    rng : numpy.random.Generator, optional

    Returns
    -------
    dict
        ``threshold`` (NaN when performance never crosses the criterion),
        ``flag`` ('ok', 'above_range', 'below_range', 'extrapolated',
        'fit_failed'), ``location``, ``slope``, ``lapse``, ``nll``,
        ``threshold_interp`` (linear interpolation of the observed
        proportions), and, with bootstrap, ``ci_low``, ``ci_high``,
        ``boot_se`` and ``boot_frac_out`` (fraction of bootstrap samples that
        did not cross the criterion; these count as +/- infinity in the
        percentile CI so that it stays conservative).
    '''
    x = np.asarray(x, dtype=float)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    order = np.argsort(x)
    x, k, n = x[order], k[order], n[order]
    psi = PsychometricFunction(family, value_scale, guess, link)
    t = psi.transform(x)
    p_obs = k / n
    out = {'family': family, 'criterion': criterion, 'guess': guess,
           'threshold_interp': _interp_threshold(x, p_obs, criterion)}

    def threshold_from(res):
        lam = res.x[2] if lapse else 0.0
        return psi.threshold(criterion, res.x[0], np.exp(res.x[1]), lam)

    res = _fit_once(psi, t, x, k, n, lapse, lapse_max, _starts(t, lapse))
    flag = _range_flag(p_obs, criterion)
    out.update({'location': float(psi.inverse_transform(res.x[0])), 'slope': float(np.exp(res.x[1])),
                'lapse': float(res.x[2]) if lapse else 0.0, 'nll': float(res.fun)})
    thr = threshold_from(res)
    if flag == 'ok':
        if not np.isfinite(thr):
            flag = 'fit_failed'
        elif thr < x.min() or thr > x.max():
            flag = 'extrapolated'
    out['threshold'] = thr if flag in ('ok', 'extrapolated') else np.nan
    out['flag'] = flag

    if n_boot:
        rng = rng or np.random.default_rng()
        lam = res.x[2] if lapse else 0.0
        p_gen = psi(x, res.x[0], np.exp(res.x[1]), lam) if bootstrap == 'parametric' else p_obs
        if bootstrap not in ('parametric', 'nonparametric'):
            raise ValueError(f'Unknown bootstrap {bootstrap!r}')
        n_int = np.maximum(np.round(n).astype(int), 1)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            kb = rng.binomial(n_int, p_gen).astype(float)
            fb = _range_flag(kb / n_int, criterion)
            if fb == 'above_range':
                boots[b] = np.inf
                continue
            if fb == 'below_range':
                boots[b] = -np.inf
                continue
            rb = _fit_once(psi, t, x, kb, n_int, lapse, lapse_max, [res.x])
            boots[b] = threshold_from(rb)
        out.update(_summarise_boot(boots, ci))
    return out


def _summarise_boot(boots, ci):
    boots = np.where(np.isnan(boots), np.inf, boots)
    a = (1 - ci) / 2
    finite = boots[np.isfinite(boots)]
    return {'ci_low': float(np.quantile(boots, a, method='linear')) if boots.size else np.nan,
            'ci_high': float(np.quantile(boots, 1 - a, method='linear')) if boots.size else np.nan,
            'boot_se': float(finite.std(ddof=1)) if finite.size > 1 else np.nan,
            'boot_frac_out': float(np.mean(~np.isfinite(boots)))}


def _interp_threshold(x, p, criterion):
    '''
    First upward crossing of ``criterion`` by linear interpolation (NaN if none).
    '''
    above = p >= criterion
    if above.all() or not above.any():
        return np.nan
    i = int(np.argmax(above))
    if i == 0:
        return np.nan
    x0, x1, p0, p1 = x[i - 1], x[i], p[i - 1], p[i]
    return float(x0 + (criterion - p0) * (x1 - x0) / (p1 - p0))


################################################################################
# Paradigm specifications and the detection runner
################################################################################
def parse_paradigm(spec):
    '''
    Normalise a paradigm specification (dict, as in experiment configs).

    n-AFC: ``{'type': 'nafc', 'n': 3, 'criterion': 0.707, 'method': 'exact'}``.
    ``criterion`` defaults to the Pc of ``criterion_dprime`` if that is
    given, else to 0.707 for n = 2 or 3 and to the midpoint between chance
    and 1 for other n.

    Go/no-go: ``{'type': 'gonogo', 'criterion_dprime': 1.0,
    'dprime': 'auc'}`` thresholds at d' = 1 where d' comes from ROC area
    ('auc', distribution-free), the Gaussian fit ('gauss') or the rates of an
    unbiased observer ('rates'). For 'auc' the fitted performance is the ROC
    area itself (criterion ``Phi(d'_crit / sqrt(2))``); for 'gauss' and
    'rates' it is the equivalent unbiased yes/no proportion correct
    ``Phi(d' / 2)`` with ``n_reference + n_target`` trials. With
    ``'fa_rate': 0.1`` the criterion is set per value to give that FA rate
    and the hit rate is fitted (lower asymptote = FA rate); threshold is at
    ``criterion_hit`` (default: the hit rate equivalent to
    ``criterion_dprime``, ``Phi(d'_crit - z(1 - fa_rate))``).
    '''
    spec = dict(spec)
    kind = spec.get('type', 'nafc')
    if kind == 'nafc':
        n = int(spec.get('n', 3))
        if 'criterion' in spec:
            crit = float(spec['criterion'])
        elif 'criterion_dprime' in spec:
            crit = pc_nafc_from_dprime(float(spec['criterion_dprime']), n)
        elif n in (2, 3):
            # 70.7% (2-down 1-up) is the convention for 2- and 3-AFC tracks.
            crit = 0.707
        else:
            crit = 0.5 * (1 + 1 / n)
        spec.update(type='nafc', n=n, criterion=crit, method=spec.get('method', 'exact'))
        spec.setdefault('label', f'{n}afc')
        spec['guess'] = 1 / n
        spec['measure'] = 'pc'
        spec['link'] = ('nafc', n)
    elif kind == 'gonogo':
        dcrit = float(spec.get('criterion_dprime', 1.0))
        spec['criterion_dprime'] = dcrit
        spec.setdefault('dprime', 'auc')
        if spec['dprime'] not in ('auc', 'gauss', 'rates'):
            raise ValueError("gonogo 'dprime' must be 'auc', 'gauss' or 'rates'")
        fa = spec.get('fa_rate')
        if fa is not None:
            fa = float(fa)
            spec['criterion'] = float(spec.get('criterion_hit', stats.norm.cdf(dcrit - stats.norm.ppf(1 - fa))))
            spec['guess'] = fa
            spec['measure'] = 'hit'
            spec['link'] = ('hit', fa)
        elif spec['dprime'] == 'auc':
            # Fit the ROC area itself (= 2AFC Pc): unlike d'_auc it needs no
            # clipping at AUC = 1, which would act as a spurious lapse rate
            # and bias the threshold low.
            spec['criterion'] = float(stats.norm.cdf(dcrit / np.sqrt(2)))
            spec['guess'] = 0.5
            spec['measure'] = 'auc'
            spec['link'] = ('auc',)
        else:
            spec['criterion'] = float(stats.norm.cdf(dcrit / 2))
            spec['guess'] = 0.5
            spec['measure'] = 'pc_yn'
            spec['link'] = ('yn',)
        spec.setdefault('label', 'gonogo')
    else:
        raise ValueError(f'Unknown paradigm type {kind!r}')
    return spec


def paradigm_performance(dv_reference, dv_target, paradigm, rng=None):
    '''
    Performance of one paradigm at one stimulus value.

    Returns
    -------
    dict
        ``performance`` (the fitted measure), ``n`` (binomial weight) and
        paradigm-specific statistics (hit, fa, d' variants, c, auc or pc).
    '''
    p = paradigm if 'measure' in paradigm else parse_paradigm(paradigm)
    r = _as_1d(dv_reference)
    t = _as_1d(dv_target)
    if p['type'] == 'nafc':
        pc = nafc_pc(r, t, p['n'], p['method'], p.get('n_trials'), rng)
        n_trials = p.get('n_trials') or t.size
        return {'performance': pc, 'n': n_trials, 'pc': pc,
                'dprime': dprime_from_pc_nafc(np.clip(pc, 1 / p['n'], 1 - 0.5 / n_trials), p['n'])}
    s = gonogo_stats(r, t, criterion=p.get('criterion_dv'), fa_rate=p.get('fa_rate'))
    if p['measure'] == 'hit':
        perf, n = s['hit'], s['n_target']
    elif p['measure'] == 'auc':
        # Binomial weight: harmonic mean of the trial counts, the n of a
        # 2AFC experiment with similar precision (CIs should come from the
        # DV bootstrap, which uses the actual sampling variance).
        perf, n = s['auc'], 2 / (1 / s['n_reference'] + 1 / s['n_target'])
    else:
        perf, n = float(ndtr(s[f"dprime_{p['dprime']}"] / 2)), s['n_reference'] + s['n_target']
    s['dprime'] = s[f"dprime_{p['dprime']}"]
    return {'performance': perf, 'n': n, **s}


def _get_dvs(d, value):
    if isinstance(d, dict):
        return d[value]
    return d


def run_detection(dv_reference_by_value, dv_target_by_value, paradigms=({'type': 'nafc', 'n': 3},),
                  family='dprime', value_scale='db', lapse=False, n_boot=0, bootstrap='dv',
                  ci=0.95, seed=None, labels=None):
    '''
    Performance and thresholds for each paradigm from test-trial DVs.

    Parameters
    ----------
    dv_reference_by_value : dict of value -> array, or array
        DVs of reference test trials at each stimulus value. Reference stimuli
        do not depend on the value, but the observer is usually retrained per
        value, so per-value arrays are accepted; a single array is shared.
    dv_target_by_value : dict of value -> array
        DVs of target test trials at each stimulus value (the adaptive
        variable, e.g. modulation depth in dB).
    paradigms : sequence of dict
        Paradigm specifications (see :func:`parse_paradigm`).
    family, value_scale, lapse : see :func:`fit_psychometric`.
    n_boot : int
        Bootstrap samples for threshold CIs (0 = none).
    bootstrap : {'dv', 'parametric', 'nonparametric'}
        'dv' resamples the reference and target DVs with replacement at every
        value and recomputes performance, which carries the actual sampling
        variance of each performance measure (including the exact n-AFC and
        ROC-based estimates). 'parametric' and 'nonparametric' resample
        binomial counts (see :func:`fit_psychometric`). None of these include
        the variability of the trained observer itself.
    ci : float
        CI coverage.
    seed : int or numpy.random.Generator, optional
    labels : dict, optional
        Extra columns (e.g. condition labels) added to both tables.

    Returns
    -------
    performance : pandas.DataFrame
        One row per value and paradigm: ``value``, ``paradigm``, ``measure``,
        ``performance``, ``n`` and the paradigm statistics.
    thresholds : pandas.DataFrame
        One row per paradigm: ``threshold``, ``flag``, ``criterion``,
        ``ci_low``, ``ci_high``, fit parameters.
    '''
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    values = sorted(dv_target_by_value)
    labels = labels or {}
    perf_rows, thr_rows = [], []
    for spec in paradigms:
        p = parse_paradigm(spec)
        rows = []
        for v in values:
            res = paradigm_performance(_get_dvs(dv_reference_by_value, v), dv_target_by_value[v], p, rng)
            rows.append({'value': v, 'paradigm': p['label'], 'measure': p['measure'], **res})
        perf_rows.extend(rows)
        x = np.array(values, dtype=float)
        perf = np.array([r['performance'] for r in rows])
        n = np.array([r['n'] for r in rows], dtype=float)
        boot_kind = bootstrap if bootstrap != 'dv' else 'parametric'
        fit = fit_psychometric(x, perf * n, n, p['criterion'], guess=p['guess'], family=family,
                               value_scale=value_scale, lapse=lapse,
                               n_boot=n_boot if bootstrap != 'dv' else 0, bootstrap=boot_kind,
                               ci=ci, rng=rng, link=p['link'])
        if n_boot and bootstrap == 'dv':
            fit.update(_dv_bootstrap(dv_reference_by_value, dv_target_by_value, values, p, fit,
                                     family, value_scale, lapse, n_boot, ci, rng))
        thr_rows.append({'paradigm': p['label'], 'type': p['type'], 'measure': p['measure'],
                         'value_scale': value_scale, **fit})
    perf_df = pd.DataFrame(perf_rows)
    thr_df = pd.DataFrame(thr_rows)
    for k, v in labels.items():
        perf_df[k] = v
        thr_df[k] = v
    return perf_df, thr_df


def _dv_bootstrap(dv_ref, dv_tgt, values, p, fit, family, value_scale, lapse, n_boot, ci, rng):
    x = np.array(values, dtype=float)
    psi = PsychometricFunction(family, value_scale, p['guess'], p['link'])
    t = psi.transform(x)
    start = [psi.transform(fit['location']), np.log(fit['slope'])] + ([fit['lapse']] if lapse else [])
    shared_ref = not isinstance(dv_ref, dict)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        if shared_ref:
            r0 = _as_1d(dv_ref)
            rb_shared = rng.choice(r0, r0.size)
        perf = np.empty(x.size)
        n = np.empty(x.size)
        for i, v in enumerate(values):
            if shared_ref:
                rb = rb_shared
            else:
                r0 = _as_1d(dv_ref[v])
                rb = rng.choice(r0, r0.size)
            t0 = _as_1d(dv_tgt[v])
            res = paradigm_performance(rb, rng.choice(t0, t0.size), p, rng)
            perf[i], n[i] = res['performance'], res['n']
        fb = _range_flag(perf, p['criterion'])
        if fb != 'ok':
            boots[b] = np.inf if fb == 'above_range' else -np.inf
            continue
        res = _fit_once(psi, t, x, perf * n, n, lapse, DEFAULT_LAPSE_MAX, [start])
        lam = res.x[2] if lapse else 0.0
        boots[b] = psi.threshold(p['criterion'], res.x[0], np.exp(res.x[1]), lam)
    return _summarise_boot(boots, ci)


def dvs_by_value_from_dprime(dprime_by_value, n_reference, n_target, rng):
    '''
    Synthetic equal-variance Gaussian DVs with a given d' at each value.

    Useful for testing paradigms and fits: reference DVs ~ N(0, 1), target
    DVs ~ N(d', 1), independent across values.

    Returns
    -------
    dv_reference, dv_target : dict of value -> array
    '''
    ref, tgt = {}, {}
    for v, d in dprime_by_value.items():
        ref[v] = rng.standard_normal(n_reference)
        tgt[v] = rng.standard_normal(n_target) + d
    return ref, tgt
