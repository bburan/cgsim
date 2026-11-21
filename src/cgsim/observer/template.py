'''
Template-matching observer.

The template is the difference between the mean target and mean reference
feature vectors of the training trials. The DV of a test trial is the
projection of its (centred) features onto a weight vector derived from the
template:

``'none'``
    ``w = template``: cross-correlation with the template, the "optimal
    detector" of Dau et al. (1996) and the decision device of the Dau/CASP
    models. Ideal only if the noise is white (independent, equal variance).
``'diagonal'``
    ``w = template / var``: diagonal LDA. Ideal for independent noise with
    unequal variances across features (e.g., Poisson-like AN noise, where
    variance grows with rate).
``'shrinkage'``
    ``w = D^-1 (a * I + (1 - a) * R)^-1 D^-1 template`` with the pooled
    within-class correlation matrix ``R``, ``D = diag(sd)`` and the
    Ledoit-Wolf shrinkage ``a`` (or a fixed value), i.e. the covariance is
    shrunk towards its diagonal. ``a = 1`` gives the diagonal template;
    ``a = 0`` the full LDA template. Approaches the optimal linear template
    for correlated noise. Solved in the dual (trial) space when
    there are more features than trials, so 10^5 features cost no more than
    the trial-by-trial Gram matrix.
'''
import numpy as np

from ..registry import OBSERVER
from .base import Observer


def ledoit_wolf_from_gram(gram, n, p):
    '''
    Ledoit-Wolf shrinkage towards ``m * I`` from the Gram matrix of centred data.

    Parameters
    ----------
    gram : array, shape (n, n)
        ``Xc @ Xc.T`` of the centred data (rows = observations).
    n, p : int
        Number of observations and features.

    Returns
    -------
    shrinkage : float in [0, 1]
    m : float
        ``trace(S) / p`` with ``S = Xc.T @ Xc / n``.

    Notes
    -----
    Uses the Ledoit & Wolf (2004) estimator, with every Frobenius norm of
    p-by-p matrices rewritten in terms of the n-by-n Gram matrix so the cost
    does not depend on p.
    '''
    sq_norms = np.diag(gram)                      # ||x_k||^2
    m = sq_norms.sum() / (n * p)
    s_fro2 = np.sum(gram ** 2) / n ** 2           # ||S||_F^2
    d2 = s_fro2 - p * m ** 2                      # ||S - m I||_F^2
    # sum_k ||x_k x_k^T - S||_F^2 = sum_k ||x_k||^4 - 2 x_k^T S x_k + ||S||_F^2
    xsx = np.sum(gram ** 2, axis=1) / n           # x_k^T S x_k
    b2_bar = np.sum(sq_norms ** 2 - 2 * xsx + s_fro2) / n ** 2
    if d2 <= 0:
        return 1.0, m
    return float(np.clip(min(b2_bar, d2) / d2, 0, 1)), m


@OBSERVER.register('template')
class TemplateObserver(Observer):
    '''
    Template-matching observer (see module docstring).

    Parameters
    ----------
    normalization : {'diagonal', 'shrinkage', 'none'}
        How the template is weighted by the noise statistics. 'diagonal' is
        the default. 'shrinkage' is recommended when features are correlated
        (adjacent CFs/time bins): it was within about 0.1 d' of the best
        observer option in most
        synthetic tests: equal to 'diagonal' for independent noise and much
        better for correlated noise with enough training trials (50
        features, 1000 trials: d' 1.95 vs 0.69 of an ideal 2). It was not
        always best: with 1000 correlated features, cross-validated LDA was
        higher at 500 trials (0.95 vs 0.87) and 'diagonal' slightly higher at
        20-50 trials (see ``scripts/validate_observer.py``). Use 'none' for
        the Dau-style unweighted template.
    shrinkage : 'auto' or float
        Shrinkage for ``normalization='shrinkage'``: 'auto' (Ledoit-Wolf) or
        a fixed value in [0, 1].
    var_floor : float
        Variances are floored at ``var_floor`` times the mean variance so that
        silent features (zero variance) do not get infinite weight.
    '''

    def __init__(self, normalization='diagonal', shrinkage='auto', var_floor=1e-3):
        if normalization not in ('none', 'diagonal', 'shrinkage'):
            raise ValueError(f'Unknown normalization {normalization!r}')
        if shrinkage != 'auto' and not 0 <= float(shrinkage) <= 1:
            raise ValueError("shrinkage must be 'auto' or in [0, 1]")
        self.normalization = normalization
        self.shrinkage = shrinkage
        self.var_floor = var_floor

    def config(self):
        return {'normalization': self.normalization, 'shrinkage': self.shrinkage,
                'var_floor': self.var_floor}

    def fit(self, reference, target, template=None):
        '''
        Estimate the template and weights from training trials.

        Parameters
        ----------
        reference, target : array, shape (n_trials, n_features)
        template : array, shape (n_features,), optional
            Use this template (e.g. the noise-free expected difference, as in
            Dau et al.'s optimal detector) instead of the difference of the
            training means. The training trials then only supply the noise
            statistics for the weighting and the centring point.
        '''
        r = np.asarray(reference, dtype=float)
        t = np.asarray(target, dtype=float)
        if r.ndim != 2 or t.ndim != 2 or r.shape[1] != t.shape[1]:
            raise ValueError('reference and target must be (n_trials, n_features) with equal n_features')
        mu_r, mu_t = r.mean(0), t.mean(0)
        if template is None:
            self.template_ = mu_t - mu_r
        else:
            self.template_ = np.asarray(template, dtype=float)
            if self.template_.shape != mu_r.shape:
                raise ValueError(f'template shape {self.template_.shape} != feature shape {mu_r.shape}')
        self.center_ = 0.5 * (mu_r + mu_t)
        self.shrinkage_ = None
        if self.normalization == 'none':
            w = self.template_
        else:
            xc = np.concatenate([r - mu_r, t - mu_t])
            n, p = xc.shape
            # Pooled within-class variance with the unbiased (two-means) dof.
            dof = max(n - 2, 1)
            var = np.sum(xc ** 2, axis=0) / dof
            floor = self.var_floor * max(var.mean(), np.finfo(float).tiny)
            var = np.maximum(var, floor)
            if self.normalization == 'diagonal':
                w = self.template_ / var
            else:
                # Shrink the correlation matrix (covariance of standardised
                # features) towards I, i.e. the covariance towards its
                # diagonal: full shrinkage then equals the diagonal template.
                # Shrinking the raw covariance towards m * I instead would
                # collapse to the unweighted template when feature variances
                # differ, which is far from ideal for rate-like features.
                sd = np.sqrt(var)
                w = self._shrinkage_weights(xc / sd, self.template_ / sd, dof) / sd
        self.weights_ = w
        return self

    def _shrinkage_weights(self, xc, delta, dof):
        n, p = xc.shape
        gram = xc @ xc.T
        if self.shrinkage == 'auto':
            a, _ = ledoit_wolf_from_gram(gram, n, p)
        else:
            a = float(self.shrinkage)
        self.shrinkage_ = a
        m = np.trace(gram) / (dof * p)
        lam = a * m
        b = (1 - a) / dof
        if lam <= 0:
            # No shrinkage: plain (pseudo-)inverse of the sample covariance.
            return np.linalg.lstsq(xc.T @ xc / dof, delta, rcond=None)[0]
        if p <= n:
            cov = b * (xc.T @ xc)
            cov[np.diag_indices(p)] += lam
            return np.linalg.solve(cov, delta)
        # Woodbury: (lam I + b Xc^T Xc)^-1 = (I - b Xc^T (lam I + b Xc Xc^T)^-1 Xc) / lam
        inner = b * gram
        inner[np.diag_indices(n)] += lam
        return (delta - b * xc.T @ np.linalg.solve(inner, xc @ delta)) / lam

    def decision_variable(self, features):
        '''
        Projection of centred features onto the weights; shape (n_trials,).
        '''
        x = np.asarray(features, dtype=float)
        return (x - self.center_) @ self.weights_
