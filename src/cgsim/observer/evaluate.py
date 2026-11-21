'''
Train/test bookkeeping for observers.

Observers must be tested on trials that were not used to train them;
otherwise the DVs overstate sensitivity, badly so for many features (see the
observer validation notes). Two schemes:

- :func:`train_test_dvs`: separate training and test sets.
- :func:`crossfit_dvs`: k-fold cross-fitting, so every trial serves as a test
  trial once while the observer is trained on the other folds. Useful when
  trials are expensive (each one is a cochlear simulation or a Poisson draw
  from a few cached tokens).
'''
import copy

import numpy as np


def train_test_dvs(observer, train_reference, train_target, test_reference, test_target):
    '''
    Fit ``observer`` on training trials and return DVs of the test trials.

    Returns
    -------
    dv_reference, dv_target : array
    '''
    observer.fit(train_reference, train_target)
    return observer.decision_variable(test_reference), observer.decision_variable(test_target)


def crossfit_dvs(observer, reference, target, n_folds=5, rng=None):
    '''
    Out-of-fold DVs from k-fold cross-fitting.

    Each class is split into ``n_folds`` folds at random. For each fold a copy
    of ``observer`` is trained on the other folds and gives the DVs of that
    fold.

    Parameters
    ----------
    observer : Observer
        Template; deep-copied per fold, so it is not modified.
    reference, target : array, shape (n_trials, n_features)
    n_folds : int
    rng : numpy.random.Generator, optional

    Returns
    -------
    dv_reference, dv_target : array
        Out-of-fold DVs, in the order of the input trials.

    Notes
    -----
    DVs from different folds come from slightly different weight vectors.
    Pooling them across folds (as ROC and n-AFC computations do) adds a small
    amount of variance relative to a single observer, which makes the
    estimate slightly conservative.
    '''
    rng = rng or np.random.default_rng()
    reference = np.asarray(reference, dtype=float)
    target = np.asarray(target, dtype=float)
    fold_r = rng.permutation(len(reference)) % n_folds
    fold_t = rng.permutation(len(target)) % n_folds
    dv_r = np.empty(len(reference))
    dv_t = np.empty(len(target))
    for k in range(n_folds):
        obs = copy.deepcopy(observer)
        obs.fit(reference[fold_r != k], target[fold_t != k])
        dv_r[fold_r == k] = obs.decision_variable(reference[fold_r == k])
        dv_t[fold_t == k] = obs.decision_variable(target[fold_t == k])
    return dv_r, dv_t
