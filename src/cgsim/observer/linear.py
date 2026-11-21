'''
Linear classifiers from scikit-learn as observers.

The DV is the classifier's ``decision_function`` (signed distance from the
decision boundary, larger = target). Hyperparameters are chosen by
stratified k-fold cross-validation on the training trials only, so the test
trials stay independent.
'''
import numpy as np

from ..registry import OBSERVER
from .base import Observer


DEFAULT_SHRINKAGE_GRID = (0.0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
DEFAULT_C_GRID = tuple(np.logspace(-5, 3, 9))


@OBSERVER.register('linear')
class LinearObserver(Observer):
    '''
    Shrinkage LDA or L2-regularised logistic regression.

    Parameters
    ----------
    method : {'lda', 'logistic'}
        'lda' is :class:`sklearn.discriminant_analysis.LinearDiscriminantAnalysis`
        with the 'lsqr' solver; 'logistic' is L2-penalised
        :class:`sklearn.linear_model.LogisticRegression`.
    shrinkage : 'cv', 'auto' or float
        LDA covariance shrinkage: chosen by cross-validation over
        ``shrinkage_grid`` ('cv'), Ledoit-Wolf ('auto') or fixed. Features
        are standardised first, so the shrinkage target is the diagonal
        covariance (shrinkage = 1 is a diagonal LDA).
    C : 'cv' or float
        Inverse L2 penalty for logistic regression, cross-validated over
        ``C_grid`` or fixed. Features are standardised first, so one grid
        suits features of any scale.
    cv : int
        Number of stratified folds for hyperparameter selection.
    scoring : str
        scikit-learn scorer for cross-validation ('roc_auc' matches the
        observer's purpose: separating the DV distributions).
    max_dense_features : int
        LDA forms a p-by-p covariance matrix; above this many features it
        refuses (use ``TemplateObserver(normalization='shrinkage')``, which
        works in trial space, or pool features).
    random_state : int, optional
        Seed for the fold assignment.
    '''

    def __init__(self, method='lda', shrinkage='cv', C='cv', cv=5, scoring='roc_auc',
                 shrinkage_grid=DEFAULT_SHRINKAGE_GRID, C_grid=DEFAULT_C_GRID,
                 max_dense_features=5000, max_iter=2000, random_state=0):
        if method not in ('lda', 'logistic'):
            raise ValueError(f'Unknown method {method!r}')
        self.method = method
        self.shrinkage = shrinkage
        self.C = C
        self.cv = cv
        self.scoring = scoring
        self.shrinkage_grid = tuple(shrinkage_grid)
        self.C_grid = tuple(C_grid)
        self.max_dense_features = max_dense_features
        self.max_iter = max_iter
        self.random_state = random_state

    def config(self):
        return {'method': self.method, 'shrinkage': self.shrinkage, 'C': self.C, 'cv': self.cv,
                'scoring': self.scoring, 'shrinkage_grid': list(self.shrinkage_grid),
                'C_grid': [float(c) for c in self.C_grid]}

    def _folds(self, n_min):
        from sklearn.model_selection import StratifiedKFold
        # Each fold needs at least one trial of each class.
        return StratifiedKFold(n_splits=max(2, min(self.cv, n_min)), shuffle=True,
                               random_state=self.random_state)

    def fit(self, reference, target):
        '''
        Fit on training trials, choosing hyperparameters by cross-validation.

        Parameters
        ----------
        reference, target : array, shape (n_trials, n_features)
        '''
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        r = np.asarray(reference, dtype=float)
        t = np.asarray(target, dtype=float)
        x = np.concatenate([r, t])
        y = np.r_[np.zeros(len(r)), np.ones(len(t))]
        n_min = min(len(r), len(t))
        p = x.shape[1]

        if self.method == 'lda':
            if p > self.max_dense_features:
                raise ValueError(f'{p} features exceeds max_dense_features={self.max_dense_features}; '
                                 "pool features or use TemplateObserver(normalization='shrinkage')")
            # scikit-learn shrinks a fixed-value covariance towards a scaled
            # identity (it standardises only for 'auto'). Standardising first
            # makes the target the diagonal covariance, so shrinkage = 1 is
            # the diagonal LDA rather than the unweighted template.
            base = make_pipeline(StandardScaler(),
                                 LinearDiscriminantAnalysis(
                                     solver='lsqr',
                                     shrinkage=None if self.shrinkage == 'cv' else self.shrinkage))
            if self.shrinkage == 'cv':
                est = GridSearchCV(base, {'lineardiscriminantanalysis__shrinkage': list(self.shrinkage_grid)},
                                   cv=self._folds(n_min), scoring=self.scoring)
            else:
                est = base
        else:
            base = make_pipeline(StandardScaler(),
                                 LogisticRegression(C=1.0 if self.C == 'cv' else float(self.C),
                                                    max_iter=self.max_iter))
            if self.C == 'cv':
                est = GridSearchCV(base, {'logisticregression__C': list(self.C_grid)},
                                   cv=self._folds(n_min), scoring=self.scoring)
            else:
                est = base
        est.fit(x, y)
        self.estimator_ = est
        self.best_params_ = getattr(est, 'best_params_', None)
        return self

    def decision_variable(self, features):
        '''
        ``decision_function`` of the fitted classifier; shape (n_trials,).
        '''
        return np.asarray(self.estimator_.decision_function(np.asarray(features, dtype=float)))
