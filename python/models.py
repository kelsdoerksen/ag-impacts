"""
Model registry for yield prediction.
Instantiate with a model type string; the class wraps fit/predict/score
and exposes feature_importances_ when available.

Supported types:
    rf    — RandomForestRegressor
    gbm   — GradientBoostingRegressor
    xgb   — XGBRegressor (requires xgboost package)
    ridge — RidgeCV, standardised (linear, heavily regularised)
    enet  — ElasticNetCV, standardised (linear, sparse + regularised)
    tabpfn — TabPFN v2, a transformer pretrained on synthetic tabular tasks
             (pip install "tabpfn>=6.4,<7"; see TabPFNModel)

WHY LINEAR MODELS BELONG HERE

The ensembles calibrate their flexibility to the ROW count, and for seasonal
climate features that count is misleading. The part of yield that weather moves
is largely a common year effect -- districts within a year share their weather,
so their residuals are correlated (r ~ 0.28 for Zambian maize). The number of
independent realisations is therefore closer to the number of YEARS (tens) than
the number of district-years (thousands). A 200-tree forest against ~33
effective points fits idiosyncrasy and carries it into the held-out year as
noise, which shows up as a strongly negative anomaly R2 next to a healthy
absolute R2.

Ridge is the natural counterpart: its capacity is set by a penalty chosen on the
data rather than by the row count, and where there is no signal it shrinks
towards the mean instead of inventing one. Both linear models standardise first,
inside the pipeline, so the penalty is applied on comparable scales and the fold
statistics are learned on training rows only.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor,
                              RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# XGBoost, set up against overfitting. The effective sample size for weather
# is the number of years, not rows, so the trees are kept shallow and leaves
# large, rows and columns are subsampled, leaf weights are shrunk, and the
# number of trees is not fixed but chosen per fold on held-out training years
# (YieldModel._fit_xgb_early_stopped). n_estimators is only the ceiling.
#   max_depth 3        interactions of at most three features
#   min_child_weight   >= this many rows per leaf (squared error: hessian 1/row)
#   reg_lambda 10      L2 shrinkage of leaf weights; unit-free, so it acts the
#                      same on kg/ha, % and z-score targets
#   learning_rate .03  small steps, so early stopping has a fine grid
XGB_REG_PARAMS = dict(n_estimators=1000, max_depth=3, learning_rate=0.03,
                      min_child_weight=50, subsample=0.7, colsample_bytree=0.7,
                      reg_lambda=10.0, tree_method="hist")
# Log-loss hessians are p(1-p) <= 0.25 per row, so a smaller min_child_weight
# still means >= ~40 rows per leaf.
XGB_CLF_PARAMS = dict(n_estimators=1000, max_depth=3, learning_rate=0.03,
                      min_child_weight=10, subsample=0.7, colsample_bytree=0.7,
                      reg_lambda=10.0, tree_method="hist")
XGB_ES_FRAC = 0.2        # share of training years held out to stop on
XGB_ES_ROUNDS = 50       # stop after this many rounds without improvement
XGB_ES_MIN_YEARS = 6     # below this, no early stopping (fit the cap)

SUPPORTED_MODELS = ["rf", "gbm", "xgb", "ridge", "enet", "mlp", "logreg", "tabpfn"]

# Which models can do which job. ridge/enet are least-squares regressors and
# logreg is a classifier; the rest do both.
TASKS = ["regress", "classify"]
REGRESSORS  = ["rf", "gbm", "xgb", "ridge", "enet", "mlp", "tabpfn"]
CLASSIFIERS = ["rf", "gbm", "xgb", "mlp", "logreg", "tabpfn"]

# TabPFN v2's context limit: it was pretrained on tasks of up to 10k rows and
# 500 features, and attention cost grows with the square of the context.
TABPFN_MAX_ROWS = 10_000
TABPFN_MAX_FEATURES = 500

# Weight decay for the MLP, chosen by grouped CV like the ridge penalty. The
# useful value spans orders of magnitude for the same reason it does there, but
# the grid is deliberately coarse: every extra point costs n_splits network
# fits inside every outer fold, and the selection only has to find the right
# order of magnitude. Four points over six decades does that.
MLP_ALPHAS = np.logspace(-3, 3, 4)

# Spanning ten orders of magnitude: the useful penalty is tiny when the features
# genuinely carry the signal and enormous when they do not, and which regime a
# given AOI/feature-space lands in is exactly what these runs are measuring.
RIDGE_ALPHAS = np.logspace(-3, 7, 41)


class GroupedRidgeCV(RegressorMixin, BaseEstimator):
    """Ridge whose penalty is chosen by grouped CV, falling back to row-wise.

    Inherits BaseEstimator so Pipeline can introspect it: from scikit-learn 1.6
    `check_is_fitted` goes through `get_tags`, which needs `__sklearn_tags__`,
    and a plain class raises AttributeError at predict time rather than at fit.
    RegressorMixin goes first so BaseEstimator sits rightmost in the MRO, as
    sklearn requires.

    Why not sklearn's RidgeCV directly: its default generalised CV holds out one
    ROW at a time, which assumes rows are independent. Seasonal climate features
    are shared across the districts of a country in a given year, so holding out
    one district-year leaves 70 near-duplicates of it in the training set. The CV
    error therefore looks far better than it is at every alpha, and the selected
    penalty comes out much too small -- the same effective-sample-size mistake
    the forest makes, now inside the regularisation that was supposed to fix it.

    Measured on a synthetic panel with a target unrelated to the features,
    row-wise GCV picked alpha=178 and left coefficients up to 0.28; holding out
    whole years drives alpha to the top of the grid and the coefficients to zero,
    which is the honest answer.

    So when `groups` are supplied at fit time (the training rows' YEARS), alpha
    is chosen by holding out whole groups. Without groups it falls back to
    RidgeCV, which is correct for genuinely independent rows.
    """

    def __init__(self, alphas=RIDGE_ALPHAS, n_splits: int = 5):
        # Stored verbatim, not coerced: sklearn's get_params/clone contract is
        # that __init__ records its arguments untouched.
        self.alphas = alphas
        self.n_splits = n_splits

    def fit(self, X, y, groups=None):
        from sklearn.linear_model import Ridge
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        alphas = np.asarray(self.alphas, dtype=float)

        n_groups = 0 if groups is None else len(np.unique(groups))
        if groups is None or n_groups < 3:
            base = RidgeCV(alphas=alphas).fit(X, y)
            self.alpha_ = float(base.alpha_)
            self.n_groups_ = n_groups
        else:
            from sklearn.model_selection import GroupKFold
            splits = list(GroupKFold(n_splits=min(self.n_splits, n_groups)).split(X, y, groups))
            err = np.zeros(len(alphas))
            for tr, te in splits:
                for i, a in enumerate(alphas):
                    r = Ridge(alpha=a).fit(X[tr], y[tr])
                    err[i] += float(((y[te] - r.predict(X[te])) ** 2).sum())
            self.alpha_ = float(alphas[int(np.argmin(err))])
            self.n_groups_ = n_groups
            self.cv_curve_ = err / len(y)

        self._est = Ridge(alpha=self.alpha_).fit(X, y)
        self.coef_ = self._est.coef_
        self.intercept_ = self._est.intercept_
        return self

    def predict(self, X):
        return self._est.predict(np.asarray(X, dtype=float))

    def score(self, X, y):
        return self._est.score(np.asarray(X, dtype=float), np.asarray(y, dtype=float))


class TabPFNModel(BaseEstimator):
    """TabPFN v2 behind the fit/predict interface the fold runners use.

    WHAT IT IS. A transformer pretrained on millions of synthetic tabular
    tasks, which "fits" by taking the training rows as context and predicts
    in one forward pass -- in-context learning, not gradient descent. Built
    for exactly the regime most AOIs are in (hundreds to a few thousand rows,
    tens of features), where a forest has too little data to tune itself.

    No hyperparameters are selected, so there is no inner CV to group by
    year, and so nothing for the held-out year to leak into.

    THE ROW CAP. Above TABPFN_MAX_ROWS (US, BR, AR pooled) the context is
    subsampled -- by YEAR-STRATIFIED random rows, so every training year stays
    represented. Recorded in n_context_ so a capped fit is visible.

    VERSION. Always the open v2 checkpoint, requested explicitly. tabpfn >= 6
    defaults to the gated 2.5 weights, and with an HF token configured it
    would silently use them -- a different model under the same name. Pinning
    V2 keeps runs comparable across machines. (2.2.1, the last release that
    defaulted to v2, pins pandas < 3 and scikit-learn < 1.7; 6.4.1 has no such
    pins and gives identical v2 predictions, checked 2026-12-01.) Weights
    download from Hugging Face on first use, no token needed.
    """

    def __init__(self, task: str = "regress", random_state: int = 42,
                 n_estimators: int = 8, device: str = "auto",
                 max_rows: int = TABPFN_MAX_ROWS):
        self.task = task
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.device = device
        self.max_rows = max_rows

    def _est(self):
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
        except ImportError as exc:
            raise ImportError(
                'tabpfn is not installed: pip install "tabpfn>=6.4,<7"') from exc
        cls = TabPFNClassifier if self.task == "classify" else TabPFNRegressor
        kw = dict(n_estimators=self.n_estimators, random_state=self.random_state,
                  device=self.device, ignore_pretraining_limits=True)
        try:
            from tabpfn.constants import ModelVersion
        except ImportError:                  # tabpfn 2.x: v2 is the default
            return cls(**kw)
        return cls.create_default_for_version(ModelVersion.V2, **kw)

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if X.shape[1] > TABPFN_MAX_FEATURES:
            raise ValueError(
                f"TabPFN takes at most {TABPFN_MAX_FEATURES} features, got "
                f"{X.shape[1]}; use --reduce season, not dekads/blocks")
        idx = np.arange(len(X))
        if len(X) > self.max_rows:
            rng = np.random.default_rng(self.random_state)
            g = np.asarray(groups) if groups is not None else np.zeros(len(X))
            keep = []
            frac = self.max_rows / len(X)
            for v in np.unique(g):
                rows = idx[g == v]
                k = max(1, int(round(frac * len(rows))))
                keep.append(rng.choice(rows, min(k, len(rows)), replace=False))
            idx = np.sort(np.concatenate(keep))[: self.max_rows]
        self.n_context_ = int(len(idx))
        self.model_ = self._est().fit(X[idx], y[idx])
        if self.task == "classify":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict_quantiles(self, X, quantiles):
        """(n, len(quantiles)) from TabPFN's own predictive distribution."""
        q = self.model_.predict(np.asarray(X, dtype=np.float32),
                                output_type="quantiles", quantiles=list(quantiles))
        return np.column_stack([np.asarray(v, float) for v in q])


class GroupedLogRegCV(BaseEstimator):
    """LogisticRegressionCV whose C is chosen by holding out whole GROUPS.

    sklearn's LogisticRegressionCV(cv=4) splits ROWS. Rows from one year share
    that year's weather, so each validation fold has near-duplicates of itself
    in training, every C looks better than it is, and the selected penalty is
    too weak -- over-confident probabilities. Same failure GroupedRidgeCV
    exists to avoid. Until 2026-12-02 the classifier used row folds despite
    CLAUDE.md saying otherwise; runs made before carry no `logreg_cv` stamp in
    run_meta.json.

    `scoring`: balanced_accuracy for the direction task (as before);
    neg_log_loss for the tercile task, whose probabilities are what is scored.
    """

    def __init__(self, Cs=None, n_splits: int = 4, scoring: str = "balanced_accuracy",
                 random_state: int = 42):
        self.Cs = Cs
        self.n_splits = n_splits
        self.scoring = scoring
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        from sklearn.model_selection import GroupKFold
        Cs = np.logspace(-4, 3, 15) if self.Cs is None else self.Cs
        n_groups = 0 if groups is None else len(np.unique(groups))
        if groups is None or n_groups < 3:
            cv = self.n_splits
        else:
            cv = list(GroupKFold(n_splits=min(self.n_splits, n_groups))
                      .split(X, y, np.asarray(groups)))
        self._est = LogisticRegressionCV(
            Cs=Cs, cv=cv, max_iter=5000, class_weight="balanced",
            scoring=self.scoring, random_state=self.random_state, n_jobs=-1).fit(X, y)
        self.classes_ = self._est.classes_
        self.coef_ = self._est.coef_
        self.C_ = float(np.ravel(self._est.C_)[0])
        self.n_groups_ = n_groups
        return self

    def predict(self, X):
        return self._est.predict(X)

    def predict_proba(self, X):
        return self._est.predict_proba(X)


class GroupedMLP(BaseEstimator):
    """An MLP whose weight decay is chosen by holding out whole GROUPS.

    Two deliberate departures from sklearn's defaults.

    No early stopping. MLPRegressor's early_stopping holds out a random
    FRACTION OF ROWS, and for a climate panel those rows are not independent:
    the districts of a country share a year's weather, so a random split leaves
    near-duplicates of each validation row in the training half. The validation
    curve then keeps improving long after the model has started fitting
    year-specific idiosyncrasy, and training stops too late. The same
    effective-sample-size mistake GroupedRidgeCV exists to avoid.

    Capacity is set by `alpha` instead, selected by GroupKFold over the
    training rows' YEARS. Where there is no signal the penalty goes to the top
    of the grid and the network collapses towards the mean, which is the honest
    answer; where there is signal it stays small.

    WHY AN MLP AT ALL, next to a forest. A forest predicts an average of leaf
    means, so its output is bounded by the range of the training targets and
    the anomalies it implies are bounded by anomalies it has already seen. An
    MLP's output layer is affine and extrapolates, so it can predict a
    deviation larger than any in training. That is the difference that shows up
    in sd_ratio_anom -- not that one model is better, but that one of them is
    structurally incapable of an unprecedented year.
    """

    def __init__(self, task: str = "regress", hidden=(64, 32),
                 alphas=MLP_ALPHAS, n_splits: int = 3, max_iter: int = 500,
                 random_state: int = 42):
        self.task = task
        self.hidden = hidden
        self.alphas = alphas
        self.n_splits = n_splits
        self.max_iter = max_iter
        self.random_state = random_state

    def _net(self, alpha):
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        cls = MLPClassifier if self.task == "classify" else MLPRegressor
        return cls(hidden_layer_sizes=tuple(self.hidden), alpha=float(alpha),
                   activation="relu", solver="adam", learning_rate_init=1e-3,
                   max_iter=int(self.max_iter), early_stopping=False,
                   n_iter_no_change=15, shuffle=True,
                   random_state=self.random_state)

    def fit(self, X, y, groups=None):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.task == "regress":
            y = y.astype(float)
        alphas = np.asarray(self.alphas, dtype=float)
        n_groups = 0 if groups is None else len(np.unique(groups))
        self.n_groups_ = n_groups

        with warnings.catch_warnings():
            # adam on a few thousand rows often stops on max_iter rather than
            # tol; that is a tuning signal, not a failure, and one warning per
            # alpha per fold would bury the run log.
            warnings.simplefilter("ignore", ConvergenceWarning)
            if n_groups < 3 or len(alphas) == 1:
                self.alpha_ = float(alphas[len(alphas) // 2])
            else:
                from sklearn.model_selection import GroupKFold
                splits = list(GroupKFold(n_splits=min(self.n_splits, n_groups))
                              .split(X, y, groups))
                err = np.zeros(len(alphas))
                for tr, te in splits:
                    for i, a in enumerate(alphas):
                        m = self._net(a).fit(X[tr], y[tr])
                        if self.task == "classify":
                            err[i] += float((m.predict(X[te]) != y[te]).sum())
                        else:
                            err[i] += float(((y[te] - m.predict(X[te])) ** 2).sum())
                self.alpha_ = float(alphas[int(np.argmin(err))])
                self.cv_curve_ = err / len(y)
            self._est = self._net(self.alpha_).fit(X, y)
        if self.task == "classify":
            self.classes_ = self._est.classes_
        return self

    def predict(self, X):
        return self._est.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        return self._est.predict_proba(np.asarray(X, dtype=float))

    def score(self, X, y):
        return self._est.score(np.asarray(X, dtype=float), np.asarray(y))

    def __sklearn_tags__(self):
        # Mirrors what RegressorMixin/ClassifierMixin would set, but the
        # estimator type is only known once `task` is, so it is set here.
        tags = super().__sklearn_tags__()
        tags.estimator_type = ("classifier" if self.task == "classify"
                               else "regressor")
        return tags


class YieldModel:
    """One handle over every estimator, for either task.

    `task` is "regress" (predict kg/ha, or a unit-centred anomaly) or
    "classify" (predict a direction class against a prior year). The same token
    means the same model family in both: `rf` is a random forest either way, so
    a regression run and a direction run differ in the question asked, not in
    the learner.
    """

    def __init__(self, model_type: str, random_state: int = 42,
                 task: str = "regress", mlp_hidden=None, mlp_alpha=None,
                 clf_scoring: str = "balanced_accuracy", device: str = "auto"):
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}. Choose from: {TASKS}")
        allowed = CLASSIFIERS if task == "classify" else REGRESSORS
        if model_type not in allowed:
            raise ValueError(
                f"model_type '{model_type}' cannot do task '{task}'. "
                f"Choose from: {allowed}"
            )
        self.model_type = model_type
        self.task = task
        self.clf_scoring = clf_scoring
        # tabpfn only. "auto" takes cuda:0, so two GPU jobs on one machine
        # collide unless the caller names a device (cuda:1).
        self.device = device
        # Pinning alpha skips the grouped search entirely, which is the
        # difference between minutes and hours on a large panel. Worth doing
        # once the search has told you which decade matters.
        self._mlp_kw = {}
        if mlp_hidden:
            self._mlp_kw["hidden"] = tuple(mlp_hidden)
        if mlp_alpha is not None:
            self._mlp_kw["alphas"] = [float(mlp_alpha)]
        self._model = self._build(model_type, random_state, task)

    def _build(self, model_type, random_state, task="regress", **kw):
        if task == "classify":
            return self._build_classifier(model_type, random_state)
        if model_type == "rf":
            return RandomForestRegressor(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
            )
        if model_type == "gbm":
            return GradientBoostingRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                min_samples_leaf=3,
                random_state=random_state,
            )
        if model_type == "xgb":
            try:
                from xgboost import XGBRegressor
            except ImportError as exc:
                raise ImportError(
                    "xgboost is not installed. Run: pip install xgboost"
                ) from exc
            return XGBRegressor(**XGB_REG_PARAMS, random_state=random_state,
                                n_jobs=-1, verbosity=0)
        if model_type == "ridge":
            # Leave-one-out generalised CV over RIDGE_ALPHAS, refit on the whole
            # training fold. The alpha is chosen inside each outer LOO fold, so
            # the held-out year never informs the penalty.
            return Pipeline([
                ("scale", StandardScaler()),
                ("model", GroupedRidgeCV(alphas=RIDGE_ALPHAS)),
            ])
        if model_type == "mlp":
            # Standardisation is not optional for a network: with GDD in the
            # thousands and VPD around one, the first layer's gradients are
            # dominated by whichever feature happens to have the larger unit.
            return Pipeline([
                ("scale", StandardScaler()),
                ("model", GroupedMLP(task="regress", random_state=random_state,
                                     **self._mlp_kw)),
            ])
        if model_type == "tabpfn":
            return TabPFNModel(task="regress", random_state=random_state,
                               device=self.device)
        if model_type == "enet":
            # l1_ratio grid rather than a fixed value: with correlated seasonal
            # aggregates, pure lasso arbitrarily keeps one of a colinear pair,
            # and the ratio that works is an empirical question per feature set.
            return Pipeline([
                ("scale", StandardScaler()),
                ("model", ElasticNetCV(
                    l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                    n_alphas=50, cv=5, random_state=random_state,
                    max_iter=20000, n_jobs=-1)),
            ])

    def _build_classifier(self, model_type, random_state):
        """Classifier counterparts, matched to the regressors above.

        class_weight="balanced" on the tree models and logistic regression:
        with a flat band around zero the three direction classes are usually
        unequal, and an unweighted fit answers "predict the common class" with
        a respectable accuracy and no skill. Weighting makes the model pay for
        missing the rare class, and the reported balanced accuracy and Heidke
        score check that it actually did.
        """
        if model_type == "rf":
            return RandomForestClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=3,
                class_weight="balanced", random_state=random_state, n_jobs=-1)
        if model_type == "gbm":
            # No class_weight on sklearn's boosting; it is reachable only via
            # sample_weight at fit time, which the fold runner does not thread.
            return GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                min_samples_leaf=3, random_state=random_state)
        if model_type == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:
                raise ImportError(
                    "xgboost is not installed. Run: pip install xgboost") from exc
            return XGBClassifier(**XGB_CLF_PARAMS, random_state=random_state,
                                 n_jobs=-1, verbosity=0, eval_metric="mlogloss")
        if model_type == "mlp":
            return Pipeline([
                ("scale", StandardScaler()),
                ("model", GroupedMLP(task="classify", random_state=random_state,
                                     **self._mlp_kw)),
            ])
        if model_type == "tabpfn":
            return TabPFNModel(task="classify", random_state=random_state,
                               device=self.device)
        if model_type == "logreg":
            # The regularised linear counterpart, and the one to compare the
            # others against: its penalty is chosen by holding out whole years
            # (GroupedLogRegCV), so if it wins there was no nonlinearity worth
            # the extra capacity.
            return Pipeline([
                ("scale", StandardScaler()),
                ("model", GroupedLogRegCV(scoring=self.clf_scoring,
                                          random_state=random_state)),
            ])

    def fit(self, X, y, groups=None):
        """Fit, passing `groups` to estimators that select hyperparameters by CV.

        `groups` should be the training rows' years. The linear CV models use
        it to pick their penalty; xgb uses it to pick its number of trees (see
        _fit_xgb_early_stopped). rf and gbm ignore it.
        """
        self.n_trees_ = None
        # XGBClassifier only accepts integer labels 0..K-1; the direction
        # task passes strings ("down", "flat", "up"). Encode here, decode in
        # predict / classes_, so callers never see the difference.
        self._le = None
        if self.task == "classify" and self.model_type == "xgb":
            self._le = LabelEncoder().fit(np.asarray(y))
            y = self._le.transform(np.asarray(y))
        if self.model_type == "tabpfn":
            self._model.fit(X, y, groups=groups)
        elif groups is not None and self._uses_groups():
            self._model.fit(X, y, model__groups=np.asarray(groups))
        elif groups is not None and self.model_type == "xgb":
            self._fit_xgb_early_stopped(X, y, np.asarray(groups))
        else:
            self._model.fit(X, y)
        return self

    def _fit_xgb_early_stopped(self, X, y, groups):
        """Choose the tree count on held-out YEARS, then refit on all of them.

        Boosting keeps adding trees until it fits noise, and with seasonal
        features the noise that matters is the year effect: rows within a year
        share their weather, so ~90k rows carry roughly as many independent
        weather realisations as there are years. A random-row validation split
        would share those years with training and never stop. So
        XGB_ES_FRAC of the training years (at least 2) are held out, trees are
        added until their error has not improved for XGB_ES_ROUNDS rounds, and
        the model is refit on every training year with that many trees. The
        outer test year is never involved.
        """
        years = np.unique(groups)
        if len(years) < XGB_ES_MIN_YEARS:
            self._model.fit(X, y)
            self.n_trees_ = int(self._model.get_params()["n_estimators"])
            return
        rng = np.random.default_rng(self._model.get_params()["random_state"])
        n_val = max(2, int(round(XGB_ES_FRAC * len(years))))
        val = np.isin(groups, rng.choice(years, n_val, replace=False))
        Xa, ya = (X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)), np.asarray(y)
        probe = clone(self._model).set_params(early_stopping_rounds=XGB_ES_ROUNDS)
        try:
            probe.fit(Xa[~val], ya[~val], eval_set=[(Xa[val], ya[val])],
                      verbose=False)
            best = int(probe.best_iteration) + 1
        except ValueError:
            # A classifier whose validation years hold a class the training
            # years lack cannot be scored; fall back to the configured cap.
            best = int(self._model.get_params()["n_estimators"])
        self._model.set_params(n_estimators=max(best, 1))
        self._model.fit(X, y)
        self.n_trees_ = best

    def _uses_groups(self) -> bool:
        if not isinstance(self._model, Pipeline):
            return False
        return isinstance(self._model.named_steps.get("model"),
                          (GroupedRidgeCV, GroupedMLP, GroupedLogRegCV))

    def predict(self, X):
        p = self._model.predict(X)
        if getattr(self, "_le", None) is not None:
            p = self._le.inverse_transform(np.asarray(p).astype(int))
        return p

    def predict_quantiles(self, X, quantiles):
        """Predictive quantiles, or None for a model without a distribution."""
        fn = getattr(self._model, "predict_quantiles", None)
        return None if fn is None else fn(X, quantiles)

    def predict_proba(self, X):
        """Class probabilities, or None for a regressor / a model without them."""
        fn = getattr(self._model, "predict_proba", None)
        return None if fn is None else fn(X)

    @property
    def classes_(self):
        if getattr(self, "_le", None) is not None:
            return self._le.classes_
        est = self._model
        if isinstance(est, Pipeline):
            est = est.named_steps.get("model")
        return getattr(est, "classes_", None)

    def score(self, X, y):
        return self._model.score(X, y)

    @property
    def feature_importances_(self):
        """Tree importances, or |standardised coefficient| for the linear models.

        Not the same quantity -- one is impurity reduction, the other is effect
        size on standardised inputs -- but both answer "which columns is this
        model actually using", which is what the callers want. Absolute value
        because the caller ranks them; sign is available via .coef_.
        """
        imp = getattr(self._model, "feature_importances_", None)
        if imp is not None:
            return imp
        coef = self.coef_
        return None if coef is None else np.abs(coef)

    @property
    def coef_(self):
        """Signed standardised coefficients for the linear models, else None.

        The pipeline standardises first, so these are already on a common scale:
        yield units per one standard deviation of each feature.
        """
        est = self._model
        if isinstance(est, Pipeline):
            est = est.named_steps.get("model")
        return getattr(est, "coef_", None)

    @property
    def n_iter_(self):
        """Iterations the network actually ran, or None. Equal to max_iter means
        it was still improving when it was cut off."""
        est = self._model
        if isinstance(est, Pipeline):
            est = est.named_steps.get("model")
        inner = getattr(est, "_est", None)
        return getattr(inner, "n_iter_", None)

    @property
    def alpha_(self):
        """The penalty the CV actually selected, or None. Worth logging: an alpha
        pinned at the top of RIDGE_ALPHAS means the fold found no signal and
        shrank everything to the mean."""
        est = self._model
        if isinstance(est, Pipeline):
            est = est.named_steps.get("model")
        return getattr(est, "alpha_", None)
