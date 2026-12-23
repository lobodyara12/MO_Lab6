"""Обучение выполняется только на переданных строках."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from .common import split, preprocess, SEED
from .metrics import oob_auc


# При 2494 и 2408 заказах порог 3:1 не достигнут.
WEIGHT = None
BOOST = "LightGBM"


def candidates():
    return {"Random Forest": rf_grid(),
            BOOST: [(f"n={n}, leaves={d}", LGBMClassifier(n_estimators=n,
                    num_leaves=d, learning_rate=0.06, random_state=SEED,
                    verbosity=-1, n_jobs=2)) for n in (60, 130) for d in (7, 15)]}


def combine(X, chosen):
    pair = [(key, chosen[name][-1]) for key, name in
            [("forest", "Random Forest"), ("boost", BOOST)]]
    return {**chosen, "Soft Voting": wrap(X, VotingClassifier(pair, voting="soft"))}


def wrap(X, model):
    return Pipeline([("prep", preprocess(X)), ("model", model)])


def trees(X):
    return {f"{tag} {criterion}": wrap(X, DecisionTreeClassifier(
                random_state=SEED, max_depth=depth, min_samples_leaf=leaf,
                criterion=criterion, class_weight=WEIGHT))
            for tag, depth, leaf in [("D3", 3, 1), ("Deep", None, 10)]
            for criterion in ["gini", "entropy"]}


def forest(n, depth):
    return RandomForestClassifier(n_estimators=n, max_depth=depth, min_samples_leaf=3,
                                  class_weight=WEIGHT, oob_score=True,
                                  n_jobs=2, random_state=SEED)


def rf_grid():
    return [(f"n={n}, depth={d}", forest(n, d))
            for n in (80, 160) for d in (6, 12)]


def tune(X, y):
    """Фиксированная стратифицированная валидация внутри train."""
    a, b, u, v = split(X, y)
    selected, rows = {}, []
    for group, variants in candidates().items():
        best = -np.inf
        for params, model in variants:
            pipe = wrap(a, model).fit(a, u)
            auc = roc_auc_score(v, pipe.predict_proba(b)[:, 1])
            rows.append((group, params, auc))
            if auc > best:
                best = auc
                selected[group] = clone(pipe)
    return selected, pd.DataFrame(rows, columns=["method", "parameters", "val_auc"])


def train_cv(models, X, y):
    fitted, stats = {}, {}
    for name, pipe in models.items():
        print(name, flush=True)
        cv = cross_validate(pipe, X, y, cv=5, scoring=["roc_auc", "f1", "recall"],
                            error_score="raise")
        fitted[name] = clone(pipe).fit(X, y)
        model = fitted[name]
        stats[name] = dict(cv=cv["test_roc_auc"].mean(), sd=cv["test_roc_auc"].std(),
                           cv_f1=cv["test_f1"].mean(), cv_recall=cv["test_recall"].mean(),
                           oob=oob_auc(model[-1], y),
                           train=roc_auc_score(y, model.predict_proba(X)[:, 1]))
    return fitted, pd.DataFrame(stats).T
