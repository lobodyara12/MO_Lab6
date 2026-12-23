"""Метрики бинарной классификации и интерпретация разбиений."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def root_gain(estimator):
    """Уменьшение неоднородности в корне с учётом весов классов."""
    t = estimator.tree_
    left, right = t.children_left[0], t.children_right[0]
    if left == -1:
        return 0.0
    n = t.weighted_n_node_samples
    return t.impurity[0] - (n[left]*t.impurity[left] + n[right]*t.impurity[right])/n[0]


def oob_auc(estimator, y):
    """ROC-AUC по вероятностям от деревьев, не видевших объект в бутстрэпе."""
    p = getattr(estimator, 'oob_decision_function_', None)
    if p is None:
        return np.nan
    ok = np.isfinite(p).all(axis=1) & (p.sum(axis=1) > 0)
    return roc_auc_score(np.asarray(y)[ok], p[ok, 1])


def scores(y, prob):
    pred = np.asarray(prob) > 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y, prob), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                gmean=np.sqrt(tp/(tp+fn)*tn/(tn+fp)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def importance(pipe, X, y):
    """Сравнение MDI и падения AUC при перестановке на валидации."""
    pre, model = pipe.steps[0][1], pipe.steps[-1][1]
    names = pre.get_feature_names_out()
    z = pre.transform(X)
    perm = permutation_importance(model, z, y, scoring='roc_auc', n_repeats=3,
                                  random_state=42)
    return pd.DataFrame({'MDI': model.feature_importances_,
                         'Permutation': perm.importances_mean},
                        index=names).sort_values('MDI', ascending=False)
