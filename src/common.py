"""Загрузка, разбиение, подготовка признаков и графики."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import plot_tree
from .download_data import FILE

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load():
    path = ROOT / "data" / FILE
    if not path.is_file():
        raise FileNotFoundError("Выполните python src/download_data.py --variant V2")
    return pd.read_csv(path, na_values=[" "])


LABELS = ["Без поездки", "Поездка"]
GROUP = "city"
VALUE = "wait_min"


def features(df):
    # В момент оффера дальнейшие события ещё неизвестны.
    d = df.dropna(subset=["flag_trip", "offer_time", "order_time"])
    a, b = [pd.to_datetime(d[c], format="%d.%m.%Y,%H:%M:%S")
            for c in ("order_time", "offer_time")]
    if (b < a).any() or not d.flag_trip.isin([0, 1]).all():
        raise ValueError("Проверьте хронологию и метки классов в CSV")
    X = d[["city", "lat", "long"]].copy()
    X["wait_min"] = (b-a).dt.total_seconds()/60
    for name, dt in [("order", a), ("offer", b)]:
        X[name+"_hour"] = dt.dt.hour
        X[name+"_weekday"] = dt.dt.dayofweek.astype(str)
    X["next_day"] = (a.dt.date != b.dt.date).astype(int)
    return X, d.flag_trip.astype(int)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def columns(X):
    num = list(X.select_dtypes(include="number"))
    return num, [c for c in X if c not in num]


def preprocess(X):
    num, cat = columns(X)
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categories = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))])
    return ColumnTransformer([("num", numbers, num), ("cat", categories, cat)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / (name + ".png"), dpi=160, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def draw_tree(pipe):
    fig, ax = plt.subplots(figsize=(24, 9))
    plot_tree(pipe[-1], ax=ax, feature_names=list(pipe[0].get_feature_names_out()),
              class_names=LABELS, filled=True, rounded=True, fontsize=9, precision=3)
    save(fig, "tree")


def evaluate(name, pipe, X, y):
    from .metrics import scores
    prob = pipe.predict_proba(X)[:, 1]
    pred = (prob > 0.5).astype(int)
    print(name, classification_report(y, pred, target_names=LABELS,
                                        digits=4, zero_division=0), sep="\n")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=LABELS,
        cmap="Blues", colorbar=False, ax=ax, values_format="d")
    ax.set(xlabel="Прогноз", ylabel="Факт", title=name)
    save(fig, "cm_" + name.replace(" ", "_"))
    return scores(y, prob)
