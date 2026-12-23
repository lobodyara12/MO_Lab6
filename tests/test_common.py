"""Пять проверок на искусственных примерах. Реальный CSV не нужен."""
import unittest
import numpy as np
import pandas as pd
from src.common import features, preprocess, split


def orders():
    return pd.DataFrame({
        "order_time": ["1.1.2025,23:58:00", "2.1.2025,13:00:00"],
        "offer_time": ["2.1.2025,00:03:00", None], "flag_trip": [1, 0],
        "lat": [1., 2.], "long": [3., 4.], "city": ["A", "B"],
        "id_order": [1, 2], "assign_time": [None, None],
        "arrive_time": [None, None], "trip_time": ["заполнено", None]
    })


class TestCommon(unittest.TestCase):
    def test_only_orders_with_offer(self):
        X, y = features(orders())
        self.assertEqual(y.tolist(), [1])
        self.assertTrue(X.index.equals(y.index))

    def test_no_future_information(self):
        X, _ = features(orders())
        forbidden = {"id_order", "assign_time", "arrive_time", "trip_time", "flag_trip"}
        self.assertFalse(forbidden.intersection(X.columns))
        modified = orders().assign(trip_time=None, assign_time="позже", arrive_time="позже")
        pd.testing.assert_frame_equal(X, features(modified)[0])

    def test_midnight(self):
        X, _ = features(orders())
        self.assertEqual(X.loc[0, "wait_min"], 5.)
        self.assertEqual(X.loc[0, "next_day"], 1)

    def test_stratified_split(self):
        y = pd.Series([0]*80 + [1]*20)
        X = pd.DataFrame({"n": range(100)})
        a, b, u, v = split(X, y)
        self.assertEqual((len(a), len(b), v.sum()), (80, 20, 4))
        self.assertTrue(a.index.intersection(b.index).empty)
        self.assertTrue(split(X, y)[1].equals(b))

    def test_unknown_category_and_missing(self):
        train = pd.DataFrame({"x": [1., np.nan, 3.], "s": ["a", "a", "b"]})
        pre = preprocess(train).fit(train)
        z = pre.transform(pd.DataFrame({"x": [np.nan], "s": ["c"]}))
        np.testing.assert_allclose(z, [[0, 0, 0]])
