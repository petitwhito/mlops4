"""Tests de régression pour drift_split.make_baseline_current.

Le bug d'origine (notebook, expérience ``nb_rooms + 1``) : le décalage
était appliqué avant le split, donc baseline et current bougeaient
ensemble et aucun drift n'existait entre eux ; le label ``price``
restait en plus dans les deux jeux.
"""

import unittest

import numpy as np
import pandas as pd

from drift_split import make_baseline_current


def houses(n=1000):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "size": rng.normal(100, 20, n),
            "nb_rooms": rng.integers(1, 7, n),
            "price": rng.normal(300_000, 50_000, n),
        }
    )


class TestMakeBaselineCurrent(unittest.TestCase):
    def test_shift_applies_to_current_only(self):
        df = houses()
        baseline, current = make_baseline_current(
            df, label="price", shift={"nb_rooms": 1}
        )
        # Chaque ligne current vaut l'originale + 1, baseline inchangé :
        # le drift entre les deux jeux vaut donc bien +1, pas ~0.
        pd.testing.assert_series_equal(
            current["nb_rooms"], df.loc[current.index, "nb_rooms"] + 1
        )
        pd.testing.assert_series_equal(
            baseline["nb_rooms"], df.loc[baseline.index, "nb_rooms"]
        )

    def test_label_excluded_from_both(self):
        baseline, current = make_baseline_current(houses(), label="price")
        self.assertNotIn("price", baseline.columns)
        self.assertNotIn("price", current.columns)

    def test_disjoint_and_covering(self):
        df = houses()
        baseline, current = make_baseline_current(df, label="price")
        self.assertEqual(len(set(baseline.index) & set(current.index)), 0)
        self.assertEqual(
            set(baseline.index) | set(current.index), set(df.index)
        )

    def test_original_dataframe_not_mutated(self):
        df = houses()
        before = df.copy(deep=True)
        make_baseline_current(df, label="price", shift={"nb_rooms": 1})
        pd.testing.assert_frame_equal(df, before)

    def test_no_drift_keeps_original_values(self):
        df = houses()
        baseline, current = make_baseline_current(df, label="price")
        for part in (baseline, current):
            pd.testing.assert_frame_equal(
                part, df.loc[part.index].drop(columns=["price"])
            )

    def test_scale_applies_to_current_only(self):
        df = houses()
        baseline, current = make_baseline_current(
            df, label="price", scale={"size": 1.05}
        )
        pd.testing.assert_series_equal(
            current["size"], df.loc[current.index, "size"] * 1.05
        )
        pd.testing.assert_series_equal(
            baseline["size"], df.loc[baseline.index, "size"]
        )

    def test_reproducible_split(self):
        df = houses()
        _, current_a = make_baseline_current(df, label="price", random_state=7)
        _, current_b = make_baseline_current(df, label="price", random_state=7)
        self.assertEqual(list(current_a.index), list(current_b.index))

    def test_invalid_inputs_raise(self):
        df = houses()
        with self.assertRaises(ValueError):
            make_baseline_current(df, label="price", shift={"price": 1})
        with self.assertRaises(ValueError):
            make_baseline_current(df, label="price", shift={"inconnue": 1})
        with self.assertRaises(ValueError):
            make_baseline_current(df, label="absent")
        with self.assertRaises(ValueError):
            make_baseline_current(df, frac_current=1.0)


if __name__ == "__main__":
    unittest.main()
