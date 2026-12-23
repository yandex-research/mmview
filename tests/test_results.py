"""Offline checks for the paper's grid and reported six-fold means."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1] / "exp"


class PaperResults(unittest.TestCase):
    def test_grid_and_mix(self):
        runs = pd.read_csv(EXP / "replay/data.csv")
        datasets = sorted(runs.dataset.unique())
        self.assertEqual(len(datasets), 80)
        keys = ["head", "enc", "dataset", "k", "fold"]
        self.assertFalse(runs.duplicated(keys).any())
        for size, heads, ks in [("S", ["kumo", "iclv2", "tabpfn3p5"], range(9)),
                                ("L", ["iclv2", "tabpfn3p5"], [0, 4, 8])]:
            expected = pd.MultiIndex.from_product([heads, [size], datasets, ks, range(6)], names=keys)
            actual = runs[runs.enc == size].set_index(keys).index
            self.assertTrue(actual.sort_values().equals(expected.sort_values()))
        self.assertEqual(len(runs), 15840)
        # Large Kumo uses the original submission's six folds.
        board = pd.read_csv(EXP / "board/mmview_runs.csv")
        extra = board[(board.encoding == "MMView-L") & board.model.str.endswith("-Kumo-Tabular")]
        self.assertEqual(len(extra), 1440)
        extra = extra.assign(head="kumo", enc="L", k=extra.model.str[6].astype(int))
        scores = pd.concat([runs, extra], ignore_index=True)
        means = scores.groupby(keys[:-1]).test_error.mean().unstack().sort_index()
        reported = pd.read_csv(EXP / "mix/data.csv").set_index(keys[:3]).sort_index()
        self.assertTrue(means.index.equals(reported.index))
        # The CSVs store eight significant digits.
        np.testing.assert_allclose(means[[0, 4, 8]], reported[["k0", "k4", "k8"]], rtol=1e-7)
