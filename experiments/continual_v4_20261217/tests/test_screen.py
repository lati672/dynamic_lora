"""Synthetic controls only. Never read a development or confirmation result."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import DOSES, MODES, SITES, summarize


class Screen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for order in ("O1", "O2"):
            self.write(order)

    def write(self, order, winner="q_proj", cost=0.5, better_scale=False, missing=False):
        def row(site, d, mode, accuracy=80, nll=0.7, loss=0):
            return dict(site=site, dose=d, mode=mode, mnli_n=1000, qqp_n=1000,
                        seed=42, order=order, mnli_accuracy_pct=accuracy,
                        mnli_nll=nll, qqp_delta_pp=-loss)
        rows = [row("all", 0, "full")]
        for site in SITES:
            for d in DOSES:
                for mode in MODES:
                    if site == winner and d == .25 and mode == "old":
                        rows.append(row(site, d, mode, 81, .50, cost))
                    elif mode == "scale" and d == 1 and better_scale:
                        rows.append(row(site, d, mode, 82, .45))
                    else:
                        nll = {"random0": .4, "random1": .6, "random2": .8}.get(mode, .6)
                        rows.append(row(site, d, mode, 80, nll))
        with (self.folder/f"{order}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows[:-1] if missing else rows)

    def test_boundary_and_random_mean(self):
        result = summarize(self.folder)
        self.assertTrue(result["passes"])
        self.assertAlmostEqual(result["selection"]["controls"]["random"]["same_dose"], .1)

    def test_no_reselection(self):
        self.write("O2",winner="v_proj")
        self.assertFalse(summarize(self.folder)["passes"])

    def test_other_dose_control_wins(self):
        self.write("O1",better_scale=True)
        self.assertIsNone(summarize(self.folder)["selection"])

    def test_qqp_cost(self):
        self.write("O1",cost=.6)
        self.assertFalse(summarize(self.folder)["passes"])

    def test_incomplete(self):
        self.write("O2", missing=True)
        with self.assertRaises(AssertionError):
            summarize(self.folder)


if __name__ == "__main__":
    unittest.main()
