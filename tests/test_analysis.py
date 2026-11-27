"""Unit tests for src.analysis.stats and src.analysis.tables."""

from __future__ import annotations

import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

from src.analysis.stats import (
    aggregate_seed_runs,
    compute_condition_comparisons,
    compute_grouped_comparisons,
    paired_bootstrap_ci,
)
from src.analysis.tables import (
    PENDING_TOKEN,
    build_table_4_3_1_rows,
    build_table_4_3_2_rows,
    format_table_4_3_1_csv,
    format_table_4_3_1_markdown,
    format_table_4_3_2_csv,
    format_table_4_3_2_markdown,
    write_all_tables,
)


class TestConditionComparisons(unittest.TestCase):
    def test_exact_arithmetic(self) -> None:
        scores = {"A": 25.0, "B": 26.5, "C": 21.0, "D": 24.5}
        res = compute_condition_comparisons(scores)

        # B - A = 26.5 - 25.0 = 1.5
        self.assertAlmostEqual(res["training_effect"], 1.5, places=12)
        # A - C = 25.0 - 21.0 = 4.0
        self.assertAlmostEqual(res["canonical_robustness_loss"], 4.0, places=12)
        # B - D = 26.5 - 24.5 = 2.0
        self.assertAlmostEqual(res["stochastic_robustness_loss"], 2.0, places=12)
        # (A - C) - (B - D) = 4.0 - 2.0 = 2.0
        self.assertAlmostEqual(res["robustness_gain"], 2.0, places=12)

    def test_missing_condition_returns_none_for_dependent_comparisons(self) -> None:
        scores = {"A": 20.0, "B": 22.0, "C": None}
        res = compute_condition_comparisons(scores)

        self.assertAlmostEqual(res["training_effect"], 2.0, places=12)
        self.assertIsNone(res["canonical_robustness_loss"])
        self.assertIsNone(res["stochastic_robustness_loss"])
        self.assertIsNone(res["robustness_gain"])

    def test_grouped_comparisons_by_language_and_vocab(self) -> None:
        records = [
            # hi, 8000
            {"language": "hi", "vocab_size": 8000, "condition": "A", "bleu": 20.0},
            {"language": "hi", "vocab_size": 8000, "condition": "B", "bleu": 22.0},
            {"language": "hi", "vocab_size": 8000, "condition": "C", "bleu": 16.0},
            {"language": "hi", "vocab_size": 8000, "condition": "D", "bleu": 20.0},
            # hi, 16000
            {"language": "hi", "vocab_size": 16000, "condition": "A", "bleu": 24.0},
            {"language": "hi", "vocab_size": 16000, "condition": "B", "bleu": 26.0},
            {"language": "hi", "vocab_size": 16000, "condition": "C", "bleu": 18.0},
            {"language": "hi", "vocab_size": 16000, "condition": "D", "bleu": 24.0},
            # ta, 8000
            {"language": "ta", "vocab_size": 8000, "condition": "A", "bleu": 14.0},
            {"language": "ta", "vocab_size": 8000, "condition": "B", "bleu": 15.0},
            {"language": "ta", "vocab_size": 8000, "condition": "C", "bleu": 10.0},
            {"language": "ta", "vocab_size": 8000, "condition": "D", "bleu": 13.0},
        ]

        grouped = compute_grouped_comparisons(records, metric="bleu")

        # Check (hi, 16000): B-A=2, A-C=6, B-D=2, gain=4
        hi_16k = grouped["by_language_vocab"]["hi"][16000]["comparisons"]
        self.assertAlmostEqual(hi_16k["training_effect"], 2.0, places=12)
        self.assertAlmostEqual(hi_16k["canonical_robustness_loss"], 6.0, places=12)
        self.assertAlmostEqual(hi_16k["stochastic_robustness_loss"], 2.0, places=12)
        self.assertAlmostEqual(hi_16k["robustness_gain"], 4.0, places=12)

        # Check language-wise aggregation for hi: mean(A)=22, mean(B)=24, mean(C)=17, mean(D)=22
        hi_comp = grouped["by_language"]["hi"]["comparisons"]
        self.assertAlmostEqual(hi_comp["training_effect"], 2.0, places=12)
        self.assertAlmostEqual(hi_comp["canonical_robustness_loss"], 5.0, places=12)
        self.assertAlmostEqual(hi_comp["stochastic_robustness_loss"], 2.0, places=12)
        self.assertAlmostEqual(hi_comp["robustness_gain"], 3.0, places=12)

        # Check bn (all missing) -> None
        self.assertIsNone(grouped["by_language"]["bn"]["comparisons"]["training_effect"])

        # Check vocab-size 8000 across hi & ta:
        # mean(A)=(20+14)/2=17, mean(B)=(22+15)/2=18.5, mean(C)=(16+10)/2=13, mean(D)=(20+13)/2=16.5
        v8k_comp = grouped["by_vocab_size"][8000]["comparisons"]
        self.assertAlmostEqual(v8k_comp["training_effect"], 1.5, places=12)
        self.assertAlmostEqual(v8k_comp["canonical_robustness_loss"], 4.0, places=12)
        self.assertAlmostEqual(v8k_comp["stochastic_robustness_loss"], 2.0, places=12)
        self.assertAlmostEqual(v8k_comp["robustness_gain"], 2.0, places=12)


class TestPairedBootstrapCI(unittest.TestCase):
    def test_determinism_and_bounds(self) -> None:
        scores_x = [12.0, 15.0, 18.0, 14.0, 20.0, 17.0, 19.0, 16.0]
        scores_y = [10.0, 14.0, 15.0, 13.0, 17.0, 15.0, 16.0, 14.0]

        res1 = paired_bootstrap_ci(scores_x, scores_y, n_resamples=500, alpha=0.05, seed=42)
        res2 = paired_bootstrap_ci(scores_x, scores_y, n_resamples=500, alpha=0.05, seed=42)

        self.assertEqual(res1, res2)
        expected_mean = sum(x - y for x, y in zip(scores_x, scores_y)) / len(scores_x)
        self.assertAlmostEqual(res1["mean_diff"], expected_mean, places=12)
        self.assertLessEqual(res1["ci_low"], res1["mean_diff"])
        self.assertLessEqual(res1["mean_diff"], res1["ci_high"])
        self.assertGreater(res1["ci_low"], 0.0)
        self.assertGreaterEqual(res1["p_value"], 0.0)
        self.assertLessEqual(res1["p_value"], 1.0)
        self.assertLess(res1["p_value"], 0.01)

        # Verify explicit metadata warning about test-set sampling vs multi-seed variance
        warning = res1["metadata"]["warning"].lower()
        self.assertIn("test-set sampling uncertainty", warning)
        self.assertIn("not a substitute for multi-seed training variance", warning)

    def test_identical_scores_p_value_one(self) -> None:
        scores = [10.0, 20.0, 30.0, 40.0]
        res = paired_bootstrap_ci(scores, scores, n_resamples=200, seed=7)
        self.assertEqual(res["mean_diff"], 0.0)
        self.assertEqual(res["ci_low"], 0.0)
        self.assertEqual(res["ci_high"], 0.0)
        self.assertEqual(res["p_value"], 1.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([], [])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0], [1.0], n_resamples=0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0], [1.0], alpha=1.0)


class TestAggregateSeedRuns(unittest.TestCase):
    def test_multi_seed_aggregation(self) -> None:
        runs = [
            {"bleu": 20.0, "chrf": 45.0},
            {"bleu": 22.0, "chrf": 47.0},
            {"bleu": 24.0, "chrf": 49.0},
        ]
        agg = aggregate_seed_runs(runs)

        self.assertAlmostEqual(agg["bleu"]["mean"], 22.0, places=12)
        self.assertAlmostEqual(agg["bleu"]["std"], 2.0, places=12)
        self.assertAlmostEqual(agg["bleu"]["min"], 20.0, places=12)
        self.assertAlmostEqual(agg["bleu"]["max"], 24.0, places=12)

        self.assertAlmostEqual(agg["chrf"]["mean"], 47.0, places=12)
        self.assertAlmostEqual(agg["chrf"]["std"], math.sqrt(4.0), places=12)

    def test_single_seed_and_empty(self) -> None:
        self.assertEqual(aggregate_seed_runs([]), {})
        single = aggregate_seed_runs([{"bleu": 19.5}])
        self.assertAlmostEqual(single["bleu"]["mean"], 19.5, places=12)
        self.assertEqual(single["bleu"]["std"], 0.0)
        self.assertEqual(single["bleu"]["min"], 19.5)
        self.assertEqual(single["bleu"]["max"], 19.5)


class TestTables(unittest.TestCase):
    def test_empty_table_4_3_1_marks_all_pending(self) -> None:
        rows = build_table_4_3_1_rows(None)
        self.assertEqual(len(rows), 6)  # 3 languages x 2 vocab sizes

        for row in rows:
            for cond in ("A", "B", "C", "D"):
                self.assertEqual(row[f"Cond {cond} (BLEU)"], PENDING_TOKEN)
                self.assertEqual(row[f"Cond {cond} (chrF++)"], PENDING_TOKEN)

        md = format_table_4_3_1_markdown(None)
        self.assertIn(PENDING_TOKEN, md)
        self.assertIn("Hindi (hi)", md)

        csv_text = format_table_4_3_1_csv(None)
        parsed = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(parsed), 6)
        self.assertEqual(parsed[0]["Cond A (BLEU)"], PENDING_TOKEN)

    def test_partial_table_4_3_1_populates_available_and_keeps_pending(self) -> None:
        records = [
            {
                "language": "hi",
                "vocab_size": 8000,
                "condition": "A",
                "bleu": 24.123,
                "chrf++": 51.456,
            },
            {
                "language": "ta",
                "vocab_size": 16000,
                "condition": "D",
                "bleu": 18.5,
                "chrf": 44.0,
            },
        ]
        rows = build_table_4_3_1_rows(records)
        hi_8k = rows[0]
        self.assertEqual(hi_8k["Language"], "Hindi (hi)")
        self.assertEqual(hi_8k["Vocab Size"], "8000")
        self.assertEqual(hi_8k["Cond A (BLEU)"], "24.12")
        self.assertEqual(hi_8k["Cond A (chrF++)"], "51.46")
        self.assertEqual(hi_8k["Cond B (BLEU)"], PENDING_TOKEN)

        ta_16k = rows[3]
        self.assertEqual(ta_16k["Cond D (BLEU)"], "18.50")
        self.assertEqual(ta_16k["Cond D (chrF++)"], "44.00")
        self.assertEqual(ta_16k["Cond A (BLEU)"], PENDING_TOKEN)

    def test_table_4_3_2_empty_and_populated(self) -> None:
        empty_rows = build_table_4_3_2_rows(None)
        self.assertEqual(len(empty_rows), 6)
        for row in empty_rows:
            self.assertEqual(row["Canonical Fertility"], PENDING_TOKEN)
            self.assertEqual(row["BPE-Dropout Fertility"], PENDING_TOKEN)
            self.assertEqual(row["Test Perturbation Fertility"], PENDING_TOKEN)

        fertility_stats = {
            ("bn", 8000): {
                "canonical": 1.8421,
                "bpe_dropout": 2.1356,
                "perturbed": 2.1402,
            }
        }
        md = format_table_4_3_2_markdown(fertility_stats)
        self.assertIn("1.842", md)
        self.assertIn("2.136", md)
        self.assertIn("2.140", md)
        self.assertIn(PENDING_TOKEN, md)

        csv_text = format_table_4_3_2_csv(fertility_stats)
        parsed = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(parsed), 6)
        bn_8k = [r for r in parsed if r["Language"] == "Bengali (bn)" and r["Vocab Size"] == "8000"][0]
        self.assertEqual(bn_8k["Canonical Fertility"], "1.842")
        self.assertEqual(bn_8k["BPE-Dropout Fertility"], "2.136")
        self.assertEqual(bn_8k["Test Perturbation Fertility"], "2.140")

    def test_write_all_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_all_tables(Path(tmpdir))
            self.assertEqual(len(paths), 4)
            for p in paths.values():
                self.assertTrue(p.exists())
                content = p.read_text(encoding="utf-8")
                self.assertIn(PENDING_TOKEN, content)


if __name__ == "__main__":
    unittest.main()
