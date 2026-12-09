import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import clinical_bench as cb

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "clinical_notes.jsonl")


class TestLoadJsonl(unittest.TestCase):
    def test_loads_all_records(self):
        self.assertEqual(len(cb.load_jsonl(FIXTURE)), 8)

    def test_skips_blank_lines(self):
        path = os.path.join(os.path.dirname(FIXTURE), "_tmp_blank.jsonl")
        with open(path, "w") as fh:
            fh.write('{"id": "a", "text": "x", "label": "general"}\n\n\n')
        self.assertEqual(len(cb.load_jsonl(path)), 1)
        os.remove(path)


class TestValidateDataset(unittest.TestCase):
    def setUp(self):
        self.records = cb.load_jsonl(FIXTURE)

    def test_fixture_is_clean(self):
        self.assertEqual(cb.validate_dataset(self.records), [])

    def test_missing_id_flagged(self):
        bad = [{"text": "x", "label": "general"}]
        self.assertEqual(len(cb.validate_dataset(bad)), 1)

    def test_duplicate_id_flagged(self):
        bad = [dict(self.records[0]), dict(self.records[0])]
        self.assertEqual(len(cb.validate_dataset(bad)), 1)

    def test_empty_text_flagged(self):
        bad = [{"id": "z", "text": "   ", "label": "general"}]
        self.assertEqual(len(cb.validate_dataset(bad)), 1)

    def test_bad_label_flagged(self):
        bad = [{"id": "z", "text": "note", "label": "dermatology"}]
        self.assertEqual(len(cb.validate_dataset(bad)), 1)


class TestTokenizerCoverage(unittest.TestCase):
    def test_tokenize_lowercases(self):
        self.assertEqual(cb.tokenize("Chest PAIN"), ["chest", "pain"])

    def test_tokenize_splits_punctuation(self):
        self.assertIn(";", cb.tokenize("a; b"))

    def test_coverage_full_vocab_zero_oov(self):
        rep = cb.coverage_report(["chest pain"], {"chest", "pain"})
        self.assertEqual(rep["oov_rate"], 0.0)

    def test_coverage_flags_unknown_term(self):
        rep = cb.coverage_report(["chest angioedema"], {"chest"})
        self.assertEqual(rep["oov"], 1)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        labels = ["cardiology", "neurology"]
        m = cb.classification_metrics(labels, labels)
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["per_label"]["cardiology"]["f1"], 1.0)

    def test_all_wrong_zero_recall(self):
        m = cb.classification_metrics(["cardiology"], ["neurology"])
        self.assertEqual(m["per_label"]["cardiology"]["recall"], 0.0)

    def test_keyword_baseline_scores_fixture(self):
        records = cb.load_jsonl(FIXTURE)
        preds = cb.keyword_baseline(records)
        m = cb.classification_metrics([r["label"] for r in records], preds)
        self.assertGreaterEqual(m["accuracy"], 0.75)

    def test_accuracy_partial(self):
        m = cb.classification_metrics(["cardiology", "general", "general", "general"], ["cardiology", "general", "neurology", "orthopedics"])
        self.assertEqual(m["accuracy"], 0.5)

    def test_label_distribution_counts(self):
        dist = cb.label_distribution(cb.load_jsonl(FIXTURE))
        self.assertEqual(dist, {"cardiology": 2, "neurology": 2, "orthopedics": 2, "general": 2})


class TestRobustness(unittest.TestCase):
    def test_unhashable_id_is_reported_not_raised(self):
        records = [{"id": ["a"], "text": "x", "label": "general"}]
        errors = cb.validate_dataset(records)
        self.assertTrue(any("id" in e for e in errors))

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            cb.classification_metrics(["general", "general"], ["general"])


if __name__ == "__main__":
    unittest.main()
