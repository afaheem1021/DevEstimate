"""Check prediction math, training data boundaries and saved model evidence."""

import hashlib
import math
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from devestimate import DATA_DIR, MODEL_PATH, RESULTS_DIR
from devestimate.embeddings import fingerprint
from devestimate.model import overrun_inputs
from devestimate.personal import K_PERSONAL, SIMILARITY_FLOOR, adjust, miss
from devestimate.train import BASELINE, FULL, NO_TEXT, SYNTHETIC_PATH, fit_two_steps, load_tasks, new_logreg, passed


class PersonalLayer(unittest.TestCase):
    """Check personal time adjustments using vectors with known similarities."""

    def test_miss_is_the_log_ratio_within_limits(self):
        self.assertAlmostEqual(miss(25, 12), math.log(25 / 12))
        self.assertEqual(miss(12, 12), 0)
        self.assertEqual(miss(100000, 1), 3)      # an extreme miss is limited
        self.assertEqual(miss(5e-324, 12), -3)    # dividing first would round to zero

    def test_adjust_moves_toward_similar_tasks_only(self):
        # The two unit vectors have cosine similarity zero. Each scores one against itself.
        same, unrelated = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
        self.assertEqual(adjust(12, same, []), (12, []))
        self.assertEqual(adjust(12, same, [(unrelated, 1.0)]), (12, []))
        # Smoothing keeps the adjusted forecast between the original 12 minutes
        # and the 25 minutes recorded for the one matching task.
        minutes, matches = adjust(12, same, [(same, miss(25, 12)), (unrelated, -2.0)])
        self.assertAlmostEqual(minutes, 12 * math.exp(miss(25, 12) / (K_PERSONAL + 1)), places=5)
        self.assertTrue(12 < minutes < 25)
        self.assertEqual([i for i, _ in matches], [0])
        self.assertGreaterEqual(matches[0][1], SIMILARITY_FLOOR)


class Pipeline(unittest.TestCase):
    """Check how the two models train and how the app selects its risk estimate."""

    def test_synthetic_duration_labels_stay_out_of_overrun_training(self):
        real = pd.DataFrame({"person_id": np.repeat(range(4), 3),
                             "estimate_min": [10, 15, 20] * 4, "actual_min": [10, 25, 15] * 4,
                             "overrun": [0, 1, 0] * 4})
        # Synthetic rows deliberately have no assignee or binary outcome.
        extra = pd.DataFrame({"estimate_min": [3, 5], "actual_min": [4, 7]})
        features = np.arange(len(real), dtype=float).reshape(-1, 1)
        classifier = new_logreg()
        # Wrap fit so the classifier still trains. Its arguments let us verify
        # that only the duration model gained two extra training rows.
        with patch("devestimate.train.new_logreg", return_value=classifier), patch.object(
                classifier, "fit", wraps=classifier.fit) as calibrate:
            minutes, _ = fit_two_steps(real, features, synthetic=(extra, np.array([[.1], [.2]])))
        self.assertEqual(minutes[0].n_samples_seen_, len(real) + len(extra))
        self.assertEqual(calibrate.call_args.args[0].shape, (len(real), 2))
        np.testing.assert_array_equal(calibrate.call_args.args[1], real.overrun)

    def test_fingerprint_changes_with_text_or_order(self):
        tasks = pd.DataFrame({"task_id": [1, 2], "description": ["Fix bug", "Add page"]})
        edited = tasks.assign(description=["Fix bug", "Add a page"])
        self.assertEqual(fingerprint(tasks), fingerprint(tasks.copy()))
        self.assertNotEqual(fingerprint(tasks), fingerprint(edited))
        self.assertNotEqual(fingerprint(tasks), fingerprint(tasks.iloc[::-1]))

    def test_gap_is_negative_when_the_model_expects_longer_than_the_estimate(self):
        gap, log_estimate = overrun_inputs(np.log([60.0]), [45.0])[0]
        self.assertLess(gap, 0)
        self.assertAlmostEqual(log_estimate, math.log(45))

    def test_pass_rule_needs_the_description_to_beat_both_comparisons(self):
        def table(full):
            """Hold both controls fixed and vary only the text model's Brier score."""
            return pd.DataFrame({"method": [BASELINE, NO_TEXT, FULL], "brier": [0.2088, 0.2086, full]})

        self.assertTrue(passed(table(0.2074)))
        self.assertFalse(passed(table(0.2087)))   # beats the baseline but not the no-description control

    def test_included_model_matches_training_file_and_published_metrics(self):
        bundle = joblib.load(MODEL_PATH)
        self.assertEqual(bundle["synthetic_csv_sha256"], hashlib.sha256(SYNTHETIC_PATH.read_bytes()).hexdigest())
        self.assertEqual(bundle["synthetic_training_tasks"], len(pd.read_csv(SYNTHETIC_PATH)))
        self.assertEqual(bundle["duration_training_tasks"], bundle["tasks"] + bundle["synthetic_training_tasks"])
        for name in ("scores", "gain"):
            published = pd.read_csv(RESULTS_DIR / "text_model" / f"{name}.csv")
            # CSVs round to six decimal places. Allow half a unit in the last
            # place plus a small margin for floating-point representation.
            pd.testing.assert_frame_equal(pd.DataFrame(bundle[name]), published, atol=0.00000051, rtol=0)

    def test_saved_model_carries_the_evidence_for_its_pass_decision(self):
        bundle = joblib.load(MODEL_PATH)
        scores = pd.DataFrame(bundle["scores"])
        # The live app uses this flag to choose its probability source. Recompute
        # it from both evaluations to check the saved decision.
        self.assertEqual(set(scores.test), {"held-out assignees", "time split"})
        self.assertEqual(bundle["passes"], all(passed(rows) for _, rows in scores.groupby("test")))
        self.assertEqual({row["test"] for row in bundle["gain"]}, set(scores.test))
        self.assertGreater(bundle["minutes_miss"]["estimate"], 0)

    @unittest.skipUnless(
        all((DATA_DIR / name).exists() for name in ("sip_tasks.csv", "sip_embeddings.npy", "sip_embeddings.txt")),
        "Optional SiP cache missing. Run python -m devestimate.get_sip and python -m devestimate.embeddings.",
    )
    def test_saved_embeddings_match_the_cleaned_tasks(self):
        tasks, vectors = load_tasks()             # stops with an error if the fingerprint differs
        self.assertEqual(vectors.shape, (len(tasks), 384))
        self.assertFalse(tasks.description.str.contains(r"[\x80-\x9f]").any())   # no mis-decoded punctuation
        self.assertEqual(joblib.load(MODEL_PATH)["data_fingerprint"], fingerprint(tasks))
