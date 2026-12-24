"""Regression checks for the server bundle and its experimental protocol."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from reference_rig import ReferenceRig, audit, model_signature, verify_model
from audit_cdpr import run_case
from server_data import PAIRS, HELD, labels, pairs_for, scenes, thresholds


class ServerTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("RL_VLA_ROOT"), "No CDPR source")
    def test_overlap_is_detected_before_first_step(self):
        rig = ReferenceRig()
        rig.block_z = -.0075
        with self.assertRaisesRegex(RuntimeError, "intersects palm"):
            rig.reset(np.array([0., -.04, .49]))

    @unittest.skipUnless(os.getenv("RL_VLA_ROOT"), "No CDPR source")
    def test_grasp_clearance_and_free_release(self):
        report = audit()
        self.assertLess(report["original_gap_mm"], -5.)
        self.assertGreater(report["corrected_gap_mm"], 4.)
        self.assertGreater(report["separation_after_release_m"], .07)
        self.assertGreater(report["min_palm_mm"], 0.)
        self.assertGreaterEqual(report["min_finger_mm"], -.1)

    @unittest.skipUnless(os.getenv("RL_VLA_ROOT"), "No CDPR source")
    def test_exposed_inner_edge_contact_repairs_unlimited_branch(self):
        with TemporaryDirectory() as tmp:
            legacy = run_case(Path(tmp), "unlimited_regression", collidable_tips=False)
            corrected = run_case(Path(tmp), "unlimited_regression")
        self.assertIn("finger_r_edge_front_inner", legacy["violation"])
        self.assertLess(legacy["min_finger_observed_mm"], -.1)
        self.assertIsNone(corrected["violation"])
        self.assertGreaterEqual(corrected["min_finger_observed_mm"], 0.)
        self.assertEqual(corrected["status"], [["A", "ok"], ["B", "ok"]])

    @unittest.skipUnless(os.getenv("RL_VLA_ROOT"), "No CDPR source")
    def test_corrected_contacts_and_manifest_are_required_in_study(self):
        rig = ReferenceRig()
        self.assertEqual(len(rig.payload_contacts - rig.pads), 6)
        self.assertEqual(model_signature()["contact_model"], "tip_proxy")
        verify_model(model_signature())
        with self.assertRaisesRegex(RuntimeError, "contact model"):
            verify_model(model_signature(collidable_tips=False))

    def test_splits(self):
        self.assertFalse(set(HELD) & set(PAIRS))
        self.assertEqual(pairs_for("test", False), HELD)
        self.assertTrue(set(pairs_for("test", True)) <= set(PAIRS))
        starts = [tuple(scenes(split, 2, smoke)[0]["start"])
                  for split in ("train", "val", "test", "design", "atoms", "check")
                  for smoke in (False, True)]
        self.assertEqual(len(set(starts)), len(starts))

    def test_deadlines_per_operation_exclude_failures(self):
        samples = np.array([[[[-1, 309, 311]], [[487, 490, 493]]]])
        cut = thresholds(samples, HELD[::-1])
        self.assertEqual(cut, {"park": 310, "cross": 490})
        np.testing.assert_array_equal(labels(samples, HELD[::-1], cut),
                                      [[[[0, 1, 0]], [[1, 1, 0]]]])


if __name__ == "__main__":
    unittest.main()
