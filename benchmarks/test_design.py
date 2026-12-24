"""Regression checks for the CDPR pilot. Run with unittest discovery."""
import os
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from analyze_design import bounds, conflict_counts, time_cost
from cdpr_physics import BLOCK, Rig, length
from run_design import initialize, layouts, run_scene


class DesignTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CDPR_XML"), "Optional reference XML not supplied")
    def test_reference_dynamics(self):
        path = Path(os.environ["CDPR_XML"]).resolve()
        xml = path.read_text().replace("meshes/base2.stl", str(path.parent / "meshes/base2.stl"))
        xml = xml.replace("</worldbody>", BLOCK + "</worldbody>")
        ref = Rig(mj.MjModel.from_xml_string(xml))
        rig = Rig()
        start = np.array([0., -.10, .49])
        for r in (ref, rig):
            r.reset(start)
        for count, goal in [(10, start), (25, start + [.04, 0., .06]), (115, start + [.15, .20, 0.])]:
            for _ in range(count):
                for r in (ref, rig):
                    u = .5 * (goal - r.p) - .05 * r.v
                    target = length(r.p + u * min(1., .02 / max(np.linalg.norm(u), 1e-9)))
                    for _ in range(10):
                        r.step(target)
                np.testing.assert_allclose(ref.d.qpos, rig.d.qpos, atol=1e-10, rtol=0)

    def test_separate_and_common(self):
        # Same candidate possible, disjoint, one impossible, both impossible.
        y = np.array([[[[1, 1], [0, 1]], [[0, 1], [1, 0]],
                       [[0, 0], [1, 1]], [[0, 0], [0, 0]]]])
        result = bounds(y)
        self.assertEqual(result["shared"], .5)
        self.assertEqual(result["goal"], .625)
        self.assertEqual(result["G"], .125)
        self.assertEqual(result["disjoint_pairs"], 1)

    def test_deadlines_match_brute_force_with_ties(self):
        b = np.random.default_rng(1).integers(1, 20, size=(7, 4, 2, 5))
        times, counts = conflict_counts(b)
        for t, n in zip(times, counts):
            self.assertEqual(n, bounds(b <= t)["disjoint_pairs"])
        self.assertEqual(counts[-1], 0)

    def test_time_ties_and_disjoint_optima(self):
        times = np.array([[[[10, 50], [30, 5]], [[10, 10], [10, 20]]]])
        s = time_cost(times)
        self.assertEqual(s["different_optima"], 1)
        self.assertEqual(s["gain_ms"], 6.25)

    def test_free_block_falls_when_gripper_opens(self):
        rig = Rig()
        initialize(rig, np.array([0., -.1, .49]))
        self.assertEqual(rig.contacts(), 2)
        rig.d.ctrl[5] = 1.
        target = length(rig.p)
        for _ in range(100):
            rig.step(target)
        self.assertEqual(rig.contacts(), 0)
        self.assertGreater(rig.p[2] - rig.obj[2], .1)

    def test_one_layout_replay(self):
        layout = layouts(1, 42)[0]
        rows, _ = run_scene((layout, .013, True))
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(r["a_status"] == "ok" for r in rows))
        self.assertGreater(sum(r["b_limited"] for r in rows), 0)


if __name__ == "__main__":
    unittest.main()
