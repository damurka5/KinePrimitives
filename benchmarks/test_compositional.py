"""Regression checks for isolation, closed splits and physical branch joins."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from compositional_data import (FAMILIES, PAIRS, PARTITIONS, SCENE_SEEDS, SPLITS, COLORS, examples,
                                known_rule, parse, render_text, scene_seed, skeleton, study_scenes,
                                verify_families, verify_split)
from compositional_planner import inputs, infer, requests_for
from server_planner import head
from study_report import branch_results, summarize_planner


class CompositionTest(unittest.TestCase):
    def test_first_action_is_independent_of_second_action_and_goal(self):
        original = inputs("Lift the block, then stop above the red marker.", "same.png")
        changed_b = inputs("Lift the block, then cross over the red marker.", "same.png")
        changed_color = inputs("Lift the block, then stop above the blue marker.", "same.png")
        changed_identity = inputs("Lift the block, then stop above that striped flag.", "same.png")
        self.assertEqual(original["a"], changed_b["a"])
        self.assertNotEqual(original["b"], changed_b["b"])
        for alternate in (changed_color, changed_identity):
            self.assertEqual(original["a"], alternate["a"])
            self.assertEqual(original["b"], alternate["b"])
            self.assertNotEqual(original["target"], alternate["target"])

    def test_goal_uses_only_pixels_and_target_reference(self):
        before = requests_for("Before you traverse above the disk in red, Hoist the cube.", 2, 4, "test")
        after = requests_for("Once you Sink the payload, settle in place over the disk in red.", 2, 4, "test")
        for mode in ("rgb", "swapped", "shuffled", "text"):
            self.assertEqual(before[f"target_{mode}"], after[f"target_{mode}"])
        self.assertEqual(before["target_rgb"], ("the disk in red", "2.png"))
        self.assertEqual(before["target_swapped"], ("the disk in red", "2_swapped.png"))
        self.assertEqual(before["target_shuffled"], ("the disk in red", "3.png"))
        self.assertEqual(before["target_text"], ("the disk in red", None))
        self.assertNotEqual(before["a"], after["a"])
        self.assertNotEqual(before["b"], after["b"])

    def test_grammar_extracts_every_declared_family_from_text(self):
        for language, phrases in FAMILIES.items():
            for a, b in PAIRS:
                for ids in product(*(range(len(phrases[k])) for k in (a, b, "goal", "join"))):
                    for color in COLORS:
                        sentence = render_text(language, a, b, ids, color)
                        result = parse(sentence)
                        self.assertFalse(result.error, sentence)
                        self.assertEqual(result.first, phrases[a][ids[0]].lower())
                        self.assertEqual(result.masked, phrases[b][ids[1]].format(goal="[target]"))
                        self.assertEqual(result.goal, phrases["goal"][ids[2]].format(color=color))
        self.assertEqual(known_rule("Lift the block, then stop above the red marker."), (0, 0))
        self.assertEqual(known_rule("Once you Hoist the cube, traverse above the disk in red."), (-1, -1))

    def test_refusal_is_traced_and_counts_against_exact(self):
        bad = "Lift the block, then pass across."
        result = parse(bad)
        self.assertEqual(result.first, "lift the block")
        self.assertEqual(result.second, "pass across")
        self.assertEqual(result.error, "missing_or_ambiguous_target")
        self.assertEqual(set(inputs(bad, "0.png")), {"baseline"})
        report = summarize_planner({"composed_rgb": np.array([[[-1, -1, -1]]])},
                                  [dict(scene=0, text=bad, parse={"error": result.error},
                                        label=[0, 1, 0], language="novel", pairing="held")], "primary")
        metrics = report["metrics"]["composed_rgb"]["novel_held"]
        self.assertEqual(metrics["exact"]["mean"], 0)
        self.assertEqual(metrics["parser_error"]["mean"], 1)
        self.assertEqual(metrics["confusion_a"][0][-1], 1)

    def test_actual_inference_preserves_shared_codes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "splits/test/rgb").mkdir(parents=True)
            for image in ("0.png", "0_swapped.png"):
                Image.new("RGB", (12, 12)).save(folder / "splits/test/rgb" / image)
            rows = [{"text": text, "scene": 0} for text in (
                "Lift the block, then stop above the red marker.",
                "Lift the block, then cross over the red marker.",
                "Lift the block, then stop above the blue marker.",
                "Lower the block, then stop above the red marker.",
                "Lift the block, then stop.",
            )]
            from compositional_planner import FIT_HEADS, unique_requests
            with patch("compositional_planner.join_rows", return_value=(rows, 1)):
                modes, indices = unique_requests(folder, "test")
                rng = np.random.default_rng(7)
                for method in modes:
                    key = folder / "splits/test" / f"cache_{method}.npz"
                    np.savez(key, x=rng.normal(size=(len(modes[method]), 4)).astype("float32"), index=indices[method])
                for method, classes in FIT_HEADS.items():
                    torch.save(dict(state=head(4, "cpu", classes).state_dict(), width=4), folder / f"P_{method}_11.pt")
                predictions = infer(folder, folder, "test", 11, "cpu")
                pred = predictions["composed_rgb"]
            self.assertEqual(predictions["baseline_swapped"].shape, (len(rows), 3))
            self.assertEqual(predictions["composed_swapped"].shape, (len(rows), 3))
            self.assertTrue(all(programs.shape == (len(rows), 3) for programs in predictions.values()))
            np.testing.assert_array_equal(pred[0, :1], pred[1, :1])
            np.testing.assert_array_equal(pred[0, :2], pred[2, :2])
            self.assertEqual(pred[0, 2], pred[3, 2])
            np.testing.assert_array_equal(pred[4], [-1, -1, -1])

    def test_all_splits_are_balanced_isolated_and_paired(self):
        verify_families()
        all_seeds = set()
        scene_keys = set()
        for robot, partition, split, smoke in product(SCENE_SEEDS, PARTITIONS, SPLITS, (False, True)):
            seed = scene_seed(robot, partition, split, smoke)
            self.assertNotIn(seed, all_seeds)
            all_seeds.add(seed)
            if split == "test" and not smoke:
                continue
            layouts = study_scenes(robot, partition, split, smoke)
            coordinates = {tuple(layout["start"]) for layout in layouts}
            self.assertFalse(coordinates & scene_keys)
            scene_keys.update(coordinates)
            records = examples(layouts, partition, split, seed)
            verify_split(records, layouts, partition, split)
            if split == "test":
                familiar = {skeleton(r["text"]) for r in records if r["language"] == "familiar"}
                novel = {skeleton(r["text"]) for r in records if r["language"] == "novel"}
                self.assertFalse(familiar & novel)
                for scene in layouts:
                    matches = [r for r in records if r["scene"] == scene["scene"]]
                    for pairing in ("seen", "held"):
                        targets = [[r["label"] for r in matches if r["pairing"] == pairing and r["language"] == lang]
                                   for lang in FAMILIES]
                        self.assertEqual(*targets)
            else:
                self.assertEqual({r["label"][0] for r in records}, {0, 1, 2})
                self.assertEqual({r["label"][1] for r in records}, {0, 1})

    def test_recolored_forbidden_commands_are_rejected_in_train_and_validation(self):
        for split in ("train", "val"):
            layouts = study_scenes("panda", "primary", split, True)
            records = examples(layouts, "primary", split, 77)
            for slot, color in enumerate(COLORS):
                forged = dict(scene=0, family=[0, 0, 0, 0], label=[0, 1, slot], language="familiar", pairing="seen",
                              text=render_text("familiar", "lift", "cross", (0, 0, 0, 0), color))
                with self.assertRaises(ValueError):
                    verify_split([*records, forged], layouts, "primary", split)


class BranchJoinTest(unittest.TestCase):
    def test_predicted_pair_slot_and_candidate_are_used_and_invalid_is_a_failure(self):
        meta = dict(scene_ids=[13, 9], pairs=[["lower", "cross"], ["lift", "park"]])
        shape = (2, 2, 2, 5)
        bank = dict(y=np.zeros(shape, dtype=int), ticks=np.full(shape, -1),
                    prefix=np.full((2, 2, 5), "bad_start"), status=np.full(shape, "timeout"),
                    prefix_ticks=np.full((2, 2, 5), -1))
        choices = np.zeros(shape[:-1], dtype=int)
        # Correct join uses the predicted pair and side on scene 9 and selects
        # candidate four. The same scene's expected program is unsuccessful.
        choices[1, 0, 1] = 4
        bank["y"][1, 0, 1, 4] = 1
        bank["ticks"][1, 0, 1, 4] = 17
        bank["status"][1, 0, 1, 4] = "ok"
        bank["prefix"][1, 0, 4] = "ok"
        bank["prefix_ticks"][1, 0, 4] = 3
        rows = [{"scene": 9}, {"scene": 9}, {"scene": 13}]
        programs = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
        results = branch_results(bank, choices, meta, rows, programs)
        np.testing.assert_array_equal(results["candidate"], [4, 0, -1])
        np.testing.assert_array_equal(results["a_ticks"], [3, -1, -1])
        np.testing.assert_array_equal(results["b_ticks"], [17, -1, -1])
        np.testing.assert_array_equal(results["b_status"], ["ok", "timeout", "no_program"])
        np.testing.assert_array_equal(results["deadline"], [True, False, False])


if __name__ == "__main__":
    unittest.main()
