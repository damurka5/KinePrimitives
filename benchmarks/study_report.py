"""Scene-paired program and handoff metrics with explicit branch joins."""
import csv
from itertools import product

import numpy as np

from compositional_data import CONDITIONS, PARTITIONS, parse_pair
from compositional_planner import infer, join_rows, read
from rank_baselines import choose
from server_data import OPS, write
from server_train import features, mlp

METHODS = ("shortest_path", "base", "axes", "next", "oracle")


def rank_choices(out, split, seed):
    import torch

    folder = out / "bank"
    with np.load(folder / f"{split}.npz") as data:
        raw, y = data["x"], data["y"]
    result = dict(shortest_path=(raw[..., 24] + raw[..., 25]).argmin(axis=-1), oracle=choose(y, raw))
    for method in ("base", "axes", "next"):
        saved = torch.load(folder / f"R_{method}_{seed}.pt", map_location="cpu", weights_only=True)
        model = mlp(46, 128, 64, 1).eval()
        model.load_state_dict(saved["state"])
        with torch.inference_mode():
            x = torch.as_tensor(features(raw, method))
            scores = model((x - saved["mean"]) / saved["scale"]).squeeze(-1).numpy()
        result[method] = choose(scores, raw)
    return result


def branch_indices(meta, rows, programs):
    scene_map = {sid: i for i, sid in enumerate(meta["scene_ids"])}
    pair_map = {parse_pair(*pair): i for i, pair in enumerate(meta["pairs"])}
    if len(scene_map) != len(meta["scene_ids"]) or len(pair_map) != len(meta["pairs"]):
        raise ValueError("Duplicate physical scene or pair")
    if programs.shape != (len(rows), 3):
        raise ValueError("Misaligned predicted program arrays")
    scene = np.array([scene_map[r["scene"]] for r in rows])
    pair = np.array([pair_map.get((a, b), -1) for a, b, _ in programs])
    side = programs[:, 2]
    valid = (pair >= 0) & (side >= 0) & (side < 2)
    return valid, (scene[valid], pair[valid], side[valid])


def branch_results(bank, choices, meta, rows, programs):
    valid, index = branch_indices(meta, rows, programs)
    selection = choices[index]
    full = (*index, selection)
    result = dict(valid=valid, candidate=np.full(len(rows), -1, dtype=int),
                  deadline=np.zeros(len(rows), dtype=bool), completed=np.zeros(len(rows), dtype=bool),
                  a_status=np.full(len(rows), "no_program", dtype="U16"),
                  b_status=np.full(len(rows), "no_program", dtype="U16"),
                  a_ticks=np.full(len(rows), -1, dtype=int), b_ticks=np.full(len(rows), -1, dtype=int))
    result["candidate"][valid] = selection
    result["deadline"][valid] = bank["y"][full]
    result["b_ticks"][valid] = bank["ticks"][full]
    result["completed"][valid] = result["b_ticks"][valid] > 0
    result["a_status"][valid] = bank["prefix"][index[0], index[1], selection]
    result["a_ticks"][valid] = bank["prefix_ticks"][index[0], index[1], selection]
    result["b_status"][valid] = bank["status"][full]
    return result


def scene_rates(values, scenes):
    return np.stack([values[:, scenes == scene].mean(1) for scene in np.unique(scenes)], axis=1)


def bootstrap(values, scenes):
    rates = scene_rates(values, scenes)
    nseed, nscene = rates.shape
    rng = np.random.default_rng(42)
    seed_draw = rng.integers(nseed, size=(10000, nseed, 1))
    scene_draw = rng.integers(nscene, size=(10000, 1, nscene))
    draws = rates[seed_draw, scene_draw].mean(axis=(1, 2))
    return dict(mean=float(rates.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                per_seed=rates.mean(1).tolist(), scenes=nscene)


def confusion(target, pred, classes):
    y = np.broadcast_to(target, pred.shape).ravel()
    pred = np.where(pred < 0, classes, pred).ravel()
    return np.bincount(y * (classes + 1) + pred, minlength=classes * (classes + 1)).reshape(classes, classes + 1).tolist()


def summarize_planner(predictions, rows, partition):
    labels = np.asarray([r["label"] for r in rows])
    scene = np.asarray([r["scene"] for r in rows])
    parse_error = np.asarray([bool(r["parse"]["error"]) for r in rows])
    familiar = set(product(range(3), range(2))) - {parse_pair(*pair) for pair in PARTITIONS[partition]}
    groups, exact = {}, {}
    for key, pred in predictions.items():
        target = labels.copy()
        if key.endswith("_swapped"):
            target[:, 2] = 1 - target[:, 2]
        correct = pred == target
        exact[key] = correct.all(-1)
        seen = np.asarray([[tuple(program[:2]) in familiar for program in per_seed] for per_seed in pred])
        valid_pair = (pred[..., :2] >= 0).all(-1)
        by_condition = {}
        for language, pairing in CONDITIONS:
            mask = np.array([(r["language"], r["pairing"]) == (language, pairing) for r in rows])
            if not mask.any():
                continue
            local_scene = scene[mask]
            entry = {name: bootstrap(correct[:, mask, i], local_scene) for i, name in enumerate(("a", "b", "slot"))}
            error = np.broadcast_to(parse_error, exact[key].shape)
            entry.update(exact=bootstrap(exact[key][:, mask], local_scene),
                         parser_error=bootstrap(error[:, mask], local_scene),
                         known_pair=bootstrap(seen[:, mask], local_scene),
                         known_pair_given_valid=float(seen[:, mask].sum() / valid_pair[:, mask].sum())
                         if valid_pair[:, mask].any() else None,
                         confusion_a=confusion(target[mask, 0], pred[:, mask, 0], 3),
                         confusion_b=confusion(target[mask, 1], pred[:, mask, 1], 2))
            by_condition[f"{language}_{pairing}"] = entry
        groups[key] = by_condition
    comparisons = {}
    for first, second in (("composed_rgb", "baseline_rgb"), ("composed_rgb", "composed_text"),
                          ("composed_rgb", "composed_shuffled"), ("composed_rgb", "composed_swapped"),
                          ("baseline_rgb", "baseline_shuffled"), ("baseline_rgb", "baseline_swapped"),
                          ("color_control_rgb", "color_control_text")):
        if first not in exact or second not in exact:
            continue
        diff = exact[first].astype(int) - exact[second]
        comparisons[f"{first}_minus_{second}"] = {}
        for language, pairing in CONDITIONS:
            mask = np.array([(r["language"], r["pairing"]) == (language, pairing) for r in rows])
            if mask.any():
                comparisons[f"{first}_minus_{second}"][f"{language}_{pairing}"] = bootstrap(diff[:, mask], scene[mask])
    error_reasons = {key: sum(r["parse"]["error"] == key for r in rows)
                     for key in sorted({r["parse"]["error"] for r in rows} - {""})}
    return dict(metrics=groups, paired_deltas=comparisons, parse_failures=error_reasons,
                confusion_order={"a": [*OPS[:3], "reject"], "b": [*OPS[3:], "reject"]})


def evaluate(out, split, seeds, device, partition, checkpoints=None, score_physics=True):
    import json

    rows, _ = join_rows(out, split)
    where = out / "splits" / split if checkpoints is None else checkpoints
    predictions = {}
    with (where / "predictions.jsonl").open("w") as trace:
        for seed in seeds:
            outputs = infer(out, out / "checkpoints" if checkpoints is None else checkpoints, split, seed, device)
            for method, values in outputs.items():
                predictions.setdefault(method, []).append(values)
            for i, row in enumerate(rows):
                trace.write(json.dumps(dict(seed=seed, row=i, **row,
                                            predictions={k: v[i].tolist() for k, v in outputs.items()})) + "\n")
    predictions = {method: np.stack(values) for method, values in predictions.items()}
    report = summarize_planner(predictions, rows, partition)
    if score_physics:
        report["rankers"] = evaluate_physics(out, where, split, rows, predictions, seeds)
    write(where / "report.json", report)
    with (where / "planner_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "condition", "metric", "mean", "ci95_low", "ci95_high"))
        for method, conditions in report["metrics"].items():
            for condition, metrics in conditions.items():
                for metric, info in metrics.items():
                    if isinstance(info, dict):
                        writer.writerow((method, condition, metric, info["mean"], *info["ci95"]))
    return report


def evaluate_physics(out, where, split, rows, predictions, seeds):
    target = np.asarray([r["label"] for r in rows])
    scenes = np.asarray([r["scene"] for r in rows])
    analytic = read(out / "bank" / f"{split}_analytic_bank.json")
    bank = np.load(out / "bank" / f"{split}.npz")
    choices_file = {}
    combined, contrast = {}, {}
    with (where / "physical_branches.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("seed", "row", "scene", "language", "pairing", "ranker", "program_source",
                         "a", "b", "slot", "exact", "candidate", "deadline", "completed", "a_status", "b_status",
                         "a_ticks", "b_ticks"))
        for seed_i, seed in enumerate(seeds):
            selections = rank_choices(out, split, seed)
            for method in METHODS:
                choices_file[f"{method}_{seed}"] = selections[method]
                for source in ("reference", "baseline_rgb", "composed_rgb"):
                    if source != "reference" and method == "oracle":
                        continue
                    programs = target if source == "reference" else predictions[source][seed_i]
                    result = branch_results(bank, selections[method], analytic, rows, programs)
                    if source == "reference" and not result["valid"].all():
                        raise RuntimeError("A reference program is absent from the physical bank")
                    exact = (programs == target).all(1)
                    for i, row in enumerate(rows):
                        writer.writerow((seed, i, row["scene"], row["language"], row["pairing"], method, source,
                                         *programs[i], int(exact[i]), result["candidate"][i],
                                         int(result["deadline"][i]), int(result["completed"][i]),
                                         result["a_status"][i], result["b_status"][i],
                                         result["a_ticks"][i], result["b_ticks"][i]))
                    signals = {"deadline": result["deadline"], "completed_2_5s": result["completed"]}
                    if source == "reference":
                        for planner in ("baseline_rgb", "composed_rgb"):
                            plan_ok = (predictions[planner][seed_i] == target).all(1)
                            signals[f"exact_{planner}_and_reference_deadline"] = plan_ok & result["deadline"]
                    else:
                        signals["matches_intended_program_and_deadline"] = exact & result["deadline"]
                    for metric, values in signals.items():
                        combined.setdefault((method, source, metric), []).append(values)
    bank.close()
    np.savez_compressed(where / "rank_choices.npz", **choices_file)
    score = []
    with (where / "ranker_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("condition", "ranker", "program_source", "metric", "mean", "ci95_low", "ci95_high"))
        for language, pairing in CONDITIONS:
            condition = f"{language}_{pairing}"
            mask = np.array([(r["language"], r["pairing"]) == (language, pairing) for r in rows])
            if not mask.any():
                continue
            for (method, source, metric), values in combined.items():
                result = bootstrap(np.asarray(values)[:, mask], scenes[mask])
                score.append(dict(condition=condition, ranker=method, program_source=source, metric=metric, **result))
                writer.writerow((condition, method, source, metric, result["mean"], *result["ci95"]))
            next_ok = np.asarray(combined["next", "reference", "deadline"], dtype=int)
            base_ok = np.asarray(combined["base", "reference", "deadline"], dtype=int)
            contrast[condition] = bootstrap((next_ok - base_ok)[:, mask], scenes[mask])
    return dict(physical_bank=analytic, scores=score, oracle_program_next_minus_base=contrast)
