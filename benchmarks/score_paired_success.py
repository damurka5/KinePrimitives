"""Compute macro-averaged paired command success from two evaluation CSVs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


PAIR_FIELDS = ("seed", "robot", "task", "scene_id")
REQUIRED_FIELDS = set(PAIR_FIELDS) | {"command_slot", "success"}
COMMAND_SLOTS = {"A", "B"}


def read_pairs(path):
    pairs = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        missing = REQUIRED_FIELDS - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")

        for row in rows:
            key = tuple((row[field] or "").strip() for field in PAIR_FIELDS)
            slot = (row["command_slot"] or "").strip()
            success = (row["success"] or "").strip()
            if not all(key) or slot not in COMMAND_SLOTS or success not in {"0", "1"}:
                raise ValueError(f"{path}:{rows.line_num}: invalid pair, command slot or success")
            if slot in pairs[key]:
                raise ValueError(f"{path}:{rows.line_num}: duplicate pair and slot {key}, {slot}")
            pairs[key][slot] = success == "1"

    if not pairs:
        raise ValueError(f"{path}: no completed episodes")

    for key, outcomes in pairs.items():
        if outcomes.keys() != COMMAND_SLOTS:
            raise ValueError(f"{path}: pair {key} must have one A and one B episode")

    return {key: all(outcomes.values()) for key, outcomes in pairs.items()}


def report(baseline, conditioned):
    if baseline.keys() != conditioned.keys():
        baseline_example = min(baseline.keys() - conditioned.keys(), default=None)
        conditioned_example = min(conditioned.keys() - baseline.keys(), default=None)
        raise ValueError(
            "paired scene sets differ "
            f"(baseline-only example: {baseline_example}; conditioned-only example: {conditioned_example})"
        )

    strata = defaultdict(list)
    for key, baseline_success in baseline.items():
        seed, robot, task, _ = key
        strata[seed, robot, task].append((baseline_success, conditioned[key]))

    baseline_rates = []
    conditioned_rates = []
    print("seed\trobot\ttask\tpairs\tbaseline %\tconditioned %\tdelta pp")
    for (seed, robot, task), outcomes in sorted(strata.items()):
        left, right = zip(*outcomes)
        baseline_rate = 100 * mean(left)
        conditioned_rate = 100 * mean(right)
        baseline_rates.append(baseline_rate)
        conditioned_rates.append(conditioned_rate)
        delta = conditioned_rate - baseline_rate
        print(f"{seed}\t{robot}\t{task}\t{len(outcomes)}\t{baseline_rate:.2f}\t{conditioned_rate:.2f}\t{delta:+.2f}")

    baseline_macro = mean(baseline_rates)
    conditioned_macro = mean(conditioned_rates)
    print(f"Macro-averaged paired success: {baseline_macro:.2f}% → {conditioned_macro:.2f}%")
    print(f"Effect: {conditioned_macro - baseline_macro:+.2f} pp across {len(baseline)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("conditioned", type=Path)
    args = parser.parse_args()
    try:
        report(read_pairs(args.baseline), read_pairs(args.conditioned))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
