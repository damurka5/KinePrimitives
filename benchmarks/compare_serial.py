"""Put the two independent arm pilots into a side-by-side CSV."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = []
    for robot in ("panda", "ur5e"):
        path = folder / robot / "summary.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        for regime in ("held_limited", "held_no_added_limit"):
            if regime not in data:
                continue
            pilot = data[regime]
            for horizon in ("1.0", "2.5s"):
                result = pilot["horizons"][horizon]
                rows.append(dict(robot=robot, regime=regime, horizon=horizon,
                                 park_deadline_s=result["cut_s"][0], cross_deadline_s=result["cut_s"][1],
                                 center=result["choices"]["center"], shortest=result["choices"]["shortest"],
                                 directed=result["choices"]["directed"], analytical=result["choices"]["analytical"],
                                 shared_oracle=result["shared"], goal_oracle=result["goal"],
                                 oracle_gain_pp=100 * result["G"], ci_low_pp=result["ci_pp"][0],
                                 ci_high_pp=result["ci_pp"][1], physics_failures=pilot["physics_failures"]))
    if rows:
        with (folder / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
