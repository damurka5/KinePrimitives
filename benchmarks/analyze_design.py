"""Summarize complete candidate banks. All timing diagnostics are exploratory."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

PAIRS = ("lift_park", "lower_cross", "shift_park", "shift_cross")
CANDIDATES = ("center", "west", "east", "near", "far")
SIDES = ("left", "right")


def read(path, manifest):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(int(r["scene"]), r["a"] + "_" + r["b"], r["side"], r["candidate"]): r for r in rows}
    n = manifest["scene_count"]
    if len(rows) != len(by_key) or len(rows) != n * 40:
        raise ValueError("Expected one result per scene, pair, target and candidate")
    ordered = []
    for scene in manifest["scenes"]:
        for pair in PAIRS:
            for side in SIDES:
                for name in CANDIDATES:
                    r = by_key[scene["scene"], pair, side, name]
                    expected = "red" if side == scene["red_side"] else "blue"
                    if int(r["channel"]) != scene["channel"] or r["color"] != expected:
                        raise ValueError("Layout mismatch")
                    if r["success"] not in ("0", "1") or (r["success"] == "1") != (
                            r["a_status"] == r["b_status"] == "ok"):
                        raise ValueError("Inconsistent outcome")
                    ordered.append(r)
    shape = (n, 4, 2, 5)
    def column(k):
        return np.array([float(r[k] or 0) for r in ordered]).reshape(shape)
    for field in ("a_ticks", "end_x", "end_y", "end_z"):
        x = column(field)
        if not np.array_equal(x[:, :, 0], x[:, :, 1]):
            raise ValueError("Different prefix for a paired goal")
    return ordered, column


def bounds(y):
    # Axes: layout, ordered operation pair, target, candidate.
    shared = y.mean(axis=2).max(axis=-1)
    goal = y.max(axis=-1).mean(axis=2)
    gap = goal - shared
    mixed = y.max(axis=-1) != y.min(axis=-1)
    return dict(shared=float(shared.mean()), goal=float(goal.mean()), G=float(gap.mean()),
                disjoint_pairs=int((gap > 0).sum()), disjoint_scenes=int((gap > 0).any(1).sum()),
                mixed_groups=int(mixed.sum()), mixed_rate=float(mixed.mean()),
                gate=bool(goal.mean() >= .60 and gap.mean() >= .05 and mixed.mean() >= .20))


def time_cost(t):
    # Only called for complete groups where all candidates succeeded.
    common = t.mean(axis=2).min(axis=-1)
    per_target = t.min(axis=-1).mean(axis=2)
    gain = common - per_target
    rng = np.random.default_rng(42)
    idx = rng.integers(len(t), size=(10000, len(t)))
    ci = np.quantile(gain.mean(axis=1)[idx].mean(axis=1), [.025, .975])
    return dict(shared_ms=round(float(common.mean()), 3),
                goal_ms=round(float(per_target.mean()), 3),
                gain_ms=round(float(gain.mean()), 3),
                gain_ci_ms=np.round(ci, 3).tolist(),
                different_optima=int((gain > 0).sum()),
                gain_at_least_20ms=int((gain >= 20).sum()))


def select(x, index):
    return np.take_along_axis(x, index[..., None], axis=-1)[..., 0]


def conflict_counts(b):
    """Count conflicts for each possible uniform B deadline, given complete timings.

    At lo both goals first become individually feasible. At hi the first common
    candidate works for both, so the interval [lo, hi) contributes 1/2 to G.
    """
    lo = b.min(axis=-1).max(axis=2).ravel()
    hi = b.max(axis=2).min(axis=-1).ravel()
    assert np.all(lo <= hi)
    changes = Counter(lo)
    changes.subtract(hi)
    times = np.array(sorted(changes))
    count = np.cumsum([changes[t] for t in times])
    return times, count


def analyze(rows, col, deadline, dt):
    y = col("success").astype(int)
    a, b = col("a_ticks") * dt, col("b_ticks") * dt
    total = a + b
    tight = y * (b <= deadline)
    length = col("length_m")
    z = col("z")
    choices = {"center": np.zeros_like(y[..., 0]), "shortest": length.argmin(-1),
               "max_z": np.where(z == z.max(-1, keepdims=True), length, np.inf).argmin(-1)}
    summary = dict(branches=len(rows), outcomes=Counter(
        r["a_status"] if r["a_status"] != "ok" else r["b_status"] for r in rows),
        main=bounds(y), exploratory_deadline=bounds(tight),
        max_slip_mm=float(np.maximum(col("a_slip_mm"), col("b_slip_mm")).max()),
        prefix_ok=sum(r["a_status"] == "ok" for r in rows) / len(rows),
        b_limited_share=float(col("b_limited").sum() / max(1, col("b_calls").sum())),
        methods={}, pairs={})
    for name, index in choices.items():
        summary["methods"][name] = dict(success=float(select(y, index).mean()),
                                         tight_success=float(select(tight, index).mean()))
    if y.all():
        _, conflicts = conflict_counts(b)
        summary["any_uniform_b_deadline"] = dict(
            max_disjoint_pairs=int(conflicts.max()),
            upper_bound_G=float(conflicts.max() / (2 * len(y) * len(PAIRS))))
        summary.update(total_time=time_cost(total), b_time=time_cost(b),
                       a_max_ms=int(a.max()), b_max_ms=int(b.max()))
        for name, index in choices.items():
            summary["methods"][name].update(total_ms=round(float(select(total, index).mean()), 3),
                                             b_ms=round(float(select(b, index).mean()), 3))
    for i, pair in enumerate(PAIRS):
        sub = slice(i, i+1)
        item = dict(main=bounds(y[:, sub]), exploratory_deadline=bounds(tight[:, sub]))
        if y[:, sub].all():
            item.update(total_time=time_cost(total[:, sub]), b_time=time_cost(b[:, sub]))
        summary["pairs"][pair] = item
    return summary


def summarize(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    dt = manifest["timestep_s"] * 1000
    data = {key: read(folder / (key + ".csv"), manifest) for key in ("unlimited", "limited")}
    limited = data["limited"][1]
    # One design-only sensitivity check. No search for the largest G.
    deadline = int(20 * round(np.median(limited("b_ticks")[limited("success") == 1]) * dt / 20))
    report = dict(exploratory_b_deadline_ms=deadline)
    for key, (rows, col) in data.items():
        report[key] = analyze(rows, col, deadline, dt)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    print(json.dumps(result, indent=2))
