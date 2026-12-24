"""Paired analytical-controller sensitivity on scenes independent of the pilot and final test."""
import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import server_data
from analyze_design import bounds
from rank_baselines import analytic_choices, outcomes
from reference_rig import model_signature
from run_design import DT, PAIRS
from server_data import collect, labels, scenes, worker_init, write

REGIMES = ("nominal", "channel_shift", "no_limiter", "closer", "farther")
DEADLINES = (.75, .90, 1., 1.10, 1.25, 1.50, "2.5s")


def job(item, regime):
    scene = copy.deepcopy(item)
    if regime == "channel_shift":
        scene["channel"] = (scene["channel"] + 1) % 4
    if regime in ("closer", "farther"):
        scale = .75 if regime == "closer" else 1.25
        x = scene["start"][0]
        for side in ("left", "right"):
            scene[side][0] = x + scale * (scene[side][0] - x)
    try:
        records, physics = collect(scene, apply_limits=regime != "no_limiter")
    except RuntimeError as exc:
        rig = server_data.RIG
        return scene, None, dict(error=str(exc), branch=getattr(rig, "branch", ("initial",)),
                                 time_s=rig.d.time, state=rig.save().tolist(), **rig.audit)
    return scene, records, physics


def summarize(regime, x, t, prefix, prefix_ticks):
    rules = analytic_choices(x, seed=42)
    prefix_rates = {k: float(outcomes(np.broadcast_to(prefix[:, :, None, :], t.shape) == "ok", ix).mean())
                    for k, ix in rules.items()}
    rows = []
    rng = np.random.default_rng(42)
    draws = rng.integers(len(t), size=(10000, len(t)))
    for multiplier in DEADLINES:
        cut = {op: 1250 if multiplier == "2.5s" else round(multiplier * ticks)
               for op, ticks in (("park", 310), ("cross", 490))}
        y = labels(t, PAIRS, cut)
        g = (y.max(axis=-1).sum(axis=-1) - y.sum(axis=-2).max(axis=-1)).mean(axis=1) / 2
        lo, hi = np.quantile(g[draws].mean(axis=1), [.025, .975])
        summary = dict(regime=regime, multiplier=multiplier, park_ms=cut["park"]*DT*1000,
                       cross_ms=cut["cross"]*DT*1000, **bounds(y), g_lower=lo, g_upper=hi,
                       raw_branch_success=float((t > 0).mean()))
        for method, ix in rules.items():
            success = outcomes(y, ix)
            summary[method] = float(success.mean())
            summary[f"{method}_joint"] = float(success.all(axis=-1).mean())
            summary[f"{method}_prefix"] = prefix_rates[method]
        total = np.where(t > 0, t + prefix_ticks[:, :, None, :], np.inf)
        shared = total.mean(axis=-2).min(axis=-1)
        separate = total.min(axis=-1).mean(axis=-1)
        common = np.isfinite(shared)
        summary["oracle_latency_saving_ms"] = float((shared[common] - separate[common]).mean()*DT*1000) if common.any() else None
        rows.append(summary)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regime", choices=REGIMES, nargs="+")
    model = ap.add_mutually_exclusive_group()
    model.add_argument("--collidable-tips", action="store_true", default=True,
                       help="Use corrected contacts (default)")
    model.add_argument("--legacy-contact", dest="collidable_tips", action="store_false",
                       help="Reproduce pre-fix geometry for diagnosis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    items = scenes("design", 32, seed=4811)
    all_rows = []
    invalid = []
    write(args.out / "configuration.json", dict(seed=4811, **model_signature(args.collidable_tips)))
    with ProcessPoolExecutor(args.workers, initializer=worker_init, initargs=(None, args.collidable_tips)) as pool:
        for regime in args.regime or REGIMES:
            batches = list(pool.map(job, items, [regime] * len(items)))
            write(args.out / f"{regime}.json", [dict(scene=s, physics=p) for s, _, p in batches])
            failures = [s["scene"] for s, records, _ in batches if records is None]
            if failures:
                print(regime, "invalid geometry in scenes", failures, flush=True)
                invalid.append(regime)
                continue
            x, t, a, status, a_ticks = [
                np.asarray([[record[i] for record in records] for _, records, _ in batches])
                for i in range(5)
            ]
            np.savez_compressed(args.out / f"{regime}.npz", x=x, ticks=t, prefix=a,
                                status=status, prefix_ticks=a_ticks)
            all_rows.extend(summarize(regime, x, t, a, a_ticks))
            with (args.out / "sensitivity.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=all_rows[0])
                writer.writeheader()
                writer.writerows(all_rows)
            print(regime, all_rows[-5], flush=True)
    if invalid:
        raise SystemExit("Physics violation in: " + ", ".join(invalid))


if __name__ == "__main__":
    main()
