"""Paired, CPU-only handoff pilot on matched Panda and UR5e scenes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from analyze_design import bounds
from run_design import CHOICES, PAIRS
from serial_rig import DT, MODELS, SerialRig

# The serial-arm task frame has +X away from the base and +Y to the left.
PERIOD = .02
STEP_M = .012
BUDGET = .04
LEASH = .05
OFFSET = {"lift": [0., 0., .04], "lower": [0., 0., -.035], "shift": [.035, 0., 0.]}
WIDTH = .024
RIG = None


def layouts(count, seed):
    rng = np.random.default_rng(seed)
    for sid in range(count):
        p = rng.uniform([.519, -.009, .271], [.540, .009, .289])
        dy = rng.uniform(.082, .102)
        x = p[0] + rng.uniform(.022, .041)
        yield dict(scene=sid, start=p.tolist(), left=[x, p[1] + dy, .285],
                   right=[x, p[1] - dy, .285], channel=sid % 3)


def goals(b, target):
    return target[None, :] if b == "park" else target + np.array(
        [[-.035, 0., 0.], [0., 0., 0.], [.035, 0., 0.]]
    )


def move(rig, skill, path, budget, lost=0):
    prefix = skill in OFFSET
    horizon = round((1.5 if prefix else 2.5) / DT)
    dwell_limit = round((.06 if prefix else .20 if skill == "park" else .10) / DT)
    radius = .015 if prefix or skill == "cross" else .020
    tick_period = round(PERIOD / DT)
    dwell = waypoint = 0
    peak = 0.
    max_depth = 0.
    status, forbidden = "timeout", []
    for tick in range(1, horizon + 1):
        if (tick - 1) % tick_period == 0:
            error = path[waypoint] - rig.target
            proposal = rig.target + error * min(1., STEP_M / max(np.linalg.norm(error), 1e-9))
            lag = proposal - rig.p
            proposal = rig.p + lag * min(1., LEASH / max(np.linalg.norm(lag), 1e-9))
            prev = rig.d.ctrl[rig.arm].copy()
            q = rig.ik(proposal, prev, iterations=8)
            dq = q - prev
            scale = min(1., float(np.min(budget / np.maximum(abs(dq), 1e-10))))
            rig.d.ctrl[rig.arm] = prev + scale * dq
            rig.target += scale * (proposal - rig.target)
        mj.mj_step(rig.m, rig.d)
        loads, forbidden, depth = rig.sample()
        max_depth = max(max_depth, depth)
        mj.mj_kinematics(rig.m, rig.d)
        slip = rig.cube_position - rig.p - rig.initial_offset
        peak = max(peak, float(np.linalg.norm(slip)))
        lost = lost + 1 if not np.any(loads > 0) else 0
        if forbidden or depth > .0001:
            status = "physics"
            break
        if peak > .025 or lost > round(.06 / DT):
            status = "grasp"
            break
        close = np.linalg.norm(rig.p - path[waypoint]) <= radius
        if close and waypoint < len(path) - 1:
            waypoint += 1
            dwell = 0
        else:
            dwell = dwell + 1 if close else 0
            if dwell >= dwell_limit:
                status = "ok"
                break
    return dict(status=status, ticks=tick, lost=lost, slip_mm=peak * 1000,
                error_mm=float(1000 * np.linalg.norm(path[waypoint] - rig.p)),
                max_depth_mm=max_depth * 1000, forbidden=forbidden)


def rule_scores(rig, start, handoff, tail, budget, with_geometry=False):
    direction = tail[0] - handoff
    q = rig.ik(handoff, rig.initial_guess)
    inverse, error = rig.differential(q, handoff)
    if np.linalg.norm(error) > .003:
        raise RuntimeError(f"Unreachable scoring pose {handoff.tolist()}: pose error {error.tolist()}")
    reserve = np.min(budget / np.maximum(abs(inverse[:, :3] @ (direction / np.linalg.norm(direction))), 1e-9))
    path = np.vstack([start, handoff, tail])
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    q = rig.ik(start, rig.initial_guess)
    time = 0.
    for point, next_point in zip(path[:-1], path[1:]):
        delta = (next_point - point) / 4
        for i in range(1, 5):
            qnext = rig.ik(point + i * delta, q, iterations=10)
            time += max(float(np.linalg.norm(delta) / STEP_M), float(np.max(abs(qnext - q) / budget)))
            q = qnext
    if with_geometry:
        axes = np.min(budget[:, None] / np.maximum(abs(inverse[:, :3]), 1e-9), axis=0)
        return length, reserve, time, axes
    return length, reserve, time


def rank_geometry(rig, start, end, tail, budget, pair, axes, reserve):
    a, b = pair
    q = rig.d.qpos[rig.qaddr]
    gap = np.minimum(q - rig.low, rig.high - q)
    delta_a, delta_b = end - start, tail[0] - end
    # Preserve the v3 feature blocks used by Base, Axes and Next.
    base = np.r_[np.eye(3)[tuple(OFFSET).index(a)], np.eye(2)[("park", "cross").index(b)],
                 start, rig.p - start, q.mean(), q.std(), gap.min(), gap.mean(),
                 delta_a, delta_b, tail[-1] - end, np.linalg.norm(delta_a), np.linalg.norm(delta_b),
                 budget[:4], np.zeros(4)]
    return np.r_[base, np.zeros(12), np.minimum(2., axes / STEP_M), min(2., reserve / STEP_M)]


def init_worker(root, robot):
    global RIG
    RIG = SerialRig(root, robot)


def run_scene(job, pairs=PAIRS, with_geometry=False):
    scene, regime = job
    rig = RIG
    start = np.array(scene["start"])
    grip = rig.reset(start)
    saved = rig.state()
    limits = np.full(len(rig.arm), BUDGET)
    if regime == "limited":
        limits[scene["channel"]] *= .5
    active = limits if regime == "limited" else np.full_like(limits, np.inf)
    shape = (len(pairs), 2, len(CHOICES))
    ticks = np.full(shape, -1, dtype=int)
    prefix_ticks = np.full((len(pairs), len(CHOICES)), -1, dtype=int)
    scores = np.empty((*shape, 3))
    features = np.empty((*shape, 50)) if with_geometry else None
    bad_start = grip["forbidden"] or grip["max_depth_mm"] > .1 or grip["both_loaded"] < .5 or grip["offset_mm"] > 15.
    traces = []
    for i, (a, b) in enumerate(pairs):
        continuations = [goals(b, np.array(scene[s])) for s in ("left", "right")]
        for j, (candidate, off) in enumerate(CHOICES.items()):
            rig.restore(saved)
            end = start + OFFSET[a] + WIDTH * np.array(off)
            for side, tail in enumerate(continuations):
                rule = rule_scores(rig, start, end, tail, limits, with_geometry)
                scores[i, side, j] = rule[:3]
                if with_geometry:
                    features[i, side, j] = rank_geometry(rig, start, end, tail, limits, (a, b), rule[3], rule[1])
            if bad_start:
                continue
            prefix = move(rig, a, end[None], active)
            record = dict(pair=[a, b], candidate=candidate, prefix=prefix, tails=[])
            traces.append(record)
            if prefix["status"] != "ok":
                continue
            prefix_ticks[i, j] = prefix["ticks"]
            midpoint = rig.state()
            for k, tail in enumerate(continuations):
                rig.restore(midpoint)
                result = move(rig, b, tail, active, lost=prefix["lost"])
                record["tails"].append(result)
                if result["status"] == "ok":
                    ticks[i, k, j] = result["ticks"]
    result = ticks, prefix_ticks, scores, dict(scene=scene, grip=grip, bad_start=bool(bad_start), traces=traces)
    return (*result, features) if with_geometry else result


def deadlines(design):
    out = {}
    for j, op in enumerate(("park", "cross")):
        rows = design[:, [i for i, pair in enumerate(PAIRS) if pair[1] == op]]
        completed = rows[rows > 0]
        if not completed.size:
            raise RuntimeError(f"No successful design examples of {op}; examine the physical traces")
        out[op] = max(1., round(np.median(completed) * DT / PERIOD)) * PERIOD
    return out


def summarize(ticks, prefix, scores, traces, calibration):
    choices = dict(center=np.zeros(ticks.shape[:-1], dtype=int),
                   shortest=scores[..., 0].argmin(axis=-1),
                   directed=scores[..., 1].argmax(axis=-1),
                   analytical=scores[..., 2].argmin(axis=-1))
    metrics = {}
    draws = np.random.default_rng(42).integers(len(ticks), size=(10000, len(ticks)))
    for factor in (.75, .9, 1., 1.1, 1.25, 1.5, "2.5s"):
        cutoff = np.array([2.5 if factor == "2.5s" else calibration[b] * factor for _, b in PAIRS])
        y = ((ticks > 0) & (ticks * DT <= cutoff[None, :, None, None] + 1e-9)).astype(int)
        scene_g = (y.max(axis=-1).sum(axis=-1) - y.sum(axis=-2).max(axis=-1)).mean(axis=1) / 2
        metrics[str(factor)] = dict(**bounds(y), cut_s=cutoff.tolist(),
                                    ci_pp=(100 * np.quantile(scene_g[draws].mean(axis=1), [.025, .975])).tolist(),
                                    choices={name: float(np.take_along_axis(y, ix[..., None], axis=-1).mean())
                                             for name, ix in choices.items()})
    total = np.where(ticks > 0, ticks + prefix[:, :, None, :], np.inf)
    shared = total.mean(axis=-2).min(axis=-1)
    separate = total.min(axis=-1).mean(axis=-1)
    common = np.isfinite(shared)
    states = [phase for trace in traces for branch in trace["traces"] for phase in (branch["prefix"], *branch["tails"])]
    return dict(completed=float((ticks > 0).mean()), bad_starts=sum(row["bad_start"] for row in traces),
                peak_slip_mm=max((f["slip_mm"] for f in states), default=0.),
                physics_failures=sum(f["status"] == "physics" for f in states),
                grasp_failures=sum(f["status"] == "grasp" for f in states),
                common_reachable_pairs=int(common.sum()),
                oracle_latency_ms=float((shared[common] - separate[common]).mean() * DT * 1000) if common.any() else None,
                horizons=metrics)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=tuple(MODELS), required=True)
    ap.add_argument("--menagerie", type=Path, default=os.getenv("MENAGERIE_ROOT"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", type=int, default=8, help="Scenes per design and held-out split")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.menagerie is None:
        ap.error("Set MENAGERIE_ROOT or pass --menagerie")
    if min(args.scenes, args.workers) < 1:
        ap.error("Use positive scene and worker counts")
    args.out.mkdir(parents=True, exist_ok=False)
    rig = SerialRig(args.menagerie, args.robot)
    grip = rig.reset(np.array([.53, 0., .28]))
    release = rig.release_check()
    git = subprocess.run(["git", "-C", str(args.menagerie), "rev-parse", "HEAD"], capture_output=True, text=True)
    summary = dict(robot=args.robot, mujoco=mj.__version__, menagerie_revision=git.stdout.strip(),
                   assets=rig.hashes, timestep_s=DT, command_period_s=PERIOD, cube_m=.04,
                   cube_kg=.04, centered_grasp=grip, release=release,
                   split_seeds={"design": 85101, "held": 85102}, pairs=PAIRS)
    path = args.out / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    if grip["both_loaded"] < .5 or grip["forbidden"] or grip["max_depth_mm"] > .1:
        raise RuntimeError(f"Grasp preflight failed: {grip}")
    if max(release["normal_N"]) > 0 or release["drop_mm"] < 20:
        raise RuntimeError(f"Release preflight failed: {release}")
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.menagerie, args.robot)) as pool:
        for split, seed, regime in (("design", 85101, "limited"), ("held_limited", 85102, "limited"),
                                    ("held_no_added_limit", 85102, "unlimited")):
            data = list(pool.map(run_scene, [(s, regime) for s in layouts(args.scenes, seed)]))
            ticks, prefix, scores = (np.stack([r[i] for r in data]) for i in range(3))
            traces = [r[3] for r in data]
            np.savez_compressed(args.out / f"{split}.npz", ticks=ticks, prefix_ticks=prefix, scores=scores)
            (args.out / f"{split}_traces.json").write_text(json.dumps(traces, indent=2) + "\n")
            if split == "design":
                calibration = deadlines(ticks)
            summary[split] = summarize(ticks, prefix, scores, traces, calibration)
            path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(args.robot, split, "completed", int((ticks > 0).sum()), "/", ticks.size,
                  "physical failures", summary[split]["physics_failures"], flush=True)
    if any(summary[s]["physics_failures"] or summary[s]["bad_starts"] for s in (
            "design", "held_limited", "held_no_added_limit")):
        raise SystemExit("Invalid physical states recorded. Inspect per-scene traces.")


if __name__ == "__main__":
    main()
