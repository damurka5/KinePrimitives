"""Run the pre-learning CDPR design split, no rendering or network access."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from cdpr_channel_geometry import length, local_map
from cdpr_physics import Rig

PAIRS = (("lift", "park"), ("lower", "cross"), ("shift", "park"), ("shift", "cross"))
OFFSETS = {"lift": [0., 0., .06], "lower": [0., 0., -.06], "shift": [0., .07, 0.]}
CHOICES = dict(center=[0, 0, 0], west=[-1, 0, 0], east=[1, 0, 0],
               near=[0, -1, 0], far=[0, 1, 0])
LOW = np.array([-.25, -.25, .40])
HIGH = np.array([.25, .25, .60])
H = .02
DT = .002
TICKS = 10
SCALES = np.arange(20, -1, -1) / 20


def layouts(n, seed):
    rng = np.random.default_rng(seed)
    channels = rng.permutation(np.arange(n) % 4)
    scenes = []
    for sid, i in enumerate(channels):
        p = rng.uniform([-.04, -.12, .48], [.04, -.08, .50])
        left = [rng.uniform(-.18, -.12), rng.uniform(.06, .12), .49]
        right = [rng.uniform(.12, .18), rng.uniform(.06, .12), .49]
        scenes.append(dict(scene=sid, start=p.tolist(), left=left, right=right,
                           red_side=rng.choice(["left", "right"]), channel=int(i + 1)))
    return scenes


def initialize(rig, start):
    # Compensate sag in the initial 0.2 s hold without writing the payload pose.
    target = start.copy()
    for _ in range(2):
        rig.reset(start)
        goal_lengths = length(target)
        for tick in range(round(.2 / rig.dt)):
            rig.step(goal_lengths)
            if tick >= round(.01 / rig.dt) and rig.contacts() != 2:
                raise RuntimeError("Invalid initial grasp")
        target += start - rig.p
    if np.linalg.norm(start - rig.p) > .001:
        raise RuntimeError("Settling error over 1 mm")
    return rig.save()


def waypoints(op, goal):
    if op == "park":
        return np.array([goal])
    return goal + np.array([[0., -.04, 0.], [0., 0., 0.], [0., .04, 0.]])


def command(rig, goal, limits, calibration, op=None, waypoint=0):
    p = rig.p
    u = .5 * (goal - p) - .05 * rig.v
    u *= H / max(H, np.linalg.norm(u))
    if getattr(rig, "executor", None) is not None:
        u = rig.executor(op, waypoint, goal - p, rig.v, u)
        if not np.isfinite(u).all() or np.linalg.norm(u) > H + 1e-8:
            raise ValueError("Executor produced an invalid Cartesian command")
    u = np.clip(p + u, LOW, HIGH) - p
    l0 = length(p)
    target = length(p + u)
    delta = rig.kappa * (l0 - target)
    if calibration is not None and np.linalg.norm(u) > 1e-10:
        calibration.append(np.abs(delta))
    scale = 1.
    if limits is not None and (np.abs(delta) > limits).any():
        lengths = length(p + SCALES[:, None, None] * u)
        good = (np.abs(rig.kappa * (l0 - lengths)) <= limits).all(axis=1)
        k = np.flatnonzero(good)[0]
        target, scale = lengths[k], SCALES[k]
    return target, scale


def phase(rig, op, path, limits, initial_offset, calibration=None, lost=0):
    prefix = op in OFFSETS
    hold = round((.06 if prefix else .2 if op == "park" else .1) / rig.dt)
    interval = round((TICKS * DT) / rig.dt)
    horizon = round((1.5 if prefix else 2.5) / rig.dt)
    loss_limit = round(.06 / rig.dt)
    radius = .02 if op == "park" else .015
    inside = waypoint = calls = limited = 0
    min_scale, peak_slip = 1., 0.
    reason = "timeout"
    for tick in range(1, horizon + 1):
        if (tick - 1) % interval == 0:
            target, scale = command(rig, path[waypoint], limits, calibration, op, waypoint)
            calls += 1
            limited += int(scale < 1)
            min_scale = min(scale, min_scale)
        rig.step(target)
        pads = rig.contacts()
        lost = lost + 1 if pads == 0 else 0
        slip = rig.obj - rig.p - initial_offset
        peak_slip = max(peak_slip, float(slip @ slip))
        if pads < 0:
            reason = "contact"
            break
        if lost > loss_limit or peak_slip > .025**2:
            reason = "grasp"
            break
        error = rig.p - path[waypoint]
        inside = inside + 1 if error @ error <= radius**2 else 0
        if inside:
            if waypoint < len(path) - 1:
                waypoint += 1
                inside = 0
            elif inside >= hold:
                reason = "ok"
                break
    if not np.isfinite(rig.d.qpos).all() or any(w.number for w in rig.d.warning):
        raise RuntimeError("Numerical error in MuJoCo")
    return dict(status=reason, ticks=tick, calls=calls, limited=limited,
                min_scale=min_scale, slip_mm=round(1000 * np.sqrt(peak_slip), 5),
                lost=lost, waypoint=waypoint, error_mm=float(1000 * np.linalg.norm(rig.p - path[waypoint])))


def run_scene(args):
    scene, b0, verify = args
    rig = Rig()
    assert rig.dt == DT
    initial = initialize(rig, np.array(scene["start"]))
    p0 = rig.p.copy()
    initial_offset = rig.obj - p0
    limits = None
    calibration = [] if b0 is None else None
    if b0 is not None:
        limits = np.full(4, b0)
        limits[scene["channel"] - 1] *= .5
    results = []
    for a, b in PAIRS:
        center = p0 + OFFSETS[a]
        for name, offset in CHOICES.items():
            end = center + .04 * np.array(offset)
            assert np.all((LOW <= end) & (end <= HIGH))
            # The 15 mm endpoint tolerance also implies the 55 mm disk and z bound.
            rig.restore(initial)
            first = phase(rig, a, [end], limits, initial_offset, calibration)
            handoff = rig.save()
            actual = rig.p.copy()
            for side in ["left", "right"]:
                path = waypoints(b, scene[side])
                assert np.all((LOW <= path) & (path <= HIGH))
                d = path[0] - end
                dist = np.linalg.norm(d)
                m = np.abs(rig.kappa * (local_map(end) @ (d / dist)))
                z = 2. if limits is None else min(2., np.min(limits / np.maximum(m, 1e-12)) / H)
                row = dict(scene=scene["scene"], channel=scene["channel"], a=a, b=b,
                           candidate=name, side=side, color="red" if scene["red_side"] == side else "blue",
                           length_m=round(np.linalg.norm(end - p0) + dist, 8), z=round(z, 8),
                           end_x=round(actual[0], 7), end_y=round(actual[1], 7), end_z=round(actual[2], 7))
                row.update({"a_" + key: val for key, val in first.items()})
                second = None
                if first["status"] == "ok":
                    rig.restore(handoff)
                    second = phase(rig, b, path, limits, initial_offset, calibration, first["lost"])
                    if verify and name == "center" and side == "left":
                        final = rig.save()
                        rig.restore(initial)
                        replay_a = phase(rig, a, [end], limits, initial_offset)
                        replay_b = phase(rig, b, path, limits, initial_offset, lost=replay_a["lost"])
                        if replay_a != first or replay_b != second or not np.array_equal(final, rig.save()):
                            raise RuntimeError("Snapshot replay did not match uninterrupted execution")
                for key in first:
                    row["b_" + key] = second[key] if second else ""
                row["success"] = int(second is not None and second["status"] == "ok")
                results.append(row)
    return results, np.asarray(calibration) if calibration is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scenes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    scenes = layouts(args.scenes, args.seed)
    manifest = dict(seed=args.seed, mujoco=mj.__version__, numpy=np.__version__,
                    timestep_s=DT, scene_count=len(scenes), scenes=scenes)
    b0 = None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in ("unlimited", "limited"):
            start = time.monotonic()
            samples, rows = [], []
            for i, (group, values) in enumerate(pool.map(
                    run_scene, [(s, b0, s["scene"] < 5) for s in scenes]), 1):
                rows.extend(group)
                if values is not None:
                    samples.append(values)
                if i % 8 == 0:
                    print(mode, i, "scenes in", round(time.monotonic() - start, 1), "s", flush=True)
            if mode == "unlimited":
                b0 = float(np.quantile(np.concatenate(samples), .9))
                manifest["b0_m"] = b0
                manifest["calibration_requests"] = sum(map(len, samples))
                print("b0:", b0, flush=True)
            with (args.out / (mode + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(mode, sum(r["success"] for r in rows), "/", len(rows), flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
