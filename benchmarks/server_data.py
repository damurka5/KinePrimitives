"""Generate version 2 banks. Only analytical policies interact with design scenes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analyze_design import bounds
from cdpr_channel_geometry import local_map
from reference_rig import ReferenceRig, audit, verify_model
from run_design import CHOICES, DT, H, OFFSETS, PAIRS, phase, waypoints

HELD = (("lift", "cross"), ("lower", "park"))
OPS = ("lift", "lower", "shift", "park", "cross")
SEEDS = {"design": 811, "train": 812, "val": 813, "test": 814, "atoms": 815, "check": 816}
B0 = .013031349207957503  # fixed from the first pilot, not estimated on test


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pairs_for(split, smoke):
    return (PAIRS[:2] if smoke else HELD) if split == "test" else PAIRS


def scenes(split, n, smoke=False, *, seed=None):
    rng = np.random.default_rng(SEEDS[split] + (10000 if smoke else 0) if seed is None else seed)
    channels = rng.permutation(np.arange(n) % 4)
    result = []
    for i in range(n):
        start = rng.uniform([-.02, -.07, .48], [.02, -.05, .50])
        x = rng.uniform(.14, .18)
        y = start[1] + .035 + rng.uniform(-.01, .01)
        result.append(dict(scene=i, split=split, smoke=smoke, start=start.tolist(), channel=int(channels[i]),
                           red_side=rng.choice(["left", "right"]),
                           left=[start[0]-x, y, .49], right=[start[0]+x, y, .49]))
    return result


def limits_for(scene):
    b = np.full(4, B0)
    b[scene["channel"]] *= .5
    return b


def inputs(op, wp, error, velocity):
    along = np.array([error[0], error[1], 0.])
    norm = np.linalg.norm(along)
    along = along / norm if norm > 1e-9 else np.array([1., 0., 0.])
    basis = np.array([along, [-along[1], along[0], 0.], [0., 0., 1.]])
    x = np.r_[np.eye(5)[OPS.index(op)], np.eye(3)[wp], basis @ error, basis @ velocity]
    return x, basis


def actor(weights):
    def policy(op, wp, error, velocity, teacher):
        x, basis = inputs(op, wp, error, velocity)
        h = (x - weights["mean"]) / weights["scale"]
        for i in (0, 1, 2):
            h = weights[f"W{i}"] @ h + weights[f"b{i}"]
            if i < 2:
                h = h / (1 + np.exp(-np.clip(h, -60, 60)))
        w = np.tanh(h)
        return H * (basis.T @ w) / max(1., np.linalg.norm(w))
    return policy


def candidates(start, velocity, sliders, kappa, b, pair, goal):
    a, op = pair
    center = start + OFFSETS[a]
    path = waypoints(op, goal)
    result = []
    for off in CHOICES.values():
        p = center + .04 * np.array(off)
        d = path[0] - p
        dist = np.linalg.norm(d)
        M = -kappa[:, None] * local_map(p)
        def reserve(u):
            return min(2., np.min(b / np.maximum(1e-12, abs(M @ u))) / H)
        raw = np.r_[np.eye(3)[OPS.index(a)], np.eye(2)[OPS.index(op)-3],
                    start, velocity, sliders, p-start, d, path[-1]-p,
                    np.linalg.norm(p-start), dist, b, kappa]
        # 34 base columns + matrix(12), axes(3), directed(1).
        result.append(np.r_[raw, M.flatten(), [reserve(u) for u in np.eye(3)], reserve(d/dist)])
    return np.stack(result)


RIG = None


def worker_init(executor, collidable_tips=True):
    global RIG
    RIG = ReferenceRig(collidable_tips)
    if executor:
        with np.load(executor) as weights:
            RIG.executor = actor(dict(weights))


def atomic(scene, validate):
    rig = RIG
    rng = np.random.default_rng([SEEDS[scene["split"]] + 10000*scene["smoke"], scene["scene"]])
    op = OPS[scene["scene"] % 5]
    if op not in OFFSETS:
        scene["start"] = rng.uniform([-.06, -.09, .42], [.06, .04, .56]).tolist()
    rig.scene(scene)
    if op in OFFSETS:
        p = rig.p + OFFSETS[op] + .04*np.array(list(CHOICES.values())[rng.integers(5)])
        path = [p]
    else:
        path = waypoints(op, scene[rng.choice(["left", "right"])])
    samples = []
    def record(op, wp, err, v, u):
        x, basis = inputs(op, wp, err, v)
        samples.append(np.r_[x, basis @ u / H])
        return u
    if not validate:
        rig.executor = record
    info = phase(rig, op, path, limits_for(scene), rig.obj - rig.p)
    return op, info["status"], samples, rig.audit.copy()


def collect(scene, apply_limits=True, pairs=None, trace=None):
    rig = RIG
    rig.branch = ("initial",)
    state = rig.scene(scene)
    start, velocity = rig.p.copy(), rig.v.copy()
    sliders = rig.d.qpos[:4].copy()
    delta = rig.obj - start
    bounds_m = limits_for(scene)
    if not apply_limits:
        bounds_m = np.full(4, 2 * H * max(abs(rig.kappa)))
    limits = bounds_m if apply_limits else None
    if pairs is None:
        pairs = pairs_for(scene["split"], scene["smoke"])
    records = []
    for a, op in pairs:
        sides = ("left", "right")
        feats = np.stack([candidates(start, velocity, sliders, rig.kappa, bounds_m,
                                     (a, op), scene[t]) for t in sides])
        times = np.full((2, 5), -1)
        first = []
        prefix_ticks = []
        codes = np.full((2, 5), "a_failed", dtype="U16")
        for j, (candidate, off) in enumerate(CHOICES.items()):
            rig.restore(state)
            end = start + OFFSETS[a] + .04 * np.array(off)
            rig.branch = (a, op, j, "prefix")
            prefix = phase(rig, a, [end], limits, delta)
            if trace is not None:
                trace.append(dict(pair=[a, op], candidate=candidate, prefix=prefix, tails=[]))
            first.append(prefix["status"])
            prefix_ticks.append(prefix["ticks"])
            if prefix["status"] != "ok":
                continue
            mid = rig.save()
            for t, side in enumerate(sides):
                rig.restore(mid)
                rig.branch = (a, op, j, side)
                info = phase(rig, op, waypoints(op, scene[side]), limits, delta, lost=prefix["lost"])
                if trace is not None:
                    trace[-1]["tails"].append(info)
                codes[t, j] = info["status"]
                if info["status"] == "ok":
                    times[t, j] = info["ticks"]
        records.append((feats, times, first, codes, prefix_ticks))
    return records, rig.audit.copy()


def thresholds(times, pairs):
    # A single per-operation rule, specified before collection. Includes all
    # completed design branches. Never adjust on training, validation or test.
    out = {}
    for op in OPS[3:]:
        t = times[:, [i for i, pair in enumerate(pairs) if pair[1] == op]]
        if not (t > 0).any():
            raise RuntimeError("No completed design branch for " + op)
        out[op] = int(round(np.median(t[t > 0])/10)*10)
    return out


def labels(t, pairs, deadlines):
    cut = np.array([deadlines[op] for _, op in pairs])[None, :, None, None]
    return ((t > 0) & (t <= cut)).astype(int)


def generate(args):
    folder, split = args.out, args.split
    folder.mkdir(parents=True, exist_ok=True)
    if split == "design":
        if (folder/"physics.json").exists():
            raise RuntimeError("This run already contains a pilot manifest. Choose a fresh output directory.")
        write(folder/"physics.json", audit())
    physics = json.loads((folder/"physics.json").read_text())
    verify_model(physics)
    if split != "design":
        design = json.loads((folder/"design.json").read_text())
        if design.get("model_sha256") != physics["model_sha256"]:
            raise RuntimeError("The pilot and its physics manifest describe different contact models")
        if design["smoke"] != args.smoke:
            raise RuntimeError("Cannot mix smoke and research data")
        if not design["gate"] and not args.smoke:
            raise RuntimeError("Design failed. Do not collect training or test data.")
    n = args.count
    items = scenes(split, n, args.smoke)
    rgb_scenes = folder/"rgb"/split/"scenes.json"
    if split == "test" and rgb_scenes.exists() and items != json.loads(rgb_scenes.read_text()):
        raise RuntimeError("Planner and rollout test layouts differ")
    write(folder/f"{split}_scenes.json", items)
    executor = folder/"executor.npz" if split in ("check","train","val","test") else None
    if executor and not executor.exists():
        raise RuntimeError("Missing frozen executor")
    if split in ("train","val","test") and not args.smoke:
        if min(json.loads((folder/"check.json").read_text()).values()) < .85:
            raise RuntimeError("Executor below 85% on held-out atomic runs")
    with ProcessPoolExecutor(args.workers, initializer=worker_init, initargs=(executor,)) as pool:
        if split in ("atoms", "check"):
            batches = list(pool.map(atomic, items, [split == "check"]*n))
            rates = {o:float(np.mean([s=="ok" for a,s,_,_ in batches if o==a])) for o in OPS}
            write(folder/f"{split}.json", rates)
            if split == "atoms":
                steps = [r for _,_,rows,_ in batches for r in rows]
                np.savez_compressed(folder/"atoms.npz", samples=np.array(steps),
                                    lengths=[len(rows) for _,_,rows,_ in batches])
            write(folder/f"{split}_physics.json", [r[-1] for r in batches])
            print(split, rates, flush=True)
            return
        batches = []
        for batch in pool.map(collect, items):
            batches.append(batch)
            if len(batches) % 16 == 0:
                print(split, len(batches), "/", n, flush=True)
    write(folder/f"{split}_physics.json", [audit_row for _, audit_row in batches])
    x, t, first, codes, prefix_ticks = [
        np.array([[row[i] for row in group] for group, _ in batches]) for i in range(5)
    ]
    pairs = pairs_for(split, args.smoke)
    cut = thresholds(t, pairs) if split == "design" else design["deadline_ticks"]
    y = labels(t, pairs, cut)
    info = dict(**bounds(y), deadline_ticks=cut, seconds={k:v*DT for k,v in cut.items()},
                raw_success=float((t>0).mean()), pairs=pairs, b0=B0,
                contact_model=physics["contact_model"], model_sha256=physics["model_sha256"])
    np.savez_compressed(folder/f"{split}.npz", x=x, ticks=t, y=y, prefix=first,
                        status=codes, prefix_ticks=prefix_ticks)
    if split=="design":
        info["smoke"] = args.smoke
    write(folder/f"{split}.json", info)
    print(split, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SEEDS)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--count", required=True, type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    generate(p.parse_args())
