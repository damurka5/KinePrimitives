"""Reproducible RGB and physical transition banks for the three study rigs."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np
from PIL import Image

from compositional_data import PAIRS, PARTITIONS, SIDES
from reference_rig import ReferenceRig, audit, model_signature
from run_design import CHOICES, DT
import serial_pilot as serial
from serial_rig import SerialRig
import server_data as cdpr
from server_data import write
from server_planner import render_checked_image

MENAGERIE_REVISION = "0b8773ab17a2472e819ac366cd9f73d4df352435"
CONFIGS = {
    "cdpr": dict(name="CDPR v3", executor="learned_v3", cube_m=.07, deadline_ms={"park": 620, "cross": 980}),
    "panda": dict(name="Franka Panda", executor="analytical_ik", cube_m=.04,
                  deadline_ms={"park": 440, "cross": 720},
                  assets_sha256="0217f02f738deffdee1c0b4d7f150d353d8e41cefd491d00ce5d799b37d2ccec"),
    "ur5e": dict(name="UR5e + Robotiq 2F-85", executor="analytical_ik", cube_m=.04,
                 deadline_ms={"park": 680, "cross": 1800},
                 assets_sha256="a0a30b072c1785ba780385d6e087c11e0bb65bb47ca4c2650df24a7fb0272992"),
}


def check_version():
    if mj.__version__ != "3.2.4":
        raise RuntimeError("Use the pinned study environment with MuJoCo 3.2.4")


def rig_for(robot, menagerie):
    if robot == "cdpr":
        return ReferenceRig()
    if menagerie is None:
        raise ValueError("Set MENAGERIE_ROOT for the serial robots")
    rig = SerialRig(menagerie, robot)
    checksum = hashlib.sha256(json.dumps(rig.hashes, sort_keys=True).encode()).hexdigest()
    if checksum != CONFIGS[robot]["assets_sha256"]:
        raise RuntimeError(f"{robot} assets differ from the pinned Menagerie revision {MENAGERIE_REVISION}")
    return rig


def preflight(out, robot, menagerie, smoke):
    check_version()
    rig = rig_for(robot, menagerie)
    config = dict(robot=robot, mujoco=mj.__version__, timestep_s=DT, command_period_s=.02,
                  horizon_s={"a": 1.5, "b": 2.5}, radius_mm={"a": 15, "park": 20, "cross": 15}, **CONFIGS[robot])
    if robot == "cdpr":
        config.update(audit())
        audit_cli = Path(__file__).with_name("audit_cdpr.py")
        cmd = [sys.executable, str(audit_cli), "--out", str(out / "cdpr_audit"), "--pilot-scene", "35"]
        if smoke:
            cmd.append("--tip-regression")
        subprocess.run(cmd, check=True)
    else:
        grip = rig.reset(np.array([.53, 0., .28]))
        released = rig.release_check()
        config.update(menagerie_revision=MENAGERIE_REVISION, assets=rig.hashes,
                      centered_grasp=grip, release=released)
        if (grip["both_loaded"] < .5 or grip["forbidden"] or grip["max_depth_mm"] > .1
                or max(released["normal_N"]) > 0 or released["drop_mm"] < 20):
            raise RuntimeError(f"Invalid grasp or release for {robot}: {grip}, {released}")
    write(out / "physics.json", config)


def verify_assets(out, robot, menagerie):
    check_version()
    with (out / "physics.json").open() as f:
        saved = json.load(f)
    if robot == "cdpr":
        if any(saved.get(k) != v for k, v in model_signature().items()):
            raise RuntimeError("CDPR assets changed after the physical audit")
    else:
        rig_for(robot, menagerie)


def serial_rgb(rig, scene):
    for side in SIDES:
        color = "red" if side == scene["red_side"] else "blue"
        rig.m.site(color).pos[:2] = scene[side][:2]
    rig.reset(np.asarray(scene["start"]))
    mj.mj_forward(rig.m, rig.d)


def render(out, robot, menagerie, split, scenes):
    rig = rig_for(robot, menagerie)
    folder = out / "splits" / split / "rgb"
    folder.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(rig.m, height=336, width=448) as renderer:
        for scene in scenes:
            index = scene["scene"]
            variants = [(scene, f"{index}.png")]
            if split == "test":
                swapped = dict(scene, red_side=SIDES[1 - SIDES.index(scene["red_side"])])
                variants.append((swapped, f"{index}_swapped.png"))
            for layout, name in variants:
                if robot == "cdpr":
                    rig.scene(layout)
                else:
                    serial_rgb(rig, layout)
                rgb = render_checked_image(renderer, rig, f"{robot}/{split}/{name}", index)
                Image.fromarray(rgb).save(folder / name)
    print(f"Rendered {robot}/{split} ({len(scenes)} scenes)", flush=True)


def cdpr_executor(folder, smoke, workers, device):
    from server_train import executor

    for split, count in (("atoms", 100 if smoke else 2000), ("check", 10 if smoke else 250)):
        layouts = cdpr.scenes(split, count, smoke)
        write(folder / f"{split}_scenes.json", layouts)
        frozen = folder / "executor.npz" if split == "check" else None
        with ProcessPoolExecutor(workers, initializer=cdpr.worker_init, initargs=(frozen,)) as pool:
            batches = list(pool.map(cdpr.atomic, layouts, [split == "check"] * count))
        if split == "atoms":
            np.savez_compressed(folder / "atoms.npz", samples=np.array([r for _, _, batch, _ in batches for r in batch]),
                                lengths=[len(batch) for _, _, batch, _ in batches])
            executor(folder, device, smoke)
        rates = {op: float(np.mean([status == "ok" for key, status, _, _ in batches if key == op]))
                 for op in cdpr.OPS}
        write(folder / f"{split}.json", rates)
        write(folder / f"{split}_physics.json", [result[-1] for result in batches])
        if split == "check" and not smoke and min(rates.values()) < .85:
            raise RuntimeError(f"CDPR frozen executor failed the 85% per-skill gate: {rates}")


def cdpr_scene(scene, pairs):
    trace = []
    try:
        rows, geometry = cdpr.collect(scene, pairs=pairs, trace=trace)
    except RuntimeError as exc:
        raise RuntimeError(f"CDPR scene {scene['scene']}, branch {cdpr.RIG.branch}: {exc}") from exc
    x, ticks, prefix, status, prefix_ticks = map(np.asarray, zip(*rows))
    return x, ticks, prefix, status, prefix_ticks, dict(scene=scene, geometry=geometry, traces=trace)


def serial_scene(scene, pairs):
    ticks, prefix_ticks, _, trace, x = serial.run_scene((scene, "limited"), pairs, with_geometry=True)
    prefix = np.full(ticks.shape[:1] + ticks.shape[-1:], "bad_start", dtype="U16")
    status = np.full(ticks.shape, "a_failed", dtype="U16")
    for branch in trace["traces"]:
        i, j = pairs.index(tuple(branch["pair"])), tuple(CHOICES).index(branch["candidate"])
        prefix[i, j] = branch["prefix"]["status"]
        for slot, phase in enumerate(branch["tails"]):
            status[i, slot, j] = phase["status"]
    return x, ticks, prefix, status, prefix_ticks, trace


def summarize(traces, status, prefix):
    phases = [phase for trace in traces for row in trace["traces"] for phase in (row["prefix"], *row["tails"])]
    cross_timeout = [phase["error_mm"] for trace in traces for row in trace["traces"]
                     if row["pair"][1] == "cross" for phase in row["tails"] if phase["status"] == "timeout"]
    return dict(prefix_status=counts(prefix), tail_status=counts(status),
                bad_starts=sum(row.get("bad_start", False) for row in traces),
                peak_penetration_mm=max([0.] + [p.get("max_depth_mm", 0.) for p in phases]
                                        + [r.get("geometry", {}).get("max_pad_penetration_mm", 0.) for r in traces]),
                peak_slip_mm=max([0.] + [p["slip_mm"] for p in phases]),
                cross_timeout_error_mm=cross_timeout,
                cross_timeout_above_radius_mm=[round(e - 15., 6) for e in cross_timeout])


def counts(values):
    keys, ns = np.unique(values, return_counts=True)
    return {str(key): int(n) for key, n in zip(keys, ns)}


def bank(out, robot, menagerie, partition, split, scenes, workers, smoke):
    folder = out / "bank"
    pairs = PAIRS if split == "test" else tuple(pair for pair in PAIRS if pair not in PARTITIONS[partition])
    if not smoke and split != "test":
        scenes = scenes[:dict(train=400, val=60)[split]]
    if robot == "cdpr":
        init, args, work = cdpr.worker_init, (folder / "executor.npz",), cdpr_scene
    else:
        init, args, work = serial.init_worker, (menagerie, robot), serial_scene
    batches = []
    try:
        with ProcessPoolExecutor(workers, initializer=init, initargs=args) as pool:
            for row in pool.map(partial(work, pairs=pairs), scenes):
                batches.append(row)
                if len(batches) % 16 == 0:
                    print(f"Bank {robot}/{split} {len(batches)}/{len(scenes)}", flush=True)
    except RuntimeError as exc:
        write(folder / f"{split}_violation.json", {"error": str(exc), "processed_scenes": len(batches)})
        raise
    x, ticks, prefix, status, prefix_ticks, traces = zip(*batches)
    x, ticks, prefix, status, prefix_ticks = map(np.stack, (x, ticks, prefix, status, prefix_ticks))
    limits = CONFIGS[robot]["deadline_ms"]
    y = cdpr.labels(ticks, pairs, {op: round(ms / (DT * 1000)) for op, ms in limits.items()})
    analytic = summarize(traces, status, prefix)
    analytic.update(pairs=pairs, candidates=list(CHOICES), scene_ids=[s["scene"] for s in scenes],
                    deadline_ms=limits, raw_completed=int((ticks > 0).sum()), branches=int(ticks.size),
                    executor=CONFIGS[robot]["executor"])
    write(folder / f"{split}_analytic_bank.json", analytic)
    write(folder / f"{split}_physical_traces.json", traces)
    np.savez_compressed(folder / f"{split}.npz", x=x, ticks=ticks, y=y, prefix=prefix, status=status,
                        prefix_ticks=prefix_ticks)
    print(f"Bank {robot}/{split} completed {analytic['raw_completed']}/{analytic['branches']}", flush=True)
    invalid = {"physics", "contact", "grasp"} & (analytic["prefix_status"].keys() | analytic["tail_status"].keys())
    if analytic["bad_starts"] or invalid:
        raise RuntimeError(f"Invalid physics in {robot}/{split}: {sorted(invalid)}; see physical traces")
