"""Diagnostic rollouts for the reference gripper, with synchronized forces."""
import argparse
import json
from pathlib import Path
import platform
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from cdpr_channel_geometry import local_map
from cdpr_physics import Rig
from reference_rig import ReferenceRig, audit, model_signature, reference_dir
from run_design import CHOICES, HIGH, LOW, OFFSETS, PAIRS, command, initialize, phase, waypoints
from server_data import limits_for, scenes, write

STATE = mj.mjtState.mjSTATE_INTEGRATION


def rotation(data, geom):
    return data.geom_xmat[geom].reshape(3, 3)


def stl_triangles(rig, data):
    """Read the STL itself, independently of MuJoCo's convex collision mesh."""
    base = reference_dir()
    asset = ET.parse(base / "cdpr.xml").find(".//asset/mesh[@name='real_gripper_base']")
    raw = (base / asset.get("file")).read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    faces = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("flag", "<u2")])
    triangles = np.frombuffer(raw, dtype=faces, offset=84, count=count)["vertices"].astype(float)
    triangles *= np.fromstring(asset.get("scale"), sep=" ")
    triangles *= [1, -1, -1]  # XML euler="180 0 0"
    triangles += [0, 0, -.025]  # palm geom translation in the parent body
    parent = rig.m.geom_bodyid[rig.palm]
    return triangles @ data.xmat[parent].reshape(3, 3).T + data.xpos[parent]


def surface_evidence(rig, data):
    """Exact triangle/box SAT intersection and conservative vertical gap."""
    world = stl_triangles(rig, data)
    cube = (world - data.geom_xpos[rig.cube]) @ rotation(data, rig.cube)
    half = rig.m.geom_size[rig.cube]
    edges = np.roll(cube, -1, axis=1) - cube
    axes = np.concatenate((
        np.broadcast_to(np.eye(3), (len(cube), 3, 3)),
        np.cross(edges[:, 0], edges[:, 1])[:, None],
        np.cross(edges[:, :, None], np.eye(3)).reshape(-1, 9, 3),
    ), axis=1)
    projected = np.einsum("nvi,nai->nva", cube, axes)
    radius = np.abs(axes) @ half
    separated = (projected.min(axis=1) > radius + 1e-14) | (projected.max(axis=1) < -radius - 1e-14)
    return dict(triangles=len(world), triangles_intersecting_cube=int((~separated.any(axis=1)).sum()),
                lower_bound_mm=1000 * max(0., float(cube[..., 2].min() - half[2])),
                mesh_world_extent_mm=(1000 * np.ptp(world.reshape(-1, 3), axis=0)).tolist())


def jacobian_evidence(rig, data):
    m = rig.m
    work = mj.MjData(m)
    q = data.qpos.copy()
    numeric = np.empty((4, 7))
    eps = 1e-6
    for j, dof in enumerate([4, 5, 6, 0, 1, 2, 3]):
        dv = np.eye(m.nv)[dof]
        lengths = []
        for sign in (-1, 1):
            work.qpos[:] = q
            mj.mj_integratePos(m, work.qpos, dv, sign * eps)
            mj.mj_fwdPosition(m, work)
            lengths.append(work.ten_length.copy())
        numeric[:, j] = (lengths[1] - lengths[0]) / (2 * eps)
    calibration = np.diag(numeric[:, 3:])
    realized = -numeric[:, :3] / calibration[:, None]
    model = -rig.kappa[:, None] * local_map(q[4:7])
    # Gravity-only static force equilibrium, translational degrees of freedom.
    # All cables share one attachment. This test gives no torque or upper bounds.
    directions = -numeric[:, :3].T
    mass = m.body_subtreemass[m.body("ee_base").id] + m.body_mass[m.body("stable_block").id]
    weight = -mass * m.opt.gravity
    solution, *_ = np.linalg.lstsq(directions, weight, rcond=None)
    return dict(max_abs_slider_jacobian_error=float(np.max(abs(realized - model))),
                relative_frobenius_error=float(np.linalg.norm(realized - model) / np.linalg.norm(realized)),
                modeled=model.tolist(), routed=realized.tolist(), routed_dlength_dq=calibration.tolist(),
                gravity_only_lstsq_N=solution.tolist(),
                gravity_only_residual_N=float(np.linalg.norm(directions @ solution - weight)),
                routed_translation_rank=int(np.linalg.matrix_rank(directions)))


class Probe(ReferenceRig):
    def __init__(self, dt, mass_scale=1., friction_scale=1., time_scale=1., collidable_tips=True):
        super().__init__(collidable_tips)
        self.dt = self.m.opt.timestep = dt
        cube_body = self.m.body("stable_block").id
        self.m.body_mass[cube_body] *= mass_scale
        self.m.body_inertia[cube_body] *= mass_scale
        tested = [self.cube, *sorted(self.pads)]
        self.m.geom_friction[tested] *= friction_scale
        self.m.geom_solref[tested, 0] *= time_scale
        mj.mj_setConst(self.m, self.d)
        self.sync = mj.MjData(self.m)
        self.stage = "settle"
        self.worst = None
        self.rows = []
        self.samples = []
        self.min_finger = np.inf
        self.capture = False

    def observe(self):
        m, d = self.m, self.sync
        mj.mj_setState(m, d, self.save(), STATE)
        mj.mj_forward(m, d)
        normals = {pad: 0. for pad in sorted(self.pads)}
        for i, contact in enumerate(d.contact):
            a, b = contact.geom1, contact.geom2
            other = b if a == self.cube else a if b == self.cube else -1
            if other in normals:
                force = np.zeros(6)
                mj.mj_contactForce(m, d, i, force)
                normals[other] += force[0]
        tension = np.zeros(m.ntendon)
        active = d.efc_type == int(mj.mjtConstraint.mjCNSTR_LIMIT_TENDON)
        tension[d.efc_id[active]] = d.efc_force[active]
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied) or m.nmocap:
            raise RuntimeError("External force or mocap during diagnostic rollout")
        finger_gap, geom = min(
            (mj.mj_geomDistance(m, d, i, self.cube, .1, None), i)
            for i in self.surfaces if i != self.palm
        )
        palm_gap = mj.mj_geomDistance(m, d, self.palm, self.cube, .1, None)
        if finger_gap < self.min_finger:
            self.min_finger = finger_gap
            self.worst = (self.stage, m.geom(geom).name, self.save())
        relative = (d.geom_xpos[self.cube] - d.geom_xpos[self.palm]) @ rotation(d, self.palm)
        self.rows.append([d.time, *self.p, *self.obj, *relative, palm_gap, finger_gap,
                          *normals.values(), *tension, *d.actuator_force[:4],
                          *d.ten_length, *d.ctrl[:4]])
        if self.capture and (len(self.rows) % round(.02 / self.dt) == 1):
            self.samples.append((self.stage, self.save()))

    def step(self, target_lengths):
        try:
            super().step(target_lengths)
        except RuntimeError:
            self.samples.append((self.stage + "_violation", self.save()))
            self.observe()
            raise
        if self.stage != "settle":
            self.observe()


def fixed_motion(rig, goal, seconds, limits):
    for tick in range(round(seconds / rig.dt)):
        if tick % round(.02 / rig.dt) == 0:
            target, _ = command(rig, goal, limits, None)
        rig.step(target)


def run_case(folder, name, dt=.002, mass=1., friction=1., solref=1., collidable_tips=True, *, pilot_scene=35):
    rig = Probe(dt, mass, friction, solref, collidable_tips)
    worst_unlimited = name == "unlimited_regression"
    scene_index = pilot_scene if name == "worst_pilot_scene" else 35
    layout = scenes("design", 32, seed=4811)[21] if worst_unlimited else scenes("design", 64)[scene_index]
    limits = None if worst_unlimited else limits_for(layout)
    start = np.array(layout["start"])
    status, violation = [], None
    evidence = None
    try:
        state = rig.scene(layout)
        rig.stage, rig.capture = "hold", True
        rig.observe()
        evidence = jacobian_evidence(rig, rig.sync)
        p = rig.p.copy()
        if name == "worst_pilot_scene":
            rig.capture = False
            for a, b in PAIRS:
                for candidate, off in CHOICES.items():
                    rig.restore(state)
                    delta = rig.obj - rig.p
                    rig.stage = f"{a}/{b}/{candidate}/A"
                    out = phase(rig, a, [p + OFFSETS[a] + .04 * np.array(off)], limits, delta)
                    if out["status"] != "ok":
                        status.append([rig.stage, out["status"]])
                        continue
                    mid = rig.save()
                    for side in ("left", "right"):
                        rig.restore(mid)
                        rig.stage = f"{a}/{b}/{candidate}/{side}/B"
                        out = phase(rig, b, waypoints(b, layout[side]), limits, delta, lost=out["lost"])
                        status.append([rig.stage, out["status"]])
        elif name == "release":
            fixed_motion(rig, p, .3, limits)
            rig.stage = "release"
            rig.d.ctrl[5] = 1.
            fixed_motion(rig, p, .18, limits)
        elif name == "handoff" or worst_unlimited:
            delta = rig.obj - rig.p
            rig.stage = "lift/A"
            candidate, side = ("far", "left") if worst_unlimited else ("east", "right")
            end = p + OFFSETS["lift"] + .04 * np.array(CHOICES[candidate])
            prefix = phase(rig, "lift", [end], limits, delta)
            rig.samples.append(("handoff/A to B", rig.save()))
            rig.stage = f"park/{side}/B"
            tail = phase(rig, "park", waypoints("park", layout[side]),
                         limits, delta, lost=prefix["lost"])
            status.extend([["A", prefix["status"]], ["B", tail["status"]]])
        elif name == "axes_and_reversal":
            for label, delta in (("x", [.12, 0, 0]), ("reverse_x", [-.12, 0, 0]),
                                 ("y", [0, .12, 0]), ("z", [0, .0, .075]),
                                 ("diagonal", [.12, .11, -.055])):
                rig.stage = label
                fixed_motion(rig, p + delta, .7 if label == "x" else 1.7, limits)
                status.append([label, float(np.linalg.norm(rig.p - p - delta))])
        elif name == "workspace_edges":
            for label, goal in (("low_corner", LOW), ("high_corner", HIGH)):
                rig.stage = label
                fixed_motion(rig, goal, 2.5, limits)
                status.append([label, float(np.linalg.norm(rig.p - goal))])
        else:
            fixed_motion(rig, p, 1.5, limits)
    except RuntimeError as exc:
        violation = f"{rig.stage}: {exc}"

    entry = dict(case=name, scene=layout["scene"], dt_s=dt, mass_scale=mass, friction_scale=friction, solref_time_scale=solref,
                 collidable_tips=collidable_tips, violation=violation, status=status, jacobian=evidence, **rig.audit)
    if not rig.rows:
        return entry
    rows = np.asarray(rig.rows)
    stages = [s for s, _ in rig.samples]
    frames = [x for _, x in rig.samples]
    worst_stage, finger, worst_state = rig.worst
    mj.mj_setState(rig.m, rig.sync, worst_state, STATE)
    mj.mj_forward(rig.m, rig.sync)
    held_rows = rows if name != "release" else rows[rows[:, 0] < rows[0, 0] + .3]
    report_name = f"{name}_{dt:g}_{mass:g}_{friction:g}_{solref:g}" + ("_tip_proxy" if collidable_tips else "")
    np.savez_compressed(folder / (report_name + ".npz"), rows=rows,
                        frame_state=np.asarray(frames + [worst_state]),
                        frame_stage=np.array(stages + [worst_stage]), dt=dt,
                        columns=["time_s", "px", "py", "pz", "cube_x", "cube_y", "cube_z",
                                 "rel_x", "rel_y", "rel_z", "palm_gap_m", "finger_gap_m",
                                 "left_normal_N", "right_normal_N",
                                 *[f"tension_{i}_N" for i in range(4)],
                                 *[f"actuator_{i}_N" for i in range(4)],
                                 *[f"tendon_{i}_m" for i in range(4)], *[f"ctrl_{i}_m" for i in range(4)]])
    entry.update(record=report_name + ".npz", min_finger_observed_mm=1000 * rig.min_finger,
                 min_finger_geom=finger, min_finger_stage=worst_stage,
                 cad_at_worst=surface_evidence(rig, rig.sync),
                 slip_mm_peak=1000 * float(np.linalg.norm(held_rows[:, 7:10] - rows[0, 7:10], axis=1).max()),
                 normals_min_N=held_rows[:, 12:14].min(axis=0).tolist(),
                 normals_max_N=held_rows[:, 12:14].max(axis=0).tolist(),
                 any_unloaded_pad_fraction=float(np.any(held_rows[:, 12:14] <= 0, axis=1).mean()),
                 slack_fraction_by_cable=(held_rows[:, 14:18] <= 1e-6).mean(axis=0).tolist(),
                 max_tension_N=held_rows[:, 14:18].max(axis=0).tolist(),
                 max_actuator_force_N=np.abs(held_rows[:, 18:22]).max(axis=0).tolist(),
                 max_tendon_extension_mm=(1000 * (held_rows[:, 22:26] - rig.m.tendon_range[:, 1]).max(axis=0)).tolist(),
                 final_drop_mm=1000 * float(rows[0, 6] - rows[-1, 6]),
                 final_pad_normal_N=rows[-1, 12:14].tolist())
    jacobian = jacobian_evidence(rig, rig.sync)
    entry["jacobian_at_min_gap"] = jacobian
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tip-regression", action="store_true")
    ap.add_argument("--pilot-physics", type=Path, help="Per-scene clearances for the 64-scene corrected pilot")
    ap.add_argument("--pilot-scene", type=int, help="Explicit design scene for the step-size stress test")
    args = ap.parse_args()
    if args.pilot_scene is not None and args.pilot_physics is not None:
        ap.error("Use either --pilot-scene or --pilot-physics")
    args.out.mkdir(parents=True, exist_ok=False)
    legacy = audit()
    rig = ReferenceRig()
    p = np.array([0., -.04, .49])
    evidence = {}
    for key, z in (("old", -.0075), ("corrected", -.0175)):
        rig.block_z = z
        Rig.reset(rig, p)
        evidence[key] = surface_evidence(rig, rig.d)
    config = [("static",), ("axes_and_reversal",), ("workspace_edges",), ("release",),
              ("static", .001, 1.1, .9, 1.1), ("axes_and_reversal", .001, 1.1, .9, 1.1),
              ("axes_and_reversal", .002, 1.1, .9, 1.1), ("release", .001),
              ("worst_pilot_scene",), ("worst_pilot_scene", .001), ("worst_pilot_scene", .0005),
              ("worst_pilot_scene", .002, 1.1, .9, 1.1), ("handoff",)]
    if args.tip_regression:
        config = [("unlimited_regression", dt, 1., 1., 1., fix)
                  for fix in (False, True) for dt in (.002, .001, .0005)]
        config.extend((name, .002, 1., 1., 1., True) for name in ("static", "release", "handoff"))
    else:
        config.extend(("unlimited_regression", dt) for dt in (.002, .001, .0005))
    pilot_file = args.pilot_physics
    if pilot_file is None and args.pilot_scene is None:
        bundled = Path(__file__).resolve().parents[1] / "results/contact64/design_physics.json"
        if bundled.exists():
            pilot_file = bundled
    pilot_scene = 35 if args.pilot_scene is None else args.pilot_scene
    if pilot_file is not None:
        rows = json.loads(pilot_file.read_text())
        if len(rows) != 64:
            raise ValueError("Expected clearances from the 64-scene design split")
        pilot_scene = min(range(len(rows)), key=lambda i: rows[i]["min_finger_mm"])
    results = []
    for case in config:
        row = run_case(args.out, *case, pilot_scene=pilot_scene)
        results.append(row)
        print(row["case"], row["dt_s"], row.get("min_finger_observed_mm"), row["violation"], flush=True)
        write(args.out / "physics_diagnostics.json",
              dict(**model_signature(), mujoco=mj.__version__, numpy=np.__version__,
                   platform=platform.platform(), initial=legacy, stl=evidence, cases=results))
    checked = [row for row in results if row["collidable_tips"]]
    if any(row["violation"] for row in checked):
        raise SystemExit("Physics violations recorded in physics_diagnostics.json")
    regressions = [row for row in checked if row["case"] == "unlimited_regression"]
    if any(row["status"] != [["A", "ok"], ["B", "ok"]] for row in regressions):
        raise SystemExit("Known no-limiter trajectory did not complete. Inspect physics_diagnostics.json")


if __name__ == "__main__":
    main()
