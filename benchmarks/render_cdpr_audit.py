"""Software orthographic renders of audited MuJoCo states, with contact overlays."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from audit_cdpr import STATE, rotation, stl_triangles
from reference_rig import ReferenceRig
from server_data import scenes

CORNERS = np.array(list(product((-1, 1), repeat=3)))
FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
         [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
CAMERAS = {
    "front": ([1, 0, 0], [0, 0, 1]),
    "side": ([0, 1, 0], [0, 0, 1]),
    "top": ([1, 0, 0], [0, 1, 0]),
    "detail": ([.85, .53, 0], [-.22, .35, .91]),
}
WIDTH, HEIGHT = 768, 576


def view(rig, state, camera, stage):
    m, d = rig.m, rig.d
    mj.mj_setState(m, d, state, STATE)
    mj.mj_forward(m, d)
    horizontal, vertical = np.array(CAMERAS[camera], dtype=float)
    horizontal /= np.linalg.norm(horizontal)
    vertical -= (horizontal @ vertical) * horizontal
    vertical /= np.linalg.norm(vertical)
    depth = np.cross(horizontal, vertical)
    transform = np.stack([horizontal, -vertical, depth], axis=1)
    detail = camera == "detail"
    center = (d.geom_xpos[rig.palm] + d.geom_xpos[rig.cube]) / 2 if detail else np.array([0, 0, .67])
    scale = (1700 if "release" in stage or "opening" in stage else 2450) if detail else 325

    def project(x):
        value = (x - center) @ transform
        value[..., :2] *= scale
        value[..., :2] += [WIDTH / 2, HEIGHT / 2]
        return value

    pixels = Image.new("RGB", (WIDTH, HEIGHT), "#f5f7f8")
    draw = ImageDraw.Draw(pixels)
    layers = []
    desk_z = .15
    if not detail:
        desk_top = np.array([[-.38, -.38, desk_z], [.38, -.38, desk_z],
                             [.38, .38, desk_z], [-.38, .38, desk_z]])
        draw.polygon([tuple(p) for p in project(desk_top)[:, :2]], fill="#d8dde3", outline="#8893a0")
        wrap = d.wrap_xpos.reshape(-1, 3)
        for adr, num in zip(d.ten_wrapadr, d.ten_wrapnum):
            line = project(wrap[adr:adr+num])
            draw.line([tuple(p) for p in line[:, :2]], fill="#6b7988", width=2)
        for name, color in (("red", "#b92323"), ("blue", "#254aaf")):
            xy = project(d.site_xpos[m.site(name).id])[:2]
            radius = .025 * scale
            draw.ellipse((*tuple(xy-radius), *tuple(xy+radius)), fill=color)
    ids = [rig.cube, *sorted(rig.pads), *rig.surfaces]
    for i in ids:
        kind = m.geom_type[i]
        pos = d.geom_xpos[i]
        if kind == int(mj.mjtGeom.mjGEOM_BOX):
            corners = (CORNERS * m.geom_size[i]) @ rotation(d, i).T + pos
            for face in FACES:
                points = project(corners[face])
                shade = "#b85b3d" if i == rig.cube else "#dbc084" if i in rig.pads else "#748ba0"
                outline = "#522817" if i == rig.cube else "#2d6687" if i in rig.pads else "#475a6a"
                layers.append((points[:, 2].mean(), points[:, :2], shade, outline))
        elif kind == int(mj.mjtGeom.mjGEOM_CAPSULE):
            radius, half, _ = m.geom_size[i]
            axis = rotation(d, i)[:, 2] * half
            points = project(np.array([pos-axis, pos+axis]))
            layers.append((points[:, 2].mean(), points[:, :2], "#415061", max(1, round(2*radius*scale))))
    if detail:
        triangles = project(stl_triangles(rig, d))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        shade = np.clip(abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-15), 0, 1)
        for poly, value in zip(triangles, shade):
            gray = round(135 + 96 * value)
            layers.append((poly[:, 2].mean(), poly[:, :2], (gray, gray, min(255, gray + 5)), None))
    else:
        xy = project(d.geom_xpos[rig.palm])
        draw.ellipse((xy[0]-13, xy[1]-10, xy[0]+13, xy[1]+10), fill="#475a6a")
    for _, pos, color, outline in sorted(layers, key=lambda x: x[0]):
        points = [tuple(xy) for xy in pos]
        if len(points) == 2:
            draw.line(points, fill=color, width=outline)
        else:
            draw.polygon(points, fill=color, outline=outline)
    for i, c in enumerate(d.contact):
        if rig.cube not in (c.geom1, c.geom2):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(m, d, i, force)
        if force[0] <= 0:
            continue
        xy = project(c.pos)[:2]
        draw.ellipse((xy[0]-3, xy[1]-3, xy[0]+3, xy[1]+3), fill="#16e0a1", outline="#043d2b")
    finger_gap = min(mj.mj_geomDistance(m, d, i, rig.cube, .1, None) for i in rig.surfaces if i != rig.palm)
    draw.rectangle((0, 0, WIDTH, 49), fill="#edf0f2")
    draw.text((12, 8), f"CDPR   {camera}   |   {stage}   |   t = {d.time:.3f} s", fill="#17242c")
    draw.text((12, 28), f"Finger/cube clearance {1000*finger_gap:.3f} mm  |  Green: loaded contacts  |  Ochre: pad colliders", fill="#17242c")
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--legacy-contact", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rig = ReferenceRig(collidable_tips=not args.legacy_contact)
    model_suffix = "" if args.legacy_contact else "_tip_proxy"
    layout = scenes("design", 64)[35]
    for side in ("left", "right"):
        color = "red" if side == layout["red_side"] else "blue"
        rig.m.site(color).pos[:2] = layout[side][:2]
    for name in ("handoff", "release"):
        with np.load(args.rollouts / f"{name}_0.002_1_1_1{model_suffix}.npz") as f:
            frames, labels = f["frame_state"], f["frame_stage"]
        if name == "handoff":
            for camera in CAMERAS:
                view(rig, frames[0], camera, "initial").save(args.out / f"{camera}.png")
            i = np.flatnonzero(labels == "handoff/A to B")[0]
            view(rig, frames[i], "detail", labels[i]).save(args.out / "switch.png")
            view(rig, frames[-1], "detail", "minimum recorded clearance").save(args.out / "near_miss.png")
        else:
            view(rig, frames[-2], "detail", "after opening").save(args.out / "release.png")
        with TemporaryDirectory() as tmp:
            for j, (state, label) in enumerate(zip(frames[:-1:2], labels[:-1:2])):
                close = view(rig, state, "detail", label)
                wide = view(rig, state, "front", label)
                combined = Image.new("RGB", (2 * WIDTH, HEIGHT))
                combined.paste(wide, (0, 0))
                combined.paste(close, (WIDTH, 0))
                combined.save(Path(tmp) / f"{j:04d}.png")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-n", "-framerate", "25",
                            "-i", str(Path(tmp) / "%04d.png"), "-c:v", "libx264", "-pix_fmt",
                            "yuv420p", str(args.out / f"{name}.mp4")], check=True)
    with np.load(args.rollouts / f"workspace_edges_0.002_1_1_1{model_suffix}.npz") as f:
        states, stages = f["frame_state"], f["frame_stage"]
    for corner in ("low_corner", "high_corner"):
        indices = np.flatnonzero(stages[:-1] == corner)
        view(rig, states[indices[-1]], "detail", corner).save(args.out / f"{corner}.png")


if __name__ == "__main__":
    main()
