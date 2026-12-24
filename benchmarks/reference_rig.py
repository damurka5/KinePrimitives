"""Load the actual CDPR plus the free block, check visual and physical clearance."""
import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from cdpr_channel_geometry import anchors, length
from cdpr_physics import Rig
from run_design import initialize

FILES = ("cdpr.xml", "meshes/base2.stl", "stable_objects/stable_block.xml")
PENETRATION = .0001  # 0.1 mm numerical tolerance, not contact margin
TABLE = .15


def reference_dir():
    root = Path(os.environ["RL_VLA_ROOT"]).expanduser().resolve()
    for candidate in (root, root / "RL_VLA_Bootstrapping"):
        base = candidate / "robots/cdpr/cdpr_mujoco"
        if all((base / name).is_file() for name in FILES):
            return base
    raise FileNotFoundError(f"Expected robots/cdpr/cdpr_mujoco under {root}")


def hashes():
    base = reference_dir()
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in FILES}


def model_xml(collidable_tips=True, *, mesh_path=None):
    base = reference_dir()
    xml = ET.parse(base / FILES[0]).getroot()
    mesh = xml.find("./asset/mesh[@name='real_gripper_base']")
    if mesh.get("file") != FILES[1]:
        raise ValueError("Recheck CAD mesh and scale in reference")
    mesh.set("file", str(base / FILES[1]) if mesh_path is None else mesh_path)
    world = xml.find("worldbody")
    block = ET.parse(base / FILES[2]).getroot()
    body = block.find("./worldbody/body")
    cube = body.find("geom[@name='stable_block_collision']")
    for key, val in block.find("default/geom").attrib.items():
        cube.attrib.setdefault(key, val)
    cube.set("name", "cube")
    body.find("freejoint").set("name", "cube")
    world.append(body)
    ET.SubElement(world, "camera", name="study", pos="0 -.85 .85",
                  xyaxes="1 0 0 0 .58 .815", fovy="50")
    ET.SubElement(world, "geom", name="desk", type="box", size=".38 .38 .025",
                  pos="0 0 .125", rgba=".61 .61 .61 1")
    for color, rgba in (("red", ".95 .02 .02 1"), ("blue", ".02 .1 .95 1")):
        ET.SubElement(world, "site", name=color, type="cylinder", size=".025 .001",
                      pos="0 0 .152", rgba=rgba)
    if collidable_tips:
        # Test contacts only against the cube. Split the inner edge collision
        # proxy at the end of the pad so its overlapping volume cannot create
        # a second set of normal forces along the pad's contact face.
        pairs = ET.SubElement(xml, "contact")
        for letter in ("l", "r"):
            ET.SubElement(pairs, "pair", geom1="cube", geom2=f"finger_{letter}_tip", condim="3", margin=".0005",
                          friction=".6 .6 .005 .0001 .0001", solref=".005 1", solimp=".95 .99 .001")
            side = "left" if letter == "l" else "right"
            parent = xml.find(f".//body[@name='finger_{side}_car']")
            for direction in ("front", "back"):
                edge = parent.find(f"geom[@name='finger_{letter}_edge_{direction}_inner']")
                x, y, _, _, _, z = map(float, edge.get("fromto").split())
                name = edge.get("name") + "_exposed"
                ET.SubElement(parent, "geom", name=name, type="capsule", size=".0007",
                              fromto=f"{x} {y} -.1057 {x} {y} {z}", contype="0", conaffinity="0", group="3")
                ET.SubElement(pairs, "pair", geom1="cube", geom2=name, condim="3", margin=".0005",
                              friction=".6 .6 .005 .0001 .0001", solref=".005 1", solimp=".95 .99 .001")
    return ET.tostring(xml, encoding="unicode")


def model_signature(collidable_tips=True):
    # Asset hashes cover the file bytes. Hash the generated XML with a portable
    # mesh path so the same contact model has the same identity on both hosts.
    xml = model_xml(collidable_tips, mesh_path=FILES[1])
    return {"files": hashes(), "model_sha256": hashlib.sha256(xml.encode()).hexdigest(),
            "contact_model": "tip_proxy" if collidable_tips else "legacy"}


def verify_model(manifest):
    if any(manifest.get(key) != value for key, value in model_signature().items()):
        raise RuntimeError("Study contact model or source assets changed. Regenerate the pilot and banks in a fresh run.")


class ReferenceRig(Rig):
    block_z = -.0175

    def __init__(self, collidable_tips=True):
        super().__init__(mj.MjModel.from_xml_string(model_xml(collidable_tips)))
        m = self.m
        self.palm = m.geom("palm").id
        self.desk = m.geom("desk").id
        self.surfaces = [i for i in range(m.ngeom) if m.geom(i).name.startswith(
            ("finger_l_", "finger_r_", "palm"))]
        if not {"finger_l_tip", "finger_r_tip"} <= {m.geom(i).name for i in self.surfaces}:
            raise ValueError("Missing fingertip geometry")
        self.payload_contacts = set(self.pads)
        for first, second in zip(m.pair_geom1, m.pair_geom2):
            if first == self.cube:
                self.payload_contacts.add(int(second))
            elif second == self.cube:
                self.payload_contacts.add(int(first))
        np.testing.assert_allclose([m.body(f"rotor_{i}_up").pos for i in range(1, 5)], anchors)
        np.testing.assert_allclose(m.site("topcenter").pos, [0., 0., .08])
        np.testing.assert_allclose(m.geom("cube").size, [.035] * 3)
        np.testing.assert_allclose(m.actuator_ctrlrange[:4], [[-4.5, 4.5]] * 4)
        if (m.neq != 1 or m.eq_type[0] != mj.mjtEq.mjEQ_JOINT or
                m.opt.timestep != .002 or m.jnt_type[-1] != mj.mjtJoint.mjJNT_FREE):
            raise ValueError("Unexpected attachment, free joint or timestep")
        self.audit = {}
        self.clear_metrics()
        self.executor = None

    def clear_metrics(self):
        self.audit = dict(min_palm_mm=100., min_finger_mm=100., min_desk_mm=100.,
                          max_pad_penetration_mm=0., steps=0)

    def reset(self, p, grip=.51):
        super().reset(p, grip)
        self.check_geometry()

    def scene(self, layout):
        for side in ("left", "right"):
            color = "red" if side == layout["red_side"] else "blue"
            self.m.site(color).pos[:2] = layout[side][:2]
        self.clear_metrics()
        state = initialize(self, np.array(layout["start"]))
        mj.mj_forward(self.m, self.d)
        self.check_geometry()
        return state

    def check_geometry(self):
        m, d, stats = self.m, self.d, self.audit
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("Non-finite physics state")
        for contact in d.contact:
            a, b = contact.geom1, contact.geom2
            other = b if a == self.cube else a if b == self.cube else -1
            if other not in self.payload_contacts:
                raise RuntimeError(f"Forbidden contact {m.geom(a).name}/{m.geom(b).name}")
            if other in self.pads:
                stats["max_pad_penetration_mm"] = max(stats["max_pad_penetration_mm"], -1000*contact.dist)
            if contact.dist < -PENETRATION:
                raise RuntimeError(f"Cube intersects {m.geom(other).name} by {-1000*contact.dist:.4f} mm")
        for geom in self.surfaces:
            gap = mj.mj_geomDistance(m, d, geom, self.cube, .1, None)
            key = "min_palm_mm" if geom == self.palm else "min_finger_mm"
            stats[key] = min(stats[key], 1000*gap)
            if gap < -PENETRATION:
                raise RuntimeError(f"Cube intersects {m.geom(geom).name} by {-gap*1000:.4f} mm")
        # All parts of the gripper are within 0.2 m of ee_base for the
        # reference model. Fall back to direct distances near the desk.
        gap = mj.mj_geomDistance(m, d, self.desk, self.cube, .1, None)
        if d.xpos[m.body("ee_base").id, 2] < TABLE + .21:
            gap = min([gap] + [mj.mj_geomDistance(m, d, self.desk, i, .1, None)
                               for i in self.surfaces + list(self.pads)])
        stats["min_desk_mm"] = min(stats["min_desk_mm"], gap*1000)
        if gap <= 0:
            raise RuntimeError("Desk intersection")

    def contacts(self):
        pads = set()
        for contact in self.d.contact:
            a, b = contact.geom1, contact.geom2
            other = b if a == self.cube else a if b == self.cube else -1
            if other not in self.payload_contacts:
                return -1
            if other in self.pads:
                pads.add(other)
        return len(pads)

    def step(self, target_lengths):
        previous = self.obj.copy()
        super().step(target_lengths)
        self.audit["steps"] += 1
        # mj_step contacts are from the beginning of the integration step.
        # Refresh positions and contacts before checking the new pose, too.
        if np.linalg.norm(self.obj - previous) > .004:
            raise RuntimeError("Block displacement exceeds 4 mm per integration step")
        mj.mj_fwdPosition(self.m, self.d)
        self.check_geometry()


def audit():
    rig = ReferenceRig()
    p = np.array([0., -.04, .49])
    rig.block_z = -.0075
    Rig.reset(rig, p)  # Only measure the historical overlap. Never step this pose.
    before = mj.mj_geomDistance(rig.m, rig.d, rig.palm, rig.cube, .1, None)
    rig.block_z = ReferenceRig.block_z
    rig.reset(p)
    rig.check_geometry()
    after = rig.audit["min_palm_mm"]
    if after < 1:
        raise RuntimeError("Insufficient initial palm clearance")
    initialize(rig, p)
    if rig.contacts() != 2:
        raise RuntimeError("Expected a bilateral grasp")
    mj.mj_forward(rig.m, rig.d)
    forces = []
    loaded = set()
    for i, c in enumerate(rig.d.contact):
        pad = c.geom2 if c.geom1 == rig.cube else c.geom1
        if pad not in rig.pads:
            continue
        force = np.zeros(6)
        mj.mj_contactForce(rig.m, rig.d, i, force)
        forces.append(float(force[0]))
        if force[0] > 0:
            loaded.add(pad)
    if loaded != rig.pads:
        raise RuntimeError("Both pads must exert positive force")
    rig.d.ctrl[5] = 1.
    target = length(rig.p)
    for _ in range(70):
        rig.step(target)
    drop = rig.p[2] - rig.obj[2]
    if rig.d.ncon or drop < .07:
        raise RuntimeError("Release check failed")
    return dict(**model_signature(), original_gap_mm=1000*before, corrected_gap_mm=after,
                separation_after_release_m=drop, contact_force_N=forces, **rig.audit)

