"""Existing Panda and UR5e + Robotiq for a contact-based CPU handoff pilot."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

DT = .002
STATE = mj.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class ArmModel:
    xml: str
    joint_names: tuple
    actuator_names: tuple
    grip_actuator: str
    pad_bodies: tuple
    open_ctrl: float
    pregrasp_ctrl: float
    closed_ctrl: float


UR_NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
MODELS = {
    "panda": ArmModel("franka_emika_panda/panda.xml", tuple(f"joint{i}" for i in range(1, 8)),
                      tuple(f"actuator{i}" for i in range(1, 8)), "actuator8",
                      ("left_finger", "right_finger"), 255., 133., 0.),
    "ur5e": ArmModel("universal_robots_ur5e/ur5e.xml", tuple(f"{n}_joint" for n in UR_NAMES),
                     UR_NAMES, "r85_fingers_actuator", ("r85_left_pad", "r85_right_pad"),
                     0., 125., 160.),
}


def load_xml(path, vfs, prefix=""):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    meshdir = path.parent / compiler.attrib.pop("meshdir", "")
    for mesh in root.findall("./asset/mesh[@file]"):
        file = mesh.get("file")
        portable = prefix + Path(file).name
        mesh.set("file", portable)
        mesh.attrib.setdefault("name", Path(file).stem)
        vfs[portable] = (meshdir / file).read_bytes()
    return root


def attach_robotiq(arm, gripper):
    # Namespace each gripper element and the references in its constraints.
    for node in gripper.iter():
        for attr in ("name", "class", "childclass", "mesh", "material", "body1", "body2",
                     "joint", "joint1", "joint2", "tendon"):
            if attr in node.attrib:
                node.set(attr, "r85_" + node.get(attr))
    wrist = arm.find(".//body[@name='wrist_3_link']")
    site = wrist.find("site[@name='attachment_site']")
    mount = ET.SubElement(wrist, "body", pos=site.get("pos"), quat=site.get("quat"), name="study_mount")
    mount.append(gripper.find("./worldbody/body"))
    gripper.find(".//site[@name='r85_pinch']").set("name", "study_tcp")
    # The Menagerie pinch site is at the distal end. Use the central pad height.
    gripper.find(".//site[@name='study_tcp']").set("pos", "0 0 .135")
    for section in ("asset", "default", "contact", "tendon", "equality", "actuator"):
        source = gripper.find(section)
        target = arm.find(section)
        if target is None:
            target = ET.SubElement(arm, section)
        target.extend(source)
    arm.find("./worldbody/body").set("quat", ".7071067812 0 0 -.7071067812")
    for key, value in gripper.find("option").attrib.items():
        arm.find("option").set(key, value)


def make_model(root, robot):
    spec = MODELS[robot]
    assets = {}
    path = root / spec.xml
    arm = load_xml(path, assets)
    sources = [path]
    home = np.fromstring(arm.find("keyframe/key").get("qpos"), sep=" ")
    # Adding the cube or gripper changes nq, so keep just the original arm pose.
    arm.remove(arm.find("keyframe"))
    if robot == "ur5e":
        path = root / "robotiq_2f85/2f85.xml"
        sources.append(path)
        attach_robotiq(arm, load_xml(path, assets, prefix="r85_"))
    else:
        ET.SubElement(arm.find(".//body[@name='hand']"), "site",
                      name="study_tcp", pos="0 0 .1029", size=".002")
    arm.find("option").set("timestep", str(DT))
    arm.find("option").set("cone", "elliptic")
    arm.find("option").set("impratio", "10")
    world = arm.find("worldbody")
    ET.SubElement(world, "camera", name="study", pos=".72 0 .95",
                  xyaxes="0 -1 0 .981 0 -.194", fovy="39")
    ET.SubElement(world, "geom", name="study_table", type="box", pos=".55 0 .125",
                  size=".29 .36 .025", rgba=".48 .49 .50 1")
    for color, rgba in (("red", ".95 .02 .02 1"), ("blue", ".02 .10 .95 1")):
        ET.SubElement(world, "site", name=color, type="cylinder", size=".021 .001",
                      pos=".56 0 .152", rgba=rgba)
    cube = ET.SubElement(world, "body", name="study_payload", pos="1.5 0 2")
    ET.SubElement(cube, "freejoint", name="study_payload")
    ET.SubElement(cube, "geom", name="study_payload", type="box", size=".02 .02 .02",
                  mass=".04", friction="1 .01 .001", rgba=".8 .28 .1 1",
                  margin=".001", solref=".008 1", solimp=".9 .95 .001")
    model = mj.MjModel.from_xml_string(ET.tostring(arm, encoding="unicode"), assets=assets)
    fingerprints = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    fingerprints.update({n: hashlib.sha256(b).hexdigest() for n, b in assets.items()})
    return model, home[:len(spec.joint_names)], fingerprints


class SerialRig:
    def __init__(self, root, name):
        self.spec = MODELS[name]
        self.m, self.home, self.hashes = make_model(root, name)
        self.d, self.scratch = mj.MjData(self.m), mj.MjData(self.m)
        self.arm = np.array([self.m.actuator(n).id for n in self.spec.actuator_names])
        joints = np.array([self.m.joint(n).id for n in self.spec.joint_names])
        self.qaddr = self.m.jnt_qposadr[joints]
        self.vaddr = self.m.jnt_dofadr[joints]
        self.low = np.maximum(self.m.jnt_range[joints, 0], self.m.actuator_ctrlrange[self.arm, 0])
        self.high = np.minimum(self.m.jnt_range[joints, 1], self.m.actuator_ctrlrange[self.arm, 1])
        self.grip = self.m.actuator(self.spec.grip_actuator).id
        self.site = self.m.site("study_tcp").id
        self.cube = self.m.geom("study_payload").id
        self.cube_qaddr = int(self.m.joint("study_payload").qposadr[0])
        self.cube_vaddr = int(self.m.joint("study_payload").dofadr[0])
        self.table = self.m.geom("study_table").id
        self.pad_side = {}
        for side, body in enumerate(self.spec.pad_bodies):
            for geom in np.flatnonzero(self.m.geom_bodyid == self.m.body(body).id):
                if self.m.geom_contype[geom]:
                    self.pad_side[int(geom)] = side
        self.scratch.qpos[self.qaddr] = self.home
        mj.mj_kinematics(self.m, self.scratch)
        self.orientation = np.zeros(4)
        mj.mju_mat2Quat(self.orientation, self.scratch.site_xmat[self.site])
        self.initial_guess = self.home if name == "panda" else np.array([1.315, -1.51, 1.668, -1.728, -1.571, 2.886])
        self.jac_pos = np.empty((3, self.m.nv))
        self.jac_rot = np.empty((3, self.m.nv))
        self.max_depth = 0.
        self.target = None

    @property
    def p(self):
        return self.d.site_xpos[self.site]

    @property
    def cube_position(self):
        return self.d.qpos[self.cube_qaddr:self.cube_qaddr + 3]

    def differential(self, q, target):
        d, m = self.scratch, self.m
        d.qpos[self.qaddr] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_jacSite(m, d, self.jac_pos, self.jac_rot, self.site)
        jac = np.vstack((self.jac_pos[:, self.vaddr], self.jac_rot[:, self.vaddr]))
        quat, local_rotation = np.zeros(4), np.zeros(3)
        mj.mju_mat2Quat(quat, d.site_xmat[self.site])
        mj.mju_subQuat(local_rotation, self.orientation, quat)
        error = np.r_[target - d.site_xpos[self.site], d.site_xmat[self.site].reshape(3, 3) @ local_rotation]
        inverse = jac.T @ np.linalg.solve(jac @ jac.T + .002**2 * np.eye(6), np.eye(6))
        return inverse, error

    def ik(self, target, guess, iterations=30):
        q = np.clip(guess, self.low, self.high)
        for _ in range(iterations):
            inverse, error = self.differential(q, target)
            if np.linalg.norm(error) < 5e-5:
                return q
            delta = inverse @ error
            q = np.clip(q + delta * min(1., .2 / max(np.linalg.norm(delta), 1e-8)), self.low, self.high)
        return q

    def state(self):
        state = np.empty(mj.mj_stateSize(self.m, STATE))
        mj.mj_getState(self.m, self.d, state, STATE)
        return state, self.target.copy()

    def restore(self, snapshot):
        state, target = snapshot
        mj.mj_setState(self.m, self.d, state, STATE)
        mj.mj_fwdPosition(self.m, self.d)
        self.target = target.copy()

    def sample(self):
        force = np.zeros(6)
        loads = np.zeros(2)
        other = []
        max_depth = 0.
        for i, contact in enumerate(self.d.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.cube not in (a, b):
                if self.table in (a, b):
                    other.append(f"{self.m.geom(a).name}/{self.m.geom(b).name}")
                continue
            opposing = a if b == self.cube else b
            if opposing not in self.pad_side:
                other.append(self.m.geom(opposing).name or str(opposing))
                continue
            mj.mj_contactForce(self.m, self.d, i, force)
            loads[self.pad_side[opposing]] += force[0]
            max_depth = max(max_depth, -float(contact.dist))
        self.max_depth = max(self.max_depth, max_depth)
        return loads, other, max_depth

    def reset(self, start):
        mj.mj_resetData(self.m, self.d)
        q = self.ik(start, self.initial_guess)
        self.d.qpos[self.qaddr] = q
        self.d.ctrl[self.arm] = q
        self.d.ctrl[self.grip] = self.spec.pregrasp_ctrl
        mj.mj_forward(self.m, self.d)
        if np.linalg.norm(self.p - start) > .002:
            raise RuntimeError(f"Unreachable start for {self.spec.xml}: {start}")
        for _ in range(round(.40 / DT)):
            mj.mj_step(self.m, self.d)
        mj.mj_fwdPosition(self.m, self.d)
        # This is the sole write of the payload pose during this episode.
        self.cube_position[:] = self.p
        self.d.qvel[self.cube_vaddr:self.cube_vaddr + 6] = 0.
        self.d.ctrl[self.grip] = self.spec.closed_ctrl
        self.max_depth = 0.
        loads = []
        forbidden = set()
        for i in range(round(.35 / DT)):
            mj.mj_step(self.m, self.d)
            normal, other, _ = self.sample()
            forbidden.update(other)
            if i >= round(.25 / DT):
                loads.append(normal)
        mj.mj_fwdPosition(self.m, self.d)
        self.target = self.p.copy()
        self.initial_offset = self.cube_position - self.p
        mean_loads = np.mean(loads, axis=0)
        return dict(normal_N=mean_loads.tolist(), both_loaded=float(np.all(np.array(loads) > 0, axis=1).mean()),
                    max_depth_mm=self.max_depth * 1000, forbidden=sorted(forbidden),
                    offset_mm=1000 * float(np.linalg.norm(self.initial_offset)))

    def release_check(self):
        z = float(self.cube_position[2])
        self.d.ctrl[self.grip] = self.spec.open_ctrl
        for _ in range(round(.14 / DT)):
            mj.mj_step(self.m, self.d)
        mj.mj_forward(self.m, self.d)
        loads, _, _ = self.sample()
        return dict(drop_mm=1000 * (z - float(self.cube_position[2])), normal_N=loads.tolist())
