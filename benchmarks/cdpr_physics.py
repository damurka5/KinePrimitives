"""Headless, physics-only four-cable rig. SI units, MuJoCo 3.2.4."""
import numpy as np
import mujoco as mj

from cdpr_channel_geometry import anchors, length

# Only collision pads touch the freely moving 70 mm, 120 g block.
# No mocap, weld, object pinning or pose writes after initialization.
PAD = ('size=".0025 .014 .0175" contype="2" conaffinity="1" condim="4" '
       'friction="3 .08 .003" solref=".005 1" solimp=".95 .99 .001" margin=".001"')
BLOCK = """
<body name="block">
  <freejoint name="cube"/>
  <inertial pos="0 0 0" mass=".12" diaginertia=".000098 .000098 .000098"/>
  <geom name="cube" type="box" size=".035 .035 .035" friction="1 .01 .001"
        solref=".008 1" solimp=".90 .95 .001" margin=".001"/>
</body>"""


def make_model():
    pulleys, cables, motors, fingers = [], [], [], []
    for i, ((x, y, z), yaw) in enumerate(zip(anchors, [45, 135, -135, -45]), 1):
        pulleys.append(f"""
        <body pos="{x} {y} {z}" euler="90 {yaw} 0">
          <geom name="up{i}" type="cylinder" size=".025 .05"/>
          <site name="u{i}" pos="-.025 .00001 0"/>
          <site name="us{i}" pos="0 .05 0"/>
          <body pos="0 -1.309 0">
            <geom name="down{i}" type="cylinder" size=".025 .05"/>
            <site name="d{i}" pos=".025 -.00001 0"/>
            <site name="ds{i}" pos="0 -.05 0"/>
            <body pos="-2 0 0">
              <inertial pos="0 0 0" mass="2" diaginertia=".0001 .0001 .0001"/>
              <joint name="s{i}" type="slide" axis="-1 0 0" damping="5"/>
              <geom type="box" size=".01 .01 .01"/>
              <site name="end{i}" pos=".01 0 0"/>
            </body>
          </body>
        </body>""")
        cables.append(f"""
        <spatial limited="true" range="0 4.235">
          <site site="mount"/><geom geom="up{i}" sidesite="us{i}"/>
          <site site="u{i}"/><site site="d{i}"/>
          <geom geom="down{i}" sidesite="ds{i}"/><site site="end{i}"/>
        </spatial>""")
        motors.append(f'<position joint="s{i}" ctrlrange="-4.5 4.5" kp="6000" kv="100"/>')
    for side, sign in (("left", 1), ("right", -1)):
        fingers.append(f"""
        <body pos="{sign * .02} 0 0">
          <inertial pos="0 0 0" mass=".08" diaginertia=".0002 .0002 .00015"/>
          <joint name="finger_{side}" type="slide" axis="{sign} 0 0" range="0 .03" damping="3"/>
          <geom name="{side}_finger_pad" type="box" pos="0 0 -.0875" {PAD}/>
        </body>""")
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler autolimits="true"/>
      <option timestep=".002"/>
      <worldbody>
        {''.join(pulleys)}
        <geom type="plane" size="5 5 .1" pos="0 0 -.1"/>
        <body name="ee_base" pos="0 0 .4">
          <joint name="ee_free" type="free" damping="3" armature=".002"/>
          <inertial pos="0 0 0" mass="1.2" diaginertia=".02 .02 .02"/>
          <site name="mount" pos="0 0 .08"/>
          <body>
            <inertial pos="0 0 0" mass=".15" diaginertia=".0006 .0006 .0006"/>
            <joint name="yaw" axis="0 0 1" range="-180 180" damping=".4"/>
            <body>
              <inertial pos="0 0 0" mass=".6" diaginertia=".005 .005 .005"/>
              <joint type="ball" damping="6" stiffness="80" armature=".02"/>
              <body pos="0 0 .08">
                <inertial pos="0 0 0" mass=".35" diaginertia=".003 .003 .003"/>
                {''.join(fingers)}
              </body>
            </body>
          </body>
        </body>
        {BLOCK}
      </worldbody>
      <equality><joint joint1="finger_left" joint2="finger_right" polycoef="0 1 0 0 0"/></equality>
      <tendon>{''.join(cables)}</tendon>
      <actuator>
        {''.join(motors)}
        <position joint="yaw" kp="30" ctrlrange="-180 180"/>
        <position joint="finger_left" kp="5" kv=".1" gear="33.3333333333" ctrlrange="0 1"/>
      </actuator>
    </mujoco>""")


class Rig:
    """The first 4 coordinates are sliders, then platform pose, yaw, ball and fingers."""
    block_z = -.0075  # Historical pilot only. ReferenceRig uses a lower grasp.
    def __init__(self, model=None):
        self.m = make_model() if model is None else model
        m = self.m
        self.d = mj.MjData(m)
        assert (m.nq, m.nv, m.nu, m.ntendon) == (25, 22, 6, 4)
        assert m.joint("ee_free").qposadr[0] == 4 and m.joint("cube").qposadr[0] == 18
        self.pads = {m.geom(side + "_finger_pad").id for side in ("left", "right")}
        self.cube = m.geom("cube").id
        self.dt = m.opt.timestep
        self.kappa = np.ones(4)
        self.p = self.d.qpos[4:7]
        self.obj = self.d.qpos[18:21]
        self.v = self.d.qvel[4:7]

    def reset(self, p, grip=.51):
        d, m = self.d, self.m
        mj.mj_resetData(m, d)
        self.p[:] = p
        self.obj[:] = p + np.array([0., 0., self.block_z])
        d.qpos[16:18] = .0185
        d.ctrl[5] = grip
        for _ in range(4):
            mj.mj_forward(m, d)
            current = d.ten_length.copy()
            d.qpos[:4] += .0001
            mj.mj_forward(m, d)
            self.kappa = .0001 / (d.ten_length - current)
            d.qpos[:4] += self.kappa * (m.tendon_range[:, 1] - current) - .0001
        d.ctrl[:4] = d.qpos[:4]
        mj.mj_forward(m, d)
        assert np.max(abs(d.ten_length - m.tendon_range[:, 1])) < 1e-7

    def step(self, target_lengths):
        d = self.d
        ctrl = d.qpos[:4] + self.kappa * (length(self.p) - target_lengths)
        d.ctrl[:4] = np.clip(ctrl, -4.5, 4.5)
        mj.mj_step(self.m, d)

    def contacts(self):
        touched = set()
        for c in self.d.contact:
            a, b = c.geom1, c.geom2
            pad = b if a == self.cube else a if b == self.cube else -1
            if pad not in self.pads:
                return -1
            touched.add(pad)
        return len(touched)

    def save(self):
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(self.m, spec))
        mj.mj_getState(self.m, self.d, state, spec)
        return state

    def restore(self, state):
        mj.mj_setState(self.m, self.d, state, mj.mjtState.mjSTATE_INTEGRATION)
