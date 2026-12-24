"""Compare four rankings of two IK branches for a planar arm.

Run with Python, NumPy, and MuJoCo installed:
    python jacobian_handoff_benchmark.py

For each seeded scene, both IK branches can execute the nominal lift.
Rank the branches at the starting pose, then evaluate unseen target
corrections using nonlinear IK at six time-spaced waypoints. The test
checks joint position and velocity limits. This is a kinematic benchmark.
"""
import mujoco as mj
import numpy as np

L1, L2, L3 = 0.31, 0.24, 0.14
LOW = np.array([-2.60, -2.35, -1.65])
HIGH = np.array([2.55, 2.40, 1.52])
SPEED = np.array([0.85, 1.00, 1.30])
HOME = np.array([-0.10, 0.95, -0.55])
DURATION = 0.36
LIFT = 0.035
DT_LIMIT = SPEED * DURATION
K = 6
SAMPLES = 32
N_SCENES = 250
model = mj.MjModel.from_xml_string("""
<mujoco model="planar-handoff">
  <default><joint axis="0 -1 0"/><geom type="capsule" size="0.015"/></default>
  <worldbody>
    <body><joint/><geom fromto="0 0 0 .31 0 0"/>
      <body pos=".31 0 0"><joint/><geom fromto="0 0 0 .24 0 0"/>
        <body pos=".24 0 0"><joint/><geom fromto="0 0 0 .14 0 0"/>
          <site name="tcp" pos=".14 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
data = mj.MjData(model)
site = model.site("tcp").id
jp = np.zeros((3, model.nv))
jr = np.zeros((3, model.nv))


def inverse(pose, sign):
    x, z, theta = np.moveaxis(pose, -1, 0)
    wx = x - L3 * np.cos(theta)
    wz = z - L3 * np.sin(theta)
    c = (wx ** 2 + wz ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    q2 = sign * np.arccos(np.clip(c, -1, 1))
    q1 = np.arctan2(wz, wx) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q3 = theta - q1 - q2
    q = np.stack([q1, q2, q3], axis=-1)
    return np.where((np.abs(c) <= 1)[..., None], q, np.nan)


def jacobian(q, pose):
    data.qpos[:] = q
    mj.mj_forward(model, data)
    assert np.allclose(data.site_xpos[site, [0, 2]], pose[:2])
    mj.mj_jacSite(model, data, jp, jr, site)
    return np.stack([jp[0], jp[2], -jr[1]])


def finite_path(pose, corrections, sign):
    fractions = np.linspace(0.0, 1.0, K + 1)
    waypoints = pose + corrections[:, None, :] * fractions[None, :, None]
    q = inverse(waypoints, sign)
    in_joint_limits = np.all((q >= LOW) & (q <= HIGH), axis=(1, 2))
    in_speed_limits = np.all(np.abs(np.diff(q, axis=1)) <= DT_LIMIT / K, axis=(1, 2))
    return in_joint_limits & in_speed_limits


def linear_headroom(q, jac, corrections):
    # Fixed x, z, and pitch make this a square, full-rank system.
    deltas = np.linalg.solve(jac, corrections.T).T
    plus = np.minimum(DT_LIMIT, HIGH - q)
    minus = np.minimum(DT_LIMIT, q - LOW)
    movement = np.abs(deltas)
    available = np.where(deltas >= 0.0, plus[None, :], minus[None, :])
    factors = np.divide(available, movement, out=np.full_like(movement, np.inf), where=movement > 1e-10)
    return np.min(factors, axis=1)


def run(seed, radius):
    scoring_corrections = np.array([
        [0.0, LIFT, 0.0],
        [-radius, LIFT - radius, 0.0],
        [radius, LIFT - radius, 0.0],
        [-radius, LIFT + radius, 0.0],
        [radius, LIFT + radius, 0.0],
    ])
    rng = np.random.default_rng(seed)
    scores = []
    outcomes = []
    checked = 0
    while len(outcomes) < N_SCENES:
        checked += 1
        pose = rng.uniform([0.21, -0.19, -0.50], [0.67, 0.27, 0.50])
        signs = [-1, 1]
        if not all(finite_path(pose, scoring_corrections[:1], sign)[0] for sign in signs):
            continue
        jitter = rng.uniform(-radius, radius, size=(SAMPLES, 2))
        test = np.column_stack([jitter[:, 0], LIFT + jitter[:, 1], np.zeros(SAMPLES)])
        ranks = []
        successes = []
        for sign in signs:
            q = inverse(pose, sign)
            jac = jacobian(q, pose)
            headroom = linear_headroom(q, jac, scoring_corrections)
            scaled_jac = np.diag([1.0, 1.0, 0.15]) @ jac
            ranks.append([
                -np.linalg.norm(q - HOME),
                np.linalg.svd(scaled_jac, compute_uv=False)[-1],
                headroom[0],
                min(headroom),
            ])
            successes.append(finite_path(pose, test, sign))
        winner = np.argmax(ranks, axis=0)
        both = np.asarray(successes)
        outcomes.append(both[winner].mean(axis=-1))
        scores.append(both.mean(axis=-1))
    scores = np.asarray(scores)
    outcomes = np.asarray(outcomes)
    print(f"seed={seed} scenes={len(outcomes)} drawn={checked}", flush=True)
    print(" home distance, min singular value, nominal direction, worst direction, random, hindsight")
    print(np.round(100.0 * np.r_[outcomes.mean(axis=0), scores.mean(), scores.max(axis=1).mean()], 2))
    return outcomes, scores


if __name__ == "__main__":
    for radius in (0.010, 0.030):
        print(f"endpoint correction ±{1000 * radius:.0f} mm")
        batches = [run(seed, radius) for seed in range(3)]
        outcomes = np.concatenate([outcome for outcome, _ in batches])
        delta = outcomes[:, -1] - outcomes[:, -2]
        idx = np.random.default_rng(42).integers(len(delta), size=(2000, len(delta)))
        interval = np.quantile(delta[idx].mean(axis=1), [.025, .975])
        print("mean selection success %:", np.round(100 * outcomes.mean(axis=0), 2))
        print(f"robust minus nominal: {100 * delta.mean():.2f} pp, paired scene bootstrap 95% [{100*interval[0]:.2f}, {100*interval[1]:.2f}]")
