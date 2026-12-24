"""Check local linear mixing for the geometric part of a four-cable CDPR.

Anchor order, default offset and Euclidean length model follow
RL_VLA_Bootstrapping/robots/cdpr/cdpr_mujoco/headless_cdpr_egl.py.
Coordinates are metres. No simulation, pulleys, tensions, actuator calibration,
object contact, feasibility checks or model training are included.
"""

from itertools import product

import numpy as np

# Geometry from HeadlessCDPRController. All coordinates in metres.
anchors = np.array([[-.535, -.755, 1.309], [.755, -.525, 1.309],
                    [.535, .755, 1.309], [-.755, .525, 1.309]])
offset = np.array([0., 0., .08])

def length(p):
    return np.linalg.norm(p + offset - anchors, axis=-1)

def local_map(p):
    return (p + offset - anchors) / length(p)[:, None]


def main():
    center = np.array([0., 0., .40])
    lift = np.array([0., 0., .02])
    for p in (center, center + [.30, 0., 0.]):
        print(p, "delta lengths (mm)", np.round(1000 * (length(p + lift) - length(p)), 3))

    grid = np.linspace(-.3, .3, 7)
    points = [np.array([x, y, .40]) for x, y in product(grid, repeat=2)]
    steps = .02 * np.vstack([np.eye(3), -np.eye(3)])
    exact = np.array([length(p + d) - length(p) for p in points for d in steps])
    fixed = np.array([local_map(center) @ d for p in points for d in steps])
    local = np.array([local_map(p) @ d for p in points for d in steps])
    # Least-squares fit on the entire grid, an in-sample comparison.
    X = np.tile(steps, (len(points), 1))
    fitted = X @ np.linalg.lstsq(X, exact, rcond=None)[0]
    for name, pred in [('center', fixed), ('fitted', fitted), ('local', local)]:
        print(name, "MAE (mm)", round(1000 * np.abs(pred - exact).mean(), 4))


if __name__ == "__main__":
    main()
