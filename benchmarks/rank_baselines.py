"""Pure NumPy selection rules using only the information available before A."""
import numpy as np

from cdpr_channel_geometry import anchors, offset
from run_design import H


def outcomes(y, indices):
    return np.take_along_axis(y, indices[..., None], axis=-1)[..., 0]


def choose(scores, raw, goal_independent=False):
    dist = raw[..., 24] if goal_independent else raw[..., 24] + raw[..., 25]
    ties = scores == scores.max(-1, keepdims=True)
    return np.where(ties, dist, np.inf).argmin(-1)


def ticks_along(start, delta, kappa, limits):
    # Integrate per-segment actuator/Cartesian step budgets along a straight path.
    t = np.linspace(0., 1., 13)
    path = start[..., None, :] + delta[..., None, :] * t[:, None]
    cable = np.linalg.norm(path[..., None, :] + offset - anchors, axis=-1)
    channel_time = (abs(np.diff(cable, axis=-2)) * abs(kappa[..., None, :]) /
                    limits[..., None, :]).max(axis=-1)
    xyz_time = np.linalg.norm(delta, axis=-1) / (H * (len(t) - 1))
    return np.maximum(channel_time, xyz_time[..., None]).sum(axis=-1)


def analytic_choices(raw, seed):
    start, delta_a, delta_b = raw[..., 5:8], raw[..., 15:18], raw[..., 18:21]
    limits, kappa = raw[..., 26:30], raw[..., 30:34]
    duration = ticks_along(start, delta_a, kappa, limits)
    duration += ticks_along(start + delta_a, delta_b, kappa, limits)
    # For CROSS the waypoint legs after the first waypoint are shared by all
    # five candidates, so their cost cannot change the selected candidate.
    shape = raw.shape[:-2]
    return dict(center=np.zeros(shape, dtype=int),
                random=np.random.default_rng(seed).integers(raw.shape[-2], size=shape),
                shortest=(raw[..., 24] + raw[..., 25]).argmin(-1),
                max_z=choose(raw[..., -1], raw),
                analytic=choose(-duration, raw))
