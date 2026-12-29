"""Preserve an authored half-space, including the side allowed by Godot."""

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import pose


def plane(c):
    a, t = pose(c)
    n = np.asarray(c["normal"], float)
    d = float(c["distance"])
    if (
        n.shape != (3,)
        or not np.all(np.isfinite(np.r_[n, d, t, a.ravel()]))
        or n @ n < 1.0e-14
        or abs(np.linalg.det(a)) < 1.0e-10
    ):
        raise ValueError("invalid world boundary")
    normal = np.linalg.solve(a.T, n)
    normal /= np.linalg.norm(normal)
    point = t + a @ (n * d / (n @ n))
    # Z of a plane is its allowed-side normal. Complete a right-handed basis.
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    x = np.cross(axis, normal)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(normal, x), normal))
    quat = np.roll(Rotation.from_matrix(basis).as_quat(), 1)
    return dict(kind="plane", pos=point, quat=quat, approximation="world_halfspace")


def normal(g):
    return Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()[:, 2]


def penetrates(g, points, z0, z1):
    axis = normal(g)
    return (points - g["pos"]) @ axis + min(axis[2] * z0, axis[2] * z1) <= 0.0
