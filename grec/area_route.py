"""Opt-in static Area3D task geometry. Does not alter collision models."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .convert import bounds
from .events import PointTask
from .trials import START_HEIGHT_M, START_LATERAL_M

# Largest centre distance plus bounding radius at reset in metres:
# symmetry, FERBIN12 and HIMLoco 0.461980, EPPL 0.451516. Rotation about
# the base leaves the bound unchanged. This does not bound later steps.
GO2_START_RADIUS_M = 0.47


def check_reset(model, task, route):
    """Recheck earlier Go2 exports against the current reset envelope."""
    if (
        not task
        or not task.get("target")
        or not (task.get("goal") or {}).get("start_radius_m")
    ):
        return None
    gate = AreaRoute(
        model / "areas.json",
        task["target"],
        robot_layer=task["robot_layer"],
        go2_start=True,
    )
    if gate.sha != task["areas_sha256"]:
        raise ValueError("Areas changed since route selection")
    if not gate.start_clear(*route[:4]):
        raise ValueError(
            "Go2 reset envelope overlaps the target. Select a new start with the current Go2 preset."
        )
    return GO2_START_RADIUS_M


def interval(start, end, lower, upper):
    """Closed line segment against an axis-aligned box, including tangencies."""
    enter, leave = 0.0, 1.0
    for a, b, lo, hi in zip(start, end, lower, upper):
        if abs(b - a) < 1e-12:
            if a < lo or a > hi:
                return None
            continue
        near, far = sorted(((lo - a) / (b - a), (hi - a) / (b - a)))
        enter = max(enter, near)
        leave = min(leave, far)
        if enter > leave:
            return None
    return enter, leave


def touches(shape, start, end, radius=0.0):
    """Test a swept point or sphere. Expanded box/cylinder corners are conservative."""
    rot = Rotation.from_quat(np.roll(shape["quat"], -1)).as_matrix()
    a, b = (np.stack((start, end)) - shape["pos"]) @ rot
    kind = shape["kind"]
    if kind == "box":
        half = np.asarray(shape["size"]) * 0.5 + radius + 1e-10
        return interval(a, b, -half, half) is not None
    radius2 = (shape["radius"] + radius) ** 2 + 1e-10

    def near(p, q, span=(0.0, 1.0)):
        delta = q - p
        denom = delta @ delta
        t = span[0] if denom < 1e-25 else np.clip(-(p @ delta) / denom, *span)
        point = p + t * delta
        return bool(point @ point <= radius2)

    if kind == "sphere":
        return near(a, b)
    h = shape["height"] * 0.5
    if kind == "cylinder":
        h += radius
    valid = interval(a[2:], b[2:], [-h - 1e-10], [h + 1e-10])
    if valid and near(a[:2], b[:2], valid):
        return True
    if kind == "capsule":
        return any(near(a - [0.0, 0.0, z], b - [0.0, 0.0, z]) for z in (-h, h))
    if kind != "cylinder":
        raise ValueError("Unsupported region shape")
    return False


class AreaRoute:
    """Use actual volume membership for a goal and conservative XY bounds for exclusions."""

    def __init__(self, file, target=None, avoid=(), robot_layer=1, *, go2_start=False):
        data = file.read_bytes()
        self.sha = hashlib.sha256(data).hexdigest()
        index = json.loads(data)
        if not target and not avoid:
            raise ValueError("Choose a target or an area to avoid")
        if (
            not all(isinstance(v, str) and v for v in avoid)
            or target in avoid
            or len(set(avoid)) != len(avoid)
        ):
            raise ValueError("Use distinct target and exclusion area paths")
        self.target = target
        self.robot_layer = robot_layer
        self.start_radius = GO2_START_RADIUS_M if go2_start else 0.0
        self.goal = (
            PointTask(index, target, robot_layer=robot_layer) if target else None
        )
        self.avoid = {}
        for path in avoid:
            task = PointTask(index, path, robot_layer=robot_layer)
            self.avoid[path] = [bounds(g) for g in task.shapes]
        self.height = 0.32
        self.half = 0.30
        self.clearance = 0.56

    def obstacles(self, z):
        for name, parts in self.avoid.items():
            for lo, hi in parts:
                if hi[2] >= z and lo[2] <= z + self.clearance:
                    yield name, lo[:2], hi[:2]

    def start_clear(self, x, y, z, yaw):
        if not self.goal:
            return True
        theta = np.deg2rad(yaw)
        lateral = START_LATERAL_M * np.array([-np.sin(theta), np.cos(theta), 0.0])
        center = np.array([x, y, z + START_HEIGHT_M])
        return not any(
            touches(v, center - lateral, center + lateral, self.start_radius)
            for v in self.goal.shapes
        )

    def goal_hits(self, xyz):
        mask = np.zeros(xyz.shape[:-1], dtype=bool)
        if self.goal:
            for contains in self.goal.volumes:
                mask |= contains(xyz)
        return mask

    def masks(self, x, y, z, step):
        """Keep the full level unchanged and constrain only the proposal grid."""
        avoid = np.zeros(x.shape, dtype=bool)
        for _, lo, hi in self.obstacles(z):
            avoid |= (
                (x >= lo[0] - step / 2)
                & (x <= hi[0] + step / 2)
                & (y >= lo[1] - step / 2)
                & (y <= hi[1] + step / 2)
            )
        if not self.goal:
            return avoid, None
        goal = np.zeros(x.shape, dtype=bool)
        # Bound allocation on large worlds.
        for start in range(0, x.size, 65536):
            sl = slice(start, start + 65536)
            a = x.flat[sl]
            points = np.column_stack([a, y.flat[sl], np.full(a.size, z + self.height)])
            goal.flat[sl] = self.goal_hits(points)
        return avoid, goal

    def check(self, route, distances):
        x, y, z, yaw, length = map(float, route)
        theta = np.deg2rad(yaw)
        direction = np.array([np.cos(theta), np.sin(theta)])
        start = np.array([x, y])
        end = start + length * direction
        overlaps = {}
        for name, lo, hi in self.obstacles(z):
            span = interval(start, end, lo - self.half, hi + self.half)
            if span is not None:
                overlaps.setdefault(name, []).append([float(t * length) for t in span])
        reasons = ["excluded_area_overlap"] if overlaps else []
        sample = np.asarray(distances).reshape(-1)
        at_goal = None
        if self.goal:
            xyz = np.column_stack(
                [
                    start + sample[:, None] * direction,
                    np.full(len(sample), z + self.height),
                ]
            )
            hit = self.goal_hits(xyz)
            at_goal = dict(
                samples=int(hit.sum()),
                initial=bool(hit[0]),
                start_lateral_m=START_LATERAL_M,
                start_height_m=START_HEIGHT_M,
                start_radius_m=self.start_radius,
                start_band_clear=self.start_clear(x, y, z, yaw),
                first_m=float(sample[hit][0]) if hit.any() else None,
            )
            if hit[0]:
                reasons.append("target_initially_inside")
            elif not at_goal["start_band_clear"]:
                reasons.append("target_overlaps_start_band")
            if not hit.any():
                reasons.append("target_not_crossed")
        report = dict(
            schema="grec.area_route/1",
            areas_sha256=self.sha,
            robot_layer=self.robot_layer,
            target=self.target,
            avoid=list(self.avoid),
            goal=at_goal,
            excluded_intervals_m=overlaps,
            base_reference_m=self.height,
            exclusion_half_width_m=self.half,
            exclusion_height_m=self.clearance,
            scope="Static area volumes only. Target uses sampled base points. Exclusion uses a swept axis-aligned box and conservative volume bounds. No gameplay or reward assignment.",
        )
        return report, reasons
