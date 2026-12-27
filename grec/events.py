"""Optional robot-point events for explicitly selected, static Area3D primitives.

A sampled point crossing a region is useful as a task label. This does not replay
Godot's script, overlap an entire articulated body or detect swept intersections.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import write_json


def compile_volume(v):
    kind = v["kind"]
    position = np.asarray(v["pos"], float)
    quat = np.asarray(v["quat"], float)
    if (
        position.shape != (3,)
        or quat.shape != (4,)
        or not np.isfinite([*position, *quat]).all()
    ):
        raise ValueError("Invalid region transform")
    rotation = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    if kind == "box":
        half = np.asarray(v["size"], float) * 0.5
        if half.shape != (3,) or not np.isfinite(half).all() or min(half) <= 0:
            raise ValueError("Invalid region size")

        def contains(point):
            hit = (np.abs((point - position) @ rotation) <= half + 1e-10).all(axis=-1)
            return bool(hit) if hit.ndim == 0 else hit
    elif kind in ("sphere", "cylinder", "capsule"):
        r = float(v["radius"])
        half = 0 if kind == "sphere" else float(v["height"]) * 0.5
        if not np.isfinite([r, half]).all() or r <= 0 or half < 0:
            raise ValueError("Invalid region dimensions")

        def contains(point):
            x, y, z = np.moveaxis((point - position) @ rotation, -1, 0)
            if kind == "cylinder":
                hit = (x * x + y * y <= r * r + 1e-10) & (abs(z) <= half + 1e-10)
            else:
                hit = x * x + y * y + np.maximum(0, abs(z) - half) ** 2 <= r * r + 1e-10
            return bool(hit) if np.ndim(hit) == 0 else hit
    else:
        raise ValueError("Unsupported point-query volume")
    return contains


class PointTask:
    """One target per episode. Call reset() between trials and step(xyz) at each sample."""

    def __init__(self, index, path, *, robot_layer=1, first_entry_reward=0.0):
        if index.get("schema") != "grec.areas/1":
            raise ValueError("Unknown area schema")
        selected = [a for a in index["areas"] if a["path"] == path]
        if len(selected) != 1:
            raise ValueError("Choose one exact area path from areas.json")
        area = selected[0]
        if area.get("monitoring") is not True:
            raise ValueError(
                "Area monitoring disabled or unknown. Check a fresh snapshot."
            )
        if not isinstance(robot_layer, int) or not 0 < robot_layer < 2**32:
            raise ValueError("Expected a nonzero 32-bit robot layer bitmask")
        if not np.isfinite(first_entry_reward):
            raise ValueError("Expected a finite reward")
        self.volumes = []
        self.shapes = []
        for shape in area["shapes"]:
            if shape["disabled"] or not int(shape["mask"]) & robot_layer:
                continue
            if "volume" not in shape:
                raise ValueError("Unsupported active region shape " + shape["path"])
            self.volumes.append(compile_volume(shape["volume"]))
            self.shapes.append(shape["volume"])
        if not self.volumes:
            raise ValueError("No enabled shapes monitor this robot layer")
        self.first_entry_reward = float(first_entry_reward)
        self.reset()

    def reset(self):
        self.inside = None
        self.entries = 0
        self.total = 0.0

    def step(self, xyz):
        point = np.asarray(xyz, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Expected a finite world point in metres")
        inside = any(query(point) for query in self.volumes)
        event = None
        value = 0.0
        if self.inside is None:
            if inside:
                event = "initial_inside"
        elif inside != self.inside:
            event = "enter" if inside else "exit"
            if inside:
                self.entries += 1
                if self.entries == 1:
                    value = self.first_entry_reward
                    self.total += value
        self.inside = inside
        return dict(inside=inside, event=event, reward=value)


def replay(model, trace, path, *, require_outside_start=False, **options):
    index = json.loads((Path(model) / "areas.json").read_text())
    task = PointTask(index, path, **options)
    events = []
    previous = -np.inf
    count = 0
    with Path(trace).open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(("t", "x", "y", "z")).issubset(rows.fieldnames or ()):
            raise ValueError("Expected CSV columns t,x,y,z")
        for i, row in enumerate(rows):
            t = float(row["t"])
            if not np.isfinite(t) or t <= previous:
                raise ValueError("Expected strictly increasing finite timestamps")
            previous = t
            xyz = [float(row[k]) for k in ("x", "y", "z")]
            result = task.step(xyz)
            if require_outside_start and result["event"] == "initial_inside":
                # Keep real transitions for diagnostics, but an invalid spawn
                # cannot earn credit by leaving and immediately re-entering.
                task.first_entry_reward = 0.0
            if result["event"]:
                events.append(dict(sample=i, time_s=t, point_m=xyz, **result))
            count += 1
    if not count:
        raise ValueError("Empty trajectory")
    return dict(
        schema="grec.point_events/1",
        scope="Sampled point in a static snapshot. No scripted pickup or contact inference.",
        area=path,
        robot_layer=options.get("robot_layer", 1),
        first_entry_reward=float(options.get("first_entry_reward", 0.0)),
        samples=count,
        events=events,
        entries=task.entries,
        total_reward=task.total,
    )


def transitions(inside, flags=None, parts=()):
    out = []
    for idx in np.flatnonzero(np.diff(inside.astype(int), prepend=0)):
        i = int(idx)
        event = dict(
            sample=i,
            time_s=i / 50,
            event=("initial_inside" if i == 0 else "enter") if inside[i] else "exit",
        )
        if flags is not None and inside[i]:
            event["geoms"] = [
                item["geom"] for j, item in enumerate(parts) if int(flags[i]) & (2 << j)
            ]
        out.append(event)
    return dict(inside_samples=int(inside.sum()), events=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--area", required=True, help="Exact path in model/areas.json")
    p.add_argument(
        "--trace",
        type=Path,
        required=True,
        help="CSV containing t,x,y,z in seconds and metres",
    )
    p.add_argument(
        "--robot-layer",
        type=int,
        default=1,
        help="Bitmask seen by the area's collision mask",
    )
    p.add_argument(
        "--first-entry-reward",
        type=float,
        default=0.0,
        help="Award once on the first outside-to-inside transition",
    )
    p.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    try:
        result = replay(
            args.model,
            args.trace,
            args.area,
            robot_layer=args.robot_layer,
            first_entry_reward=args.first_entry_reward,
        )
    except (KeyError, ValueError, OSError) as exc:
        p.error(str(exc))
    write_json(args.out, result)
    print("GREC_POINT_EVENTS", result["entries"], result["total_reward"], args.out)


if __name__ == "__main__":
    main()
