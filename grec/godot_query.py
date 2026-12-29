"""Opt-in ground truth from a trusted Godot project. Never used for default export."""

import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from .scene import pose, write_json
from .support import RouteUnavailable

ROOT = Path(__file__).resolve().parents[1]


def vertical(points, low, high):
    a = points.copy()
    b = points.copy()
    a[:, 2] += low
    b[:, 2] += high
    return np.stack([a, b], axis=1)


def route_segments(points, stride):
    """Common finite support, overhead and forward rays for the route screens."""
    ground = points - [0.0, 0.0, 0.6]
    edges = ground.reshape(-1, stride, 3)[[0, -1]].transpose(1, 0, 2)
    front = np.concatenate(
        [edges + [0.0, 0.0, h] for h in (0.07, 0.13, 0.24, 0.39, 0.54)]
    )
    return np.concatenate(
        [vertical(ground, 0.6, -0.75), vertical(ground, 0.055, 0.56), front]
    )


class GodotQuery:
    """Save each batch of finite world-space segments, first hits and Godot log."""

    def __init__(
        self,
        project,
        scene,
        output,
        layer,
        frames,
        *,
        freeze_bodies=None,
        scale_adjustments=None,
        wall_file=None,
    ):
        self.project = Path(project).resolve()
        self.scene = scene
        self.output = Path(output).resolve()
        self.layer = layer
        self.frames = frames
        self.freeze_bodies = freeze_bodies
        self.scale_adjustments = scale_adjustments
        self.wall_file = Path(wall_file).resolve() if wall_file else None
        self.count = 0

    def query(self, rays, label):
        self.count += 1
        d = self.output / f"{self.count:02d}-{label}"
        d.mkdir(parents=True, exist_ok=False)
        requests = d / "queries.json"
        hits = d / "hits.json"
        # Keep large grids compact on disk.
        requests.write_text(
            json.dumps(
                [[a, b, self.layer] for a, b in np.asarray(rays).tolist()],
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        try:
            with (d / "godot.log").open("w") as log:
                subprocess.run(
                    [
                        ROOT / "scripts/godot.sh",
                        "--path",
                        self.project,
                        "--script",
                        ROOT / "grec/ray_probe.gd",
                        "--",
                        self.scene,
                        requests,
                        hits,
                        str(self.frames),
                        *(
                            ["-", self.freeze_bodies or "-", self.wall_file]
                            if self.wall_file
                            else ["-", self.freeze_bodies]
                            if self.freeze_bodies
                            else []
                        ),
                    ],
                    check=True,
                    timeout=240,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            errors = [
                s
                for s in (d / "godot.log").read_text(errors="replace").splitlines()
                if "ERROR:" in s
            ]
            if self.scale_adjustments:
                from .jolt import validate_scale_messages

                n = validate_scale_messages(errors, self.scale_adjustments)
                write_json(d / "jolt_scales.json", dict(matched=n, diagnostics=errors))
            elif errors:
                raise ValueError("Godot reported an error")
            rows = json.loads(hits.read_text())
            distances = np.asarray([row[0] for row in rows], float)
            if (
                len(rows) != len(rays)
                or not np.isfinite(distances).all()
                or ((distances < 0) & (distances != -1)).any()
                or (
                    distances > np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1) + 1e-4
                ).any()
            ):
                raise ValueError("Incomplete Godot queries")
        except (
            subprocess.SubprocessError,
            OSError,
            ValueError,
            IndexError,
            TypeError,
        ) as e:
            raise RouteUnavailable(
                f"Godot reference unavailable. Inspect reference/{d.name}/godot.log"
            ) from e
        return distances, rows, d.name

    def route(self, points, stride):
        n = len(points)
        rays = route_segments(points, stride)
        dist, rows, folder = self.query(rays, "route")
        info = dict(
            batch=folder,
            wall_reference="filtered_copy" if self.wall_file else "original",
            layer=self.layer,
            frames=self.frames,
            upward_hits=int((dist[n : 2 * n] >= 0).sum()),
            horizontal_hits=int((dist[2 * n :] >= 0).sum()),
            floor_sources=dict(
                Counter(node for distance, node in rows[:n] if distance >= 0)
            ),
            obstruction_sources=dict(
                Counter(node for distance, node in rows[n:] if distance >= 0)
            ),
        )
        return dist[:n], dist[n : 2 * n] >= 0, info

    def through_actor(self, snap, actor_path, model, output, roi=None):
        from .anchor import collision_heights, select_actor, through_spawn
        from .clearance import envelope

        actor = select_actor(snap, actor_path)
        origin = pose(actor)[1]
        dist, rows, _ = self.query(vertical(origin[None, :], 0.35, -4.0), "spawn")
        if dist[0] < 0:
            raise RouteUnavailable("No physical support at spawn in Godot")
        h = float(origin[2] + 0.35 - dist[0])
        info = dict(
            actor=actor["path"],
            anchor=origin,
            reference="godot",
            godot_z=h,
            root_collider=rows[0][1],
            added_boxes=0,
        )
        write_json(output / "anchor.json", info)
        count, step = 100, 0.1
        spacing = np.arange(-count, count + 1) * step
        x, y = np.meshgrid(origin[0] + spacing, origin[1] + spacing)
        floor = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, h)])
        rays = np.concatenate(
            [vertical(floor, 0.6, -0.75), vertical(floor, 0.055, 0.56)]
        )
        distances, _, batch = self.query(rays, "region")
        down, up = distances.reshape(2, *x.shape)
        measured = collision_heights(model, floor + [0.0, 0.0, 0.6]).reshape(x.shape)
        shapes = json.loads((model / "shapes.json").read_text())
        blocked, _ = envelope(x, y, np.full(x.shape, h), shapes)
        ok = (
            (abs(down - 0.6) <= 0.03)
            & (up < 0)
            & (abs(measured - h) <= 0.03)
            & ~blocked
        )
        ok &= abs(measured - (h + 0.6 - down)) <= 0.03
        if roi is not None:
            ok &= ((floor >= roi[0]) & (floor <= roi[1])).all(axis=1).reshape(x.shape)
        np.savez_compressed(
            output / "support.npz",
            x=x[0],
            y=y[:, 0],
            godot=np.where(down >= 0, h + 0.6 - down, np.nan),
            mjcf=measured,
            valid=ok,
            blocked=blocked,
        )
        length, yaw, t0, clear = through_spawn(ok, step, count)
        start = origin[:2] + t0 * np.array(
            [np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))]
        )
        line = [float(start[0]), float(start[1]), h, float(yaw), float(length)]
        info.update(
            candidate=line,
            batch=batch,
            step=step,
            anchor_distance_m=-t0,
            spawn_clearance_m=float(clear[count, count]),
        )
        write_json(output / "anchor.json", info)
        return info
