"""Synthetic camera paths, including an occluder hidden behind a collectable."""

import numpy as np
import pytest

from research.camera_check import inspect

OPTICS = dict(
    azimuth=0.0,
    elevation=0.0,
    distance=2.0,
    end_distance=2.0,
    lead=0.0,
    lift=0.0,
    orbit=0.0,
    fovy=45.0,
)


def wall(name, x):
    return name, np.array([[[x, -1, -1], [x, 1, -1], [x, 0, 1]]], dtype=np.float32)


def example(meshes, **kw):
    rows = np.zeros((5, 20))
    rows[:, 0] = np.arange(5) / 50
    targets = np.zeros((5, 2, 3))
    targets[3:, 1, 2] = 1.5
    return inspect(rows, targets, meshes, **(OPTICS | kw))


def test_sightline_intervals():
    r = example([wall("behind", 0.1), wall("behind_camera", -3.0)])
    assert r["rays"] == 10
    assert r["offscreen_spans_s"] == [[0.06, 0.08]]
    assert not r["blocked_frames"] and r["blocking_meshes"] == []
    r = example([wall("screen", -1)])
    assert r["blocked_spans_s"] == [[0.0, 0.08]]
    assert r["max_blocked"] == 2 and r["blocking_meshes"] == ["screen"]


def test_recast_beyond_collected_visual():
    event = dict(sample=2, groups=[dict(name="coin", mjcf=True)])
    first = wall("coin", -1.5)
    r = example([first], event=event)
    assert r["blocked_spans_s"] == [[0.0, 0.02]] and r["removed"] == ["coin"]
    r = example([first, wall("wall", -1.0)], event=event)
    assert r["blocked_frames"] == 5 and r["blocking_meshes"] == ["coin", "wall"]
    with pytest.raises(ValueError, match="Collection"):
        example([wall("wall", -1.0)], event=event)


@pytest.mark.parametrize(
    "option",
    [dict(elevation=90.0), dict(distance=0.0), dict(orbit=np.nan), dict(fovy=180.0)],
)
def test_invalid_settings(option):
    with pytest.raises(ValueError, match="camera"):
        example([wall("wall", -1.0)], **option)
