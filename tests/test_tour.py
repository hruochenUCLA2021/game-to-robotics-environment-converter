"""The distributed motion log and curve can be checked without third-party assets."""

import csv

import numpy as np
import pytest
from PIL import Image

from grec.go2 import ROOT
from grec.trials import basis
from research.sponza_tour import RECORDING, Course, Steering, metrics, read_him
from research.tour_replay import validate


def test_route_and_all_physics_samples():
    with np.load(RECORDING, allow_pickle=False) as recording:
        trace, poses, camera = (recording[k] for k in ("trace", "qpos", "camera"))
    validate(trace, poses, camera)
    assert len(trace) == 4836
    assert np.max(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)) < 0.01
    assert np.max(np.linalg.norm(np.diff(camera[:, :3], axis=0), axis=1)) < 0.03
    assert np.all(np.linalg.norm(camera[:, 3:6] - camera[:, :3], axis=1) > 0.9)
    assert np.all((camera[:, 6] > 40) & (camera[:, 6] < 75))
    course = Course()
    assert course.length == pytest.approx(61.6622, abs=0.0001)
    assert np.sum(np.diff(course.a)) == pytest.approx(3 * np.pi, abs=0.001)
    assert trace[-1, 8] > course.length - 0.08
    assert np.max(np.abs(trace[:, 9])) < 0.06
    # The first and last passes through the middle must use different course indices.
    for k in (450, 4400):
        i = np.argmin(abs(course.s - trace[k, 8]))
        assert course.closest(trace[k, 1:3], i - 1) == i
    assert np.linalg.norm(trace[450, 1:3] - trace[4400, 1:3]) < 0.3
    assert trace[4400, 8] - trace[450, 8] > 50
    with RECORDING.with_name("sponza-tour-runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    assert {(r["policy"], int(r["seed"])) for r in rows} == {
        (name, n) for name in ("himloco", "eppl_v6") for n in range(1701, 1711)
    }
    demo = next(r for r in rows if r["policy"] == "himloco" and r["seed"] == "1701")
    for key, v in metrics(trace, course).items():
        assert float(demo[key]) == pytest.approx(v, abs=5.1e-8)


def test_all_commands_follow_the_measured_pose():
    with np.load(RECORDING, allow_pickle=False) as recording:
        trace = recording["trace"]
    steering = Steering(Course())
    commands = []
    for k, row in enumerate(trace):
        rot = basis(row[4:8])
        along, cross, error, command = steering.update(
            k, row[1:3], np.arctan2(rot[1, 0], rot[0, 0])
        )
        commands.append([along, cross, error, *command])
    assert steering.finish == 4765
    np.testing.assert_allclose(commands, trace[:, 8:14], rtol=0, atol=1e-10)


def test_detect_inconsistent_pose_and_time():
    with np.load(RECORDING, allow_pickle=False) as recording:
        trace, camera = recording["trace"][:8], recording["camera"][:8]
        poses = recording["qpos"][:33]
    validate(trace, poses, camera)
    poses[4, 1] += 0.25
    with pytest.raises(ValueError, match="substeps"):
        validate(trace, poses, camera)
    trace[2, 0] = trace[1, 0]
    with pytest.raises(ValueError, match="continuous"):
        validate(trace, poses, camera)


def test_him_checkpoint_identity_checked_before_reading(tmp_path):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"not a policy")
    with pytest.raises(ValueError, match="checkpoint"):
        read_him(path)


def test_readmes_show_the_full_tour():
    """The first image in each guide must cover the whole recorded walk."""
    primary = "media/go2-sponza-full.avif"
    fallback = "media/go2-sponza-compact.webp"
    for guide in ("README.md", "CONVERTER.zh.md"):
        intro = (ROOT / guide).read_text(encoding="utf-8").split("\n## ", 1)[0]
        assert f'srcset="{primary}"' in intro
        assert f'src="{fallback}"' in intro
        assert "go2-sponza-tour.mp4" in intro
    with np.load(RECORDING, allow_pickle=False) as recording:
        count = len(recording["trace"])
    for path, stride in ((primary, 2), (fallback, 4)):
        with Image.open(ROOT / path) as frames:
            assert frames.n_frames * stride == count
            frames.load()
            assert frames.info["duration"] == stride * 20
            if frames.format == "WEBP":
                assert frames.info["loop"] == 0


def test_avif_repeats_the_whole_tour():
    """FFmpeg signals repetition in the edit list and an unbounded track duration."""
    with (ROOT / "media/go2-sponza-full.avif").open("rb") as stream:
        header = stream.read(16384).split(b"mdat", 1)[0]
    edits = header.index(b"elst")
    assert int.from_bytes(header[edits + 5 : edits + 8], "big") & 1
    track = header.index(b"tkhd")
    assert header[track + 4] == 1  # Version 1 uses a 64-bit duration.
    duration = int.from_bytes(header[track + 32 : track + 40], "big")
    assert duration in (2**63 - 1, 2**64 - 1)
