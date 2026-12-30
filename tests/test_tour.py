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


def test_archived_sponza_recording_and_previews_match():
    """Keep the original 96.72 s film and motion record aligned."""
    primary = "media/go2-sponza-full.avif"
    fallback = "media/go2-sponza-compact.webp"
    with np.load(RECORDING, allow_pickle=False) as recording:
        count = len(recording["trace"])
    for path, stride in ((primary, 2), (fallback, 4)):
        with Image.open(ROOT / path) as frames:
            assert frames.n_frames * stride == count
            frames.load()
            assert frames.info["duration"] == stride * 20
            if frames.format == "WEBP":
                assert frames.info["loop"] == 0


def test_archived_avif_repeats_the_whole_tour():
    """FFmpeg signals repetition in the edit list and an unbounded track duration."""
    with (ROOT / "media/go2-sponza-full.avif").open("rb") as stream:
        header = stream.read(16384).split(b"mdat", 1)[0]
    edits = header.index(b"elst")
    assert int.from_bytes(header[edits + 5 : edits + 8], "big") & 1
    track = header.index(b"tkhd")
    assert header[track + 4] == 1  # Version 1 uses a 64-bit duration.
    duration = int.from_bytes(header[track + 32 : track + 40], "big")
    assert duration in (2**63 - 1, 2**64 - 1)


# The 50 Hz canal run has an odd number of frames. Preserve its last
# 20 ms instead of rounding the take to an integer number of 40 ms samples.
FILMS = (
    ("go2-cdmx", 3967, 50),
    ("go2-sponza-symmetry", 4976, 50),
    ("go2-stair-contact", 1453, 50),
    ("go2-flowshot", 1394, 25),
    ("go2-invisible-walls", 611, 50),
)


@pytest.mark.parametrize("guide", ["README.md", "CONVERTER.zh.md"])
def test_guides_lead_with_the_walks_and_wall_comparison(guide):
    intro = (ROOT / guide).read_text(encoding="utf-8").split("\n## ", 1)[0]
    assert intro.count("<picture>") == len(FILMS)
    panels = intro.split("<picture>")[1:]
    for panel, (key, _, _) in zip(panels, FILMS, strict=True):
        picture = panel.split("</picture>", 1)[0]
        assert f'type="image/avif" srcset="media/{key}.avif"' in picture
        assert f'<img src="media/{key}.webp"' in picture
        assert f"/media/{key}.mp4)" in intro
        assert (ROOT / "media" / (key + ".mp4")).is_file()
    assert "go2-sponza-tour.mp4" not in intro


@pytest.mark.parametrize("key,count,fps", FILMS)
def test_animated_previews_keep_the_complete_loop(key, count, fps):
    frame_ms = 1000 // fps
    for ext, stride in (("avif", fps // 25), ("webp", 2 * fps // 25)):
        path = ROOT / "media" / f"{key}.{ext}"
        with Image.open(path) as im:
            assert im.n_frames == (count + stride - 1) // stride
            assert im.width * 9 == im.height * 16
            im.load()
            assert im.info["duration"] == frame_ms * stride
            if ext == "webp":
                assert im.info["loop"] == 0
        if ext == "webp":
            # ANMF stores the duration in milliseconds as a little-endian uint24.
            b = path.read_bytes()
            pos = 12
            delay = []
            while pos < len(b):
                size = int.from_bytes(b[pos + 4 : pos + 8], "little")
                if b[pos : pos + 4] == b"ANMF":
                    delay.append(int.from_bytes(b[pos + 20 : pos + 23], "little"))
                pos += 8 + size + size % 2
            assert delay == [
                min(stride, count - i) * frame_ms for i in range(0, count, stride)
            ]
        else:
            with path.open("rb") as stream:
                b = stream.read(16384).split(b"mdat", 1)[0]
            elst = b.index(b"elst")
            assert int.from_bytes(b[elst + 5 : elst + 8], "big") & 1
            track = b.index(b"tkhd")
            assert b[track + 4] == 1
            assert int.from_bytes(b[track + 32 : track + 40], "big") in (
                2**63 - 1,
                2**64 - 1,
            )
            # Media duration includes the short final sample in the canal clip.
            mdhd = b.index(b"mdhd")
            assert b[mdhd + 4] == 0
            rate = int.from_bytes(b[mdhd + 16 : mdhd + 20], "big")
            ticks = int.from_bytes(b[mdhd + 20 : mdhd + 24], "big")
            assert rate > 0 and ticks * fps == count * rate
