"""Render a continuous Sponza take with Godot 4 and FFmpeg on Linux."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from grec.go2 import ROOT

EXPOSURE = (
    "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos,format=yuv444p,"
    "tmix=frames=2:weights='1 1',select='eq(mod(n,2),1)',"
    "setpts=N/(50*TB),format=yuv420p"
)


def render(project, rig, out, first, end, width):
    height = width * 9 // 16
    size = f"{width}x{height}"
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-filter_threads",
        "4",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        size,
        "-framerate",
        "100",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        EXPOSURE,
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "fast",
        "-crf",
        "14",
        "-g",
        "100",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        "-r",
        "50",
        "-fps_mode",
        "cfr",
        str(out),
    ]
    with tempfile.TemporaryDirectory(prefix="grec-") as queue:
        game = [
            os.environ["GODOT_BIN"],
            "--path",
            str(project),
            "--rendering-driver",
            "vulkan",
            "--resolution",
            size,
            "--windowed",
            "--disable-vsync",
            "--audio-driver",
            "Dummy",
            "--fixed-fps",
            "100",
            "--script",
            str(ROOT / "research/tour_camera.gd"),
            "--",
            str(rig.resolve()),
            queue,
            str(first),
            str(end),
        ]
        with subprocess.Popen(enc, stdin=subprocess.PIPE) as pipe:
            prod = subprocess.Popen(game)
            try:
                for i in range((end - first) * 2):
                    src = Path(queue) / f"{i:06}.rgba"
                    stop = time.monotonic() + 120
                    while not src.exists():
                        if prod.poll() is not None or time.monotonic() > stop:
                            raise RuntimeError(f"Godot stopped before sample {i}")
                        time.sleep(0.006)
                    frame = src.read_bytes()
                    if len(frame) != width * height * 4:
                        raise ValueError(
                            "Unexpected render size. Check the display resolution."
                        )
                    pipe.stdin.write(frame)
                    src.unlink()
                pipe.stdin.close()
                if pipe.wait() != 0 or prod.wait(timeout=60) != 0:
                    raise RuntimeError("Godot or FFmpeg failed")
            finally:
                if prod.poll() is None:
                    prod.kill()
                    prod.wait()
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration,nb_frames,codec_name",
            out,
        ]
    )
    stream = json.loads(probe)["streams"][0]
    if int(stream["nb_frames"]) != end - first or stream["r_frame_rate"] != "50/1":
        raise ValueError("Unexpected frame count or rate")
    print(out, stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--project", type=Path, required=True, help="Imported Sponza Godot project"
    )
    p.add_argument(
        "--rig", type=Path, required=True, help="Directory built by tour_replay"
    )
    p.add_argument("--out", type=Path, required=True, help="New MP4 file")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--end", type=int, help="Exclusive last frame")
    p.add_argument("--width", type=int, choices=(640, 1280, 1920), default=1920)
    args = p.parse_args()
    frames = json.loads((args.rig / "info.json").read_text())["count"]
    end = frames if args.end is None else args.end
    if args.out.exists() or args.out.suffix.lower() != ".mp4":
        p.error("Choose a new .mp4 path")
    if not 0 <= args.first < end <= frames:
        p.error("Invalid frame range")
    if (
        not os.environ.get("GODOT_BIN")
        or not (args.project / "scenes/sponza.scn").is_file()
    ):
        p.error("Set GODOT_BIN and supply a local Sponza project")
    render(args.project, args.rig, args.out, args.first, end, args.width)


if __name__ == "__main__":
    main()
