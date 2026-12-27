"""Write verified RGB frame streams in the conversion or Isaac environment."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def write_media(output, images, width, height, fps):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch) / output.name
        if output.suffix.lower() == ".mp4":
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise ValueError("Install FFmpeg with libx264 to encode video")
            cmd = [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(tmp),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
                try:
                    for rgb in images:
                        process.stdin.write(rgb.tobytes())
                finally:
                    process.stdin.close()
                if process.wait():
                    raise ValueError("FFmpeg failed")
        else:
            Image.fromarray(next(images)).save(tmp)
        if not tmp.is_file() or not tmp.stat().st_size:
            raise ValueError("No image was written")
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output path already in use")
        tmp.rename(output)
