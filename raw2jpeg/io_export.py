"""JPEG encoding, atomic publication and selective ExifTool metadata transfer."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

# Allowlist capture details. In particular omit previews, dimensions, maker
# notes, old colorspace/profile, RAW processing instructions and orientation.
TAGS = (
    "Make",
    "Model",
    "LensMake",
    "LensModel",
    "DateTimeOriginal",
    "CreateDate",
    "SubSecTimeOriginal",
    "OffsetTimeOriginal",
    "ExposureTime",
    "FNumber",
    "ISO",
    "ExposureProgram",
    "ExposureCompensation",
    "MeteringMode",
    "Flash",
    "FocalLength",
    "FocalLengthIn35mmFormat",
    "Artist",
    "Copyright",
    "ImageDescription",
)


def capture_dates(paths: list[Path], tool: str) -> dict[str, str]:
    """Read timestamps for a bounded group of absolute paths."""
    proc = subprocess.run(
        [tool, "-j", "-DateTimeOriginal", *map(str, paths)],
        check=False,
        capture_output=True,
        timeout=120,
    )
    return {
        str(Path(item["SourceFile"])): item["DateTimeOriginal"]
        for item in json.loads(proc.stdout)
        if "DateTimeOriginal" in item
    }


def encode(rgb: np.ndarray, quality: int) -> bytes:
    """Insert ICC APP2 and normal EXIF orientation without JPEG recompression."""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise OSError("JPEG encoding failed")
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    icc = b"ICC_PROFILE\0\x01\x01" + profile
    exif = Image.Exif()
    exif[274] = 1
    header = exif.tobytes()
    return (
        b"\xff\xd8\xff\xe1"
        + (len(header) + 2).to_bytes(2, "big")
        + header
        + b"\xff\xe2"
        + (len(icc) + 2).to_bytes(2, "big")
        + icc
        + jpg[2:].tobytes()
    )


def save_jpeg(
    dest: Path,
    rgb: np.ndarray,
    quality: int,
    source: Path | None = None,
    tool: str | None = None,
    overwrite: bool = False,
) -> str:
    """Keep valid JPEGs even if metadata copying fails. Return any warning."""
    warning = ""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".raw2jpeg-") as tmp:
        stage = Path(tmp) / "image.jpg"
        stage.write_bytes(encode(rgb, quality))
        if source and tool:
            try:
                proc = subprocess.run(
                    [
                        tool,
                        "-overwrite_original",
                        "-TagsFromFile",
                        str(source),
                        *("-EXIF:" + tag for tag in TAGS),
                        "-Orientation#=1",
                        "-EXIF:ColorSpace#=1",
                        str(stage),
                    ],
                    check=False,
                    capture_output=True,
                    timeout=60,
                    text=True,
                    errors="replace",
                )
                warning = proc.stderr.strip()
                if proc.returncode:
                    warning = f"ExifTool failed ({proc.returncode}) {warning}"
            except (OSError, subprocess.TimeoutExpired) as exc:
                warning = f"Metadata unavailable: {exc}"
        if overwrite:
            os.replace(stage, dest)
        else:
            # Publish without overwriting a file created by a concurrent run.
            try:
                os.link(stage, dest)
            except FileExistsError:
                raise
            except OSError:
                # Some removable media (e.g. exFAT) lack hard links.
                with stage.open("rb") as src, dest.open("xb") as target:
                    shutil.copyfileobj(src, target)
    return warning
