"""Small reproducible RAW fixture for decoding without a camera archive."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def dng(tmp_path: Path) -> Path:
    path = tmp_path / "sample.DNG"
    image = np.broadcast_to(np.linspace(256, 4000, 320, dtype=np.uint16), (240, 320))
    matrix = (
        4124,
        10000,
        3576,
        10000,
        1805,
        10000,
        2126,
        10000,
        7152,
        10000,
        722,
        10000,
        193,
        10000,
        1192,
        10000,
        9505,
        10000,
    )
    tags = [
        (271, "s", 0, "Test", False),
        (272, "s", 0, "Bayer Fixture", False),
        (274, "H", 1, 6, False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "Test Bayer Fixture", False),
        (50714, "H", 1, 64, False),
        (50717, "I", 1, 4095, False),
        (50721, "2i", 9, matrix, False),
        (50728, "2I", 3, (1, 1, 1, 1, 1, 1), False),
        (50778, "H", 1, 21, False),
    ]
    tifffile.imwrite(path, image, photometric=32803, metadata=None, extratags=tags)
    if shutil.which("exiftool"):
        subprocess.run(
            ["exiftool", "-overwrite_original", "-DateTimeOriginal=2024:02:03 12:34:56", path],
            check=True,
        )
    return path
