"""Linear, camera-balanced LibRaw decode."""

import ctypes
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy

logger = logging.getLogger(__name__)


@dataclass
class Frame:
    rgb: np.ndarray
    as_shot: tuple[float, ...]
    daylight: tuple[float, ...]
    black: tuple[int, ...]
    white: int
    matrix: np.ndarray
    flip: int


def check_camera() -> None:
    """Query the LibRaw linked to rawpy when its C API is exported."""
    version = rawpy.libraw_version
    if version < (0, 21, 0):
        raise RuntimeError(f"LibRaw {version} is too old. Install LibRaw >= 0.21.")
    try:
        lib = ctypes.CDLL(rawpy._rawpy.__file__)
        lib.libraw_cameraList.restype = ctypes.POINTER(ctypes.c_char_p)
        names = lib.libraw_cameraList()[: lib.libraw_cameraCount()]
        if any(b"SONY ZV-E10" == name.strip().upper() for name in names):
            logger.info("LibRaw %s lists Sony ZV-E10", version)
        else:
            logger.warning("Sony ZV-E10 absent from LibRaw %s camera list", version)
    except (AttributeError, OSError):
        logger.warning("Cannot query Sony ZV-E10 support in LibRaw %s", version)


def decode(path: Path, demosaic: str = "ahd", fast: bool = False) -> Frame:
    """LibRaw applies file/camera calibration and default EXIF orientation once."""
    with rawpy.imread(str(path)) as raw:
        shot = tuple(raw.camera_whitebalance)
        daylight = tuple(raw.daylight_whitebalance)
        black = tuple(raw.black_level_per_channel)
        white = raw.white_level
        matrix = raw.color_matrix.copy()
        if not matrix.any():
            matrix = raw.rgb_xyz_matrix.copy()
        flip = raw.sizes.flip
        has_wb = len(shot) >= 3 and min(shot[:3]) > 0
        data = raw.postprocess(
            output_bps=16,
            gamma=(1, 1),
            no_auto_bright=True,
            use_camera_wb=has_wb,
            use_auto_wb=False,
            output_color=rawpy.ColorSpace.sRGB,
            half_size=fast,
            demosaic_algorithm=rawpy.DemosaicAlgorithm[demosaic.upper()],
        )
    rgb = data.astype(np.float32)
    rgb *= 1 / 65535  # output_bps, independent of sensor packing
    return Frame(rgb, shot, daylight, black, white, matrix, flip)
