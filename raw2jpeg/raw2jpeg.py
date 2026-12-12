"""Command-line entry point for the RAW archive converter."""

import argparse
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path

# Avoid multiplying native worker pools by the number of spawned processes.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from batch import run

ROOT = Path(__file__).resolve().parent


def bounded(lo: float, hi: float, kind: type = float):
    """Construct a numeric argparse converter with inclusive bounds."""

    def parse(value: str) -> float | int:
        n = kind(value)
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"expected {lo}..{hi}")
        return n

    return parse


def hue(value: str) -> tuple[float, float]:
    start, end = map(bounded(0, 360), value.split(","))
    if start == end:
        raise argparse.ArgumentTypeError("use distinct hue endpoints")
    return start, end


def options(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse JSON options through the same validation as command-line values."""
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=Path, help="JSON object of CLI options")
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--config", type=Path)
    config, _ = pre.parse_known_args(argv)
    p.add_argument("--input", type=Path, default=ROOT / "input", help="RAW directory")
    p.add_argument("--output", type=Path, default=ROOT / "output", help="JPEG directory")
    for key, default, help_text in [
        ("recursive", False, "mirror subfolders"),
        ("overwrite", False, "replace existing JPEGs"),
        ("fast", False, "half-size decode"),
        ("exposure-auto", True, "normalize midtones"),
        ("protect-skin", True, "protect skin-like colors"),
        ("show-clipping", False, "write red/blue debug overlays"),
        ("vignette-correction", False, "apply profile flat-field correction"),
        ("distortion-correction", False, "apply profile radial remap"),
        ("batch-consistency", False, "smooth WB within timestamp groups"),
        ("benchmark", False, "print throughput"),
    ]:
        p.add_argument(
            "--" + key, default=default, action=argparse.BooleanOptionalAction, help=help_text
        )
    p.add_argument("--lens-profile", type=Path, help="calibrated JSON file")
    p.add_argument(
        "--demosaic",
        choices=["ahd", "dht", "aahd", "dcb", "ppg", "vng", "linear"],
        default="ahd",
        help="LibRaw algorithm",
    )
    p.add_argument(
        "--wb-mode",
        choices=["camera", "auto", "hybrid"],
        default="hybrid",
        help="residual white balance mode",
    )
    p.add_argument("--hue-mask", type=hue, metavar="H_MIN,H_MAX", help="degrees (0..360)")
    for flag, default, lo, hi, kind in [
        ("quality", 92, 1, 100, int),
        ("workers", None, 1, 1024, int),
        ("resize", None, 1, 65500, int),
        ("wb-strength", 1.0, 0, 1, float),
        ("max-wb-shift", 1500.0, 0, 23000, float),
        ("highlights", 0.15, 0, 1, float),
        ("shadows", 0.12, 0, 1, float),
        ("saturation", 0.0, -1, 1, float),
        ("vibrance", 0.03, -1, 1, float),
        ("gap-seconds", 5.0, 0, 86400, float),
    ]:
        p.add_argument(
            "--" + flag, type=bounded(lo, hi, kind), default=default, help=f"range {lo}..{hi}"
        )
    try:
        defaults = {}
        if config.config:
            data = json.loads(config.config.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                p.error("config must be a JSON object")
            actions = {a.dest: a for a in p._actions if a.dest not in ("help", "config")}
            for key, value in data.items():
                dest = key.replace("-", "_")
                if dest not in actions:
                    p.error(f"unknown setting {key}")
                action = actions[dest]
                if isinstance(action, argparse.BooleanOptionalAction):
                    if not isinstance(value, bool):
                        p.error(f"{key} requires a boolean")
                else:
                    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                        p.error(f"invalid setting {key}")
                    value = (action.type or str)(str(value))
                    if action.choices and value not in action.choices:
                        p.error(f"invalid setting {key}")
                defaults[dest] = value
        p.set_defaults(**defaults)
        opts = p.parse_args(argv)
        opts.input, opts.output = opts.input.resolve(), opts.output.resolve()
        if opts.input == opts.output or opts.output in opts.input.parents:
            p.error("input cannot be the output directory or inside it")
        if opts.vignette_correction or opts.distortion_correction:
            if not opts.lens_profile:
                p.error("lens corrections require --lens-profile")
            profile = json.loads(opts.lens_profile.read_text(encoding="utf-8"))
            for name in ("vignette", "distortion"):
                if getattr(opts, name + "_correction"):
                    pair = profile[name]
                    if (
                        not isinstance(pair, list)
                        or len(pair) != 2
                        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair)
                    ):
                        p.error(f"{name} requires two finite coefficients")
            opts.lens_profile = profile
        return opts
    except (ValueError, OSError, KeyError, TypeError, argparse.ArgumentTypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(run(options()))
