"""Exercise real spawned workers, LibRaw, OpenCV and optional ExifTool."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import rawpy
from PIL import Image, JpegImagePlugin

from decode import decode
from raw2jpeg import options

ROOT = Path(__file__).resolve().parents[1]


def cli(
    cwd: Path,
    *args: object,
    script: Path = ROOT / "raw2jpeg.py",
    status: int = 0,
    no_exif: bool = False,
) -> str:
    env = os.environ.copy()
    if no_exif:
        env["PATH"] = ""
    result = subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == status, (result.stdout, result.stderr)
    return result.stdout


def report(out: Path) -> list[dict]:
    with max(out.glob("report_*.csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_default_folders(tmp_path: Path) -> None:
    project = tmp_path / "app"
    project.mkdir()
    for module in ROOT.glob("*.py"):
        shutil.copy(module, project)
    text = cli(tmp_path, script=project / "raw2jpeg.py")
    assert "No RAW files found in ./input" in text
    assert (project / "input").is_dir()
    assert report(project / "output") == []
    assert not (tmp_path / "input").exists()


def test_corrupt_resume_exclusion_and_metadata(dng: Path, tmp_path: Path) -> None:
    out = tmp_path / "result"
    out.mkdir()
    (out / "hidden.ARW").write_bytes(b"never read")
    sub = tmp_path / "nested"
    sub.mkdir()
    bad = sub / "broken.ARW"
    bad.write_bytes(b"not a raw file")
    second = sub / dng.name
    shutil.copy(dng, second)
    original = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (bad, dng, second)}
    args = ("--input", tmp_path, "--output", out, "--recursive", "--workers", 2)
    text = cli(tmp_path, *args, "--show-clipping", "--benchmark", "--batch-consistency", status=1)
    assert "seconds/image" in text
    rows = report(out)
    assert sorted(r["status"] for r in rows) == ["error", "ok", "ok"]
    assert next(r for r in rows if r["status"] == "error")["filename"] == str(
        bad.relative_to(tmp_path)
    )
    assert (out / "debug/nested/sample.jpg").is_file()
    with Image.open(out / "nested/sample.jpg") as jpg:
        assert jpg.size == (240, 320)
        assert jpg.getexif()[274] == 1 and jpg.info["icc_profile"]
        assert JpegImagePlugin.get_sampling(jpg) == 0
        if shutil.which("exiftool"):
            assert jpg.getexif()[272] == "Bayer Fixture"
            assert jpg.getexif().get_ifd(34665)[36867] == "2024:02:03 12:34:56"
    cli(tmp_path, *args, status=1)
    assert sorted(r["status"] for r in report(out)) == ["error", "skipped", "skipped"]
    assert original == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in original}


def test_collision_and_no_exiftool(dng: Path, tmp_path: Path) -> None:
    out = tmp_path / "dest"
    args = ("--input", tmp_path, "--output", out, "--fast")
    cli(tmp_path, *args, no_exif=True)
    assert "ExifTool unavailable" in next(out.glob("*.log")).read_text()
    first = out / "sample.jpg"
    with Image.open(first) as img:
        assert img.size == (120, 160) and img.info["icc_profile"]
        assert img.getexif()[274] == 1
    shutil.copy(dng, dng.with_suffix(".ARW"))
    cli(tmp_path, *args, "--resize", 80)
    assert {r["status"] for r in report(out)} == {"skipped", "ok"}
    with Image.open(out / "sample_2.jpg") as img:
        assert img.size == (60, 80)
    cli(tmp_path, *args, "--overwrite", "--resize", 100)
    with Image.open(first) as img:
        assert img.size == (75, 100)


def test_config_and_profile(tmp_path: Path, dng: Path) -> None:
    config = tmp_path / "options.json"
    config.write_text(json.dumps({"quality": 90, "wb-mode": "auto", "recursive": True}))
    opt = options(["--config", str(config), "--quality", "95", "--no-recursive"])
    assert opt.quality == 95 and opt.wb_mode == "auto" and not opt.recursive
    profile = tmp_path / "profile.json"
    profile.write_text('{"distortion":[-0.05,0.01],"vignette":[0.12,0.01]}')
    cli(
        tmp_path,
        "--input",
        tmp_path,
        "--output",
        tmp_path / "out",
        "--config",
        config,
        "--distortion-correction",
        "--vignette-correction",
        "--lens-profile",
        profile,
    )
    frame = decode(dng)
    assert frame.white == 4095 and frame.black[0] == 64
    assert frame.rgb.shape == (320, 240, 3) and min(frame.as_shot[:3]) > 0


def test_real_arw(tmp_path: Path) -> None:
    source = next((p for p in (ROOT / "tests/data").iterdir() if p.suffix.lower() == ".arw"), None)
    if not source:
        pytest.skip("Place a real Sony ARW in tests/data")
    with rawpy.imread(str(source)) as raw:
        size = raw.sizes
        expected = (size.width, size.height) if size.flip in (5, 6) else (size.height, size.width)
    frame = decode(source)
    assert frame.rgb.shape == (*expected, 3)
    assert min(frame.as_shot[:3]) > 0
    del frame
    if not shutil.which("exiftool"):
        pytest.skip("Metadata check requires ExifTool")
    rawdir = tmp_path / "raw"
    rawdir.mkdir()
    shutil.copy(source, rawdir)
    cli(tmp_path, "--input", rawdir, "--output", tmp_path / "jpg")
    dest = tmp_path / "jpg" / source.with_suffix(".jpg").name
    records = json.loads(
        subprocess.check_output(["exiftool", "-j", "-Model", "-DateTimeOriginal", source, dest])
    )
    assert records[0]["Model"] == records[1]["Model"]
    assert records[0]["DateTimeOriginal"] == records[1]["DateTimeOriginal"]


def test_timestamp_smoothing_respects_gap_and_fallback(tmp_path: Path, monkeypatch) -> None:
    import batch
    from wb_estimation import Estimate

    jobs = [batch.Job(tmp_path / f"{i}.DNG", tmp_path / f"{i}.jpg") for i in range(5)]
    stamps = {
        str(j.source): f"2025:01:01 11:11:{sec:02d}"
        for j, sec in zip(jobs, (1, 3, 4, 20, 22), strict=True)
    }
    estimates = [
        Estimate(0.1, 0.03, 1.0, False),
        Estimate(0.0, 0.01, 1.0, False),
        Estimate(),
        Estimate(-0.01, 0, 0.8, False),
        Estimate(-0.01, 0, 0.8, False),
    ]
    monkeypatch.setattr(batch, "capture_dates", lambda paths, tool: stamps)
    monkeypatch.setattr(
        batch,
        "parallel",
        lambda items, opts, preview: [
            (j, {"wb": w}) for j, w in zip(items, estimates, strict=True)
        ],
    )
    opts = options(["--batch-consistency"])
    opts.tool = "exiftool"
    batch.consistency(jobs, opts)
    assert jobs[0].wb.temperature == pytest.approx(0.05)
    assert jobs[1].wb.tint == pytest.approx(0.02)
    assert jobs[2].wb.fallback
    assert jobs[3].wb.temperature == pytest.approx(-0.01)
