"""Parent-owned discovery, naming, reporting and bounded process scheduling."""

import csv
import logging
import multiprocessing as mp
import os
import shutil
import sqlite3
import subprocess
import time
from argparse import Namespace
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
from tqdm import tqdm

from decode import check_camera, decode
from io_export import capture_dates, save_jpeg
from pipeline import render
from wb_estimation import Estimate, estimate

logger = logging.getLogger(__name__)

FORMATS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf"}
FIELDS = (
    "filename",
    "output",
    "status",
    "wb_shift_k",
    "tint",
    "confidence",
    "fallback",
    "highlights_pct",
    "shadows_pct",
    "seconds",
    "message",
)


def default_workers() -> int:
    """Budget 2 GiB per 24 MP worker with a 35% reserve, respecting cgroup v2."""
    free = psutil.virtual_memory().available
    cpu = os.cpu_count() or 1
    try:
        cpu = min(cpu, len(psutil.Process().cpu_affinity()))
    except (AttributeError, psutil.Error):
        pass
    root = Path("/sys/fs/cgroup")
    try:
        limit = int((root / "memory.max").read_text())
        free = min(free, limit - int((root / "memory.current").read_text()))
    except (OSError, ValueError):
        pass
    try:
        quota, period = (root / "cpu.max").read_text().split()
        cpu = min(cpu, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return max(1, min(cpu, int(0.65 * free / (2 * 1024**3)), 8))


def discover(base: Path, output: Path, recursive: bool) -> list[Path]:
    """Prune the actual output tree and ignore symlinked files and folders."""
    found = []
    if base == output or output in base.parents:
        return found
    for folder, dirs, files in os.walk(base, onerror=lambda e: logger.error("%s", e)):
        root = Path(folder)
        dirs[:] = [
            d for d in dirs if recursive and root / d != output and not (root / d).is_symlink()
        ]
        found.extend(
            root / f
            for f in files
            if Path(f).suffix.lower() in FORMATS and not (root / f).is_symlink()
        )
    return sorted(found)


@dataclass
class Job:
    source: Path
    dest: Path
    wb: Estimate | None = None
    pre_seconds: float = 0.0


def jobs(files: list[Path], opts: Namespace) -> list[Job]:
    """Persist assignments to keep collision suffixes stable across resumption."""
    result = []
    db = opts.output / ".raw2jpeg.sqlite3"
    if db.is_symlink():
        raise ValueError("Refusing symlinked output database")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS names (source TEXT PRIMARY KEY, dest TEXT UNIQUE)")
        names = dict(conn.execute("SELECT source, dest FROM names"))
        used = {name.casefold() for name in names.values()}
        used.update(str(Path("debug") / name).casefold() for name in names.values())
        for path in files:
            rel = path.relative_to(opts.input)
            key = str(path)
            if key not in names:
                candidate = rel.with_suffix(".jpg")
                suffix = 2
                while (
                    str(candidate).casefold() in used
                    or str(Path("debug") / candidate).casefold() in used
                ):
                    candidate = rel.with_name(f"{rel.stem}_{suffix}.jpg")
                    suffix += 1
                names[key] = str(candidate)
                used.add(names[key].casefold())
                used.add(str(Path("debug") / candidate).casefold())
                conn.execute("INSERT INTO names VALUES (?,?)", (key, names[key]))
            result.append(Job(path, opts.output / names[key]))
    return result


def process(job: Job, opts: Namespace, preview: bool) -> dict:
    """Workers pass paths and measurements only, never full frames."""
    start = time.monotonic()
    try:
        cv2.setNumThreads(1)
        frame = decode(job.source, opts.demosaic, preview or opts.fast)
        wb = job.wb
        if opts.wb_mode == "camera":
            wb = Estimate(confidence=1.0, fallback=False)
        elif wb is None:
            wb = estimate(frame.rgb, opts.protect_skin)
        if preview:
            return {"wb": wb, "seconds": time.monotonic() - start}
        rgb, debug, stats = render(frame, wb, opts)
        notes = []
        if not frame.as_shot or min(frame.as_shot[:3]) <= 0:
            notes.append("Missing as-shot WB, using LibRaw daylight baseline")
        if wb.fallback:
            notes.append("low-confidence")
        if debug is not None:
            overlay = opts.output / "debug" / job.dest.relative_to(opts.output)
            if overlay.resolve() != overlay:
                raise ValueError("Unsafe debug path")
            if not overlay.exists() or opts.overwrite:
                save_jpeg(overlay, debug, opts.quality, overwrite=opts.overwrite)
            else:
                notes.append("Existing overlay retained")
        warning = save_jpeg(job.dest, rgb, opts.quality, job.source, opts.tool, opts.overwrite)
        if warning:
            notes.append(warning)
        record = dict(status="ok", message=" | ".join(notes), **stats)
    except Exception as exc:  # noqa: BLE001 - isolate codec failures per image
        record = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    record["seconds"] = round(time.monotonic() - start + job.pre_seconds, 4)
    return record


def parallel(
    items: list[Job], opts: Namespace, preview: bool = False
) -> Iterator[tuple[Job, dict]]:
    """Limit outstanding tasks. Isolate retries if a native decoder kills a worker."""
    if not items:
        return
    count = min(opts.workers, len(items))
    ctx = mp.get_context("spawn")
    pending = {job.source: job for job in items}
    try:
        with ProcessPoolExecutor(count, mp_context=ctx) as pool:
            for start in range(0, len(items), count * 4):
                block = items[start : start + count * 4]
                futures = {pool.submit(process, job, opts, preview): job for job in block}
                for future in as_completed(futures):
                    job = futures[future]
                    record = future.result()
                    del pending[job.source]
                    yield job, record
    except BrokenProcessPool:
        logger.exception("Worker exited unexpectedly. Retrying remaining files in isolation")
        for job in pending.values():
            try:
                with ProcessPoolExecutor(1, mp_context=ctx) as pool:
                    yield job, pool.submit(process, job, opts, preview).result()
            except BrokenProcessPool:
                yield job, {"status": "error", "message": "Native worker crashed"}


def consistency(items: list[Job], opts: Namespace) -> None:
    """Smooth high-confidence WB in timestamp order with a five-frame window."""
    if not opts.tool or opts.wb_mode == "camera" or len(items) < 2:
        return
    dated = []
    for start in range(0, len(items), 64):
        chunk = items[start : start + 64]
        try:
            stamps = capture_dates([j.source for j in chunk], opts.tool)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            logger.warning("Timestamp extraction failed: %s", exc)
            continue
        for job in chunk:
            try:
                stamp = datetime.strptime(stamps[str(job.source)], "%Y:%m:%d %H:%M:%S")
                dated.append((stamp, job))
            except (KeyError, ValueError):
                logger.warning("No usable capture time for %s", job.source)
    dated.sort(key=lambda pair: pair[0])
    groups = []
    previous = None
    for stamp, job in dated:
        if previous is None or (stamp - previous).total_seconds() > opts.gap_seconds:
            groups.append([])
        groups[-1].append(job)
        previous = stamp
    sequences = [group for group in groups if len(group) > 1]
    previews = [j for group in sequences for j in group]
    for job, row in tqdm(parallel(previews, opts, True), total=len(previews), desc="WB"):
        job.wb = row.get("wb")
        job.pre_seconds = row.get("seconds", 0.0)
        if job.wb is None:
            logger.warning("Preview failed %s: %s", job.source, row["message"])
    for group in sequences:
        original = [job.wb for job in group]
        for i, job in enumerate(group):
            current = original[i]
            if current is None or current.fallback:
                continue
            neighbors = [
                w
                for w in original[max(0, i - 2) : i + 3]
                if w
                and not w.fallback
                and np.hypot(w.temperature - current.temperature, w.tint - current.tint) < 0.15
            ]
            axes = np.average(
                [(w.temperature, w.tint) for w in neighbors],
                weights=[w.confidence for w in neighbors],
                axis=0,
            )
            job.wb = Estimate(*axes, current.confidence, False)


def run(opts: Namespace) -> int:
    """Run an archive conversion, returning nonzero after any file errors."""
    opts.input.mkdir(parents=True, exist_ok=True)
    opts.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    logging.basicConfig(
        filename=opts.output / f"run_{stamp}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    check_camera()
    opts.workers = opts.workers or default_workers()
    opts.tool = shutil.which("exiftool")
    if not opts.tool:
        logger.warning("ExifTool unavailable. Metadata copying and WB grouping disabled.")
    files = discover(opts.input, opts.output, opts.recursive)
    report = opts.output / f"report_{stamp}.csv"
    start = time.monotonic()
    failures = successes = 0
    with report.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        if not files:
            label = (
                "./input" if opts.input == Path(__file__).resolve().parent / "input" else opts.input
            )
            print(f"No RAW files found in {label}")
            logger.info("No RAW files found in %s", opts.input)
            return 0

        def record(job: Job, row: dict) -> None:
            nonlocal failures, successes
            status = row["status"]
            failures += status == "error"
            successes += status == "ok"
            writer.writerow(
                dict(
                    filename=str(job.source.relative_to(opts.input)),
                    output=str(job.dest.relative_to(opts.output)),
                    **row,
                )
            )
            stream.flush()
            level = (
                logging.ERROR
                if status == "error"
                else (logging.WARNING if row.get("message") else logging.INFO)
            )
            logger.log(level, "%s %s %s", job.source, status, row.get("message", ""))

        todo = []
        for job in jobs(files, opts):
            try:
                unsafe = (
                    not job.dest.is_relative_to(opts.output)
                    or job.dest.resolve() != job.dest
                    or job.dest.suffix != ".jpg"
                )
            except (RuntimeError, OSError):
                unsafe = True
            if unsafe:
                record(job, {"status": "error", "message": "Unsafe output path"})
            elif job.dest.exists() and not opts.overwrite:
                record(job, {"status": "skipped", "seconds": 0})
            else:
                todo.append(job)
        if opts.batch_consistency:
            consistency(todo, opts)
        for job, row in tqdm(parallel(todo, opts), total=len(todo), unit="image"):
            record(job, row)
    elapsed = time.monotonic() - start
    print(
        f"{successes} converted, {len(files) - successes - failures} skipped, {failures} failed. {report}"
    )
    if opts.benchmark and successes:
        print(f"{elapsed / successes:.3f} seconds/image (wall time, {successes} JPEGs)")
    return int(failures > 0)
