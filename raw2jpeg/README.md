# raw2jpeg

Batch-convert camera RAWs to sRGB JPEGs on Python 3.10+. Sony ARW is the
primary format. CR2, CR3, NEF, DNG, RAF and ORF use the same path and depend on
the installed LibRaw build and exact camera/compression. File extensions are
case-insensitive.

## Install

From this directory, create a virtual environment and install dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` in Command Prompt.
Install [ExifTool](https://exiftool.org/) on PATH to copy capture metadata
and group frames by time. On Debian/Ubuntu use
`sudo apt install libimage-exiftool-perl`, or on macOS use
`brew install exiftool`. Verify with `exiftool -ver`. Without it, the run log
records a warning and conversion proceeds with sRGB ICC and normal orientation.
Pillow supplies the ICC and EXIF headers. OpenCV encodes the JPEG.
Use a recent rawpy wheel with LibRaw 0.21 or newer. Startup logs the Sony
ZV-E10 camera-list check, including a warning when support cannot be confirmed.

## Quick start

1. Copy your ARW files into `input/`.
2. Run `python raw2jpeg.py`.
3. Find the JPEGs in `output/`.

Default paths are next to the script, even when launched from another
directory. Missing folders are created. Explicit paths resolve from the
working directory. The tool reads originals in place, skips symlinks and
prunes the selected output tree. Use distinct input and output folders.

```sh
python raw2jpeg.py --recursive --workers 4 --wb-mode hybrid --quality 95
python raw2jpeg.py --input /photos --output /exports --recursive --batch-consistency --gap-seconds 4
python raw2jpeg.py --fast --resize 1600 --output previews --benchmark --show-clipping
python raw2jpeg.py --wb-mode camera --no-exposure-auto --highlights 0 --shadows 0 --vibrance 0
python raw2jpeg.py --wb-strength 0.65 --max-wb-shift 750 --hue-mask 330,30 --vibrance 0.1
python raw2jpeg.py --help
```

### Runs and recovery

- `--recursive` mirrors subfolders. `DSC00123.ARW` becomes
  `DSC00123.jpg`. Collisions get `_2`, `_3`, etc. Keep the hidden
  `.raw2jpeg.sqlite3` in output. It records absolute source paths and
  relative JPEG assignments, so adding files preserves earlier suffixes.
  A relocated source is a new identity. The database contains local paths.
- Existing JPEGs are skipped even if settings changed. Use a separate output
  folder for previews or `--overwrite` to regenerate. JPEGs are staged on
  the destination filesystem. Filesystems without hard links use an exclusive
  copy for new files, so inspect interrupted copies before resuming.
- Each run creates a timestamped CSV and log in output. CSV columns include
  source, destination, status, applied WB shift in equivalent kelvin, log tint,
  confidence, fallback, high/low percentages, processing seconds and messages.
  Camera mode reports confidence 1 and zero shift by convention. A fallback
  has status `ok` and message `low-confidence`. File errors are recorded
  individually. The command finishes the batch and returns 1 for any file
  failures, 0 for success or empty input, and 2 for invalid options.
- `--benchmark` reports elapsed batch time divided by successfully written
  JPEGs, including worker startup and any consistency pass. The progress bar
  counts files pending conversion. The default worker count uses CPU and
  available RAM, accounting for cgroup v2 limits when available. It reserves
  35% of available memory, budgets 2 GiB per worker and caps concurrency at
  eight. Use `--workers 1` for very large images or limited RAM. Explicit
  worker counts override the estimate.
- Spawned workers load files locally. Normal processing reuses the full
  float32 RGB frame and runs pointwise operations in 512 × 768 tiles. Lens
  remapping requires a second frame. Debug mode retains an extra 8-bit frame.

## Processing and controls

**Decode.** LibRaw demosaics the sensor data into 16-bit linear sRGB, using
its file and camera calibration for black/white levels, color transform,
as-shot multipliers and orientation. It uses daylight WB with a warning if
as-shot multipliers are missing. No preview, creative style, log transform
or automatic brightening is applied. Choose `--demosaic ahd` (default),
`dht`, `aahd`, `dcb`, `ppg`, `vng` or `linear`. `--fast` requests
LibRaw half-size processing, which can bypass normal demosaicing.

**White balance.** After camera WB, the tool takes a spatial sample of
linear RGB. It rejects dark, near-clipped and saturated pixels, plus strong
skin-like pixels when protection is enabled. Three means use all eligible
pixels, near-neutral chromaticities (each channel within 21% of pixel mean),
and the top 3% by Rec. 709 luminance including ties. Each mean yields a red/blue
log gain ratio and an independent green/magenta log gain.

Support for each estimator saturates at 50%, 10% and 2% of the sample,
respectively, with at least 32 pixels for full support. Relative weights
are 1, 2 and 1 times support. Pairwise Gaussian agreement in both axes
reduces each weight. The sum of adjusted weights divided by four gives
confidence before color-dominance and plausibility checks. Too few valid
pixels, dominant saturated hues, or confidence below 0.52 retain camera WB.
The score is a heuristic. A uniform pale colored subject can look identical
to a cast on a gray target.

- `--wb-mode hybrid` scales the residual correction by confidence.
  `auto` uses the full accepted estimate. Both retain fallback and clamps.
  `camera` suppresses residual WB. `--wb-strength` scales correction from
  0 to 1 (default 1). WB fades at the noise floor and near clipping.
- `--max-wb-shift` defaults to ±1500 K equivalent. The as-shot/daylight
  red-to-blue multiplier ratio anchors a Planckian-locus approximation
  around 6504 K. The CSV shift is a relative estimate, not calibrated CCT.
  Positive shift increases red relative to blue. Positive tint increases
  green. Log tint is limited to ±0.16 and scales down with limits below
  1500 K. Zero disables both. Try 500–750 K and strength 0.5–0.7 for
  archives with colored stage lights. Check representative frames before
  increasing limits. A single global illuminant estimate cannot fully
  neutralize mixed lighting. For critical work verify against a gray card
  or color chart under the actual light.
- `--batch-consistency` adds a half-size WB pass for groups of pending
  photos sorted by EXIF DateTimeOriginal. A gap greater than
  `--gap-seconds` (default 5) starts another group. Up to two nearby frames
  on each side contribute confidence-weighted estimates when their WB
  distance is under 0.15. Low-confidence results retain their fallback.
  Frames lacking timestamps use normal per-image processing.

**Tone and color.** Smooth luminance masks separate shadows, mids and
highlights. Automatic exposure targets linear 0.18 with a half-stop cap on
midtones. Use `--no-exposure-auto` to turn it off. `--highlights` (0.15)
and `--shadows` (0.12) range from 0 to 1. `--saturation` (0) and
`--vibrance` (0.03) are relative changes from −1 to 1. Vibrance favors less
saturated colors. `--hue-mask H_MIN,H_MAX` limits these two controls to a
linear RGB HSV hue range in degrees with an 8° feather and wrap through red.
Skin protection attenuates tone and chroma changes by default. Use
`--no-protect-skin` to disable it.

**Output.** A soft toe and shoulder limit extremes without per-channel
hard cutoffs. Fully clipped sensor detail cannot be recovered. Reported
percentages and `--show-clipping` overlays refer to linear RGB after any lens
correction and before residual WB and tone, rather than measured sensor
saturation. Red marks any channel ≥0.999, blue marks all channels ≤0.002.
Overlays go to `output/debug/` at decode resolution. `--resize N` downsizes
the final long edge in linear space before the piecewise sRGB curve.
JPEG quality defaults to 92 with 4:4:4 where supported. ExifTool copies
selected EXIF capture, lens, exposure and attribution tags. Previews, maker
notes, GPS, old dimensions and embedded RAW profiles are omitted. Orientation
is reset to 1.

**Optional lens corrections.** Provide a calibrated `--lens-profile lens.json`
for the lens, zoom, aperture and crop in use. Both switches default off.
The JSON shape below gives an identity transform. Replace the coefficients
with measured values for your setup.

```json
{"distortion": [0.0, 0.0], "vignette": [0.0, 0.0]}
```

`--distortion-correction` maps output radius r to input radius
r(1 + k1 r² + k2 r⁴) with bilinear sampling and replicated edges.
`--vignette-correction` multiplies linear RGB by 1 + a r² + b r⁴ at the
source radius. Coordinates use the image center and radius 1 at the corners.
One profile applies to the run. Separate batches by optical setup.

## Configuration and tests

`python raw2jpeg.py --config settings.json --quality 95` reads a JSON
object with CLI keys (hyphens or underscores). CLI flags take precedence.
Use JSON booleans and a comma-separated string for hue.

```json
{"recursive": true, "quality": 92, "wb_mode": "hybrid", "max_wb_shift": 1000,
 "exposure_auto": true, "protect_skin": true, "workers": 2}
```

Run `python -m pytest -q` here. The suite creates a temporary Bayer DNG
and tests actual decoding, orientation, exports and batch failure handling.
Place an unmodified Sony ARW with capture date and model in `tests/data/`
to exercise the optional camera test. Install ExifTool to verify metadata.
The project ignores input, output and test photos in Git.
