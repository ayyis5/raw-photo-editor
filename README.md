# raw-photo-editor

[raw2jpeg](raw2jpeg/README.md) converts Sony ARW and other supported RAW
files into sRGB JPEGs with masked automatic adjustments.

Install Python 3.10+ and ExifTool for metadata transfer, then run from the repository root.

```sh
cd raw2jpeg
python -m pip install -r requirements.txt
# Copy RAW files into input/
python raw2jpeg.py
```

JPEGs, run logs and CSV reports appear in `raw2jpeg/output/`.
See the [full guide](raw2jpeg/README.md) for safety limits, batch settings and tests.
