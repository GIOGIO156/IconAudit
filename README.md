# IconAudit

IconAudit is a local Windows desktop tool for reviewing PNG and SVG icon assets against a consistent visual standard.

It focuses on two jobs:

- audit an icon's framing, centering, transparency, and size
- export targeted fixes without mixing different operations together

## Core Workflow

IconAudit keeps the main operations separate so users can choose the exact output they need:

- `Analyze`: inspect the icon and calculate bounding box, canvas center, geometry center, visual center, occupancy, score, and suggestions
- `Crop to Subject`: crop the original image to the detected subject bounding box, with optional padding
- `Fit to Target Canvas`: scale the full source image proportionally into a target canvas size
- `Remove Background`: turn detected background pixels transparent without changing the canvas size
- `Split Selected`: split a transparent sprite sheet into separate PNG files by connected components

These actions are independent by design:

- crop does not remove background
- fit does not crop
- remove background does not fit
- analysis does not modify exported pixels

## Detection Model

IconAudit uses one shared subject-detection path for analysis and export tools:

- transparent PNGs use the alpha channel directly
- opaque PNGs infer the background from border colors
- small isolated border noise is filtered so it does not pull the detected bounding box into empty corners

This shared detection model keeps analysis overlays and export behavior aligned.

## Analysis Metrics

For each supported image, IconAudit reports:

- canvas size
- transparency ratio
- edge transparency state
- subject bounding box
- geometry center offset from canvas center
- visual center offset from canvas center
- occupancy ratio
- batch occupancy outliers
- overall score and grade

The preview overlays show:

- bounding box
- canvas center
- geometry center
- visual center

## Export Behavior

### Crop to Subject

- Uses the detected subject bounding box
- Applies optional crop padding
- Crops the original source pixels
- Keeps existing background pixels intact
- Saves PNG output as `{name}_crop.png`

### Fit to Target Canvas

- Uses the full source image
- Preserves aspect ratio
- Centers the result on a transparent target canvas
- Saves PNG output as `{name}_fit.png`

### Remove Background

- Detects foreground pixels
- Makes detected background pixels transparent
- Keeps the original canvas size
- Saves PNG output as `{name}_bg_removed.png`

### Split Selected

- Works on transparent or already-separated foreground regions
- Bridges small internal gaps before connected-component splitting
- Supports optional per-part fit to a target canvas in the batch export helper

## Interface Overview

- Left panel: file list, multi-select, filter, select all, remove
- Center panel: preview with analysis overlays
- Right panel: export settings, analysis details, action buttons
- Top toolbar: add files, add folder, analyze selected, analyze all, export CSV

## Supported Formats

- `.png`
- `.svg`

SVG files are rendered to RGBA before analysis and export.

## Local Development

### Requirements

- Python 3.10 or newer

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the desktop app:

```bash
python run.py
```

## Tests

Run the regression suite:

```bash
python -m unittest discover -s tests
```

The test suite covers:

- transparency and centering checks
- background inference for opaque icons
- crop behavior on transparent and opaque assets
- fit behavior on full-source canvases
- background removal
- split exports and bridge behavior

## Packaging

Build the Windows executable:

```bash
python tools/build_exe.py
```

This creates:

```text
dist/IconAudit.exe
```

## Project Structure

- [iconaudit/app.py](/D:/IconAudit/iconaudit/app.py): main desktop UI
- [iconaudit/analysis.py](/D:/IconAudit/iconaudit/analysis.py): analysis and export logic
- [tests/test_regression.py](/D:/IconAudit/tests/test_regression.py): regression tests
- [sample_assets/README.md](/D:/IconAudit/sample_assets/README.md): sample asset notes

## Design Intent

The product is intentionally conservative about automatic edits.

Instead of bundling multiple image operations into one button, IconAudit keeps each tool narrow and predictable so users can decide whether they want:

- only a tighter crop
- only a transparent background
- only a target canvas fit
- only analysis and scoring
