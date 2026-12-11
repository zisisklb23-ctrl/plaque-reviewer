# Plaque Reviewer

Plaque Reviewer is a local web application for checking and correcting
automated detection of Thioflavin-S (ThS) stained amyloid plaques in
dual-channel multiphoton images, one field of view at a time.

Each field is a pair of images of the same section: a 520 nm channel (ThS) and
a 580 nm channel (tissue autofluorescence). The app runs the detector on the
pair, shows the resulting plaque mask over the image, and lets you erase,
add or remove regions until the mask is right. Every save is kept as a
numbered version, exports go to a results table, and a Cohort page shows
burden against detector sensitivity for every field at once.

The problem it addresses: an automated plaque count is only as good as the
masks behind it, and checking masks one by one in a general-purpose image
editor leaves no record of what was changed. Here the automated mask, every
correction and every exported number stay linked, and raw images are never
written.

![Review page](docs/screenshots/review.png)

![Cohort page](docs/screenshots/cohort.png)

Both screenshots show computer-generated phantom images, not microscopy data.

## What it is not

- It is a research tool. It is not validated for diagnostic or clinical use.
- It was built for one study's acquisition settings: dual-channel multiphoton
  images at 520 nm and 580 nm, 1024 x 1024 pixels, 40x objective, with a
  detector pedestal near half scale. The detector parameters in
  `plaque_reviewer/config.py` were chosen for those images. Other microscopes,
  stains or magnifications need their own calibration before the numbers mean
  anything.
- It is a single-user application that runs on your own computer. It is not a
  server for a group, and it has no user accounts.

## Requirements

- Python 3.9, 3.10 and 3.12: the versions the test suite and the steps below
  have been run on, on macOS. The included GitHub workflow runs the tests on
  Linux. Windows has not been tested.
- The packages in `requirements.txt`, pinned to exact versions. Results were
  validated on scikit-image 0.24.0; newer releases can change
  which small objects are kept, so keep the pin unless you re-validate.
- A current desktop browser. An iPad works in network mode (see below).

## Install

Download or clone this repository, then, in its folder (use one of the Python
versions above in place of `python3`):

```sh
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

All commands below are run from the repository folder.

## Quick start with the synthetic phantoms

The repository holds no microscopy data. To try the app, generate two
synthetic known-answer phantoms. Each is a 520/580 image pair with a known
number of circular "plaques" of known area, and a `ground_truth.json` file
beside it with the true plaque count, plaque area, tissue area and burden.

```sh
venv/bin/python -m plaque_reviewer.tools.make_validation_phantom
venv/bin/python -m plaque_reviewer.tools.make_validation_phantom --frame-filling
venv/bin/python -m plaque_reviewer.app
```

The last command starts the app on http://127.0.0.1:8000 and opens it in your
browser (`--port N` for another port, `--no-browser` to skip the browser; only
one copy runs per output folder). The phantoms are listed as phantoms (not as
cohort fields). Open one and compare the metric cards with the ground truth in
`plaque_reviewer/output/validation_phantom/` (`ground_truth.json` for the
default phantom, `ground_truth_frame_filling.json` for the other).

The default phantom has a disc of tissue inside the frame; `--frame-filling`
puts tissue over the whole frame. The two geometries are there because the
burden error depends on which one the detector is given.

## Using your own data

### Folder layout

Put the acquisitions under `data/` at the repository root (it is ignored by
git). The app searches it recursively. The Cohort page's Recompute and the
batch tools expect the transgenic and wild-type animals in two sub-folders:

```
data/
  FAD/
    FAD1/
      FAD1Brain/
        FAD1Brain520S1.tif
        FAD1Brain520S1.json
        FAD1Brain580S1.tif
      FAD1Leye/ ...
  WT/
    WT1/ ...
```

The folders below `FAD/` and `WT/` are optional. If a folder is named after a
mouse and tissue (for example `WT2Reye`) and a file inside it names a
different mouse or tissue, the app logs an identity conflict, because a
mislabelled file would otherwise be counted as the wrong animal.

Files whose path contains `nothio`, `unstained`, `brightfield` or `nothis` are
skipped. To use folders elsewhere instead of `data/`, set
`PLAQUE_REVIEWER_DATA_DIRS`; to look at images without making them cohort data,
add their folder to `PLAQUE_REVIEWER_STAGING_DIRS` (see Configuration).

### File names

Only `.tif` files are read. Two naming forms are parsed.

Microscope shortcode: `<MouseID><Tissue><Channel><Slide>[FOV<n>].tif`, for
example `FAD3Brain520S1.tif` or `FAD3Leye580S2FOV1.tif`.

- `MouseID`: `FAD` or `WT` followed by a number.
- `Tissue`: `Brain`, `Leye` / `L-Eye` or `Reye` / `R-Eye` (case does not
  matter). A token that does not name one of these becomes `Unknown`; a bare
  `Eye` is not guessed.
- `Channel`: `520` is the ThS channel; any other three-digit value is read as
  the autofluorescence channel.
- `Slide`: `S` followed by a number. `FOV<n>` is optional and defaults to
  `FOV1`.

Standard form, at least seven underscore-separated parts:
`<Cohort>_<Date>_<MouseID>_<Sex>_<Age>_<Tissue>_<Slide>_<FOV>_<Channel>.tif`,
for example `cohort_2026-01-15_FAD3_F_8mo_Brain_S1_FOV1_ThS.tif`. `Channel` is
`ThS` or `Autofluorescence`; `FOV` defaults to `FOV1`. Sex and age are taken
from the name; the fixative comes from the mouse inventory.

A 520 file is paired with the 580 file of the same mouse, tissue, slide and
field. A field without its partner is listed but cannot be analysed.

### Pixel scale

Areas need the pixel size. For each 520 file the app looks for a JSON sidecar
with the same name (`FAD3Brain520S1.json` beside `FAD3Brain520S1.tif`) and
reads `fov_um / pixels` (field width in micrometres over the width in pixels).
If `fov_um` is missing it falls back to `step_um / pixels` and logs a warning.
If there is no readable sidecar it uses `COHORT_40X_SCALE_UM_PX` from
`config.py` (100 µm over 1024 px, about 0.098 µm/px) and logs an error, and the
batch table marks the row. Burden in percent is a pixel ratio and does not
depend on the scale; areas and plaque density do.

### Genotype

Genotype comes from the mouse ID: `FAD...` is the transgenic group and
`WT...` the wild-type group. The cohort statistics compare these two groups.
Other IDs can be reviewed but are left out of the cohort statistics.

### Mouse inventory

`mice_inventory.csv` at the repository root holds one row per animal. It ships
with the header only. The app reads four columns: `Mouse ID`, `Sex`,
`Age at Euthanasia` (a leading `~` is dropped) and `Fixative`; the other
columns are for your own records. A mouse that is not in the file, or an empty
or missing file, gives `Unknown` for these values rather than a guess.

### Excluding fields

A field that should not be analysed, for example because the acquisition is not
good enough to score, is listed in `EXCLUDED_FOVS` in
`plaque_reviewer/config.py`, keyed by the 520 file name, with a reason:

```python
EXCLUDED_FOVS = {
    "FAD1Brain520S9.tif": "acquisition quality: out of focus (operator, 2026-01-20)",
}
```

Excluded fields stay visible and labelled in the app, are not exported to the
results table and are skipped by the batch tools, which log the reason. Decide
exclusions on the image, before looking at the numbers.

## Reviewing a field

1. Pick a field in the list on the left (← and → step through them).
2. Correct the red mask: **E**rase, **A**dd, **S**elect regions to remove, or
   **L**asso an area. Undo and Redo work on whole actions.
3. **Save** (⌘S / Ctrl+S) stores the edits as a new numbered version. Every
   version is kept under History; clicking an older one makes it active again.
4. **Export** writes the saved mask, an overlay image and the field's row to
   the results table. The line under Save tells you whether the table is up to
   date with what is saved.

The sensitivity slider only *previews*. **Apply** re-detects the field from
scratch at the new cut, so it asks first if that would set aside unsaved edits
or saved corrections.

### Smoothing check

An optional view, off by default: tick **Smoothing check** in the toolbar.

The detector smooths both channels with a light Gaussian before it scores a
pixel. The check runs the same detector on the open field a second time without
that smoothing (everything else identical: detector, sensitivity, tissue mask,
minimum object size, saturation rule). An object the second run does not touch
at all is **smoothing-dependent**; every other object is **robust**.

- In Overlay and Mask, smoothing-dependent objects are tinted amber and ringed
  with a dashed circle; robust objects stay red. The ring makes them
  distinguishable without relying on colour.
- Under the metrics: the number of robust and of smoothing-dependent objects,
  the share of the detected area that lies in smoothing-dependent objects, and
  the field's burden without the smoothing.
- It follows the sensitivity on screen (a preview, an applied cut, or the cut
  the field's saved corrections were made at).

Limits:

- It describes how robust an object's detection is, **not** whether it is a
  plaque. Small real deposits can depend on the smoothing as well as spurious
  detections can.
- It always describes the detector's own, unedited objects. Once a field has
  edits, the marks still sit on the detector's objects (an erased object keeps
  its ring) and regions you added or reshaped are not classified.
- View only: it changes no mask, metric, saved correction, export or training
  example, and nothing of it is written to disk. It is computed only while
  switched on (one extra detector run per field and sensitivity, kept in
  memory), so with it off the app does exactly what it did before.

### Keyboard shortcuts

Press **?** in the app for the same list.

| Keys | Action |
|---|---|
| ← / → | Previous / next field |
| Scroll · Space-drag | Zoom · pan |
| E · A · S · L | Erase · Add · Select · Lasso |
| + / − | Brush size |
| Shift-click | Select several regions |
| Delete or Backspace | Remove the selected regions |
| Esc | Clear the selection or abandon a lasso |
| ⌘Z / Ctrl+Z | Undo |
| ⇧⌘Z / Ctrl+Y | Redo |
| ⌘S / Ctrl+S | Save the corrections as a new version |
| T | Jump to the sensitivity slider (moving it only previews; Apply re-detects) |
| ? | Show the help sheet |

Optionally, the app can train a classifier on your saved corrections
(scikit-learn, cross-validated with folds grouped by mouse). It is not offered
for a tissue where its accuracy on unseen mice is at chance.

## The Cohort page

The Cohort page shows mean burden (and plaque density) per group against the
detector cut, with exact two-sided Mann-Whitney tests on mouse means, Cliff's
delta and a Hodges-Lehmann shift at each cut. The retina value of a mouse is the
mean of its two eyes. It needs a sensitivity sweep: either press **Recompute**
on the page (it runs on every transgenic and wild-type field the app can see,
using the `FAD/` and `WT/` sub-folders of `data/` when they exist), or run the
sweep script, which always reads `data/FAD` and `data/WT` at the repository
root:

```sh
venv/bin/python -m plaque_reviewer.tools.sensitivity_sweep
```

Until one exists the page says that nothing is available. The script writes to
`plaque_reviewer/output/sensitivity_sweep/`, which is where the app looks by
default. If you have moved the app's output with `PLAQUE_REVIEWER_OUTPUT_DIR`,
point the script there too:

```sh
venv/bin/python -m plaque_reviewer.tools.sensitivity_sweep --out "$PLAQUE_REVIEWER_OUTPUT_DIR/sensitivity_sweep"
```

The batch pipeline writes one table for a whole cohort (`cohort_burden.csv`,
one row per field, with the detector settings on every row) without the app.
It writes to `plaque_reviewer/output/cohort_analysis/`, or to the folder given
with `--out`:

```sh
venv/bin/python -m plaque_reviewer.pipelines.run_cohort_analysis --target data/FAD --baseline data/WT
```

## What the app protects

- **Raw images are never written.** Every write the app makes is checked to
  land inside the output folder, after resolving links, and never inside a
  raw-data or staging folder.
- **Nothing is half-written.** Corrections, results tables, masks, overlays,
  Cohort exports and trained models are written to a temporary file and then
  swapped in, so a crash or power cut leaves the old file or the new one, never
  a broken one. (A mask, its overlay and its table row are three such files: a
  crash between them can leave the table one export behind.)
- **Saves and exports never interleave.** Every update of a correction file or
  results table holds a lock that also works across two running copies on the
  same output folder, so no saved version or table row is lost.
  `python -m plaque_reviewer.app` refuses to start a second
  copy on the same output folder (starting the server by other means,
  e.g. `uvicorn` directly, skips that check but not the lock).
- **Not covered: two windows editing the same field.** A save made on a version
  that another window has since replaced is refused only when the page sends
  the version it was editing (`base_version`); otherwise it is stacked on top
  of the newer version. Reopen the field in one window before editing it in
  another.
- **A damaged file is reported, not overwritten.** If a correction file is not
  valid JSON, or is valid JSON but not a valid record, the field is marked in
  the list, opening or saving it is refused, and the file is left as it is.
- **Only analysed fields reach the results table.** Fields excluded in
  `config.EXCLUDED_FOVS` are not exported; validation phantoms, uploaded files
  and files from `PLAQUE_REVIEWER_STAGING_DIRS` folders go to
  `non_cohort_reviewed.csv` instead, each with correction records of their own.
  Cohort rows are matched by file name, so moving the project folder never
  duplicates a field.
- **Uploads are kept apart.** Each upload gets its own folder and its own
  correction history, whatever its file name. Only single-page 2-D TIFF pairs
  of at most 64 MB each and 32 megapixels each (read from the file header before
  any pixel is decoded) are accepted.
- **Requests are bounded.** Request bodies over the limit are refused, whether
  or not they declare their length. One save may hold at most 20 sensitivity
  changes and 40,000 lasso points (10,000 per lasso), so a field never takes
  minutes to reopen; records saved before these limits replay unchanged.
- **Only this computer can use it.** Without an access token the server serves
  only connections from this computer (checked on the connection's address,
  even if the server was started on every network interface), accepts only
  local host names, and refuses write requests coming from other web sites.
  Network mode (`tools/serve_lan.py`) requires a fresh access token every run,
  keeps it out of the server log, and sends no folder paths before the token
  is given. The connection itself is plain HTTP, so use it only on a network
  you trust.
- **Trained models must be trusted files.** A model is loaded only if its
  training report records a checksum and the file still matches it. That
  catches a damaged or swapped file, not a deliberate one: a model file can run
  code when loaded, and the report sits beside it, so never put model files
  from elsewhere into the `models/` folder.

## Where outputs go

Everything goes under `plaque_reviewer/output/` (or the folder named by the
`PLAQUE_REVIEWER_OUTPUT_DIR` environment variable):

| Folder / file | Contents |
|---|---|
| `corrections/<mouse>/<tissue>/` | One JSON file per field: every saved version and its edits |
| `corrections/_uploads/`, `corrections/_staging/` | The same, for uploaded files and for staging-folder files |
| `reviewed/master_reviewed_burden.csv` | One row per exported cohort field (the statistics read this) |
| `reviewed/non_cohort_reviewed.csv` | Exported phantoms, uploads and staging-folder files |
| `reviewed/<mouse>/masks`, `overlays` | Exported mask and overlay images |
| `cohort_view/` | Cohort page recomputes and CSV exports |
| `uploads/` | Uploaded image pairs, one folder per upload |
| `reviewer.log` | What the app did, including any error details |

## Network mode (iPad)

```sh
venv/bin/python -m plaque_reviewer.tools.serve_lan
```

This serves the app on all network interfaces on port 8000 and prints two
links, one for this computer and one for another device on the same network.
Each start creates a new random access token; only the printed links (which
carry it) open the app, and the browser then keeps it in a cookie. Limits:

- The connection is plain HTTP, not encrypted. Use it only on a network you
  trust.
- The other device must be on the same network.
- The app is still meant for one person at a time.

## Configuration

Two environment variables cover most needs. The app writes every save, export,
log and recompute under its output folder, `plaque_reviewer/output/`;
`PLAQUE_REVIEWER_OUTPUT_DIR` moves it anywhere else. It reads images from
`data/`; `PLAQUE_REVIEWER_DATA_DIRS` replaces that with one or more folders of
your own. For example:

```sh
PLAQUE_REVIEWER_OUTPUT_DIR="$HOME/plaque-results" PLAQUE_REVIEWER_DATA_DIRS="$HOME/scans" venv/bin/python -m plaque_reviewer.app
```

The batch tools in the previous section do not read these variables: they use
`data/FAD`, `data/WT` and their `--out` folder.

All environment variables:

| Variable | Effect |
|---|---|
| `PLAQUE_REVIEWER_OUTPUT_DIR` | The app's output folder instead of `plaque_reviewer/output/` |
| `PLAQUE_REVIEWER_DATA_DIRS` | Image folders to use instead of `data/`, separated by `:` (`;` on Windows) |
| `PLAQUE_REVIEWER_STAGING_DIRS` | Extra read-only image folders that are never cohort data, separated the same way |
| `PLAQUE_REVIEWER_ALLOWED_HOSTS` | Extra host names the server accepts, comma-separated |
| `PLAQUE_REVIEWER_ALLOWED_CLIENTS` | Extra client addresses the server accepts, comma-separated (the test suite uses it) |
| `PLAQUE_REVIEWER_ACCESS_TOKEN` | Require this token on every request (network mode sets it for you) |

Scientific parameters (pedestal, smoothing, cuts, minimum object size, tissue
detection, detector presets, exclusions, pixel-scale fallback) are in
`plaque_reviewer/config.py`, each with a comment explaining it. The app,
the batch pipeline and the sweep all read them from there. The sensitivity
range of the review slider is in the `REVIEWER` block of the same file.

## How the detector works

ThS and tissue autofluorescence both emit into the 520 and 580 nm channels,
but ThS is comparatively far brighter at 520, so the detector scores the
relation between the two channels rather than their difference. Both channels
have the detector pedestal removed and are lightly smoothed. Tissue extent is
taken from the 580 channel by the detector noise floor, or is the whole frame
when the section fills it. A pixel is counted as plaque only when two pieces of
evidence agree: its 520 signal is elevated over its own local background, and
its 520:580 score is elevated over the field's own tissue by a number of
robust deviations (median and MAD of that field, which absorbs gain
differences between acquisitions). The default preset scores the normalised
difference (520 − 580)/(520 + 580) and lets the median and MAD vary with
distance from the frame centre. Tissue pixels where the 520 channel saturates
count as positive, near-linear objects (scan-line artifacts) and objects below
a minimum area are dropped, and burden is plaque pixels over tissue pixels.
The cut is calibrated against wild-type tissue, which carries no amyloid, so
every wild-type detection is a false positive by definition. The full
description is in the docstrings of
`plaque_reviewer/src/core/ratio_segmentation.py`.

## Tests

```sh
venv/bin/python -m pip install -r requirements-dev.txt
venv/bin/python -m pytest
```

The tests use synthetic images and temporary folders only, so they need no
microscopy data and never touch your own output folder.

## Citing

If you use Plaque Reviewer in your work, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff).

## Licence

MIT. See [`LICENSE`](LICENSE).
