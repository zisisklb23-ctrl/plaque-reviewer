# Changelog

## 2.2.0

- **Smoothing check** on the Review page (toolbar, off by default, view only):
  marks the detector's objects that the same detector without its
  pre-smoothing does not touch, and shows how many objects are robust or
  smoothing-dependent, the share of the detected area in smoothing-dependent
  objects and the burden without the smoothing. It describes how robust a
  detection is, not whether an object is a plaque, and changes no detection,
  metric, export, correction or training data.

## 2.1.0

First public release.

### Data safety
- Saves, exports, flags and reverts are locked per file, so two tabs or two
  running copies cannot lose a save while reporting success.
- Every file is written atomically (temporary file, then swap), so the results
  table can never be caught empty or left half-written.
- A damaged correction file is listed and reported instead of emptying the
  field list, and it is never overwritten.
- Uploads get their own folder and correction history, so an upload named like
  a cohort field cannot load or change that field's corrections.

### Correct numbers
- Fields excluded from the analysis are not exported; phantoms and uploads go
  to a separate `non_cohort_reviewed.csv`.
- Exported rows are matched by file name, so moving the project folder does
  not duplicate rows.
- A brush stroke dragged past the image edge saves exactly what is shown.
- Edits are limited to tissue, so burden can never exceed 100%.
- Malformed or oversized edits are refused with a clear message.

### Security
- Only local host names are accepted, and write requests from other web sites
  are refused (cross-site uploads, DNS rebinding).
- Uploads must be a real 2-D TIFF pair, at most 64 MB each.
- Network mode (`tools/serve_lan.py`) requires a fresh access token.
- Model files are loaded only if their checksum matches.
- The write guard resolves symbolic links.
- Content-Security-Policy and standard security headers.

### Usability
- One number format everywhere (17.6020%, 1,760), whatever the browser
  language.
- History marks the exported version, and the Review panel says when the
  results table is out of date.
- Apply warns when saved corrections would be set aside.
- Progress counts the analysed fields; excluded fields, phantoms and uploads
  are labelled.
- The optional model is not offered where its accuracy is at chance.
- Help sheet (**?**), app icon, version label, clearer error messages, the
  unsaved state in the window title, keyboard access to the field list and
  History, and text colours that meet WCAG AA contrast.
- Recompute does not flood the console with warnings, and its worker
  processes stop with the server.
