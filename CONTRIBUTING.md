# Contributing

Bug reports and pull requests are welcome.

- **Run the tests** before opening a pull request:
  `pip install -r requirements-dev.txt` and then `python -m pytest`. Add a
  test for any change in behaviour. Tests must use synthetic images and a
  temporary output folder (see the existing `app_env` and `tmp_path` fixtures),
  never real acquisitions.
- **Every file write goes through the write guard.** Writes use
  `plaque_reviewer/app/services/storage.py`, and every target path passes
  `settings.assert_write_allowed` first, which refuses anything outside the
  output folder or inside an image folder. Do not add a write that bypasses it.
- **No raw data in the repository.** Do not commit microscopy images, real
  cohort tables, filled-in mouse inventories or anything from `output/`. The
  `.gitignore` excludes `data/`, `output/` and `*.tif`; keep it that way.
- **Parameters live in `plaque_reviewer/config.py`**, with a comment saying
  what each one does. Changing a detector default changes results; say so in
  the pull request and in `CHANGELOG.md`.
- Keep the code compatible with the Python versions listed in the README.
