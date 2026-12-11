"""Defaults of a fresh clone: no image data, a header-only mouse inventory.

The app must behave sensibly with nothing filled in: unknown animal metadata is
reported as Unknown (never guessed), and the raw-image folder is ``data/`` at the
repository root.
"""

from __future__ import annotations

import csv
import os

import pytest

from plaque_reviewer import config
from plaque_reviewer.app import settings
from plaque_reviewer.src.utils import naming

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HEADER = ["Mouse ID", "Genotype", "Strain", "Sex", "DOB", "Age at Euthanasia", "Euthanasia Date",
          "Fixative", "Sliced Status", "Slides Generated", "Stained Status", "Imaged Status", "Notes"]
READ_COLUMNS = {"Mouse ID", "Sex", "Age at Euthanasia", "Fixative"}


@pytest.fixture()
def inventory(tmp_path, monkeypatch):
    """Point the parser at a temporary inventory holding ``rows``."""
    def use(rows):
        path = tmp_path / "mice_inventory.csv"
        with open(path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(HEADER)
            writer.writerows(rows)
        monkeypatch.setattr(naming, "MOUSE_INVENTORY_PATH", str(path))
        monkeypatch.setattr(naming, "_INVENTORY_CACHE", None)
        return path
    yield use
    naming._INVENTORY_CACHE = None


def test_inventory_lives_at_the_repository_root_with_the_columns_the_parser_reads():
    assert os.path.abspath(config.MOUSE_INVENTORY_PATH) == os.path.join(ROOT, "mice_inventory.csv")
    with open(config.MOUSE_INVENTORY_PATH, newline="", encoding="utf-8") as fp:
        header = next(csv.reader(fp))
    assert READ_COLUMNS <= set(header)


def test_raw_images_are_read_from_data_at_the_root():
    assert settings.DATA_DIRS[0] == os.path.join(settings.REPO_ROOT, "data")
    assert settings.REPO_ROOT == ROOT


def test_header_only_inventory_gives_unknown_metadata(inventory):
    inventory([])
    meta = naming.parse_filename("FAD1Brain520S1.tif")
    assert (meta["MouseID"], meta["Genotype"], meta["Tissue"], meta["Channel"]) == ("FAD1", "FAD", "Brain", "ThS")
    assert meta["Sex"] == meta["Age"] == meta["Fixative"] == "Unknown"


def test_missing_inventory_gives_unknown_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(naming, "MOUSE_INVENTORY_PATH", str(tmp_path / "absent.csv"))
    monkeypatch.setattr(naming, "_INVENTORY_CACHE", None)
    try:
        assert naming.mouse_metadata("WT1") == {"Sex": "Unknown", "Age": "Unknown", "Fixative": "Unknown"}
    finally:
        naming._INVENTORY_CACHE = None


def test_inventory_row_is_used(inventory):
    inventory([["WT2", "WT", "C57BL/6", "F", "", "~4mo", "", "Formalin", "", "", "", "", ""]])
    meta = naming.parse_filename("WT2Reye580S3FOV2.tif")
    assert (meta["Genotype"], meta["Tissue"], meta["Channel"], meta["FOV"]) == ("WT", "R-Eye", "Autofluorescence", "FOV2")
    assert (meta["Sex"], meta["Age"], meta["Fixative"]) == ("F", "4mo", "Formalin")
    # The standard naming form takes sex and age from the name, fixative from the inventory.
    std = naming.parse_filename("cohort_2026-01-15_WT2_F_4mo_Reye_S3_FOV2_Autofluorescence.tif")
    assert (std["Tissue"], std["Channel"], std["Fixative"]) == ("R-Eye", "Autofluorescence", "Formalin")


def test_every_exclusion_has_a_reason():
    for name, reason in config.EXCLUDED_FOVS.items():
        assert name.endswith(".tif") and isinstance(reason, str) and reason.strip()
