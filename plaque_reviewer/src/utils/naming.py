import csv
import os
import re

from plaque_reviewer.config import (
    MOUSE_INVENTORY_PATH, TISSUE_CANONICAL, TISSUE_UNKNOWN, TISSUE_VALID,
)

# --------------------------------------------------------------------------- #
# Per-mouse metadata
# --------------------------------------------------------------------------- #
# Sex, age and fixative are properties of the ANIMAL, not of the filename, and
# the shortcode filenames the microscope writes carry none of them. They used to
# be hardcoded here, one value for every animal. That is wrong whenever the
# animals differ, and in ways that matter: a constant fixative makes the
# Fixative term of STATISTICS["LME_FORMULA"] degenerate and hides the confound
# it is there to control for, and a constant age hides a group difference
# (amyloid burden is strongly age-dependent in 5xFAD).
#
# The inventory is the lab's own record and is therefore the source of truth.
# A mouse missing from it resolves to "Unknown" — never to an invented default.
_INVENTORY_CACHE = None


def _load_inventory():
    """MouseID -> {Sex, Age, Fixative} from the lab inventory CSV."""
    global _INVENTORY_CACHE
    if _INVENTORY_CACHE is not None:
        return _INVENTORY_CACHE

    table = {}
    try:
        with open(MOUSE_INVENTORY_PATH, newline="", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                mouse = (row.get("Mouse ID") or "").strip().upper()
                if not mouse:
                    continue
                table[mouse] = {
                    "Sex": (row.get("Sex") or "").strip() or "Unknown",
                    # "~8mo" -> "8mo"; the tilde is the lab's own approximation
                    # marker and is not wanted in a grouping variable.
                    "Age": (row.get("Age at Euthanasia") or "").strip().lstrip("~") or "Unknown",
                    "Fixative": (row.get("Fixative") or "").strip() or "Unknown",
                }
    except (OSError, csv.Error):
        # A missing inventory must not stop ingestion; it degrades to Unknown,
        # which is visible in the export rather than silently wrong.
        table = {}

    _INVENTORY_CACHE = table
    return table


def mouse_metadata(mouse_id: str) -> dict:
    """Sex, age and fixative for one mouse, or Unknowns if it is not recorded."""
    entry = _load_inventory().get(str(mouse_id).strip().upper())
    if entry is None:
        return {"Sex": "Unknown", "Age": "Unknown", "Fixative": "Unknown"}
    return dict(entry)


def canonical_tissue(raw: str) -> str:
    """Map a raw tissue token to its canonical label.

    This is the single canonicalisation point for the whole pipeline (audit
    Fix A). Both the standard and raw-shortcode parsers route through it, so a
    given physical tissue produces exactly one Tissue string regardless of how
    the filename was written.

    Args:
        raw: Tissue token as it appears in a filename (e.g. "Reye", "R-Eye").

    Returns:
        A member of ``config.TISSUE_VALID``, or ``config.TISSUE_UNKNOWN`` if the
        token is unrecognised or ambiguous.

    Note:
        An unrecognised token resolves to Unknown, NOT to a default tissue.
        The previous raw-shortcode parser coerced anything it did not recognise
        to "Brain", which would silently mislabel an eye FOV as brain tissue.
    """
    if raw is None:
        return TISSUE_UNKNOWN
    key = str(raw).strip().lower().replace(" ", "")
    return TISSUE_CANONICAL.get(key, TISSUE_UNKNOWN)


def is_canonical_tissue(value: str) -> bool:
    """True if ``value`` is a permitted downstream tissue label."""
    return value in TISSUE_VALID


def parse_container_name(name: str):
    """Parse a shortcode DIRECTORY name such as "WT2Reye" -> (MouseID, Tissue).

    Acquisition folders are curated by hand, whereas filenames are written by
    the export step and have been observed to disagree with them: one delivery
    had every file inside one mouse's folder named after another mouse. Since
    the crawler keys its index on MouseID, that would silently collide with the
    other mouse's genuine files and discard one mouse's data.

    Returns:
        ``(MouseID, Tissue)`` when the directory encodes both, else
        ``(None, None)``. Directories that name only a mouse ("FAD1"), only a
        tissue ("Brain"), or a cohort ("Cohort_25thMay") return ``(None, None)``
        so the standard data/ layout is unaffected.
    """
    m = re.match(r"^(FAD\d+|WT\d+)([A-Za-z][A-Za-z\-_]*)$", str(name).strip(), re.IGNORECASE)
    if not m:
        return None, None
    tissue = canonical_tissue(m.group(2))
    if tissue == TISSUE_UNKNOWN:
        return None, None
    return m.group(1).upper(), tissue


def parse_filename(filename: str) -> dict:
    """
    Parses either the standard convention or the raw FAD3 shortcode convention.
    Standard: Cohort_Date_MouseID_Sex_Age_Tissue_Sample_FOV_Channel.tif
    Raw: FAD3Brain520S1.tif or FAD3Brain520S1Fov1.tif
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    meta = {"Filename": filename}

    # Standard format check
    if "_" in base and len(base.split("_")) >= 7:
        parts = base.split("_")
        meta["Cohort"] = f"{parts[0]}_{parts[1]}"
        meta["MouseID"] = parts[2]
        meta["Genotype"] = "FAD" if "FAD" in parts[2] else ("WT" if "WT" in parts[2] else "Unknown")
        meta["Sex"] = parts[3]
        meta["Age"] = parts[4]
        # Canonicalised, not taken verbatim: filenames in this format carry both
        # "R-Eye" and "Reye" for the same physical tissue.
        meta["Tissue"] = canonical_tissue(parts[5])
        meta["Slice"] = parts[6]
        meta["FOV"] = parts[7] if len(parts) > 7 else "FOV1"
        meta["Channel"] = parts[8] if len(parts) > 8 else ""
        
        # Fixative is a property of the animal, so it comes from the mouse inventory.
        meta["Fixative"] = mouse_metadata(meta["MouseID"])["Fixative"]
            
        return meta

    # Raw format check (e.g. FAD3Brain520S1, FAD3Leye580S2FOV1)
    match = re.match(r"(FAD\d+|WT\d+)([a-zA-Z\-]+)(\d{3})(S\d+)(FOV\d+|Fov\d+)?", base, re.IGNORECASE)
    if match:
        mouse_id = match.group(1).upper()
        tissue = match.group(2)
        wavelength = match.group(3)
        slice_id = match.group(4).upper()
        fov = match.group(5).upper() if match.group(5) else "FOV1"
        
        # Canonicalise through the same single map as the standard branch.
        # Previously an unrecognised token fell through to "Brain", which would
        # mislabel rather than flag; it now resolves to Unknown.
        tissue = canonical_tissue(tissue)

        meta["MouseID"] = mouse_id
        meta["Genotype"] = "FAD" if "FAD" in mouse_id else "WT"
        meta["Tissue"] = tissue
        meta["Slice"] = slice_id
        meta["FOV"] = fov
        meta["Channel"] = "ThS" if wavelength == "520" else "Autofluorescence"
        
        # Animal-level metadata comes from the lab inventory, not from a guess.
        # See _load_inventory() for what the previous hardcode got wrong.
        meta.update(mouse_metadata(mouse_id))

        # The shortcode filename encodes no acquisition date. It previously
        # claimed "cohort_30-06-26" — the label of the SUPERSEDED 20x pilot —
        # on 40x data, which misattributes the provenance of every row in the
        # export. Unknown is the honest value; the crawler fills it from the
        # sidecar timestamp when one is present.
        meta["Cohort"] = "Unknown"

        return meta

    # Fallback
    meta["MouseID"] = "Unknown"
    meta["Genotype"] = "Unknown"
    meta["Tissue"] = "Unknown"
    meta["Slice"] = "Unknown"
    meta["FOV"] = "Unknown"
    meta["Fixative"] = "Unknown"
    return meta

def generate_standard_filename(meta: dict) -> str:
    """Generates standard filename from metadata dictionary."""
    parts = [
        meta.get("Cohort", "Unknown"),
        meta.get("MouseID", "Unknown"),
        meta.get("Sex", "U"),
        meta.get("Age", "Unknown"),
        meta.get("Tissue", "Unknown"),
        meta.get("Slice", "Unknown"),
        meta.get("FOV", "Unknown"),
        meta.get("Channel", "Unknown")
    ]
    return "_".join(parts) + ".tif"
