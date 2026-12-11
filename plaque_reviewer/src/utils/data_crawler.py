import os
import json
import logging
from typing import List, Tuple, Optional
import numpy as np
from skimage import io

from plaque_reviewer.config import COHORT_40X_SCALE_UM_PX
from plaque_reviewer.src.utils.naming import parse_container_name, parse_filename

class DataCrawler:
    """
    Recursively crawls directories to discover and pair ThS ↔ Autofluorescence channels.
    Supports both Standard and Raw shortcode filename conventions.
    """
    
    EXCLUSION_TOKENS = ("nothio", "unstained", "brightfield", "nothis")
    
    def __init__(self, base_dirs: List[str], logger: logging.Logger, config_imaging: dict):
        self.base_dirs = base_dirs
        self.logger = logger
        self.config = config_imaging
        
        # Build index of all .tif files to allow robust pairing regardless of directory depth
        self._file_index = self._build_index()

    def _build_index(self) -> dict:
        index = {}
        for bdir in self.base_dirs:
            if not os.path.exists(bdir):
                self.logger.warning(f"Data crawler base dir not found: {bdir}")
                continue
                
            for root, _, files in os.walk(bdir):
                for f in files:
                    if f.endswith(".tif") and not f.startswith("."):
                        full_path = os.path.join(root, f)
                        # Skip excluded
                        if any(tok in full_path.lower() for tok in self.EXCLUSION_TOKENS):
                            continue
                            
                        meta = parse_filename(f)

                        # The acquisition folder is curated by hand; the
                        # filename is written by the export step, and the two
                        # have disagreed before: one delivery had every file
                        # inside one mouse's folder named after another mouse,
                        # which would have collided with that mouse's real files
                        # on the identity key and silently discarded one mouse.
                        #
                        # This is a guard rather than a fix — but it has to live on
                        # the ingestion path, not in a tool nobody runs, or the
                        # next delivery reintroduces the collision unnoticed.
                        folder_mouse, folder_tissue = parse_container_name(
                            os.path.basename(root)
                        )
                        if folder_mouse and folder_mouse != meta.get("MouseID"):
                            self.logger.error(
                                "IDENTITY CONFLICT: %s sits in folder %s. The folder "
                                "names mouse %s, the filename names %s. The folder is "
                                "authoritative — rename the file or move it before "
                                "trusting any row derived from it.",
                                f, os.path.basename(root), folder_mouse,
                                meta.get("MouseID"),
                            )
                        if folder_tissue and folder_tissue != meta.get("Tissue"):
                            self.logger.error(
                                "IDENTITY CONFLICT: %s sits in folder %s. The folder "
                                "names tissue %s, the filename names %s.",
                                f, os.path.basename(root), folder_tissue,
                                meta.get("Tissue"),
                            )

                        # Cohort for the identity key comes from WHERE the file
                        # is, not from what it is called. A shortcode filename
                        # ("FAD3Reye580S1.tif") encodes no cohort at all, and
                        # inventing one from the filename previously stamped the
                        # superseded 20x pilot's label onto 40x acquisitions.
                        #
                        # It stays in the key because it is what keeps two
                        # deliveries apart: the same mouse/tissue/slice/FOV is
                        # re-imaged on a re-scan, so without it a 20x pilot FOV
                        # and its 40x replacement would collide and one would be
                        # silently dropped. Mounting each delivery as its own
                        # DATA_DIRS entry is what makes that separation hold.
                        cohort_key = os.path.basename(os.path.normpath(bdir))
                        key = (cohort_key, meta["MouseID"], meta["Tissue"], meta["Slice"], meta["FOV"])
                        
                        if key not in index:
                            index[key] = {}
                            
                        if meta["Channel"] == "ThS":
                            index[key]["ThS"] = full_path
                        elif meta["Channel"] == "Autofluorescence":
                            index[key]["Auto"] = full_path
        return index

    def get_pixel_scale(self, ths_path: str) -> float:
        """Reads µm/px from the .json sidecar, else falls back to config.

        Field precedence is ``fov_um`` then ``step_um``. This ordering matters:

        The 40x acquisitions (Jul 2026) carry ``fov_um = 100.0`` on every file
        while ``step_um`` varies across the same cohort (500, 1000, 1932.5,
        17780), so ``step_um`` is not a field-of-view quantity. Using it would
        yield 1000/1024 = 0.977 µm/px, implying a 40x field of view roughly
        twice the 20x one — physically impossible when magnification doubles.
        The resulting error is 10x in linear scale and 100x in area.

        CONFIRMED (2026-08-12), previously provisional. A calibration measured 1.7333
        px/µm at 3 V drive and 512 px, i.e. a 295.4 µm field. Scan amplitude is
        linear in drive voltage, so 1 V gives 98.5 µm against the sidecar's
        stated 100.0 µm — 1.5% in length, 3.2% in area. All 154 sidecars in the
        Jul 2026 delivery agree exactly (fov_volts 1.0, fov_um 100.0, pixels
        1024, 40x Neofluar) with no mixed settings, so the earlier volts-scaled
        ~127 µm estimate was wrong, not the sidecar. Residual uncertainty is
        ~3% on absolute areas and zero on any ratio that shares the scale in
        numerator and denominator (e.g. Plaque_Burden_Pct).

        The fallback when a sidecar is missing is the 40x cohort default, NOT
        the 20x ``DEFAULT_SCALE_UM_PX``. Falling back to 20x here was a silent
        5.1x linear / 26x AREA error on 40x data, and it was silent precisely
        because a plausible number came back. It is logged at ERROR now.

        Returns:
            Pixel scale in µm/px.
        """
        json_path = ths_path.replace(".tif", ".json")
        scale = COHORT_40X_SCALE_UM_PX
        if os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    m = json.load(f)
                pixels = float(m["pixels"]) if "pixels" in m else None
                if pixels:
                    if "fov_um" in m:
                        scale = float(m["fov_um"]) / pixels
                    elif "step_um" in m:
                        scale = float(m["step_um"]) / pixels
                        self.logger.warning(
                            "%s: sidecar has no fov_um; falling back to step_um "
                            "-> %.5f µm/px. Verify this is a field-of-view value.",
                            os.path.basename(ths_path), scale,
                        )
            except Exception as exc:
                self.logger.error(
                    "%s: UNREADABLE SIDECAR (%s). Using the 40x cohort default "
                    "%.5f µm/px. Areas from this FOV rest on an assumed scale — "
                    "confirm before using them.",
                    os.path.basename(ths_path), exc, scale,
                )
        else:
            self.logger.error(
                "%s: NO SIDECAR. Using the 40x cohort default %.5f µm/px. "
                "Areas from this FOV rest on an assumed scale — confirm before "
                "using them.",
                os.path.basename(ths_path), scale,
            )
        return scale

    def load_channels(self, ths_path: str, auto_path: Optional[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        try:
            ths_img = io.imread(ths_path)
            auto_img = io.imread(auto_path) if auto_path and os.path.exists(auto_path) else None
            return ths_img, auto_img
        except Exception as exc:
            self.logger.error(f"Failed to load image pair: {exc}")
            return None, None

    def scan_eligible_pairs(self, target_cohorts: List[str] = None) -> List[dict]:
        """
        Returns a list of dictionaries with complete metadata and matched file paths.
        """
        eligible = []
        for key, channels in self._file_index.items():
            cohort, mouse_id, tissue, slice_id, fov = key
            
            # Filter by target cohort if provided
            if target_cohorts and cohort not in target_cohorts and mouse_id not in target_cohorts:
                if target_cohorts != ["all"]:
                    continue
            
            if "ThS" not in channels:
                continue
                
            ths_path = channels["ThS"]
            auto_path = channels.get("Auto")
            
            if not auto_path:
                self.logger.warning(f"No 580 nm partner found for {os.path.basename(ths_path)}; this field cannot be analysed until it is added.")
                
            meta = parse_filename(ths_path)
            meta["Paths"] = {"ThS": ths_path, "Auto": auto_path}
            eligible.append(meta)
            
        # Sort by MouseID, Tissue, Slice, FOV
        eligible.sort(key=lambda m: (m["MouseID"], m["Tissue"], m["Slice"], m["FOV"]))
        return eligible
