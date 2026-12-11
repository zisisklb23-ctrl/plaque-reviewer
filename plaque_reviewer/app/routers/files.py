"""File discovery endpoints — /api/files/*."""

from __future__ import annotations

import os
import re
import secrets
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, HTTPException, UploadFile

from plaque_reviewer.app import settings
from plaque_reviewer.app.models.schemas import FovNode, MouseNode, ScanResponse, TissueNode
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import export_service as es
from plaque_reviewer.app.services import pipeline_service as ps

router = APIRouter(prefix="/api/files", tags=["files"])

UPLOAD_GROUP = "Uploads"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ ()+-]{0,150}\.tiff?$", re.IGNORECASE)


def _upload_metas() -> List[Dict[str, Any]]:
    """Every uploaded 520/580 pair, newest first."""
    root = settings.UPLOAD_DIR
    if not os.path.isdir(root):
        return []
    metas = []
    for entry in sorted(os.listdir(root), reverse=True):
        folder = os.path.join(root, entry)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if _partner_name(name) is None:
                continue
            try:
                meta = ps.resolve_meta(os.path.join(folder, name))
            except FileNotFoundError:
                continue
            meta["_upload_label"] = name
            metas.append(meta)
    return metas


def _node(meta: Dict[str, Any], status: str, corrected: bool = False) -> FovNode:
    reason = es.exclusion_reason(meta)
    kind = es.field_kind(meta)
    return FovNode(
        filename=os.path.basename(meta["Paths"]["ThS"]),
        ths_path=meta["Paths"]["ThS"],
        auto_path=meta["Paths"].get("Auto"),
        slice_id=str(meta.get("Slice", "")) if kind != "upload" else meta.get("_upload_label", ""),
        fov=str(meta.get("FOV", "")) if kind != "upload" else "",
        status=status,
        has_af=meta["Paths"].get("Auto") is not None,
        excluded=reason,
        kind=kind,
        corrected=corrected,
    )


@router.get("/scan", response_model=ScanResponse)
def scan_files() -> ScanResponse:
    """Build the Mouse -> Tissue -> FOV tree with per-FOV review status."""
    metas = ps.scan_all()

    tree: Dict[str, Dict[str, Any]] = {}
    reviewed = analysed = analysed_reviewed = 0
    corrupt: List[str] = []

    def add(meta: Dict[str, Any], mouse_id: str, tissue: str, genotype: str, fixative: str) -> None:
        nonlocal reviewed, analysed, analysed_reviewed
        status = cs.status_for(meta)
        if status == cs.STATUS_CORRUPT:
            corrupt.append(os.path.basename(meta["Paths"]["ThS"]))
        corrected = status == cs.STATUS_REVIEWED or (status == cs.STATUS_FLAGGED and cs.has_corrections(meta))
        node = _node(meta, status, corrected)
        if corrected:
            reviewed += 1
        if node.excluded is None and node.has_af:
            analysed += 1
            if corrected:
                analysed_reviewed += 1
        mouse = tree.setdefault(mouse_id, {"id": mouse_id, "genotype": genotype,
                                           "fixative": fixative, "tissues": {}})
        mouse["tissues"].setdefault(tissue, []).append(node)

    for meta in metas:
        add(meta, meta.get("MouseID", "Unknown"), meta.get("Tissue", "Unknown"),
            meta.get("Genotype", "Unknown"), meta.get("Fixative", "Unknown"))
    uploads = _upload_metas()
    for meta in uploads:
        add(meta, UPLOAD_GROUP, "Files", "Not in cohort", "upload")

    def order(item):
        key, _ = item
        return (key == UPLOAD_GROUP, key)

    mice = [
        MouseNode(
            id=node["id"],
            genotype=node["genotype"],
            fixative=node["fixative"],
            tissues=[TissueNode(name=name, fovs=fovs) for name, fovs in sorted(node["tissues"].items())],
        )
        for _, node in sorted(tree.items(), key=order)
    ]
    return ScanResponse(mice=mice, total_fovs=len(metas) + len(uploads), reviewed_fovs=reviewed,
                        analysed_fovs=analysed, analysed_reviewed=analysed_reviewed,
                        corrupt_fovs=corrupt)


def _partner_name(name: str) -> Optional[str]:
    """The 580 file name that belongs to a 520 file name, or None."""
    return ps.upload_partner_name(name)


def _clean_name(upload: UploadFile, role: str) -> str:
    name = os.path.basename((upload.filename or "").replace("\\", "/")).strip()
    if not _SAFE_NAME.match(name):
        raise HTTPException(400, f"The {role} file name {name!r} is not usable. Use a .tif name "
                                 "made of letters, digits, spaces, dots, dashes and underscores.")
    return name


def _copy_limited(upload: UploadFile, dest: str) -> int:
    """Stream an upload to ``dest``, refusing anything over the size limit."""
    written = 0
    with open(dest, "wb") as fp:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > settings.MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{upload.filename} is larger than "
                                         f"{settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
            fp.write(chunk)
    if written == 0:
        raise HTTPException(400, f"{upload.filename} is empty")
    return written


def _check_tiff(path: str, label: str):
    import tifffile

    with open(path, "rb") as fp:
        magic = fp.read(4)
    if magic[:2] not in (b"II", b"MM"):
        raise HTTPException(400, f"{label} is not a TIFF image")
    _tiff_header_shape(path, label)
    try:
        img = tifffile.imread(path)
    except Exception as exc:  # any decoder failure means the file is unusable
        raise HTTPException(400, f"{label} could not be read as a TIFF image ({type(exc).__name__})") from exc
    if img.ndim != 2:
        raise HTTPException(400, f"{label} must be a single 2-D image (got shape {tuple(img.shape)})")
    return img.shape


def _tiff_header_shape(path: str, label: str) -> Tuple[int, int]:
    """Check a TIFF's declared layout BEFORE any pixel is decoded.

    A compressed TIFF can declare far more pixels than its file size suggests
    (a 3 MB zlib file can decode to 3 GB), so the image must be one 2-D page
    within ``settings.MAX_UPLOAD_PIXELS`` according to its header alone.
    """
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            if not tif.series:
                raise HTTPException(400, f"{label} holds no image")
            series = tif.series[0]
            shape = tuple(int(n) for n in series.shape)
            n_pages = len(series.pages)
    except HTTPException:
        raise
    except Exception as exc:  # unreadable header: not a usable TIFF
        raise HTTPException(400, f"{label} could not be read as a TIFF image ({type(exc).__name__})") from exc
    if len(shape) != 2 or n_pages != 1:
        raise HTTPException(400, f"{label} must be a single 2-D image (got shape {shape})")
    if shape[0] * shape[1] > settings.MAX_UPLOAD_PIXELS:
        raise HTTPException(413, f"{label} is {shape[1]} x {shape[0]} pixels; the limit is "
                                 f"{settings.MAX_UPLOAD_PIXELS // (1024 * 1024)} megapixels")
    return shape[0], shape[1]


@router.post("/upload")
def upload_pair(
    ths_file: UploadFile = File(...),
    auto_file: UploadFile = File(...),
) -> Dict[str, Any]:
    """Accept a 520 + 580 pair from disk.

    Each upload is stored in its own folder under ``output/uploads/`` — never in
    a raw-data folder (Zero-Data-Loss policy) — so an upload can neither overwrite an
    earlier one nor share a correction record with a cohort field. The 580 file
    is stored under the partner name the detector looks for. Anything that fails
    validation is removed again, so a rejected upload leaves nothing behind.
    """
    settings.ensure_output_dirs()
    ths_name = _clean_name(ths_file, "520")
    _clean_name(auto_file, "580")
    auto_name = _partner_name(ths_name)
    if auto_name is None:
        raise HTTPException(400, f"{ths_name}: the 520 file name must contain '520' (e.g. "
                                 "FAD3Brain520S1.tif) or end in '_ThS.tif', so its 580 partner can be matched.")

    upload_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    folder = settings.assert_write_allowed(os.path.join(settings.UPLOAD_DIR, upload_id))
    os.makedirs(folder)
    try:
        ths_path = settings.assert_write_allowed(os.path.join(folder, ths_name))
        auto_path = settings.assert_write_allowed(os.path.join(folder, auto_name))
        _copy_limited(ths_file, ths_path)
        _copy_limited(auto_file, auto_path)
        s1 = _check_tiff(ths_path, ths_file.filename or "the 520 file")
        s2 = _check_tiff(auto_path, auto_file.filename or "the 580 file")
        if s1 != s2:
            raise HTTPException(400, f"The two images differ in size ({s1} vs {s2}); they are not a pair.")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

    meta = ps.resolve_meta(ths_path)
    return {"meta": {k: v for k, v in meta.items() if k != "Paths"},
            "ths_path": ths_path, "auto_path": meta["Paths"].get("Auto"),
            "upload_id": upload_id}
