"""Regression tests for the reviewer's data-safety, correctness and security fixes.

Every test runs the real FastAPI app against a TEMPORARY output folder and a
TEMPORARY raw-data folder of synthetic images (see the ``app_env`` fixture), so
nothing here reads the real raw-data folder or writes into plaque_reviewer/output, and a
fresh clone runs every test.
"""

from __future__ import annotations

import io
import json
import os
import threading

import numpy as np
import pandas as pd
import pytest
import tifffile

from plaque_reviewer.app import settings

FIELD = "FAD3Brain520S1.tif"        # analysed cohort field with a saved correction
EXCLUDED = "FAD8Brain520S9.tif"     # synthetic; app_env lists it in EXCLUDED_FOVS
# Synthetic raw folder: FAD3 brain S1/S2 (both get a saved correction), FAD8
# brain S9 (excluded) and WT1 brain S1 (used as upload content).
RAW_FIELDS = {"FAD": {"FAD3": ["FAD3Brain520S1.tif", "FAD3Brain520S2.tif"], "FAD8": [EXCLUDED]},
              "WT": {"WT1": ["WT1Brain520S1.tif"]}}
PHANTOM_STEM = "cohort_PHANTOM_PHANTOM1_M_8mo_Brain_S1_FOV1"

def _test_client_available() -> bool:
    """Starlette's TestClient needs httpx (httpx2 on Starlette >= 1.x), a
    test-only dependency the offline Windows package does not ship."""
    try:
        from fastapi.testclient import TestClient
        from plaque_reviewer.app.main import app

        TestClient(app)
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _test_client_available(),
                       reason="API tests need httpx/httpx2 (test-only; not part of the offline package)"),
]

_RAW_ROOT = {"dir": ""}   # set by app_env: the synthetic raw folder of the current test


def _find(name: str) -> str:
    for root, _dirs, files in os.walk(_RAW_ROOT["dir"]):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


def _write_pair(folder, ths_name, frame_filling=True, auto_name=None):
    """Write a synthetic 520/580 pair (the validation phantom's images) to ``folder``."""
    from plaque_reviewer.tools.make_validation_phantom import build

    ths, af, _tissue, _plaques = build(frame_filling=frame_filling)
    os.makedirs(folder, exist_ok=True)
    auto_name = auto_name or ths_name.replace("520", "580")
    tifffile.imwrite(os.path.join(folder, ths_name), ths)
    tifffile.imwrite(os.path.join(folder, auto_name), af)
    return os.path.join(folder, ths_name)


def _make_raw(root):
    for group, mice in RAW_FIELDS.items():
        for mouse, names in mice.items():
            for name in names:
                _write_pair(os.path.join(root, group, mouse, f"{mouse}Brain"), name)


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    """The app, pointed at a fresh output folder and a synthetic raw-data folder.

    FAD3 brain S1 and S2 each start with one saved correction version, made
    through the API exactly as the operator would.
    """
    out = tmp_path / "output"
    out.mkdir()
    raw = tmp_path / "raw"
    _make_raw(str(raw))
    _write_pair(str(out / "validation_phantom"), f"{PHANTOM_STEM}_ThS.tif", frame_filling=False,
                auto_name=f"{PHANTOM_STEM}_Autofluorescence.tif")
    _RAW_ROOT["dir"] = str(raw)

    from fastapi.testclient import TestClient
    from plaque_reviewer.app.services import export_service
    from plaque_reviewer.app.services import pipeline_service as ps

    # The exclusion under test is synthetic, so the test does not depend on the
    # study's own EXCLUDED_FOVS (empty in a fresh install).
    monkeypatch.setattr(export_service, "EXCLUDED_FOVS",
                        {EXCLUDED: "acquisition quality: synthetic exclusion for the tests"})
    settings.configure(str(out), data_dirs=[str(raw)])
    ps.reset_crawler()
    from plaque_reviewer.app.main import app

    client = TestClient(app, raise_server_exceptions=False)
    for name in ("FAD3Brain520S1.tif", "FAD3Brain520S2.tif"):
        r = client.post("/api/corrections/save", json={
            "ths_path": _find(name), "version_message": "seed",
            "corrections": [{"type": "erase", "pixels": [[100, 100]], "brush_size": 8}]})
        assert r.status_code == 200, r.text
    try:
        yield client, out
    finally:
        settings.configure()
        ps.reset_crawler()
        assert settings.OUTPUT_DIR == os.path.abspath(
            os.environ.get("PLAQUE_REVIEWER_OUTPUT_DIR") or os.path.join(settings.V2_ROOT, "output"))


def _record(out, name=FIELD):
    path = out / "corrections" / "FAD3" / "Brain" / name.replace(".tif", "_corrections.json")
    return path, json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# Data safety
# --------------------------------------------------------------------------- #
def test_concurrent_saves_keep_every_version(app_env):
    client, out = app_env
    path, before = _record(out)
    n0 = len(before["versions"])
    ths = _find(FIELD)
    results = []

    def save(k):
        r = client.post("/api/corrections/save", json={
            "ths_path": ths, "corrections": [{"type": "threshold_adjust", "new_k": k}],
            "version_message": f"k{k}"})
        results.append((r.status_code, r.json().get("version")))

    threads = [threading.Thread(target=save, args=(k,)) for k in (2.0, 2.5, 3.0, 3.5)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert all(code == 200 for code, _ in results), results
    versions = sorted(v for _, v in results)
    assert versions == list(range(n0 + 1, n0 + 5))
    _, after = _record(out)
    assert [v["version"] for v in after["versions"]] == list(range(1, n0 + 5))
    assert not list(path.parent.glob("*.tmp*"))


def test_corrupt_record_is_reported_not_overwritten(app_env):
    client, out = app_env
    path, _ = _record(out)
    text = path.read_text()
    path.write_text(text[: len(text) // 2])          # truncate
    damaged = path.read_bytes()

    scan = client.get("/api/files/scan")
    assert scan.status_code == 200
    assert FIELD in scan.json()["corrupt_fovs"]

    ths = _find(FIELD)
    opened = client.post("/api/process/single", json={"ths_path": ths})
    assert opened.status_code == 409 and opened.json()["code"] == "corrupt_record"
    saved = client.post("/api/corrections/save", json={
        "ths_path": ths, "corrections": [{"type": "threshold_adjust", "new_k": 2.0}]})
    assert saved.status_code == 409
    assert path.read_bytes() == damaged


def _tiff_bytes(path):
    with open(path, "rb") as fp:
        return fp.read()


def test_upload_named_like_a_cohort_field_gets_its_own_record(app_env):
    client, out = app_env
    record_path, _ = _record(out, "FAD3Brain520S2.tif")
    before = record_path.read_bytes()
    r = client.post("/api/files/upload", files={
        "ths_file": ("FAD3Brain520S2.tif", _tiff_bytes(_find("WT1Brain520S1.tif")), "image/tiff"),
        "auto_file": ("FAD3Brain580S2.tif", _tiff_bytes(_find("WT1Brain580S1.tif")), "image/tiff")})
    assert r.status_code == 200, r.text
    up = r.json()["ths_path"]

    opened = client.post("/api/process/single", json={"ths_path": up}).json()
    assert opened["correction_version"] is None and opened["kind"] == "upload"
    saved = client.post("/api/corrections/save", json={
        "ths_path": up, "corrections": [{"type": "erase", "pixels": [[500, 500]], "brush_size": 8}]})
    assert saved.status_code == 200 and saved.json()["version"] == 1
    assert record_path.read_bytes() == before
    assert list((out / "corrections" / "_uploads").rglob("*_corrections.json"))

    exported = client.post("/api/export/fov", json={"ths_path": up}).json()
    assert exported["cohort"] is False and exported["master_csv"].endswith("non_cohort_reviewed.csv")
    assert not (out / "reviewed" / "master_reviewed_burden.csv").exists()


def test_two_uploads_with_the_same_name_do_not_overwrite_each_other(app_env):
    client, out = app_env
    files = {"ths_file": ("S520S1.tif", _tiff_bytes(_find("WT1Brain520S1.tif")), "image/tiff"),
             "auto_file": ("S580S1.tif", _tiff_bytes(_find("WT1Brain580S1.tif")), "image/tiff")}
    a = client.post("/api/files/upload", files=files).json()["ths_path"]
    b = client.post("/api/files/upload", files=files).json()["ths_path"]
    assert a != b and os.path.exists(a) and os.path.exists(b)


@pytest.mark.parametrize("ths,auto,code", [
    (("x520S1.tif", b"not a tiff at all", "image/tiff"), ("x580S1.tif", b"not a tiff at all", "image/tiff"), 400),
    (("x.tif", None, None), ("y580.tif", None, None), 400),   # 520 name cannot be matched
    (("bad<name>520.tif", None, None), ("x580.tif", None, None), 400),
])
def test_bad_uploads_are_refused_and_leave_nothing(app_env, ths, auto, code):
    client, out = app_env
    real = _tiff_bytes(_find("WT1Brain520S1.tif"))
    files = {"ths_file": (ths[0], ths[1] or real, "image/tiff"),
             "auto_file": (auto[0], auto[1] or real, "image/tiff")}
    r = client.post("/api/files/upload", files=files)
    assert r.status_code == code, r.text
    up = out / "uploads"
    assert not up.exists() or not any(up.iterdir())


def test_upload_path_traversal_stays_inside_uploads(app_env):
    client, out = app_env
    real = _tiff_bytes(_find("WT1Brain520S1.tif"))
    r = client.post("/api/files/upload", files={
        "ths_file": ("../../../evil520S1.tif", real, "image/tiff"),
        "auto_file": ("..\\..\\evil580S1.tif", _tiff_bytes(_find("WT1Brain580S1.tif")), "image/tiff")})
    assert r.status_code == 200, r.text
    stored = os.path.realpath(r.json()["ths_path"])
    assert stored.startswith(os.path.realpath(out / "uploads") + os.sep)
    assert not list(out.parent.glob("evil*"))


def test_upload_needs_both_files(app_env):
    client, _ = app_env
    r = client.post("/api/files/upload", files={
        "ths_file": ("a520S1.tif", _tiff_bytes(_find("WT1Brain520S1.tif")), "image/tiff")})
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# Wrong-number risks
# --------------------------------------------------------------------------- #
def test_excluded_field_is_never_exported(app_env):
    client, out = app_env
    r = client.post("/api/export/fov", json={"ths_path": _find(EXCLUDED)})
    assert r.status_code == 409 and r.json()["code"] == "export_refused"
    assert not (out / "reviewed" / "master_reviewed_burden.csv").exists()


def test_export_matches_rows_by_file_name_not_path(app_env):
    client, out = app_env
    reviewed = out / "reviewed"
    reviewed.mkdir()
    stale = pd.DataFrame([{"Filename": "/somewhere/else/entirely/" + FIELD, "Plaque_Burden_Pct": 99.0,
                           "Correction_Version": 1}])
    stale.to_csv(reviewed / "master_reviewed_burden.csv", index=False)
    r = client.post("/api/export/fov", json={"ths_path": _find(FIELD)})
    assert r.status_code == 200
    table = pd.read_csv(reviewed / "master_reviewed_burden.csv")
    assert (table.Filename.map(os.path.basename) == FIELD).sum() == 1
    assert table.Plaque_Burden_Pct.iloc[0] != 99.0


def test_phantom_goes_to_the_non_cohort_table(app_env):
    client, out = app_env
    phantom = next(p for p in (out / "validation_phantom").glob("*PHANTOM1*ThS.tif"))
    r = client.post("/api/export/fov", json={"ths_path": str(phantom)})
    assert r.status_code == 200 and r.json()["cohort"] is False
    assert not (out / "reviewed" / "master_reviewed_burden.csv").exists()


def test_corrected_burden_cannot_exceed_100_percent(app_env):
    client, out = app_env
    phantom = next(p for p in (out / "validation_phantom").glob("*PHANTOM1*ThS.tif"))
    r = client.post("/api/corrections/save", json={
        "ths_path": str(phantom),
        "corrections": [{"type": "lasso_add", "polygon": [[0, 0], [1023, 0], [1023, 1023], [0, 1023]]}]})
    assert r.status_code == 200
    assert r.json()["metrics"]["Plaque_Burden_Pct"] <= 100.0 + 1e-9


@pytest.mark.parametrize("op", [
    {"type": "threshold_adjust"},
    {"type": "add", "pixels": [[1]], "brush_size": 8},
    {"type": "add", "pixels": [[]], "brush_size": 8},
    {"type": "add", "pixels": [], "brush_size": 8},
    {"type": "select_remove", "seed": []},
    {"type": "select_remove", "seed": [5]},
    {"type": "lasso_add", "polygon": [[1], [2], [3]]},
    {"type": "lasso_add", "polygon": [[1, 1], [2, 2]]},
    {"type": "unknown"},
])
def test_malformed_operations_are_refused_cleanly(app_env, op):
    client, out = app_env
    path, _ = _record(out)
    before = path.read_bytes()
    r = client.post("/api/corrections/save", json={"ths_path": _find(FIELD), "corrections": [op]})
    assert r.status_code in (400, 422), r.text
    assert path.read_bytes() == before


def test_empty_save_is_refused(app_env):
    client, _ = app_env
    r = client.post("/api/corrections/save", json={"ths_path": _find(FIELD), "corrections": []})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
def test_cross_site_writes_and_foreign_hosts_are_refused(app_env):
    client, _ = app_env
    r = client.post("/api/corrections/flag", json={"ths_path": _find(FIELD)},
                    headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/corrections/flag", json={"ths_path": _find(FIELD)},
                    headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert client.get("/api/files/scan", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/health").status_code == 200
    page = client.get("/")
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "style-src 'self';" in csp and "unsafe-inline" not in csp
    assert page.headers["x-frame-options"] == "DENY"


def test_access_token_mode(app_env, monkeypatch):
    client, _ = app_env
    monkeypatch.setenv("PLAQUE_REVIEWER_ACCESS_TOKEN", "s3cret-token")
    assert client.get("/api/files/scan").status_code == 401
    assert client.get("/api/health").status_code == 200
    first = client.get("/?token=s3cret-token")
    assert first.status_code == 200 and "pr_access" in first.headers.get("set-cookie", "")
    assert client.get("/api/files/scan").status_code == 200   # cookie now carried


def test_oversized_request_is_refused(app_env):
    client, _ = app_env
    big = b"x" * (settings.MAX_JSON_BYTES + 10)
    r = client.post("/api/corrections/save", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_write_guard_follows_symlinks(app_env, tmp_path):
    _client, out = app_env
    outside = tmp_path / "outside"
    outside.mkdir()
    link = out / "sneaky"
    os.symlink(outside, link)
    with pytest.raises(PermissionError):
        settings.assert_write_allowed(str(link / "file.txt"))
    with pytest.raises(PermissionError):
        settings.assert_write_allowed(os.path.join(settings.DATA_DIRS[0], "x.tif"))


# --------------------------------------------------------------------------- #
# Storage primitives
# --------------------------------------------------------------------------- #
def test_concurrent_table_upserts_lose_no_rows(app_env):
    _client, out = app_env
    from plaque_reviewer.app.services import export_service as es

    table = str(out / "reviewed" / "table.csv")
    os.makedirs(os.path.dirname(table), exist_ok=True)
    names = [f"F{i}520S1.tif" for i in range(24)]
    threads = [threading.Thread(target=es._upsert_row, args=(table, {"Filename": n, "v": i}, True))
               for i, n in enumerate(names)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    rows = pd.read_csv(table)
    assert sorted(rows.Filename) == sorted(names)


def test_atomic_write_leaves_old_file_on_failure(tmp_path):
    from plaque_reviewer.app.services import storage

    target = tmp_path / "data.json"
    storage.atomic_write_json(str(target), {"a": 1})

    def boom(tmp):
        with open(tmp, "w") as fp:
            fp.write("partial")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        storage.atomic_write(str(target), boom)
    assert json.loads(target.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]


def test_model_with_wrong_checksum_is_not_loaded(app_env):
    _client, out = app_env
    import joblib
    from plaque_reviewer.app.services import learning_service as ls

    models = out / "models"
    models.mkdir(exist_ok=True)
    path = models / "Brain_plaque_classifier_v1.joblib"
    joblib.dump({"model": "tampered", "features": []}, path)
    (models / "Brain_plaque_classifier_v1_report.json").write_text(
        json.dumps({"accuracy": 0.7, "reliable": True, "sha256": "0" * 64}))
    assert ls.latest_model("Brain") is None


def test_replay_brush_size_for_old_ops_is_pinned_to_8(monkeypatch):
    """Ops saved before brush_size was recorded replay at radius 8, whatever the UI default."""
    from plaque_reviewer.app.services import correction_service as cs
    from plaque_reviewer.config import REVIEWER

    assert cs.LEGACY_REPLAY_BRUSH_PX == 8
    monkeypatch.setitem(REVIEWER, "BRUSH_DEFAULT_PX", 20)
    radii = []
    monkeypatch.setattr(cs, "_paint", lambda mask, pixels, radius, value: radii.append(radius))
    monkeypatch.setattr(cs.ps, "segment_context", lambda ctx, k=None, preset=None: np.zeros((8, 8), bool))

    class Ctx:
        structure_mask = np.ones((8, 8), bool)

    cs.replay(Ctx(), [{"type": "add", "pixels": [[1, 1]]}, {"type": "erase", "pixels": [[1, 1]]},
                      {"type": "add", "pixels": [[1, 1]], "brush_size": 3}])
    assert radii == [8, 8, 3]


def test_model_without_recorded_checksum_is_not_loaded(app_env):
    _client, out = app_env
    import joblib
    from plaque_reviewer.app.services import learning_service as ls

    models = out / "models"
    models.mkdir(exist_ok=True)
    joblib.dump({"model": "unverified", "features": []}, models / "Brain_plaque_classifier_v1.joblib")
    (models / "Brain_plaque_classifier_v1_report.json").write_text(
        json.dumps({"accuracy": 0.7, "reliable": True}))
    assert ls.latest_model("Brain") is None


# --------------------------------------------------------------------------- #
# Request limits
# --------------------------------------------------------------------------- #
def _chunks(data, size=4096):
    for i in range(0, len(data), size):
        yield data[i:i + size]


def test_chunked_json_body_over_the_limit_is_refused(app_env, monkeypatch):
    client, out = app_env
    path, _ = _record(out)
    before = path.read_bytes()
    monkeypatch.setattr(settings, "MAX_JSON_BYTES", 1000)
    body = json.dumps({"ths_path": _find(FIELD), "version_message": "x" * 5000,
                       "corrections": [{"type": "erase", "pixels": [[5, 5]]}]}).encode()
    r = client.post("/api/corrections/save", content=_chunks(body),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413, r.text
    assert path.read_bytes() == before


def test_chunked_upload_over_the_limit_is_refused(app_env, monkeypatch):
    client, out = app_env
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1000)   # body limit: 2 x 1000 B + 1 MB
    boundary = "testboundary"
    payload = b"II*\x00" + b"\x00" * (2 * 1024 * 1024)
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
        f"Content-Type: image/tiff\r\n\r\n".encode() + payload + b"\r\n"
        for field, name in (("ths_file", "a520S1.tif"), ("auto_file", "a580S1.tif"))
    ) + f"--{boundary}--\r\n".encode()
    r = client.post("/api/files/upload", content=_chunks(body, 65536),
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413, r.text
    up = out / "uploads"
    assert not up.exists() or not any(up.iterdir())


def _bomb_tiff(path, side=20480, tile=1024):
    """A small zlib TIFF that DECLARES side x side 16-bit pixels (never decoded here)."""
    zeros = np.zeros((tile, tile), np.uint16)
    tiles = (zeros for _ in range((side // tile) ** 2))
    tifffile.imwrite(path, tiles, shape=(side, side), dtype=np.uint16, tile=(tile, tile),
                     compression="zlib")


def test_decompression_bomb_upload_is_refused_without_decoding(app_env, tmp_path, monkeypatch):
    client, out = app_env
    bomb = tmp_path / "bomb.tif"
    _bomb_tiff(str(bomb))
    assert bomb.stat().st_size < settings.MAX_UPLOAD_BYTES          # passes the byte limit
    decoded = []
    real_imread = tifffile.imread
    monkeypatch.setattr(tifffile, "imread", lambda *a, **k: decoded.append(a) or real_imread(*a, **k))
    r = client.post("/api/files/upload", files={
        "ths_file": ("b520S1.tif", bomb.read_bytes(), "image/tiff"),
        "auto_file": ("b580S1.tif", _tiff_bytes(_find("WT1Brain580S1.tif")), "image/tiff")})
    assert r.status_code == 413, r.text
    assert decoded == []
    up = out / "uploads"
    assert not up.exists() or not any(up.iterdir())


def test_multi_page_upload_is_refused(app_env):
    client, out = app_env
    buf = io.BytesIO()
    tifffile.imwrite(buf, np.zeros((3, 64, 64), np.uint16), photometric="minisblack")   # 3 pages
    r = client.post("/api/files/upload", files={
        "ths_file": ("m520S1.tif", buf.getvalue(), "image/tiff"),
        "auto_file": ("m580S1.tif", buf.getvalue(), "image/tiff")})
    assert r.status_code == 400 and "single 2-D image" in r.json()["detail"], r.text


def test_upper_case_tif_upload_finds_its_partner(app_env):
    client, _ = app_env
    r = client.post("/api/files/upload", files={
        "ths_file": ("probe_ThS.TIF", _tiff_bytes(_find("WT1Brain520S1.tif")), "image/tiff"),
        "auto_file": ("probe_Autofluorescence.TIF", _tiff_bytes(_find("WT1Brain580S1.tif")), "image/tiff")})
    assert r.status_code == 200, r.text
    assert r.json()["auto_path"] and r.json()["auto_path"].endswith("probe_Autofluorescence.TIF")
    opened = client.post("/api/process/single", json={"ths_path": r.json()["ths_path"]})
    assert opened.status_code == 200, opened.text


# --------------------------------------------------------------------------- #
# Replay cost
# --------------------------------------------------------------------------- #
def _square(n, centre=256, radius=200):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [[int(centre + radius * np.cos(a)), int(centre + radius * np.sin(a))] for a in angles]


@pytest.mark.parametrize("ops", [
    [{"type": "threshold_adjust", "new_k": 2.0}] * 21,
    [{"type": "lasso_remove", "polygon": _square(10_001)}],
    [{"type": "lasso_remove", "polygon": _square(9_000)}] * 5,
])
def test_saves_that_would_replay_slowly_are_refused(app_env, ops):
    from plaque_reviewer.config import REVIEWER

    assert REVIEWER["MAX_THRESHOLD_OPS_PER_SAVE"] == 20
    assert REVIEWER["MAX_POLYGON_VERTICES_PER_OP"] == 10_000
    assert REVIEWER["MAX_POLYGON_VERTICES_PER_SAVE"] == 40_000
    client, out = app_env
    path, _ = _record(out)
    before = path.read_bytes()
    r = client.post("/api/corrections/save", json={"ths_path": _find(FIELD), "corrections": ops})
    assert r.status_code == 400, r.text
    assert path.read_bytes() == before


def test_saved_record_above_the_new_limits_still_replays(app_env):
    """The limits apply to new saves only; a record already on disk reopens as before."""
    client, out = app_env
    path, record = _record(out)
    record["versions"][-1]["corrections"] += [{"type": "threshold_adjust", "new_k": 2.0}] * 21
    path.write_text(json.dumps(record))
    r = client.post("/api/process/single", json={"ths_path": _find(FIELD)})
    assert r.status_code == 200, r.text
    assert r.json()["correction_version"] == record["versions"][-1]["version"]


# --------------------------------------------------------------------------- #
# Damaged records
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("damaged", [
    {"versions": [{"foo": 1}]},
    {"versions": [1, 2]},
    {"versions": [{"version": 1, "corrections": [{"no_type": 1}]}]},
    {"versions": [{"version": 1, "corrections": "erase"}]},
    {"versions": [{"version": 1, "parent_version": "one"}]},
    {"versions": [{"version": 1}], "active_version": 7},
    {"versions": [{"version": True}]},
])
def test_wrong_shape_record_is_reported_not_overwritten(app_env, damaged):
    client, out = app_env
    path, _ = _record(out)
    path.write_text(json.dumps(damaged))
    before = path.read_bytes()
    assert FIELD in client.get("/api/files/scan").json()["corrupt_fovs"]
    opened = client.post("/api/process/single", json={"ths_path": _find(FIELD)})
    assert opened.status_code == 409 and opened.json()["code"] == "corrupt_record"
    saved = client.post("/api/corrections/save", json={
        "ths_path": _find(FIELD), "corrections": [{"type": "erase", "pixels": [[5, 5]]}]})
    assert saved.status_code == 409
    assert path.read_bytes() == before


# --------------------------------------------------------------------------- #
# Two windows on one field
# --------------------------------------------------------------------------- #
def test_save_on_a_stale_version_is_refused(app_env):
    client, out = app_env
    ths = _find(FIELD)
    _, record = _record(out)
    active = record["active_version"]
    edit = [{"type": "erase", "pixels": [[50, 50]], "brush_size": 4}]

    first = client.post("/api/corrections/save", json={"ths_path": ths, "corrections": edit,
                                                       "base_version": active})
    assert first.status_code == 200 and first.json()["version"] == active + 1
    path, before = _record(out)
    stale = client.post("/api/corrections/save", json={"ths_path": ths, "corrections": edit,
                                                       "base_version": active})
    assert stale.status_code == 409 and stale.json()["code"] == "version_conflict"
    assert _record(out)[1] == before
    # Omitted: no check (previous behaviour).
    assert client.post("/api/corrections/save", json={"ths_path": ths, "corrections": edit}).status_code == 200


def test_base_version_null_means_the_automated_mask(app_env):
    client, _ = app_env
    ths = _find("WT1Brain520S1.tif")      # no saved corrections
    edit = [{"type": "erase", "pixels": [[50, 50]], "brush_size": 4}]
    ok = client.post("/api/corrections/save", json={"ths_path": ths, "corrections": edit, "base_version": None})
    assert ok.status_code == 200 and ok.json()["version"] == 1
    again = client.post("/api/corrections/save", json={"ths_path": ths, "corrections": edit, "base_version": None})
    assert again.status_code == 409


# --------------------------------------------------------------------------- #
# Staging folders
# --------------------------------------------------------------------------- #
def test_staging_field_has_its_own_record_and_table(app_env, tmp_path, monkeypatch):
    client, out = app_env
    from plaque_reviewer.app.services import pipeline_service as ps

    cohort_path, cohort_before = _record(out)
    staging = tmp_path / "staging_delivery"
    staged = _write_pair(str(staging / "FAD3Brain"), FIELD)           # same name as the cohort field
    monkeypatch.setenv("PLAQUE_REVIEWER_STAGING_DIRS", str(staging))
    settings.configure(str(out), data_dirs=[_RAW_ROOT["dir"]])
    ps.reset_crawler()

    opened = client.post("/api/process/single", json={"ths_path": staged})
    assert opened.status_code == 200, opened.text
    assert opened.json()["kind"] == "staging" and opened.json()["correction_version"] is None
    saved = client.post("/api/corrections/save", json={
        "ths_path": staged, "corrections": [{"type": "erase", "pixels": [[60, 60]], "brush_size": 4}]})
    assert saved.status_code == 200 and saved.json()["version"] == 1
    assert json.loads(cohort_path.read_text()) == cohort_before
    assert list((out / "corrections" / "_staging").rglob(FIELD.replace(".tif", "_corrections.json")))

    exported = client.post("/api/export/fov", json={"ths_path": staged}).json()
    assert exported["cohort"] is False and exported["master_csv"].endswith("non_cohort_reviewed.csv")
    assert not (out / "reviewed" / "master_reviewed_burden.csv").exists()

    # The cohort field still exports to the cohort table, as one row of its own.
    assert client.post("/api/export/fov", json={"ths_path": _find(FIELD)}).json()["cohort"] is True
    table = pd.read_csv(out / "reviewed" / "master_reviewed_burden.csv")
    assert len(table) == 1
    assert json.loads(cohort_path.read_text()) == cohort_before


# --------------------------------------------------------------------------- #
# Who may connect
# --------------------------------------------------------------------------- #
def test_non_loopback_client_is_refused_without_a_token(app_env, monkeypatch):
    _client, _ = app_env
    from fastapi.testclient import TestClient
    from plaque_reviewer.app.main import app

    monkeypatch.delenv("PLAQUE_REVIEWER_ALLOWED_CLIENTS")
    remote = TestClient(app, raise_server_exceptions=False, client=("192.168.1.50", 50000),
                        headers={"Host": "localhost"})
    assert remote.get("/api/files/scan").status_code == 403
    assert remote.get("/").status_code == 403
    local = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000),
                       base_url="http://127.0.0.1")
    assert local.get("/api/files/scan").status_code == 200
    mapped = TestClient(app, raise_server_exceptions=False, client=("::ffff:127.0.0.1", 50000),
                        base_url="http://127.0.0.1")
    assert mapped.get("/api/health").status_code == 200
    # Network mode: any address may connect, but only with the token.
    monkeypatch.setenv("PLAQUE_REVIEWER_ACCESS_TOKEN", "s3cret-token")
    assert remote.get("/api/files/scan").status_code == 401


def test_test_client_host_is_not_in_the_production_allowlist(app_env, monkeypatch):
    client, _ = app_env
    monkeypatch.delenv("PLAQUE_REVIEWER_ALLOWED_HOSTS")
    assert client.get("/api/health").status_code == 400


def test_non_ascii_token_is_refused_not_a_crash(app_env, monkeypatch):
    client, _ = app_env
    monkeypatch.setenv("PLAQUE_REVIEWER_ACCESS_TOKEN", "s3cret-token")
    assert client.get("/?token=%C3%A9").status_code == 401
    assert client.get("/api/files/scan", headers={"Cookie": "pr_access=%C3%A9"}).status_code == 401


def test_health_hides_the_output_folder_in_network_mode(app_env, monkeypatch):
    client, out = app_env
    assert client.get("/api/health").json()["output_dir"] == str(out)
    monkeypatch.setenv("PLAQUE_REVIEWER_ACCESS_TOKEN", "s3cret-token")
    health = client.get("/api/health")
    assert health.status_code == 200 and "output_dir" not in health.json()
    assert str(out) not in health.text


def test_serve_lan_keeps_the_token_out_of_the_access_log():
    import logging
    from plaque_reviewer.tools import serve_lan

    token = "abcDEF123_-xyz"
    access = logging.getLogger("uvicorn.access")
    server = serve_lan.build_server(token, port=8765)
    try:
        assert any(isinstance(f, serve_lan.RedactToken) for f in access.filters)
        record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 0,
                                   '%s - "%s %s HTTP/%s" %d',
                                   ("10.0.0.2:5000", "GET", f"/?token={token}", "1.1", 200), None)
        for f in access.filters:
            f.filter(record)
        assert token not in record.getMessage() and "<token>" in record.getMessage()
    finally:
        for name in ("uvicorn.access", "uvicorn.error"):
            lg = logging.getLogger(name)
            for f in list(lg.filters):
                if isinstance(f, serve_lan.RedactToken):
                    lg.removeFilter(f)
    assert server.config.host == "0.0.0.0"


# --------------------------------------------------------------------------- #
# Start-up
# --------------------------------------------------------------------------- #
def test_lifespan_runs_start_up(app_env):
    from fastapi.testclient import TestClient
    from plaque_reviewer.app.main import app

    _client, out = app_env
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
    assert (out / "reviewer.log").exists()


def test_single_instance_lock(tmp_path, monkeypatch):
    from plaque_reviewer.app import __main__ as launcher

    settings.configure(str(tmp_path / "output"))
    try:
        settings.ensure_output_dirs()
        first = launcher.try_lock(launcher.lock_path())
        assert first is not None
        assert launcher.lock_path() == os.path.join(str(tmp_path / "output"), ".reviewer.lock")
        assert launcher.try_lock(launcher.lock_path()) is None      # second copy refused
        first.close()
        again = launcher.try_lock(launcher.lock_path())
        assert again is not None
        again.close()
        args = launcher.parse_args(["--port", "8123", "--no-browser"])
        assert args.port == 8123 and args.no_browser
        assert launcher.parse_args([]).port == 8000 and launcher.HOST == "127.0.0.1"
    finally:
        settings.configure()


def test_data_dirs_environment_variable(tmp_path, monkeypatch):
    default = os.path.join(settings.REPO_ROOT, settings.DEFAULT_RAW_DIR)
    try:
        monkeypatch.delenv("PLAQUE_REVIEWER_DATA_DIRS", raising=False)
        settings.configure(str(tmp_path / "output"))
        assert settings.DATA_DIRS[0] == default and settings.DATA_DIRS[1] == settings.PHANTOM_DIR
        a, b = str(tmp_path / "a"), str(tmp_path / "b")
        monkeypatch.setenv("PLAQUE_REVIEWER_DATA_DIRS", os.pathsep.join([a, b]))
        settings.configure(str(tmp_path / "output"))
        assert settings.DATA_DIRS[:3] == [a, b, settings.PHANTOM_DIR]
        assert default not in settings.DATA_DIRS
    finally:
        monkeypatch.delenv("PLAQUE_REVIEWER_DATA_DIRS", raising=False)
        settings.configure()
