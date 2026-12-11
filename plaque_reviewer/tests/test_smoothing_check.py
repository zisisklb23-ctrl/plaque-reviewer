"""The Review page's smoothing check (opt-in, display only).

* Classification on a synthetic field whose answer is known by construction: a
  solid bright disk survives the detector with or without pre-smoothing
  (robust); a disk painted as a one-pixel checkerboard is a solid object after
  smoothing, but without smoothing its pixels share no edge, so the minimum
  object size removes every one of them (smoothing-dependent).
* The endpoint's contract, its cache, and that the default path (open, preview,
  save, export) never runs it and returns the same bytes whether or not it ran.

Synthetic images and temporary output folders only.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
import tifffile

from plaque_reviewer.app import settings
from plaque_reviewer.config import COHORT_40X_SCALE_UM_PX, DEFAULT_DETECTOR_PRESET, REVIEWER
from plaque_reviewer.src.core.ratio_segmentation import config_hash, detector_config, segment_by_ratio

STATIC = os.path.join(os.path.dirname(__file__), "..", "app", "static")
SIZE = 256
SOLID = (70, 70, 15)       # centre row, centre column, radius
CHECKER = (180, 180, 15)


def _disk(cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.indices((SIZE, SIZE))
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def synthetic_pair(seed: int = 0):
    """A frame-filling 520/580 pair with one robust and one smoothing-dependent object."""
    cfg = detector_config()
    rng = np.random.default_rng(seed)
    base = float(cfg["PEDESTAL_COUNTS"]) + 4000.0
    auto = base + rng.normal(0.0, 150.0, (SIZE, SIZE))
    ths = base + rng.normal(0.0, 150.0, (SIZE, SIZE))
    yy, xx = np.indices((SIZE, SIZE))
    ths[_disk(*SOLID)] += 6000.0
    ths[_disk(*CHECKER) & ((yy + xx) % 2 == 0)] += 6000.0
    return ths.astype(np.uint16), auto.astype(np.uint16)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def test_known_answer_on_a_synthetic_field():
    from plaque_reviewer.app.services.smoothing_service import classify_smoothing_dependence

    cfg = detector_config()
    before = dict(cfg)
    ths, auto = synthetic_pair()
    k = float(cfg["RATIO_K"])
    r = classify_smoothing_dependence(ths, auto, COHORT_40X_SCALE_UM_PX, k, cfg, 0.0)

    assert cfg == before                                   # the caller's config is not modified
    normal = segment_by_ratio(ths, auto, COHORT_40X_SCALE_UM_PX, ratio_k=k, config=cfg)
    assert np.array_equal(r["mask"], normal[0])            # the normal mask IS the detector's mask
    assert (r["n_objects"], r["n_robust"], r["n_dependent"]) == (2, 1, 1)

    solid, checker = _disk(*SOLID), _disk(*CHECKER)
    assert r["mask"][solid].all() and r["mask"][checker].any()
    assert not r["dependent"][solid].any()                 # robust
    assert r["dependent"][checker & r["mask"]].all()       # smoothing-dependent, whole object
    assert not r["comparison_mask"][checker].any()         # sigma 0 finds nothing there
    assert r["comparison_mask"][solid].any()
    assert not (r["dependent"] & ~r["mask"]).any()


def test_comparison_at_the_detectors_own_sigma_marks_nothing():
    from plaque_reviewer.app.services.smoothing_service import classify_smoothing_dependence

    cfg = detector_config()
    ths, auto = synthetic_pair(seed=3)
    r = classify_smoothing_dependence(ths, auto, COHORT_40X_SCALE_UM_PX, float(cfg["RATIO_K"]), cfg,
                                      float(cfg["SMOOTH_SIGMA_PX"]))
    assert r["n_objects"] > 0 and r["n_dependent"] == 0


def test_summary_numbers():
    from plaque_reviewer.app.services import image_service as ims
    from plaque_reviewer.app.services.smoothing_service import classify_smoothing_dependence, summarise

    cfg = detector_config()
    ths, auto = synthetic_pair()
    r = classify_smoothing_dependence(ths, auto, COHORT_40X_SCALE_UM_PX, float(cfg["RATIO_K"]), cfg, 0.0)
    s = summarise(r)
    tissue_px = r["tissue"].sum()
    assert s["dependent_area_pct"] == pytest.approx(r["dependent"].sum() / r["mask"].sum() * 100)
    assert s["burden_pct"] == pytest.approx(r["mask"].sum() / tissue_px * 100)
    assert s["comparison_burden_pct"] == pytest.approx(r["comparison_mask"].sum() / tissue_px * 100)
    assert np.array_equal(ims.packed_bytes_to_mask(s["dependent_packed_b64"], r["mask"].shape), r["dependent"])
    (y0, x0, y1, x1), = s["dependent_boxes"]
    cy, cx, rad = CHECKER
    assert y0 <= cy - rad + 1 and y1 >= cy + rad and x0 <= cx - rad + 1 and x1 >= cx + rad


def test_detector_configuration_is_untouched():
    assert config_hash(detector_config("chosen_2026-11-14")) == "b483bab9fda2"
    assert "SMOOTHING_CHECK" not in detector_config()
    assert REVIEWER["SMOOTHING_CHECK"]["COMPARISON_SIGMA_PX"] == 0.0


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #
def _client_available() -> bool:
    try:
        from fastapi.testclient import TestClient
        from plaque_reviewer.app.main import app

        TestClient(app)
        return True
    except Exception:
        return False


api = pytest.mark.skipif(not _client_available(), reason="API tests need httpx (test-only)")


@pytest.fixture()
def check_env(tmp_path, monkeypatch):
    """The app on a temporary output folder and one synthetic brain field."""
    out = tmp_path / "output"
    out.mkdir()
    folder = tmp_path / "raw" / "FAD" / "FAD3" / "FAD3Brain"
    folder.mkdir(parents=True)
    ths, auto = synthetic_pair()
    path = str(folder / "FAD3Brain520S1.tif")
    tifffile.imwrite(path, ths)
    tifffile.imwrite(str(folder / "FAD3Brain580S1.tif"), auto)

    from fastapi.testclient import TestClient
    from plaque_reviewer.app.services import pipeline_service as ps
    from plaque_reviewer.app.services import smoothing_service as sms

    settings.configure(str(out), data_dirs=[str(tmp_path / "raw")])
    ps.reset_crawler()
    sms.cache_clear()
    from plaque_reviewer.app.main import app

    try:
        yield TestClient(app, raise_server_exceptions=False), path, out, sms
    finally:
        sms.cache_clear()
        settings.configure()
        ps.reset_crawler()


CONTRACT = {"n_objects", "n_robust", "n_dependent", "dependent_area_pct", "burden_pct",
            "comparison_burden_pct", "comparison_count", "dependent_packed_b64", "dependent_boxes",
            "width", "height", "detector", "k", "k_source", "cut", "smooth_sigma_px",
            "comparison_sigma_px", "display"}


@api
def test_endpoint_contract(check_env):
    client, path, _out, _sms = check_env
    r = client.post("/api/process/smoothing_check", json={"ths_path": path})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == CONTRACT
    assert (body["n_objects"], body["n_robust"], body["n_dependent"]) == (2, 1, 1)
    assert body["detector"] == DEFAULT_DETECTOR_PRESET
    assert body["k_source"] == "detector_default"
    assert body["k"] == detector_config()["RATIO_K"]
    assert (body["smooth_sigma_px"], body["comparison_sigma_px"]) == (1.5, 0.0)
    assert (body["width"], body["height"]) == (SIZE, SIZE)
    assert set(body["display"]) == {"colour", "ring_dash_px", "ring_pad_px", "label_dependent",
                                    "label_robust", "help"}
    assert "not mean it is not a plaque" in body["display"]["help"]

    # The detector mask the Review page opens with is the one classified.
    from plaque_reviewer.app.services import image_service as ims
    opened = client.post("/api/process/single", json={"ths_path": path}).json()
    mask = ims.packed_bytes_to_mask(opened["mask_packed_b64"], (SIZE, SIZE))
    dependent = ims.packed_bytes_to_mask(body["dependent_packed_b64"], (SIZE, SIZE))
    assert not (dependent & ~mask).any()
    assert body["burden_pct"] == pytest.approx(opened["metrics"]["Plaque_Burden_Pct"])


@api
def test_endpoint_refusals(check_env):
    client, path, _out, _sms = check_env
    assert client.post("/api/process/smoothing_check",
                       json={"ths_path": path, "k": REVIEWER["K_MAX"] + 1}).status_code == 422
    assert client.post("/api/process/smoothing_check",
                       json={"ths_path": path + ".missing.tif"}).status_code == 404


@api
def test_cache_per_field_and_sensitivity(check_env, monkeypatch):
    client, path, _out, sms = check_env
    calls = []
    real = sms.classify_smoothing_dependence
    monkeypatch.setattr(sms, "classify_smoothing_dependence",
                        lambda *a, **kw: calls.append(a[3]) or real(*a, **kw))
    post = lambda **kw: client.post("/api/process/smoothing_check", json={"ths_path": path, **kw})  # noqa: E731

    first = post().json()
    assert post().json() == first and len(calls) == 1                      # same field and cut: cached
    assert post(k=detector_config()["RATIO_K"]).json()["n_objects"] == first["n_objects"]
    assert len(calls) == 1                                                  # same cut, asked explicitly
    post(k=2.0)
    assert len(calls) == 2                                                  # another cut: computed
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    post()
    assert len(calls) == 3                                                  # the file changed: computed
    assert sms.cache_info()["hits"] == 2

    monkeypatch.setitem(sms.SETTINGS, "CACHE_ENTRIES", 2)
    for k in (2.5, 3.0, 3.5):
        post(k=k)
    assert sms.cache_info()["entries"] == 2                                 # bounded, oldest dropped


@api
def test_default_path_never_runs_the_check(check_env, monkeypatch):
    client, path, _out, sms = check_env

    def refuse(*_a, **_kw):
        raise AssertionError("the smoothing check ran on the default path")

    monkeypatch.setattr(sms, "classify_smoothing_dependence", refuse)
    assert client.post("/api/process/single", json={"ths_path": path}).status_code == 200
    assert client.post("/api/process/single?use_model=true", json={"ths_path": path}).status_code == 200
    assert client.post("/api/threshold/preview", json={"ths_path": path, "k": 2.0}).status_code == 200
    assert client.post("/api/corrections/save", json={
        "ths_path": path, "version_message": "edit",
        "corrections": [{"type": "erase", "pixels": [[70, 70]], "brush_size": 8}]}).status_code == 200
    assert client.post("/api/export/fov", json={"ths_path": path}).status_code == 200
    assert client.post("/api/process/channels", json={"ths_path": path}).status_code == 200
    assert sms.cache_info() == {"hits": 0, "misses": 0, "entries": 0}


def _tree(root) -> dict:
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            if name.endswith(".log"):
                continue
            with open(p, "rb") as fp:
                out[os.path.relpath(p, root)] = fp.read()
    return out


@api
def test_check_changes_no_response_and_writes_nothing(check_env):
    client, path, out, _sms = check_env
    client.post("/api/corrections/save", json={
        "ths_path": path, "version_message": "edit",
        "corrections": [{"type": "erase", "pixels": [[70, 70]], "brush_size": 8}]})
    client.post("/api/export/fov", json={"ths_path": path})
    before_files = _tree(out)
    before = [client.post("/api/process/single", json={"ths_path": path}).content,
              client.post("/api/threshold/preview", json={"ths_path": path, "k": 2.0}).content,
              client.get("/api/corrections/history/" + path).content]

    assert client.post("/api/process/smoothing_check", json={"ths_path": path}).status_code == 200
    assert client.post("/api/process/smoothing_check", json={"ths_path": path, "k": 2.0}).status_code == 200

    after = [client.post("/api/process/single", json={"ths_path": path}).content,
             client.post("/api/threshold/preview", json={"ths_path": path, "k": 2.0}).content,
             client.get("/api/corrections/history/" + path).content]
    assert after == before
    assert _tree(out) == before_files    # no record, table, mask, overlay or model written


@api
def test_edits_are_not_classified_and_saved_cut_is_used(check_env):
    client, path, _out, _sms = check_env
    post = lambda **kw: client.post("/api/process/smoothing_check", json={"ths_path": path, **kw}).json()  # noqa: E731
    untouched = post()

    # Erasing the robust object changes the saved mask, not the check: it
    # describes the detector's own objects.
    client.post("/api/corrections/save", json={
        "ths_path": path, "version_message": "erase",
        "corrections": [{"type": "erase", "pixels": [[70, 70]], "brush_size": 20}]})
    edited = post()
    assert {k: edited[k] for k in CONTRACT - {"display"}} == {k: untouched[k] for k in CONTRACT - {"display"}}

    # A saved sensitivity change: the check follows the cut the mask was made at.
    client.post("/api/corrections/save", json={
        "ths_path": path, "version_message": "cut",
        "corrections": [{"type": "threshold_adjust", "new_k": 2.0}]})
    saved = post()
    assert (saved["k"], saved["k_source"]) == (2.0, "saved_corrections")
    asked = post(k=2.0)
    assert asked["k_source"] == "request"
    assert {k: asked[k] for k in CONTRACT - {"k_source"}} == {k: saved[k] for k in CONTRACT - {"k_source"}}


# --------------------------------------------------------------------------- #
# Front end
# --------------------------------------------------------------------------- #
def _static(name: str) -> str:
    with open(os.path.join(STATIC, name), encoding="utf-8") as fp:
        return fp.read()


def test_toggle_is_off_by_default_and_the_page_asks_only_when_it_is_on():
    html = _static("index.html")
    tag = re.search(r"<input[^>]*id=\"smoothing-check\"[^>]*>", html).group(0)
    assert 'type="checkbox"' in tag and "checked" not in tag.replace('id="smoothing-check"', "")
    assert 'autocomplete="off"' in tag             # a reload never restores it switched on
    assert 'id="smooth-block" class="smooth-block hidden"' in html

    js = "".join(_static(n) for n in ("app.js", "canvas.js", "metrics.js", "tools.js", "sidebar.js",
                                      "cohort.js", "undo.js", "shortcuts.js"))
    assert js.count("/api/process/smoothing_check") == 1
    app_js = _static("app.js")
    body = app_js[app_js.index("async function loadSmoothing()"):app_js.index("function renderSmoothing()")]
    assert body.index("if (!smoothingOn())") < body.index("/api/process/smoothing_check")
