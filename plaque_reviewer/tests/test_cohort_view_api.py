"""Cohort page API on synthetic data.

Runs the real app against a temporary output folder. With no sweep the page must
say that nothing is available (never a server error); with a small synthetic
sweep the group statistics must equal an independent computation from the same
table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plaque_reviewer.app import settings

CUTS = [1.0, 1.5, 2.0]
TISSUES = ["Brain", "L-Eye", "R-Eye"]
MICE = {"FAD": ["FAD1", "FAD2", "FAD3", "FAD4"], "WT": ["WT1", "WT2", "WT3"]}
SLICES = ["S1", "S2"]
TISSUE_PX = 1024 * 1024


def _client_available() -> bool:
    try:
        from fastapi.testclient import TestClient
        from plaque_reviewer.app.main import app

        TestClient(app)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _client_available(), reason="API tests need httpx (test-only)")


@pytest.fixture()
def app_env(tmp_path):
    """The app on an empty temporary output folder, seeing no image folders."""
    from fastapi.testclient import TestClient
    from plaque_reviewer.app.main import app

    out = tmp_path / "output"
    settings.configure(str(out))
    empty = tmp_path / "no_images"
    empty.mkdir()
    settings.DATA_DIRS = [str(empty), settings.PHANTOM_DIR]
    try:
        yield TestClient(app, raise_server_exceptions=False), out
    finally:
        settings.configure()


def _variant() -> str:
    from plaque_reviewer.tools import sensitivity_sweep

    return sensitivity_sweep.FROZEN_VARIANT


def _write_sweep(out) -> pd.DataFrame:
    """A per_field.csv in the sweep's format: every mouse, tissue, slice and cut."""
    rng = np.random.default_rng(7)
    rows = []
    for genotype, mice in MICE.items():
        for mouse in mice:
            for tissue in TISSUES:
                for sl in SLICES:
                    base = rng.uniform(2000, 6000) if genotype == "FAD" else rng.uniform(0, 300)
                    for cut in CUTS:
                        px = int(base / cut)
                        count = int(px // 400)
                        rows.append({
                            "variant": _variant(), "cut": cut,
                            "Filename": f"{mouse}{tissue.replace('-', '')}520{sl}.tif",
                            "MouseID": mouse, "Genotype": genotype, "Tissue": tissue, "Slice": sl,
                            "Plaque_Count": count, "Plaque_Px": px, "Tissue_Px": TISSUE_PX,
                            "Plaque_Burden_Pct": 100.0 * px / TISSUE_PX,
                            "Tissue_Area_um2": TISSUE_PX * 0.01,
                            "Plaque_Density_per_mm2": count / (TISSUE_PX * 0.01) * 1e6,
                        })
    per_field = pd.DataFrame(rows)
    folder = out / "sensitivity_sweep"
    folder.mkdir(parents=True)
    per_field.to_csv(folder / "per_field.csv", index=False)
    return per_field


def test_empty_folder_says_nothing_is_available(app_env):
    client, _ = app_env
    r = client.get("/api/cohort")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is False and body["sources"] == []

    r = client.get("/api/cohort/summary", params={"variant": _variant()})
    assert r.status_code == 404 and "not available" in r.json()["detail"]
    r = client.get("/api/cohort/fields", params={"variant": _variant(), "cut": 1.5})
    assert r.status_code == 404


def test_recompute_without_fields_is_refused_cleanly(app_env):
    client, _ = app_env
    r = client.post("/api/cohort/recompute")
    assert r.status_code == 400, r.text
    assert "no analysable fields" in r.json()["detail"]


def test_synthetic_sweep_statistics_equal_an_independent_computation(app_env):
    client, out = app_env
    per_field = _write_sweep(out)

    overview = client.get("/api/cohort").json()
    assert overview["available"] is True
    assert overview["source"]["kind"] == "sweep"
    assert overview["cuts"] == CUTS
    assert _variant() in [v["id"] for v in overview["variants"]]

    r = client.get("/api/cohort/summary", params={"variant": _variant()})
    assert r.status_code == 200, r.text
    tests = {(t["cut"], t["Tissue"]): t for t in r.json()["tests"]}
    assert len(tests) == len(CUTS) * (len(TISSUES) + 1)      # + Retina

    mouse_means = per_field.groupby(["cut", "Tissue", "Genotype", "MouseID"]).Plaque_Burden_Pct.mean()
    for (cut, tissue), t in tests.items():
        assert (t["n_FAD"], t["n_WT"]) == (len(MICE["FAD"]), len(MICE["WT"]))
        assert 0 < t["p_floor"] <= t["p_exact"] <= 1
        if tissue == "Retina":       # mean of the two eyes' means, per mouse
            eyes = mouse_means.loc[cut].loc[["L-Eye", "R-Eye"]]
            want = eyes.groupby(level=["Genotype", "MouseID"]).mean().loc["FAD"].mean()
        else:
            want = mouse_means.loc[(cut, tissue, "FAD")].mean()
        assert t["FAD_mean"] == pytest.approx(want, abs=1e-4)
    # Every FAD mouse is above every WT mouse here, so the exact test reaches its floor.
    assert all(t["p_exact"] == pytest.approx(t["p_floor"]) for t in tests.values())


def test_fields_and_export_on_a_synthetic_sweep(app_env):
    client, out = app_env
    _write_sweep(out)

    r = client.get("/api/cohort/fields", params={"variant": _variant(), "brain_cut": 1.0, "eye_cut": 2.0})
    assert r.status_code == 200, r.text
    rows = pd.DataFrame(r.json()["rows"])
    n_mice = sum(len(m) for m in MICE.values())
    assert len(rows) == n_mice * len(TISSUES) * len(SLICES)

    r = client.post("/api/cohort/export", json={"variant": _variant(), "brain_cut": 1.0, "eye_cut": 2.0})
    assert r.status_code == 200, r.text
    for path in r.json().values():
        assert path.startswith(str(out / "cohort_view"))
        assert len(pd.read_csv(path)) > 0


def test_unknown_option_is_a_clean_400(app_env):
    client, out = app_env
    _write_sweep(out)
    r = client.get("/api/cohort/summary", params={"variant": "no-such-option"})
    assert r.status_code == 400
