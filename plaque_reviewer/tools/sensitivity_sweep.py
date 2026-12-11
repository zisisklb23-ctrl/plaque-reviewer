#!/usr/bin/env python3
"""Burden against sensitivity, with one cut applied to every image.

Added 15 Oct 2026: run the automated detector on all images,
brain and both eyes, at the SAME sensitivity, and show burden as a function of
it. No manual correction is involved anywhere.

Unlike a per-tissue threshold grid (brain at 0.75 x the cut), every tissue here gets exactly the same ratio cut. The contrast
cut stays tied to it (RATIO_SEG["CONTRAST_PER_RATIO"]).

The same sweep is repeated for twelve detector options. Each is defined
absolutely, as the August detector ("thesis_aug": 520/580 ratio, one
median/MAD per field) plus the changes listed, so its meaning does not move
when config.RATIO_SEG's defaults do:

    thesis_aug       520/580 ratio, one median/MAD per field (August 2026)
    normdiff         (I520 - I580) / (I520 + I580)                      16 Oct
    radial           median/MAD vary with distance from the frame centre 16 Oct
    normdiff+radial  both: the detector frozen on 26 Oct 2026, saturation in either channel
    bg100, bg200     local-background scale 100 / 200 px instead of 40
    sat520           saturation counted at 520 only
    normdiff+radial+sat520  normdiff+radial with saturation at 520 only: the chosen
                     detector since 14 Nov 2026 (preset chosen_2026-11-14, decided 13 Nov)
    normdiff+sat520, radial+sat520   normdiff / radial with saturation at 520 only
    normdiff+radial+sat520+bg100/bg200  the chosen detector, local background 100 / 200 px

The first seven are the options chosen from on 26 Oct (kept as the record).
FIG5_OPTIONS are the seven options rebased on 520-only saturation (14 Nov 2026): the
score x normalisation factorial (sat520, normdiff+sat520, radial+sat520, chosen) and
three single changes of the chosen detector (bg100, bg200, saturation in either
channel = normdiff+radial).

Built-in controls, either failure aborts the run: "thesis_aug" at the August
operating points (1.0 in the eyes, 0.75 in brain) must reproduce the archived
cohort_burden.csv exactly, and the chosen option (config.DEFAULT_DETECTOR_PRESET's
SWEEP_VARIANT) at its cut (+1.5) must reproduce the current cohort_burden.csv when
that table was made by that preset. (Names FROZEN_* below mean "the default
preset's"; kept for the tools that import them.) Run it in the repo venv (scikit-image 0.24.0); newer scikit-image moves
four fields by one small object.

    venv/bin/python -m plaque_reviewer.tools.sensitivity_sweep [--variants thesis_aug,radial] [--jobs 8]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage import io

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

from plaque_reviewer.config import (  # noqa: E402
    DEFAULT_DETECTOR_PRESET, DETECTOR_PRESETS, RATIO_SEG,
)
from plaque_reviewer.pipelines.run_cohort_analysis import load_fovs  # noqa: E402
from plaque_reviewer.src.core.ratio_segmentation import (  # noqa: E402
    detector_config, evidence_maps, mask_from_evidence, measure,
)

OUT = os.path.join(REPO, "plaque_reviewer", "output", "sensitivity_sweep")
PUBLISHED = os.path.join(REPO, "plaque_reviewer", "output", "cohort_analysis", "cohort_burden.csv")
ARCHIVED = os.path.join(REPO, "plaque_reviewer", "output", "_archive", "2026-10-26_previous_detector",
                        "cohort_analysis", "cohort_burden.csv")
CUTS = [round(float(c), 2) for c in np.arange(0.5, 5.0001, 0.25)]
TISSUES = ["Brain", "L-Eye", "R-Eye"]
RINGS = 8   # equal-pixel rings for the radial diagnostic

# The August detector, without its per-tissue scale: the sweep applies each
# cut as it is, the same in every tissue.
_AUG = detector_config("thesis_aug")
_AUG.pop("TISSUE_SENSITIVITY_SCALE", None)
# August operating points as applied cuts (cut x tissue scale): brain 0.75, eyes 1.0.
AUG_POINT = {t: DETECTOR_PRESETS["thesis_aug"]["RATIO_K"] * s
             for t, s in DETECTOR_PRESETS["thesis_aug"]["TISSUE_SENSITIVITY_SCALE"].items()}
# The chosen (default-preset) detector and its cut, as a sweep option and grid
# point: normdiff+radial+sat520 at 1.5 since 14 Nov 2026 (normdiff+radial before).
FROZEN_VARIANT = DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["SWEEP_VARIANT"]
FROZEN_CUT = float(DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["RATIO_K"])
FROZEN_POINT = {t: FROZEN_CUT for t in TISSUES}

# name -> (changes from the August detector, description). The full detector of
# each option is VARIANTS_CFG[name].
VARIANTS: Dict[str, tuple] = {
    "thesis_aug": ({}, "August 2026: 520/580 ratio, one median/MAD per field"),
    "normdiff": ({"RATIO_FORM": "normalised_difference"}, "Normalised ratio (I520 - I580)/(I520 + I580)"),
    "radial": ({"FIELD_NORMALISATION": "radial"}, "Cut varies with distance from the centre"),
    "normdiff+radial": ({"RATIO_FORM": "normalised_difference", "FIELD_NORMALISATION": "radial"},
                        "Normalised ratio and distance-dependent cut, saturation in either channel "
                        "(frozen 26 Oct 2026)"),
    "bg100": ({"BACKGROUND_SIGMA_PX": 100.0}, "Local background 100 px (9.8 um)"),
    "bg200": ({"BACKGROUND_SIGMA_PX": 200.0}, "Local background 200 px (19.5 um)"),
    "sat520": ({"SATURATION_CHANNELS": "520"}, "Saturation counted at 520 only"),
    "normdiff+radial+sat520": ({"RATIO_FORM": "normalised_difference", "FIELD_NORMALISATION": "radial",
                                "SATURATION_CHANNELS": "520"},
                               "Normalised ratio, distance-dependent cut, saturation at 520 only "
                               "(chosen 14 Nov 2026)"),
    "normdiff+sat520": ({"RATIO_FORM": "normalised_difference", "SATURATION_CHANNELS": "520"},
                        "Normalised ratio, one median/MAD per field, saturation at 520 only"),
    "radial+sat520": ({"FIELD_NORMALISATION": "radial", "SATURATION_CHANNELS": "520"},
                      "520/580 ratio, distance-dependent cut, saturation at 520 only"),
    "normdiff+radial+sat520+bg100": ({"RATIO_FORM": "normalised_difference", "FIELD_NORMALISATION": "radial",
                                      "SATURATION_CHANNELS": "520", "BACKGROUND_SIGMA_PX": 100.0},
                                     "Chosen detector, local background 100 px (9.8 um)"),
    "normdiff+radial+sat520+bg200": ({"RATIO_FORM": "normalised_difference", "FIELD_NORMALISATION": "radial",
                                      "SATURATION_CHANNELS": "520", "BACKGROUND_SIGMA_PX": 200.0},
                                     "Chosen detector, local background 200 px (19.5 um)"),
}
# The options chosen from on 26 Oct 2026, and the 520-only-saturation set since 14 Nov 2026.
OCT26_OPTIONS = ("thesis_aug", "normdiff", "radial", "normdiff+radial", "bg100", "bg200", "sat520")
FIG5_OPTIONS = ("sat520", "normdiff+sat520", "radial+sat520", "normdiff+radial+sat520",
                "normdiff+radial+sat520+bg100", "normdiff+radial+sat520+bg200", "normdiff+radial")
VARIANTS_CFG: Dict[str, Dict] = {name: {**_AUG, **over} for name, (over, _d) in VARIANTS.items()}

# The default preset must BE its sweep option, or the sweep would describe a
# detector the pipeline does not run. Same for the 26 Oct preset, which the
# controls still check against its record.
_frozen = detector_config(DEFAULT_DETECTOR_PRESET)
_frozen.pop("TISSUE_SENSITIVITY_SCALE", None)
assert {k: v for k, v in _frozen.items() if k != "RATIO_K"} == \
    {k: v for k, v in VARIANTS_CFG[FROZEN_VARIANT].items() if k != "RATIO_K"}, \
    "default preset and its sweep option disagree"
for _name in ("frozen_2026-10-26",):
    _p = detector_config(_name)
    _p.pop("TISSUE_SENSITIVITY_SCALE", None)
    assert {k: v for k, v in _p.items() if k != "RATIO_K"} == \
        {k: v for k, v in VARIANTS_CFG[DETECTOR_PRESETS[_name]["SWEEP_VARIANT"]].items() if k != "RATIO_K"}, \
        f"preset {_name} and its sweep option disagree"


# --------------------------------------------------------------------------- #
# Per-field work (runs in worker processes)
# --------------------------------------------------------------------------- #
def _radial_profile(ths_img, auto_img, mask, tissue) -> List[Dict]:
    """Ring medians of each channel and the ratio, for the field-correction question."""
    ped = float(RATIO_SEG["PEDESTAL_COUNTS"])
    from skimage import filters
    a = filters.gaussian(np.clip(ths_img.astype(float) - ped, 0, None), RATIO_SEG["SMOOTH_SIGMA_PX"])
    b = filters.gaussian(np.clip(auto_img.astype(float) - ped, 0, None), RATIO_SEG["SMOOTH_SIGMA_PX"])
    ratio = a / np.maximum(b, 1.0)
    h, w = a.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    edges = np.quantile(rr[tissue], np.linspace(0, 1, RINGS + 1))
    ring = np.clip(np.searchsorted(edges, rr, side="right") - 1, 0, RINGS - 1)
    out = []
    for i in range(RINGS):
        sel = (ring == i) & tissue
        rv = ratio[sel]
        med = float(np.median(rv))
        out.append({"ring": i, "r_px": float(np.median(rr[sel])),
                    "i520": float(np.median(a[sel])), "i580": float(np.median(b[sel])),
                    "ratio": med, "ratio_mad": float(1.4826 * np.median(np.abs(rv - med))),
                    "detected_pct": float(mask[sel].mean() * 100.0)})
    return out


def run_field(item: Dict, variants: List[str]) -> Dict:
    ths_img, auto_img = io.imread(item["ths"]), io.imread(item["auto"])
    rows, radial = [], []
    for name in variants:
        cfg = VARIANTS_CFG[name]
        maps = evidence_maps(ths_img, auto_img, cfg)
        if maps is None:
            continue
        for k in CUTS:
            mask, tissue, _diag = mask_from_evidence(maps, item["scale"], ratio_k=k, config=cfg)
            m = measure(mask, tissue, item["scale"])
            rows.append({"variant": name, "cut": k, **item["meta"], "Plaque_Count": m["Plaque_Count"],
                         "Plaque_Px": m["Plaque_Px"], "Tissue_Px": m["Tissue_Px"],
                         "Plaque_Burden_Pct": m["Plaque_Burden_Pct"],
                         "Tissue_Area_um2": m["Tissue_Area_um2"],
                         "Plaque_Density_per_mm2": m["Plaque_Density_per_mm2"]})
            if name == FROZEN_VARIANT and k == FROZEN_CUT:
                for r in _radial_profile(ths_img, auto_img, mask, tissue):
                    radial.append({**item["meta"], **r})
    return {"rows": rows, "radial": radial}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate(per_field: pd.DataFrame):
    keys = ["variant", "cut", "Genotype", "MouseID"]
    # Plaque density (plaques per mm2, added 22 Oct) is averaged exactly like
    # burden. Sweeps written before it existed lack the column and aggregate as before.
    density = "Plaque_Density_per_mm2" in per_field.columns
    extra = {"density": ("Plaque_Density_per_mm2", "mean")} if density else {}
    per_mouse = (per_field.groupby(keys + ["Tissue"])
                 .agg(burden=("Plaque_Burden_Pct", "mean"), n_fields=("Filename", "size"),
                      fields_detected=("Plaque_Count", lambda c: int((c > 0).sum())), **extra)
                 .reset_index())
    # Retina = mean of the two eyes' means, per mouse.
    eye_means = per_mouse[per_mouse.Tissue.isin(["L-Eye", "R-Eye"])]
    retina = (eye_means.groupby(keys)
              .agg(burden=("burden", "mean"), n_fields=("n_fields", "sum"),
                   fields_detected=("fields_detected", "sum"),
                   **({"density": ("density", "mean")} if density else {}))
              .reset_index().assign(Tissue="Retina"))
    per_mouse = pd.concat([per_mouse, retina], ignore_index=True)

    def sem(x):
        return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")

    summary = (per_mouse.groupby(["variant", "cut", "Tissue", "Genotype"])
               .agg(n_mice=("MouseID", "nunique"), mean_burden=("burden", "mean"),
                    sem_burden=("burden", sem), n_fields=("n_fields", "sum"),
                    fields_detected=("fields_detected", "sum"),
                    **({"mean_density": ("density", "mean"), "sem_density": ("density", sem)}
                       if density else {}))
               .reset_index())
    summary["pct_fields_detected"] = 100.0 * summary.fields_detected / summary.n_fields
    return per_mouse, summary


def _compare(per_field: pd.DataFrame, variant: str, point: Dict[str, float], table: str,
             label: str) -> str:
    """Every field of ``variant`` at ``point`` must equal its row in ``table``.

    In the repository every row of the table must be present and identical. In
    a review package that ships only a sample, every field that was run must
    match its row.
    """
    pub = pd.read_csv(table)
    pub["Filename"] = pub.Filename.map(os.path.basename)
    cur = per_field[per_field.variant == variant].copy()
    cur = cur[cur.cut == cur.Tissue.map(point)]
    m = cur.merge(pub, on="Filename", suffixes=("", "_pub"))
    bad = m[(m.Plaque_Px != m.Plaque_Px_pub) | (m.Plaque_Count != m.Plaque_Count_pub)
            | (m.Tissue_Px != m.Tissue_Px_pub)]
    full_run = len(cur) >= len(pub)
    if len(bad) or len(m) != (len(pub) if full_run else len(cur)):
        raise SystemExit(
            f"CONTROL FAILED ({label}): {len(m)} fields compared, {len(bad)} differ from "
            f"{os.path.relpath(table, REPO)}: {', '.join(bad.Filename)}\n"
            "The sweep would not describe that detector.")
    scope = "all" if full_run else "every field run; a sample of"
    pts = ", ".join(f"{t} {point[t]:g}" for t in TISSUES)
    return f"{label}: {len(m)} fields of '{variant}' at {pts} equal {os.path.relpath(table, REPO)} ({scope} {len(pub)})"


def control(per_field: pd.DataFrame, published: str = PUBLISHED, archived: str = ARCHIVED) -> str:
    """The sweep must reproduce the tables the thesis reports.

    (1) "thesis_aug" at the August operating points equals the archived August
    table. (2) The chosen option at +1.5 equals the current cohort_burden.csv,
    checked only when that table says it was made by the default preset (a
    package or a table from before the freeze skips it, with a note).
    """
    out = []
    if os.path.exists(archived) and "thesis_aug" in set(per_field.variant):
        out.append(_compare(per_field, "thesis_aug", AUG_POINT, archived, "August detector"))
    else:
        out.append("August detector: skipped (archived table or variant not present)")
    made_by = None
    if os.path.exists(published):
        cols = pd.read_csv(published, nrows=1).columns
        made_by = pd.read_csv(published, usecols=["Detector_Preset"]).Detector_Preset.unique().tolist() \
            if "Detector_Preset" in cols else []
    if made_by == [DEFAULT_DETECTOR_PRESET] and FROZEN_VARIANT in set(per_field.variant):
        out.append(_compare(per_field, FROZEN_VARIANT, FROZEN_POINT, published, "chosen detector"))
    else:
        out.append(f"chosen detector: skipped ({os.path.relpath(published, REPO)} not made by "
                   f"{DEFAULT_DETECTOR_PRESET})")
    return "; ".join(out)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
GENO = {"FAD": ("#eb6834", "5xFAD"), "WT": ("#2a78d6", "Wild-type")}
VARIANT_STYLE = {"thesis_aug": ("#2a78d6", "o"), "normdiff": ("#eb6834", "s"), "radial": ("#1baf7a", "^"),
                 "normdiff+radial": ("#eda100", "D"), "bg100": ("#e87ba4", "v"),
                 "bg200": ("#008300", "P"), "sat520": ("#6250d6", "X"),
                 "normdiff+radial+sat520": ("#0b0b0b", "*"), "normdiff+sat520": ("#c0461b", "s"),
                 "radial+sat520": ("#11795a", "^"), "normdiff+radial+sat520+bg100": ("#b3507a", "v"),
                 "normdiff+radial+sat520+bg200": ("#005a00", "P")}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


TICKS = [0, 0.01, 0.1, 1, 10]


def _zero_log(ax, axis="y"):
    """Log above 0.01 %, linear to a true 0 below it, so 'no detection' reads as 0."""
    setter = ax.set_yscale if axis == "y" else ax.set_xscale
    setter("symlog", linthresh=0.01, linscale=0.4)
    ticks = ax.set_yticks if axis == "y" else ax.set_xticks
    labels = ax.set_yticklabels if axis == "y" else ax.set_xticklabels
    ticks(TICKS)
    labels(["0", "0.01", "0.1", "1", "10"])
    (ax.set_ylim if axis == "y" else ax.set_xlim)(-0.002, 20)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "axes.titlesize": 11, "axes.titlecolor": INK, "axes.labelcolor": INK2,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    return plt


def fig_burden(summary, per_mouse, variant, path, title, point=None):
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    s = summary[summary.variant == variant]
    pm = per_mouse[per_mouse.variant == variant]
    for j, tissue in enumerate(TISSUES):
        top, bot = axes[0, j], axes[1, j]
        for geno, (color, label) in GENO.items():
            g = s[(s.Tissue == tissue) & (s.Genotype == geno)].sort_values("cut")
            if g.empty:          # no fields of this tissue for this group
                continue
            for _mid, mouse in pm[(pm.Tissue == tissue) & (pm.Genotype == geno)].groupby("MouseID"):
                mouse = mouse.sort_values("cut")
                top.plot(mouse.cut, mouse.burden, color=color, alpha=0.18, linewidth=0.8)
            lo = (g.mean_burden - g.sem_burden.fillna(0)).clip(lower=0)
            hi = g.mean_burden + g.sem_burden.fillna(0)
            top.fill_between(g.cut, lo, hi, color=color, alpha=0.15, linewidth=0)
            top.plot(g.cut, g.mean_burden, color=color, linewidth=2,
                     label=f"{label} (n={int(g.n_mice.max())} mice)")
            bot.plot(g.cut, g.pct_fields_detected, color=color, linewidth=2, marker="o", markersize=4)
        _zero_log(top)
        top.set_title(tissue)
        if point:
            top.axvline(point[tissue], color=MUTED, linewidth=1, linestyle=":")
        bot.set_ylim(-3, 103)
        bot.set_xlabel("Ratio cut (lower = more sensitive)")
        for ax in (top, bot):
            _style(ax)
        if j == 0:
            top.set_ylabel("Plaque burden, % of field")
            bot.set_ylabel("Fields with any detection, %")
            top.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Mouse means; thick line = group mean, band = SEM, faint lines = single mice. Log scale above 0.01 %, 0 = nothing detected. "
             "Same cut for every tissue. Dotted line = the chosen operating point (+1.5).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_variant_grid(summary, variants, path):
    plt = _plt()
    fig, axes = plt.subplots(len(variants), 3, figsize=(12, 2.4 * len(variants)), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, v in enumerate(variants):
        for j, tissue in enumerate(TISSUES):
            ax = axes[i, j]
            for geno, (color, label) in GENO.items():
                g = summary[(summary.variant == v) & (summary.Tissue == tissue) & (summary.Genotype == geno)].sort_values("cut")
                ax.plot(g.cut, g.mean_burden, color=color, linewidth=2, label=label)
            _zero_log(ax)
            _style(ax)
            if i == 0:
                ax.set_title(tissue)
            if j == 0:
                ax.set_ylabel(v, fontsize=9)
            if i == len(variants) - 1:
                ax.set_xlabel("Ratio cut")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Mean burden (% of field) against the cut, for each detector option",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_separation(summary, variants, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for j, tissue in enumerate(TISSUES):
        ax = axes[j]
        for v in variants:
            color, marker = VARIANT_STYLE[v]
            s = summary[(summary.variant == v) & (summary.Tissue == tissue)]
            wt = s[s.Genotype == "WT"].set_index("cut").mean_burden
            fad = s[s.Genotype == "FAD"].set_index("cut").mean_burden
            x, y = wt, fad.reindex(wt.index)
            ax.plot(x, y, color=color, linewidth=1.6, marker=marker, markersize=5, label=v)
        ax.plot([0, 20], [0, 20], color=AXIS, linewidth=1, linestyle="--")
        _zero_log(ax, "x")
        _zero_log(ax, "y")
        ax.set_title(tissue)
        ax.set_xlabel("Wild-type mean burden, % (false positives)")
        _style(ax)
        if j == 0:
            ax.set_ylabel("5xFAD mean burden, %")
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    fig.suptitle("How well each option separates 5xFAD from wild-type: one point per cut. "
                 "Further above the dashed line is better.", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_radial(radial: pd.DataFrame, path):
    plt = _plt()
    r = radial.copy()
    r["Region"] = np.where(r.Tissue == "Brain", "Brain", "Retina")
    for col in ("i520", "i580", "ratio", "ratio_mad"):
        r[col + "_rel"] = r[col] / r.groupby("Filename")[col].transform("first")
    panels = [("i520_rel", "520 nm intensity (relative to centre)"),
              ("i580_rel", "580 nm intensity (relative to centre)"),
              ("ratio_rel", "520/580 ratio (relative to centre)"),
              ("ratio_mad_rel", "Ratio spread, MAD (relative to centre)"),
              ("detected_pct", f"Pixels detected, {FROZEN_VARIANT} at +{FROZEN_CUT:g}, %")]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.8))
    for ax, (col, label) in zip(axes, panels):
        for region, dash in (("Brain", "-"), ("Retina", "--")):
            for geno, (color, glabel) in GENO.items():
                g = r[(r.Region == region) & (r.Genotype == geno)].groupby("ring").agg(x=("r_px", "mean"), y=(col, "mean"))
                ax.plot(g.x, g.y, color=color, linestyle=dash, linewidth=2, marker="o", markersize=4,
                        label=f"{glabel}, {region.lower()}")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Distance from frame centre, px")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK2)
    fig.suptitle(f"Centre-to-edge profile, all fields ({RINGS} rings of equal pixel count)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma-separated; default: all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--published", default=PUBLISHED,
                    help="automated table to check the frozen option against")
    ap.add_argument("--archived", default=ARCHIVED,
                    help="archived August table to check the 'thesis_aug' option against")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s): {unknown}; choose from {list(VARIANTS)}")
    # the controls need the chosen option, the August one and the 26 Oct one
    for needed in (FROZEN_VARIANT, "thesis_aug", DETECTOR_PRESETS["frozen_2026-10-26"]["SWEEP_VARIANT"]):
        if needed not in variants:
            variants.insert(0, needed)

    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("sweep")
    fovs = load_fovs(os.path.join(REPO, "data", "FAD"), log) + \
        load_fovs(os.path.join(REPO, "data", "WT"), log)
    items = [{"ths": f["Paths"]["ThS"], "auto": f["Paths"]["Auto"], "scale": f["_scale"],
              "meta": {"Filename": os.path.basename(f["Paths"]["ThS"]), "MouseID": f["MouseID"],
                       "Genotype": f["Genotype"], "Tissue": f["Tissue"], "Slice": f["Slice"]}}
             for f in fovs]
    if not items:
        raise SystemExit("No analysable 520/580 field pairs were found in the raw-data folders "
                         "(FAD and WT), so there is nothing to sweep.")
    print(f"{len(items)} fields x {len(variants)} variants x {len(CUTS)} cuts, {args.jobs} workers")

    results = Parallel(n_jobs=args.jobs, verbose=0)(delayed(run_field)(it, variants) for it in items)
    per_field = pd.DataFrame([r for res in results for r in res["rows"]])
    radial = pd.DataFrame([r for res in results for r in res["radial"]])
    ctrl = control(per_field, args.published, args.archived)
    print(f"control: {ctrl}")

    per_mouse, summary = aggregate(per_field)
    os.makedirs(args.out, exist_ok=True)
    per_field.to_csv(os.path.join(args.out, "per_field.csv"), index=False)
    per_mouse.to_csv(os.path.join(args.out, "per_mouse.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    radial.to_csv(os.path.join(args.out, "radial_profile.csv"), index=False)

    try:
        import matplotlib  # noqa: F401  (figures are optional; the tables are the result)
        have_mpl = True
    except ImportError:
        have_mpl = False
    if have_mpl:
        fig_burden(summary, per_mouse, FROZEN_VARIANT, os.path.join(args.out, "fig1_burden_vs_sensitivity.png"),
                   "Automated detection only, chosen detector: burden against the cut, the same cut on every image",
                   point=FROZEN_POINT)
        fig_variant_grid(summary, variants, os.path.join(args.out, "fig2_all_options.png"))
        fig_separation(summary, variants, os.path.join(args.out, "fig3_separation.png"))
        fig_radial(radial, os.path.join(args.out, "fig4_centre_to_edge.png"))
    else:
        print("matplotlib is not installed: tables written, figures skipped "
              "(the Plaque Reviewer's Cohort page draws the same charts)")

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                         capture_output=True, text=True).stdout.strip()
    import skimage
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump({"run_at": dt.datetime.now().isoformat(timespec="seconds"), "git_head": sha,
                   "python": sys.version.split()[0], "scikit_image": skimage.__version__,
                   "n_fields": len(items), "cuts": CUTS, "same_cut_all_tissues": True,
                   "contrast_per_ratio": RATIO_SEG["CONTRAST_PER_RATIO"],
                   "variants": {v: {"changes_from_august": VARIANTS[v][0], "description": VARIANTS[v][1],
                                    "detector": VARIANTS_CFG[v]} for v in variants},
                   "frozen": {"variant": FROZEN_VARIANT, "cut": FROZEN_CUT, "preset": DEFAULT_DETECTOR_PRESET},
                   "control": ctrl},
                  fp, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
