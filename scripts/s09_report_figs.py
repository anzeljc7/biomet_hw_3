"""C1: vse slike (vektorski PDF) in LaTeX tabele za poročilo z enim ukazom.

Slog: širina enega IEEE stolpca (3.5 in), serifna pisava ~8 pt (kot besedilo).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.boxes import BLUE, GREEN, RED, draw_box
from src.data import ROOT, load_image

FIG = ROOT / "Report" / "figs"
TAB = ROOT / "results" / "tables"
RTAB = ROOT / "Report" / "tables"  # kopija za Overleaf (mapa Report/ je samostojna)
COL_W = 3.5

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"],  # Computer Modern kot v poročilu (lmodern)
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "grid.color": "#e0e0e0", "grid.linewidth": 0.5, "pdf.fonttype": 42,
})

# validirana kategorična paleta (fiksen vrstni red), barva = ekstraktor
COLORS = {"LBP": "#257de0", "HOG": "#f47230", "DSIFT": "#00b894", "FaceNet": "#f2a600"}
MARKERS = {"LBP": "o", "HOG": "s", "DSIFT": "^", "FaceNet": "D"}
STYLES = {"whole": (":", "whole image (II)"), "vj_cal": ("-", "VJ pipeline (III)"),
          "gt": ("--", "ground-truth crop")}


def fig_detection():
    """Primeri detekcij (GT / VJ / kalibriran) + histogram IoU na testu."""
    boxes = pd.read_csv(ROOT / "results" / "cache" / "vj_boxes.csv")
    from src.boxes import iou
    b = lambda r, p: tuple(int(r[f"{p}_{k}"]) for k in "xywh")
    test = boxes[boxes.split == "test"].copy()
    test["iou_vj"] = [iou(b(r, "gt"), b(r, "vj")) if r.detected else 0 for _, r in test.iterrows()]
    test["iou_cal"] = [iou(b(r, "gt"), b(r, "vj_cal")) if r.detected else 0 for _, r in test.iterrows()]

    det = test[test.detected]
    picks = [det.sort_values("iou_cal").iloc[int(q * (len(det) - 1))] for q in (0.9, 0.5, 0.03)]

    fig = plt.figure(figsize=(COL_W, 2.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], hspace=0.22, wspace=0.05)
    for k, r in enumerate(picks):
        ax = fig.add_subplot(gs[0, k])
        img = load_image(int(r.idx))
        img = draw_box(img, b(r, "gt"), GREEN, thickness=12)
        img = draw_box(img, b(r, "vj"), RED, thickness=12)
        img = draw_box(img, b(r, "vj_cal"), BLUE, thickness=12)
        ax.imshow(cv2.cvtColor(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB))
        ax.set_title(f"IoU {r.iou_vj:.2f} $\\rightarrow$ {r.iou_cal:.2f}", fontsize=7, pad=2)
        ax.axis("off")

    ax = fig.add_subplot(gs[1, :])
    bins = np.linspace(0, 1, 41)
    ax.hist(test.iou_vj, bins, color="#e04040", alpha=0.75, label="tuned VJ", edgecolor="white", lw=0.4)
    ax.hist(test.iou_cal, bins, color="#257de0", alpha=0.75, label="tuned VJ + box calibration",
            edgecolor="white", lw=0.4)
    ax.axvline(0.735, ls="--", c="#555", lw=0.8, label="best possible square box (0.735)")
    ax.set_xlabel("IoU with ground truth (test)"); ax.set_ylabel("images")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax.grid(axis="y")
    fig.savefig(FIG / "detection.pdf", bbox_inches="tight", pad_inches=0.02)


def _cmc_panel(ax, curves, feats, var, K=20):
    ks = np.arange(1, K + 1)
    for f in feats:
        for inp, (ls, _) in STYLES.items():
            c = curves[f"{f}|{inp}|{var}"][:K]
            ax.plot(ks, c, ls=ls, color=COLORS[f], lw=1.4 if inp == "vj_cal" else 1.0,
                    marker=MARKERS[f] if inp == "vj_cal" else None, markevery=[0, 4], ms=3.5)
    ax.set_xlabel("rank"); ax.set_xlim(1, K); ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.grid(True)


def _cmc_legend(fig, feats, ncol, y):
    h1 = [Line2D([], [], color=COLORS[f], marker=MARKERS[f], ms=3.5, lw=1.4, label=f) for f in feats]
    h2 = [Line2D([], [], color="#444", ls=ls, lw=1.1, label=lab) for ls, lab in STYLES.values()]
    fig.legend(handles=h1 + h2, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), columnspacing=1.0, handlelength=2.2)


def fig_cmc():
    """CMC krivulje. V poročilu: en stolpec, surove značilke (II vs III vs GT).
    Dodatno (results/figs): dve plošči, surove značilke in WPCA."""
    curves = np.load(ROOT / "results" / "cache" / "cmc.npz")
    feats = [f for f in COLORS if f"{f}|whole|base" in curves]

    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    _cmc_panel(ax, curves, feats, "base")
    ax.set_ylabel("recognition rate")
    _cmc_legend(fig, feats, ncol=4, y=-0.02)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIG / "cmc.pdf", bbox_inches="tight", pad_inches=0.02)

    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2 + 0.3, 2.2), sharey=True)
    for ax, var, title in zip(axes, ("base", "wpca"), ("(a) raw descriptors", "(b) whitened PCA")):
        _cmc_panel(ax, curves, feats, var); ax.set_title(title)
    axes[0].set_ylabel("recognition rate")
    _cmc_legend(fig, feats, ncol=7, y=-0.07)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ROOT / "results" / "figs" / "cmc_full.png", dpi=150, bbox_inches="tight")


def tab_detection():
    t = pd.read_csv(TAB / "detection.csv")
    cfg = json.load(open(TAB / "vj_best.json"))
    names = {"VJ privzeti": "VJ, defaults", "VJ uglašen": "VJ, tuned",
             "VJ uglašen + kalibracija": "VJ, tuned + calib.",
             "Prior okvir (brez detektorja)": "Mean box (no det.)"}
    lines = []
    for m, lab in names.items():
        tr = t[(t.split == "train") & (t.method == m)].iloc[0]
        te = t[(t.split == "test") & (t.method == m)].iloc[0]
        miss = "--" if np.isnan(te.no_detection) else f"{100 * te.no_detection:.1f}"
        lines.append(f"{lab} & {tr.mean_iou:.3f} & {te.mean_iou:.3f} & {te.median_iou:.3f} & "
                     f"{100 * te.iou_ge_05:.1f} & {100 * te.iou_ge_07:.1f} & {miss} \\\\")
    for d in (TAB, RTAB):
        (d / "detection.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("detection.tex:\n" + "\n".join(lines))
    print("best VJ params:", cfg["best"], "calibration:", [round(v, 3) for v in cfg["calibration"]])


def tab_recognition():
    r = pd.read_csv(TAB / "recognition.csv")
    get = lambda f, i, v, k: r[(r.feature == f) & (r.input == i) & (r.variant == v)][k].iloc[0] * 100
    lines = []
    for var, tag in (("base", ""), ("wpca", "+WPCA")):
        for f in COLORS:
            if r[(r.feature == f)].empty:
                continue
            cells = []
            for inp, v in (("whole", var), ("vj", var), ("vj_cal", var), ("vj_cal", "strict" if var == "base" else None), ("gt", var)):
                if v is None:
                    cells.append("--")
                    continue
                cells.append(f"{get(f, inp, v, 'rank1'):.1f}/{get(f, inp, v, 'rank5'):.1f}")
            lines.append(f"{f}{tag} & " + " & ".join(cells) + " \\\\")
        if var == "base":
            lines.append("\\midrule")
    for d in (TAB, RTAB):
        (d / "recognition.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("recognition.tex:\n" + "\n".join(lines))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RTAB.mkdir(exist_ok=True)
    tab_detection()
    tab_recognition()
    fig_detection()
    fig_cmc()
    print("Slike shranjene v Report/figs/")
