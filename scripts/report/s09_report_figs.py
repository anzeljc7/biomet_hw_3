"""C1: vse slike (vektorski PDF) in LaTeX tabele za poročilo z enim ukazom.

Slog: širina enega IEEE stolpca (3.5 in), serifna pisava ~8 pt (kot besedilo).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
COL_W = 252 / 72.27  # točna širina stolpca IEEEtran (252 pt) -> slika se v poročilu ne raztegne

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"],  # Computer Modern kot v poročilu (lmodern)
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "legend.title_fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    # poenoteno v vseh slikah: oznake 8 pt (kot napisi slik), številke in legende 7 pt
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "grid.color": "#e0e0e0", "grid.linewidth": 0.5, "pdf.fonttype": 42,
})

# validirana kategorična paleta (fiksen vrstni red), barva = ekstraktor
COLORS = {"LBP": "#257de0", "HOG": "#f47230", "DSIFT": "#00b894", "FaceNet": "#f2a600"}
MARKERS = {"LBP": "o", "HOG": "s", "DSIFT": "^", "FaceNet": "D"}


def _test_ious():
    boxes = pd.read_csv(ROOT / "results" / "cache" / "vj_boxes.csv")
    from src.boxes import iou
    b = lambda r, p: tuple(int(r[f"{p}_{k}"]) for k in "xywh")
    test = boxes[boxes.split == "test"].copy()
    test["iou_vj"] = [iou(b(r, "gt"), b(r, "vj")) if r.detected else 0 for _, r in test.iterrows()]
    test["iou_cal"] = [iou(b(r, "gt"), b(r, "vj_cal")) if r.detected else 0 for _, r in test.iterrows()]
    return test, b


def fig_det_examples():
    """Trije testni obrazi (dober / tipičen / slab po kalibriranem IoU) z vsemi tremi okvirji."""
    test, b = _test_ious()
    det = test[test.detected].sort_values(["iou_cal", "idx"], kind="stable")  # determinističen izbor
    picks = [("good", 0.9), ("median", 0.5), ("poor", 0.03)]
    rgb = lambda c: tuple(v / 255 for v in c[::-1])  # BGR -> RGB za matplotlib
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.62))
    # ročna postavitev: zgoraj prostor za imena in IoU, spodaj za legendo
    fig.subplots_adjust(left=0.06, right=0.94, top=0.79, bottom=0.15, wspace=0.04)
    for ax, (name, q) in zip(axes, picks):
        r = det.iloc[int(q * (len(det) - 1))]
        img = load_image(int(r.idx))
        img = draw_box(img, b(r, "gt"), GREEN, thickness=12)
        img = draw_box(img, b(r, "vj"), RED, thickness=12)
        img = draw_box(img, b(r, "vj_cal"), BLUE, thickness=12)
        ax.imshow(cv2.cvtColor(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB))
        # naslov: primer + IoU obeh okvirjev v barvi okvirja (rdeč = VJ, moder = kalibriran)
        ax.text(0.5, 1.12, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        ax.text(0.0, 1.02, f"VJ {r.iou_vj:.2f}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7, color=rgb(RED))
        ax.text(1.0, 1.02, f"calib. {r.iou_cal:.2f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color=rgb(BLUE))
        ax.axis("off")
    h = [Line2D([], [], color=rgb(c), lw=1.6, label=l) for c, l in
         ((GREEN, "annotation"), (RED, "tuned VJ"), (BLUE, "VJ + calibration"))]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.6, columnspacing=1.2)
    fig.savefig(FIG / "det_examples.pdf")


def fig_iou_hist():
    """Porazdelitev IoU na testu pred in po kalibraciji."""
    test, _ = _test_ious()
    fig, ax = plt.subplots(figsize=(COL_W, 1.16), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
    bins = np.linspace(0, 1, 41)
    ax.hist(test.iou_vj, bins, color="#e04040", alpha=0.75, label="tuned VJ", edgecolor="white", lw=0.4)
    ax.hist(test.iou_cal, bins, color="#257de0", alpha=0.75, label="VJ + calibration",
            edgecolor="white", lw=0.4)
    # najboljši kvadrat za medianski GT okvir (h/w = 1.36): IoU = 1 / (2*sqrt(1.36) - 1) = 0.75 (glej s01)
    ax.axvline(0.75, ls="--", c="#555", lw=0.8, label="best square, median box")
    ax.set_xlabel("IoU with the annotated box (test)"); ax.set_ylabel("images")
    # legenda v prazen levi del (0.05-0.5), stran od črtkane črte pri 0.75
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.04, 1.02))
    ax.grid(axis="y")
    fig.savefig(FIG / "det_iou_hist.pdf")


def fig_cmc():
    """CMC krivulje za poročilo: en stolpec, samo (II) cela slika in (III) VJ + kalibracija."""
    curves = np.load(ROOT / "results" / "cache" / "cmc.npz")
    feats = [f for f in COLORS if f"{f}|whole|base" in curves]

    # poročilo: ena plošča, surove značilke, samo zahtevana (II) in (III)
    sty = {"whole": ((0, (5, 2.5)), "whole image (II)"), "vj_cal": ("-", "VJ pipeline (III)")}
    K = 20; ks = np.arange(1, K + 1)
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for f in feats:
        for inp, (ls, _) in sty.items():
            ax.plot(ks, curves[f"{f}|{inp}|base"][:K], ls=ls, color=COLORS[f],
                    lw=1.4 if inp == "vj_cal" else 1.1,
                    marker=MARKERS[f] if inp == "vj_cal" else None, markevery=[0, 4], ms=3.5)
    # natančna os y: oznaka na vsakih 0.05 (najnižja krivulja je pri ~0.26); mreža na vsakem rangu
    ax.set_xlim(1, K); ax.set_ylim(0.25, 1.005)
    ax.set_yticks(np.round(np.arange(0.25, 1.001, 0.05), 2))
    ax.set_xticks([1, 2, 3, 4, 5, 10, 15, 20])
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
    ax.grid(True, which="major"); ax.grid(True, which="minor", color="#f0f0f0", lw=0.4)
    ax.set_xlabel("rank"); ax.set_ylabel("recognition rate")
    # legenda pod grafom, ločeno: barva = značilke, črta = vhod
    h1 = [Line2D([], [], color=COLORS[f], marker=MARKERS[f], ms=3.5, lw=1.4, label=f) for f in feats]
    h2 = [Line2D([], [], color="#444", ls=ls, lw=1.2, label=lab) for ls, lab in sty.values()]
    kw = dict(frameon=False, handlelength=2.6, labelspacing=0.3, alignment="left")
    fig.subplots_adjust(left=0.13, right=0.985, top=0.985, bottom=0.39)
    leg = fig.legend(handles=h1, title="descriptor (color)", loc="upper left", ncol=2, columnspacing=1.0,
                     bbox_to_anchor=(0.06, 0.22), **kw)
    fig.add_artist(leg)
    fig.legend(handles=h2, title="input (line style)", loc="upper right", bbox_to_anchor=(0.985, 0.22), **kw)
    fig.savefig(FIG / "cmc.pdf")


def tab_detection():
    """Tabela I: samo test (mean IoU, delež z IoU >= 0.5 / 0.7, delež zgrešenih)."""
    t = pd.read_csv(TAB / "detection.csv")
    cfg = json.load(open(TAB / "vj_best.json"))
    names = {"VJ privzeti": "VJ, default settings", "VJ uglašen": "VJ, tuned",
             "VJ uglašen + kalibracija": "VJ, tuned + calibration",
             "Prior okvir (brez detektorja)": "Mean box, no detector"}
    lines = []
    for m, lab in names.items():
        te = t[(t.split == "test") & (t.method == m)].iloc[0]
        miss = "--" if np.isnan(te.no_detection) else f"{100 * te.no_detection:.1f}"
        lines.append(f"{lab} & {te.mean_iou:.3f} & {100 * te.iou_ge_05:.1f} & "
                     f"{100 * te.iou_ge_07:.1f} & {miss} \\\\")
    for d in (TAB, RTAB):
        (d / "detection.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("detection.tex:\n" + "\n".join(lines))
    print("best VJ params:", cfg["best"], "calibration:", [round(v, 3) for v in cfg["calibration"]])


def tab_recognition():
    """Tabela II: Rank-1 in Rank-5 v ločenih stolpcih, stolpci po eksperimentih.
    Kontrole samo Rank-1."""
    r = pd.read_csv(TAB / "recognition.csv")
    get = lambda f, i, v, k: r[(r.feature == f) & (r.input == i) & (r.variant == v)][k].iloc[0] * 100
    lines = []
    for f in COLORS:
        if r[(r.feature == f)].empty:
            continue
        cells = []
        for inp in ("whole", "vj", "vj_cal"):
            cells += [f"{get(f, inp, 'base', 'rank1'):.1f}", f"{get(f, inp, 'base', 'rank5'):.1f}"]
        cells.append(f"{get(f, 'vj_cal', 'strict', 'rank1'):.1f}")
        cells.append(f"{get(f, 'gt', 'base', 'rank1'):.1f}")
        lines.append(f"{f} & " + " & ".join(cells) + " \\\\")
    for d in (TAB, RTAB):
        (d / "recognition.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("recognition.tex:\n" + "\n".join(lines))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RTAB.mkdir(exist_ok=True)
    tab_detection()
    tab_recognition()
    fig_det_examples()
    fig_iou_hist()
    fig_cmc()
    print("Slike shranjene v Report/figs/")
