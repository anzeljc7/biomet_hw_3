"""A6 / eksperiment (I): evalvacija detekcije na TEST delu (in train za primerjavo).

Primerjamo:
  - privzeti VJ (OpenCV default kaskada, sf=1.1, mn=5),
  - uglašen VJ (najboljši parametri iz s03, izbrani na train),
  - uglašen VJ + kalibracija okvirja (N1, naučena na train),
  - "prior" okvir (povprečni GT s train, brez detektorja) kot referenca.

Shranimo tudi okvirje za vse slike (results/cache/vj_boxes.csv) za eksperiment (III).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.boxes import BLUE, GREEN, RED, draw_box, iou
from src.data import ROOT, gt_box, load_annotations, load_image
from src.detection import calibrate_box, detect, pick_face

CFG = json.load(open(ROOT / "results" / "tables" / "vj_best.json"))


def _job(idx):
    img = load_image(idx)
    return idx, detect(img, **CFG["default"]), detect(img, **CFG["best"])


def main():
    df = load_annotations()
    with Pool(16) as pool:
        res = {i: (d0, d1) for i, d0, d1 in
               tqdm(pool.imap_unordered(_job, df.idx, chunksize=4), total=len(df), desc="VJ")}

    calib, prior = CFG["calibration"], tuple(CFG["prior_box"])
    rows = []
    for r in df.itertuples():
        d0, d1 = res[r.idx]
        f0, f1 = pick_face(d0), pick_face(d1)
        fc = calibrate_box(f1, calib) if f1 else None
        rows.append(dict(
            idx=r.idx, split=r.split, identity=r.identity, gt=gt_box(r),
            n_default=len(d0), n_best=len(d1), detected=f1 is not None,
            vj=f1 if f1 else prior, vj_cal=fc if fc else prior,
            iou_default=iou(gt_box(r), f0) if f0 else 0.0,
            iou_best=iou(gt_box(r), f1) if f1 else 0.0,
            iou_cal=iou(gt_box(r), fc) if fc else 0.0,
            iou_prior=iou(gt_box(r), prior)))
    boxes = pd.DataFrame(rows)

    # okvirje shranimo za (III): pri slikah brez detekcije je uporabljen prior okvir
    out = boxes[["idx", "split", "identity", "detected", "n_best"]].copy()
    for name in ("gt", "vj", "vj_cal"):
        out[[f"{name}_x", f"{name}_y", f"{name}_w", f"{name}_h"]] = pd.DataFrame(boxes[name].tolist())
    out.to_csv(ROOT / "results" / "cache" / "vj_boxes.csv", index=False)

    # tabela metrik
    methods = [("VJ privzeti", "iou_default", "n_default"),
               ("VJ uglašen", "iou_best", "n_best"),
               ("VJ uglašen + kalibracija", "iou_cal", "n_best"),
               ("Prior okvir (brez detektorja)", "iou_prior", None)]
    table = []
    for split in ("train", "test"):
        s = boxes[boxes.split == split]
        for name, col, ncol in methods:
            v = s[col].values
            table.append(dict(split=split, method=name, mean_iou=v.mean(), median_iou=np.median(v),
                              iou_ge_05=(v >= 0.5).mean(), iou_ge_07=(v >= 0.7).mean(),
                              no_detection=(s[ncol] == 0).mean() if ncol else np.nan,
                              dets_per_img=s[ncol].mean() if ncol else np.nan))
    table = pd.DataFrame(table)
    table.to_csv(ROOT / "results" / "tables" / "detection.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format="%.3f"))

    test = boxes[boxes.split == "test"]
    print(f"\nTest: brez detekcije {int((~test.detected).sum())} / {len(test)} slik "
          f"(uporabljen prior okvir)")

    # histogram IoU (test)
    fig, ax = plt.subplots(figsize=(5, 3))
    bins = np.linspace(0, 1, 41)
    ax.hist(test.iou_best, bins, alpha=0.6, label="VJ uglašen", color="tab:red")
    ax.hist(test.iou_cal, bins, alpha=0.6, label="VJ + kalibracija", color="tab:blue")
    ax.axvline(0.75, ls="--", c="k", lw=1, label="najboljši kvadrat, medianski okvir (0.75)")
    ax.set_xlabel("IoU"); ax.set_ylabel("št. slik"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(ROOT / "results" / "figs" / "iou_hist_test.png", dpi=120)

    # primeri: 3 najboljši, 3 najslabši (test), GT zelen, VJ rdeč, kalibriran moder
    pick = pd.concat([test.nlargest(3, "iou_cal"), test.nsmallest(3, "iou_cal")])
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for ax, r in zip(axes.flat, pick.itertuples()):
        img = draw_box(load_image(r.idx), r.gt, GREEN)
        if r.detected:
            img = draw_box(img, r.vj, RED)
            img = draw_box(img, r.vj_cal, BLUE)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r.idx}.jpg IoU {r.iou_best:.2f} -> {r.iou_cal:.2f}"
                     + ("" if r.detected else " (ni detekcije)"), fontsize=9)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(ROOT / "results" / "figs" / "vj_examples_test.png", dpi=110)


if __name__ == "__main__":
    main()
