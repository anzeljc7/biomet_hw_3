"""A5: grid search parametrov Viola-Jones na TRAIN delu + kalibracija okvirja (N1).

Hitrost: za vsako (kaskada, scaleFactor) detektor poženemo enkrat z minNeighbors=0
(surovi kandidati), minNeighbors in minSize pa uporabimo naknadno (group()).

Kriterij izbire: povprečni IoU glavnega obraza (slika brez detekcije šteje IoU = 0).
"""
import itertools
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.boxes import iou
from src.data import ROOT, gt_box, load_annotations, load_image, load_raw_annotations
from src.detection import CASCADES, detect_raw, group, pick_face

SCALE_FACTORS = [1.05, 1.1, 1.2, 1.3]
MIN_NEIGHBORS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
MIN_SIZES = [64, 128, 256, 384]  # v pikslih originalne slike (1024)
RAW_MIN_SIZE = min(MIN_SIZES)


def _raw_job(args):
    idx, cascade, sf = args
    return idx, cascade, sf, detect_raw(load_image(idx), cascade, sf, RAW_MIN_SIZE)


def evaluate(dets_per_img, gts, all_gts):
    """Metrike detekcije za seznam slik."""
    ious, n_det, fps = [], [], []
    for dets, gt, allg in zip(dets_per_img, gts, all_gts):
        face = pick_face(dets)
        ious.append(iou(gt, face) if face else 0.0)
        n_det.append(len(dets))
        fps.append(sum(1 for d in dets if max(iou(d, g) for g in allg) < 0.3))
    ious = np.array(ious)
    return dict(mean_iou=ious.mean(), median_iou=float(np.median(ious)),
                rate_iou50=(ious >= 0.5).mean(), miss=(np.array(n_det) == 0).mean(),
                fp_per_img=np.mean(fps), mean_dets=np.mean(n_det))


def fit_calibration(pairs):
    """Mediana relativnih zamikov med VJ kvadratom in GT okvirjem (vse relativno na w)."""
    rel = np.array([((g[0] - d[0]) / d[2], (g[1] - d[1]) / d[2], g[2] / d[2], g[3] / d[2])
                    for d, g in pairs])
    return tuple(float(v) for v in np.median(rel, axis=0))


def main():
    df = load_annotations()
    raw_ann = load_raw_annotations()
    train = df[df.split == "train"].reset_index(drop=True)
    gts = [gt_box(r) for r in train.itertuples()]
    all_gts = [[gt_box(r) for r in raw_ann[raw_ann.idx == i].itertuples()] for i in train.idx]

    # 1) surovi kandidati za vse (kaskada, sf, slika)
    cache = ROOT / "results" / "cache" / "vj_raw_train.pkl"
    if cache.exists():
        raw = pickle.load(open(cache, "rb"))
    else:
        jobs = list(itertools.product(train.idx, CASCADES, SCALE_FACTORS))
        raw = {}
        with Pool(16) as pool:
            for idx, c, sf, r in tqdm(pool.imap_unordered(_raw_job, jobs, chunksize=8),
                                      total=len(jobs), desc="VJ surovi kandidati"):
                raw[(idx, c, sf)] = r
        pickle.dump(raw, open(cache, "wb"))

    # 2) grid search: naknadno združevanje
    rows = []
    for c, sf, mn, ms in tqdm(list(itertools.product(CASCADES, SCALE_FACTORS, MIN_NEIGHBORS, MIN_SIZES)),
                              desc="grid"):
        dets = [group(raw[(i, c, sf)], mn, ms) for i in train.idx]
        rows.append(dict(cascade=c, scale_factor=sf, min_neighbors=mn, min_size=ms,
                         **evaluate(dets, gts, all_gts)))
    grid = pd.DataFrame(rows).sort_values("mean_iou", ascending=False)
    out_dir = ROOT / "results" / "tables"
    grid.to_csv(out_dir / "vj_grid_train.csv", index=False)
    print("\nTop 10 nastavitev (train):")
    print(grid.head(10).to_string(index=False, float_format="%.3f"))

    default = grid[(grid.cascade == "default") & (grid.scale_factor == 1.1)
                   & (grid.min_neighbors == 5) & (grid.min_size == 64)].iloc[0]
    print("\nPrivzeti OpenCV (default, 1.1, 5, 64):")
    print(default.to_string())

    best = grid.iloc[0]
    params = dict(cascade=best.cascade, scale_factor=float(best.scale_factor),
                  min_neighbors=int(best.min_neighbors), min_size=int(best.min_size))

    # 3) kalibracija (N1) in "prior" okvir za slike brez detekcije
    best_dets = [group(raw[(i, best.cascade, best.scale_factor)], params["min_neighbors"],
                       params["min_size"]) for i in train.idx]
    pairs = [(pick_face(d), g) for d, g in zip(best_dets, gts)
             if pick_face(d) and iou(pick_face(d), g) >= 0.4]
    calib = fit_calibration(pairs)
    prior = tuple(int(v) for v in np.mean(np.array(gts), axis=0).round())
    print(f"\nKalibracija iz {len(pairs)} parov: dx={calib[0]:.3f} dy={calib[1]:.3f} "
          f"sw={calib[2]:.3f} sh={calib[3]:.3f}")
    print(f"Prior okvir (povprečni GT na train): {prior}")

    json.dump(dict(best=params, calibration=calib, prior_box=prior,
                   default=dict(cascade="default", scale_factor=1.1, min_neighbors=5, min_size=64)),
              open(out_dir / "vj_best.json", "w"), indent=2)

    # 4) toplotna karta sf x mn za najboljšo kaskado in minSize
    sub = grid[(grid.cascade == best.cascade) & (grid.min_size == best.min_size)]
    pivot = sub.pivot(index="scale_factor", columns="min_neighbors", values="mean_iou")
    fig, ax = plt.subplots(figsize=(7, 3))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("minNeighbors"); ax.set_ylabel("scaleFactor")
    ax.set_title(f"Povprečni IoU (train), kaskada={best.cascade}, minSize={best.min_size}")
    for (i, j), v in np.ndenumerate(pivot.values):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "figs" / "vj_grid_heatmap.png", dpi=120)


if __name__ == "__main__":
    main()
