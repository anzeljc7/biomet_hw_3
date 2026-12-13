"""Nastavitev parametrov ročnih ekstraktorjev (LBP, HOG, DSIFT) na TRAIN delu.

Vhod: izrezi VJ + kalibracija (results/cache/vj_boxes.csv, s05), 461 train slik, 50 oseb.
Mera: Rank-1 z leave-one-out na train delu (enak protokol kot pri testu), ob enakem
Rank-1 odloči Rank-5. Test del pri izbiri ni uporabljen.

Izhod: results/tables/feat_grid_train.csv (vse kombinacije),
       results/tables/feat_best.json (izbrane nastavitve; prebere jih src/features.py).
Nato ponovno poženi experiments/s06 (--no-cnn), s07 in report/s09.
"""
import itertools
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data import ROOT, load_image
from src.evaluation import cmc, rank_k, ranks_loo
from src.features import DEFAULT_PARAMS, dsift_features, hog_features, lbp_features
from src.matching import distance_matrix
from src.preprocess import crop, to_gray

TAB = ROOT / "results" / "tables"

# ekstraktor -> (funkcija na sivinski 128x128 sliki, razdalja, mreža parametrov)
GRID = {
    "LBP": (lbp_features, "chi2",
            [dict(P=p, R=r, grid=g) for (p, r), g in itertools.product(
                [(8, 1), (8, 2), (8, 3), (16, 2), (16, 3)], [4, 6, 8, 10, 12, 14, 16])]),
    "HOG": (hog_features, "cosine",
            [dict(orientations=o, cell=c, block=b) for o, c, b in itertools.product(
                [9, 12, 15, 18], [8, 10, 12, 16], [1, 2])]),
    "DSIFT": (dsift_features, "cosine",
              [dict(step=st, size=sz) for st, sz in itertools.product([6, 8, 12, 16], [8, 10, 12, 16, 24])]),
}


def _gray_crop(row):
    box = tuple(int(row[f"vj_cal_{k}"]) for k in "xywh")
    return to_gray(crop(load_image(int(row["idx"])), box))


def _apply(gray, fn, params):
    return fn(gray, **params)


def main():
    meta = pd.read_csv(ROOT / "results" / "cache" / "vj_boxes.csv")
    train = meta[meta.split == "train"].reset_index(drop=True)
    y = train.identity.values
    print(f"Train: {len(train)} slik, {len(np.unique(y))} oseb (izrezi VJ + kalibracija)")

    rows = []
    with Pool(16) as pool:
        grays = list(tqdm(pool.imap(_gray_crop, train.to_dict("records"), chunksize=8),
                          total=len(train), desc="izrezi"))
        for name, (fn, metric, grid) in GRID.items():
            for params in tqdm(grid, desc=name):
                F = np.stack(pool.map(partial(_apply, fn=fn, params=params), grays, chunksize=8))
                c = cmc(ranks_loo(distance_matrix(F, metric), y), 5)
                rows.append(dict(feature=name, params=json.dumps(params), dim=F.shape[1],
                                 rank1=rank_k(c, 1), rank5=rank_k(c, 5),
                                 default=params == DEFAULT_PARAMS[name]))

    res = pd.DataFrame(rows)
    res.to_csv(TAB / "feat_grid_train.csv", index=False)

    best = {}
    for name in GRID:
        sub = res[res.feature == name].sort_values(["rank1", "rank5"], ascending=False)
        print(f"\n=== {name} (train, LOO) ===")
        print(sub[["params", "dim", "rank1", "rank5", "default"]].to_string(index=False))
        top, dflt = sub.iloc[0], sub[sub.default].iloc[0]
        best[name] = json.loads(top.params)
        print(f"-> izbrano {top.params}: Rank-1 {top.rank1:.3f} (privzeto {dflt.rank1:.3f})")

    (TAB / "feat_best.json").write_text(json.dumps({"best": best, "default": DEFAULT_PARAMS}, indent=2))
    print(f"\nShranjeno: {TAB / 'feat_best.json'}")


if __name__ == "__main__":
    main()
