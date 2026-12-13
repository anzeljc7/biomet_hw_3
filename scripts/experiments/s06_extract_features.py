"""B4: izračun značilk za vse slike (train + test) in vse vhode.

Vhodi:
  whole   - cela slika (eksperiment II)
  vj      - izrez uglašenega VJ (eksperiment III)
  vj_cal  - izrez VJ s kalibracijo okvirja (III + N1)
  gt      - izrez ročno označenega okvirja (N2, zgornja meja)

Izhod: results/cache/feat_{EKSTRAKTOR}_{VHOD}.npz s polji F, identity, idx, split, detected.
Uporaba: python scripts/experiments/s06_extract_features.py [--no-cnn]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data import ROOT, load_image
from src.features import HANDCRAFTED, REGISTRY, extract_cnn_batch
from src.preprocess import crop

CACHE = ROOT / "results" / "cache"
INPUTS = ["whole", "vj", "vj_cal", "gt"]


def boxes_of(row):
    b = lambda p: tuple(int(row[f"{p}_{k}"]) for k in "xywh")
    return {"whole": None, "vj": b("vj"), "vj_cal": b("vj_cal"), "gt": b("gt")}


def _job(row):
    img = load_image(int(row["idx"]))
    out = {}
    for inp, box in boxes_of(row).items():
        patch = crop(img, box)
        for name in HANDCRAFTED:
            out[(name, inp)] = REGISTRY[name][0](patch)
    return int(row["idx"]), out


def save(name, inp, F, meta):
    np.savez(CACHE / f"feat_{name}_{inp}.npz", F=np.asarray(F), identity=meta.identity.values,
             idx=meta.idx.values, split=meta.split.values, detected=meta.detected.values)


def main():
    meta = pd.read_csv(CACHE / "vj_boxes.csv")
    rows = meta.to_dict("records")

    with Pool(16) as pool:
        res = dict(tqdm(pool.imap(_job, rows, chunksize=4), total=len(rows), desc="LBP/HOG/DSIFT"))
    for name in HANDCRAFTED:
        for inp in INPUTS:
            F = np.stack([res[i][(name, inp)] for i in meta.idx])
            save(name, inp, F, meta)
            print(f"{name:6s} {inp:7s} -> {F.shape}")

    if "--no-cnn" in sys.argv:
        return
    feats = {inp: [] for inp in INPUTS}
    for s in tqdm(range(0, len(rows), 32), desc="FaceNet"):
        batch = rows[s:s + 32]
        imgs = [load_image(int(r["idx"])) for r in batch]
        for inp in INPUTS:
            patches = [crop(im, boxes_of(r)[inp]) for im, r in zip(imgs, batch)]
            feats[inp].append(extract_cnn_batch(patches))
    for inp in INPUTS:
        F = np.concatenate(feats[inp])
        save("FaceNet", inp, F, meta)
        print(f"FaceNet {inp:7s} -> {F.shape}")


if __name__ == "__main__":
    main()
