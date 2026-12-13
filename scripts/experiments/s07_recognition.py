"""B5/B6 - eksperimenta (II) in (III) + kontrola N2 (GT izrezi).

Protokol: leave-one-out na TEST delu (395 slik, 50 oseb), rangiranje po identitetah.
  (II)  vhod 'whole'                  - cele slike
  (III) vhod 'vj' / 'vj_cal'          - VJ detekcija -> izrez -> značilke
        stroga varianta: probe slike brez detekcije štejejo kot napaka
  N2    vhod 'gt'                     - idealen izrez (zgornja meja detekcije)

Izhod: results/tables/recognition.csv, results/cache/cmc.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data import ROOT
from src.evaluation import cmc, rank_k, ranks_loo
from src.features import REGISTRY
from src.matching import distance_matrix

CACHE = ROOT / "results" / "cache"
INPUTS = ["whole", "vj", "vj_cal", "gt"]
MAX_RANK = 50


def load(name, inp):
    p = CACHE / f"feat_{name}_{inp}.npz"
    return np.load(p, allow_pickle=True) if p.exists() else None


def main():
    rows, curves = [], {}
    for name, (_, metric) in REGISTRY.items():
        for inp in INPUTS:
            d = load(name, inp)
            if d is None:
                continue
            te = d["split"] == "test"
            F, y, det = d["F"][te], d["identity"][te], d["detected"][te].astype(bool)

            variants = {"base": (distance_matrix(F, metric), None)}
            if inp.startswith("vj"):
                variants["strict"] = (variants["base"][0], det)

            for var, (D, valid) in variants.items():
                c = cmc(ranks_loo(D, y), MAX_RANK, valid=valid)
                curves[f"{name}|{inp}|{var}"] = c
                rows.append(dict(feature=name, input=inp, variant=var,
                                 rank1=rank_k(c, 1), rank5=rank_k(c, 5)))

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "tables" / "recognition.csv", index=False)
    np.savez(CACHE / "cmc.npz", **curves)

    pd.set_option("display.width", 200)
    for var in ("base", "strict"):
        sub = res[res.variant == var]
        if sub.empty:
            continue
        print(f"\n=== {var} === (Rank-1 / Rank-5, test, LOO)")
        piv = sub.assign(v=sub.rank1.map("{:.3f}".format) + " / " + sub.rank5.map("{:.3f}".format)) \
                 .pivot(index="feature", columns="input", values="v")
        print(piv[[c for c in INPUTS if c in piv.columns]].to_string())


if __name__ == "__main__":
    main()
