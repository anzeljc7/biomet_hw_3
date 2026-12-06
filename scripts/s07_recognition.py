"""B5/B6 - eksperimenta (II) in (III) + nadgradnji N2 (GT izrezi) in N5 (WPCA).

Protokol: leave-one-out na TEST delu (395 slik, 50 oseb), rangiranje po identitetah.
  (II)  vhod 'whole'                  - cele slike
  (III) vhod 'vj' / 'vj_cal'          - VJ detekcija -> izrez -> značilke
        stroga varianta: probe slike brez detekcije štejejo kot napaka
  N2    vhod 'gt'                     - idealen izrez (zgornja meja detekcije)
  N5    PCA z beljenjem (WPCA), naučen SAMO na train osebah; število komponent izbrano
        s 2-kratnim prečnim preverjanjem po osebah znotraj train dela.
        (Preizkusili smo tudi PCA+LDA/Fisherfaces: LDA se pri ~9 slikah na osebo
        preveč prilagodi train osebam in rezultat na test osebah poslabša.)

Izhod: results/tables/recognition.csv, results/cache/cmc.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data import ROOT
from src.evaluation import cmc, rank_k, ranks_loo
from src.features import REGISTRY
from src.matching import cosine_dist, distance_matrix

CACHE = ROOT / "results" / "cache"
INPUTS = ["whole", "vj", "vj_cal", "gt"]
MAX_RANK = 50


def load(name, inp):
    p = CACHE / f"feat_{name}_{inp}.npz"
    return np.load(p, allow_pickle=True) if p.exists() else None


WPCA_DIMS = [25, 50, 100, 200]


def wpca_fit(F, n):
    return PCA(n_components=min(n, len(F) - 1), whiten=True, random_state=0).fit(F)


def select_wpca_dims(F_tr, y_tr, seed=0):
    """2-kratno prečno preverjanje po OSEBAH znotraj train: vrne n z najboljšim Rank-1."""
    ids = np.unique(y_tr)
    np.random.default_rng(seed).shuffle(ids)
    folds = (ids[:len(ids) // 2], ids[len(ids) // 2:])
    scores = {}
    for n in WPCA_DIMS:
        r1 = []
        for a, b in (folds, folds[::-1]):
            ma, mb = np.isin(y_tr, a), np.isin(y_tr, b)
            Z = wpca_fit(F_tr[ma], n).transform(F_tr[mb])
            r1.append(cmc(ranks_loo(cosine_dist(Z), y_tr[mb]), len(b))[0])
        scores[n] = np.mean(r1)
    return max(scores, key=scores.get), scores


def wpca(F_tr, y_tr, F_te, hellinger=False):
    """PCA z beljenjem, naučen na train; dimenzija izbrana s CV na train."""
    if hellinger:  # za histograme (LBP): sqrt -> kosinusna razdalja ~ hi-kvadrat
        F_tr, F_te = np.sqrt(F_tr), np.sqrt(F_te)
    n, _ = select_wpca_dims(F_tr, y_tr)
    return wpca_fit(F_tr, n).transform(F_te), n


def main():
    rows, curves, dims = [], {}, {}
    for name, (_, metric) in REGISTRY.items():
        for inp in INPUTS:
            d = load(name, inp)
            if d is None:
                continue
            te = d["split"] == "test"
            tr = ~te
            F, y, det = d["F"][te], d["identity"][te], d["detected"][te].astype(bool)

            variants = {"base": (distance_matrix(F, metric), None)}
            if inp.startswith("vj"):
                variants["strict"] = (variants["base"][0], det)
            Z, n = wpca(d["F"][tr], d["identity"][tr], F, hellinger=(metric == "chi2"))
            variants["wpca"] = (cosine_dist(Z), None)
            dims[(name, inp)] = n

            for var, (D, valid) in variants.items():
                c = cmc(ranks_loo(D, y), MAX_RANK, valid=valid)
                curves[f"{name}|{inp}|{var}"] = c
                rows.append(dict(feature=name, input=inp, variant=var,
                                 rank1=rank_k(c, 1), rank5=rank_k(c, 5),
                                 wpca_dims=dims.get((name, inp)) if var == "wpca" else None))

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "tables" / "recognition.csv", index=False)
    np.savez(CACHE / "cmc.npz", **curves)

    pd.set_option("display.width", 200)
    for var in ("base", "strict", "wpca"):
        sub = res[res.variant == var]
        if sub.empty:
            continue
        print(f"\n=== {var} === (Rank-1 / Rank-5, test, LOO)")
        piv = sub.assign(v=sub.rank1.map("{:.3f}".format) + " / " + sub.rank5.map("{:.3f}".format)) \
                 .pivot(index="feature", columns="input", values="v")
        print(piv[[c for c in INPUTS if c in piv.columns]].to_string())
    print("\nIzbrane WPCA dimenzije (CV na train):", {f"{k[0]}|{k[1]}": v for k, v in dims.items()})


if __name__ == "__main__":
    main()
