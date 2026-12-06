"""Ablacija: Fisherfaces (PCA na N-c dimenzij + LDA), naučeno na train osebah.

Pokaže, zakaj v poročilu uporabimo WPCA in ne LDA: pri ~9 slikah na osebo
se LDA preveč prilagodi 50 train osebam in na test osebah poslabša rezultat.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.data import ROOT
from src.evaluation import cmc, rank_k, ranks_loo
from src.features import REGISTRY
from src.matching import cosine_dist, distance_matrix

CACHE = ROOT / "results" / "cache"

print(f"{'descriptor':10s} {'raw R1':>7s} {'PCA+LDA R1':>11s}   (vhod: VJ + kalibracija, test LOO)")
for name, (_, metric) in REGISTRY.items():
    d = np.load(CACHE / f"feat_{name}_vj_cal.npz", allow_pickle=True)
    te = d["split"] == "test"
    tr = ~te
    F, y = d["F"], d["identity"]
    raw = rank_k(cmc(ranks_loo(distance_matrix(F[te], metric), y[te]), 50), 1)
    G = np.sqrt(F) if metric == "chi2" else F
    n_cls = len(np.unique(y[tr]))
    pca = PCA(n_components=min(tr.sum() - n_cls, G.shape[1]), random_state=0).fit(G[tr])
    lda = LinearDiscriminantAnalysis().fit(pca.transform(G[tr]), y[tr])
    Z = lda.transform(pca.transform(G[te]))
    fish = rank_k(cmc(ranks_loo(cosine_dist(Z), y[te]), 50), 1)
    print(f"{name:10s} {raw:7.3f} {fish:11.3f}")
