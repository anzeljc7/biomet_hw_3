"""B1: preverimo izračun rangov in CMC na umetnih podatkih, kjer odgovor poznamo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.evaluation import cmc, rank_k, ranks_loo
from src.matching import chi2_dist, cosine_dist

rng = np.random.default_rng(0)
labels = np.repeat(np.arange(50), 8)  # 50 oseb x 8 slik

# 1) popolne značilke: slike iste osebe so identične -> Rank-1 = 100 %
F = np.eye(50)[labels] + 0.0
c = cmc(ranks_loo(cosine_dist(F), labels), 50)
print(f"Popolne značilke:   Rank-1 = {rank_k(c, 1):.3f} (pričakovano 1.000)")
assert rank_k(c, 1) == 1.0

# 2) naključne značilke -> Rank-1 ~ 1/50 = 0.02, Rank-5 ~ 0.10
F = rng.random((len(labels), 64))
c = cmc(ranks_loo(cosine_dist(F), labels), 50)
print(f"Naključne značilke: Rank-1 = {rank_k(c, 1):.3f} (~0.02), Rank-5 = {rank_k(c, 5):.3f} (~0.10)")
assert np.all(np.diff(c) >= 0) and c[-1] == 1.0
print("CMC je monotona in CMC(50) = 1: OK")

# 3) šumne značilke -> nekje vmes
F = np.eye(50)[labels] + rng.normal(0, 0.6, (len(labels), 50))
c = cmc(ranks_loo(cosine_dist(F), labels), 50)
print(f"Šumne značilke:     Rank-1 = {rank_k(c, 1):.3f}, Rank-5 = {rank_k(c, 5):.3f}")

# 4) stroga varianta: 10 % probe slik "brez detekcije" -> Rank-1 največ 0.9
valid = rng.random(len(labels)) > 0.1
cs = cmc(ranks_loo(cosine_dist(np.eye(50)[labels]), labels), 50, valid=valid)
print(f"Stroga varianta:    Rank-1 = {rank_k(cs, 1):.3f} (= delež veljavnih {valid.mean():.3f})")

# 5) hi-kvadrat razdalja: identična histograma -> 0
h = rng.random((3, 10)); h /= h.sum(1, keepdims=True)
assert np.allclose(np.diag(chi2_dist(h)), 0)
print("Hi-kvadrat: razdalja do samega sebe = 0: OK")
