"""Evalvacija prepoznave: protokol leave-one-out, rangi, CMC krivulja.

Vsaka slika je enkrat "probe" (neznana), vse ostale slike so galerija.
Za vsako identiteto v galeriji vzamemo razdaljo do njene NAJBLIŽJE slike
(1-NN), identitete uredimo po tej razdalji in pogledamo, na katerem mestu
je prava identiteta (rang). CMC(k) = delež probe slik z rangom <= k.
"""
import numpy as np


def ranks_loo(D, labels):
    """Rang prave identitete za vsako probe sliko (1 = pravilno na prvem mestu)."""
    D = np.asarray(D, dtype=np.float64).copy()
    labels = np.asarray(labels)
    np.fill_diagonal(D, np.inf)  # probe ne sme primerjati same s sabo
    ids = np.unique(labels)
    # razdalja probe -> identiteta = min po slikah te identitete
    per_id = np.stack([D[:, labels == c].min(axis=1) for c in ids], axis=1)  # N x C
    true = per_id[np.arange(len(labels)), np.searchsorted(ids, labels)]
    return 1 + (per_id < true[:, None]).sum(axis=1)


def cmc(ranks, max_rank=None, valid=None):
    """CMC krivulja: cmc[k-1] = delež probe slik z rangom <= k.

    valid: opcijska boolean maska; probe z valid=False štejejo kot napaka pri vseh k
    (stroga varianta pipelina, ko detektor ne najde obraza).
    """
    ranks = np.asarray(ranks).astype(float)
    if valid is not None:
        ranks = np.where(valid, ranks, np.inf)
    max_rank = max_rank or int(np.nanmax(ranks[np.isfinite(ranks)]))
    return np.array([(ranks <= k).mean() for k in range(1, max_rank + 1)])


def rank_k(curve, k):
    return float(curve[k - 1])
