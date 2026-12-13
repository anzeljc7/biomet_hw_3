"""Matrike razdalj med vektorji značilk (N x N)."""
import numpy as np


def cosine_dist(A, B=None):
    B = A if B is None else B
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return 1.0 - An @ Bn.T


def chi2_dist(A, B=None, chunk=32):
    """Hi-kvadrat razdalja za histograme: sum (a-b)^2 / (a+b)."""
    B = A if B is None else B
    # manjši kos za dolge vektorje, da vmesna matrika ne preseže ~0.4 GB (rezultat je enak)
    chunk = max(1, min(chunk, int(5e7 // (len(B) * A.shape[1]))))
    D = np.empty((len(A), len(B)), dtype=np.float64)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk, None, :].astype(np.float64)
        num = (a - B[None]) ** 2
        den = a + B[None] + 1e-10
        D[s:s + chunk] = 0.5 * (num / den).sum(-1)
    return D


def distance_matrix(F, metric):
    return {"cosine": cosine_dist, "chi2": chi2_dist}[metric](F)
