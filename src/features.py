"""Ekstraktorji značilk. Vsak sprejme sliko (BGR, poljubne velikosti) in vrne 1D vektor.

Parametri ročnih ekstraktorjev so v PARAMS. Privzete vrednosti so iz literature;
če obstaja results/tables/feat_best.json (scripts/train/s03b_tune_features.py),
jih nadomestijo nastavitve, izbrane na TRAIN delu.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.preprocess import to_gray, to_rgb

DEFAULT_PARAMS = {
    "LBP": dict(P=8, R=1, grid=8),             # 8 sosedov, radij 1, mreža 8x8 celic
    "HOG": dict(orientations=9, cell=16, block=2),
    "DSIFT": dict(step=16, size=16),           # razmik točk in velikost SIFT okna (px)
}
BEST_PATH = Path(__file__).resolve().parents[1] / "results" / "tables" / "feat_best.json"
PARAMS = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
if BEST_PATH.exists():
    for k, v in json.loads(BEST_PATH.read_text())["best"].items():
        PARAMS[k] = dict(v)


# ---------------- LBP ----------------
def lbp_image(gray, P=None, R=None):
    P = P or PARAMS["LBP"]["P"]; R = R or PARAMS["LBP"]["R"]
    return local_binary_pattern(gray, P, R, method="nri_uniform")


def lbp_features(gray, P, R, grid):
    """Ahonen et al.: histogram uniformnih LBP kod v vsaki celici mreže, zlepljeno."""
    codes = lbp_image(gray, P, R)
    bins = P * (P - 1) + 3                     # 'nri_uniform' -> 59 vzorcev za P=8
    cell = codes.shape[0] // grid
    hists = []
    for i in range(grid):
        for j in range(grid):
            c = codes[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell]
            h, _ = np.histogram(c, bins=bins, range=(0, bins))
            hists.append(h / max(1, h.sum()))
    return np.concatenate(hists).astype(np.float32)


def extract_lbp(img):
    return lbp_features(to_gray(img), **PARAMS["LBP"])


# ---------------- HOG ----------------
def hog_kwargs(orientations, cell, block):
    return dict(orientations=orientations, pixels_per_cell=(cell, cell),
                cells_per_block=(block, block), block_norm="L2-Hys")


def hog_features(gray, orientations, cell, block):
    return hog(gray, **hog_kwargs(orientations, cell, block)).astype(np.float32)


def extract_hog(img):
    return hog_features(to_gray(img), **PARAMS["HOG"])


# ---------------- Dense SIFT ----------------
_sift = None


def dsift_keypoints(size=128, step=None, kp_size=None):
    step = step or PARAMS["DSIFT"]["step"]; kp_size = kp_size or PARAMS["DSIFT"]["size"]
    half = step // 2
    return [cv2.KeyPoint(float(x), float(y), kp_size)
            for y in range(half + step // 2, size - half, step)
            for x in range(half + step // 2, size - half, step)]


def dsift_features(gray, step, size):
    """SIFT deskriptorji na fiksni mreži (brez detektorja točk), RootSIFT, zlepljeni."""
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create()
    _, desc = _sift.compute(gray, dsift_keypoints(gray.shape[0], step, size))
    desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + 1e-7)  # L1
    return np.sqrt(desc).ravel().astype(np.float32)                 # RootSIFT


def extract_dsift(img):
    return dsift_features(to_gray(img), **PARAMS["DSIFT"])


# ---------------- CNN (FaceNet) ----------------
_cnn = None


def _get_cnn():
    global _cnn
    if _cnn is None:
        import torch
        from facenet_pytorch import InceptionResnetV1
        torch.set_num_threads(8)
        _cnn = InceptionResnetV1(pretrained="vggface2").eval()
    return _cnn


def extract_cnn_batch(imgs):
    """FaceNet (InceptionResnetV1, VGGFace2) 512-d vložitve za seznam BGR slik."""
    import torch
    x = np.stack([to_rgb(im) for im in imgs]).astype(np.float32)
    x = (x - 127.5) / 128.0                       # standardizacija kot v facenet-pytorch
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    with torch.no_grad():
        emb = _get_cnn()(x).numpy()
    return emb.astype(np.float32)


def extract_cnn(img):
    return extract_cnn_batch([img])[0]


# ime -> (funkcija, razdalja)
REGISTRY = {
    "LBP": (extract_lbp, "chi2"),
    "HOG": (extract_hog, "cosine"),
    "DSIFT": (extract_dsift, "cosine"),
    "FaceNet": (extract_cnn, "cosine"),
}
HANDCRAFTED = ["LBP", "HOG", "DSIFT"]
