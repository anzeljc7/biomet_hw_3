"""Ekstraktorji značilk. Vsak sprejme sliko (BGR, poljubne velikosti) in vrne 1D vektor."""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.preprocess import to_gray, to_rgb

# ---------------- LBP ----------------
LBP_P, LBP_R, LBP_GRID = 8, 1, 8  # 8 sosedov, radij 1, mreža 8x8 celic
LBP_BINS = LBP_P * (LBP_P - 1) + 3  # 'nri_uniform' -> 59 vzorcev


def lbp_image(gray):
    return local_binary_pattern(gray, LBP_P, LBP_R, method="nri_uniform")


def extract_lbp(img):
    """Ahonen et al.: histogram uniformnih LBP kod v vsaki celici mreže, zlepljeno."""
    codes = lbp_image(to_gray(img))
    cell = codes.shape[0] // LBP_GRID
    hists = []
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            c = codes[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell]
            h, _ = np.histogram(c, bins=LBP_BINS, range=(0, LBP_BINS))
            hists.append(h / max(1, h.sum()))
    return np.concatenate(hists).astype(np.float32)


# ---------------- HOG ----------------
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                  block_norm="L2-Hys")


def extract_hog(img):
    return hog(to_gray(img), **HOG_PARAMS).astype(np.float32)


# ---------------- Dense SIFT ----------------
DSIFT_STEP, DSIFT_SIZE = 16, 16
_sift = None


def dsift_keypoints(size=128):
    half = DSIFT_STEP // 2
    return [cv2.KeyPoint(float(x), float(y), DSIFT_SIZE)
            for y in range(half + DSIFT_STEP // 2, size - half, DSIFT_STEP)
            for x in range(half + DSIFT_STEP // 2, size - half, DSIFT_STEP)]


def extract_dsift(img):
    """SIFT deskriptorji na fiksni mreži (brez detektorja točk), RootSIFT, zlepljeni."""
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create()
    gray = to_gray(img)
    _, desc = _sift.compute(gray, dsift_keypoints(gray.shape[0]))
    desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + 1e-7)  # L1
    return np.sqrt(desc).ravel().astype(np.float32)                 # RootSIFT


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
