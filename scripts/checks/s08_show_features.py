"""B2/B3: kako ekstraktorji "vidijo" obraz: izrez, LBP kode, HOG, mreža Dense SIFT točk."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
from skimage.feature import hog

from src.data import ROOT, gt_box, load_annotations, load_image
from src.features import (PARAMS, dsift_keypoints, hog_kwargs, extract_dsift, extract_hog,
                          extract_lbp, lbp_image)
from src.preprocess import crop, to_gray

row = next(load_annotations().query("split == 'test'").itertuples())
face = crop(load_image(row.idx), gt_box(row))
gray = to_gray(face)

_, hog_vis = hog(gray, visualize=True, **hog_kwargs(**PARAMS["HOG"]))
kps = dsift_keypoints(gray.shape[0])

fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
ax[0].imshow(gray, cmap="gray"); ax[0].set_title("izrez 128x128 (siv, izenačen)")
ax[1].imshow(lbp_image(gray), cmap="nipy_spectral")
ax[1].set_title(f"LBP kode -> {len(extract_lbp(face))}-d")
ax[2].imshow(hog_vis, cmap="gray"); ax[2].set_title(f"HOG -> {len(extract_hog(face))}-d")
ax[3].imshow(gray, cmap="gray")
ax[3].scatter([k.pt[0] for k in kps], [k.pt[1] for k in kps], s=12, c="r")
ax[3].set_title(f"Dense SIFT {len(kps)} točk -> {len(extract_dsift(face))}-d")
for a in ax:
    a.axis("off")
plt.tight_layout()
out = ROOT / "results" / "figs" / "features_example.png"
plt.savefig(out, dpi=110)
print(f"Shranjeno: {out.relative_to(ROOT)}")
