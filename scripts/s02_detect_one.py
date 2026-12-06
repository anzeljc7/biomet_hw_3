"""A4: Viola-Jones na nekaj slikah: zelen = GT, rdeč = VJ, izpis IoU.

Preverimo tudi, da je hiter trik (surovi kandidati + naknadno združevanje)
enak klasičnemu klicu detectMultiScale.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib.pyplot as plt

from src.boxes import GREEN, RED, draw_box, iou
from src.data import ROOT, gt_box, load_annotations, load_image
from src.detection import detect, detect_raw, group, pick_face

df = load_annotations()
train = df[df.split == "train"]
samples = list(train.sample(6, random_state=1).itertuples())

fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
for ax, row in zip(axes.flat, samples):
    img = load_image(row.idx)
    gt = gt_box(row)
    dets = detect(img)  # privzeti parametri: default kaskada, sf=1.1, mn=5
    face = pick_face(dets)
    score = iou(gt, face) if face else 0.0
    print(f"{row.idx}.jpg: {len(dets)} detekcij, IoU glavnega obraza = {score:.3f}")

    vis = draw_box(img, gt, GREEN)
    for d in dets:
        vis = draw_box(vis, d, RED, thickness=3 if d != face else 6)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{row.idx}.jpg  det={len(dets)}  IoU={score:.2f}", fontsize=9)
    ax.axis("off")

plt.tight_layout()
out = ROOT / "results" / "figs" / "vj_examples_default.png"
plt.savefig(out, dpi=110)
print(f"Shranjeno: {out.relative_to(ROOT)}")

# Preverba ekvivalence: detect(mn=k) == group(detect_raw(), k)
ok = 0
for row in samples:
    img = load_image(row.idx)
    raw = detect_raw(img, scale_factor=1.1, min_size=64)
    for k in (1, 3, 5, 9):
        a = sorted(detect(img, scale_factor=1.1, min_neighbors=k, min_size=64))
        b = sorted(group(raw, k))
        # dopuščamo 1-2 px razlike zaradi zaokroževanja pri pomanjšavi
        ok += len(a) == len(b) and all(iou(p, q) > 0.98 for p, q in zip(a, b))
print(f"Ekvivalenca hitrega grid searcha: {ok}/{len(samples) * 4} ujemanj (toleranca ~1 px)")
