"""A2: na nekaj slik narišemo ročno označen (GT) okvir. A3: preizkus funkcije IoU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib.pyplot as plt

from src.boxes import GREEN, draw_box, iou
from src.data import ROOT, gt_box, load_annotations, load_image, load_raw_annotations

# ---------- A3: IoU na preprostih primerih ----------
A = (0, 0, 100, 100)
tests = [
    ("isti okvir", A, (0, 0, 100, 100), 1.0),
    ("brez prekrivanja", A, (200, 200, 100, 100), 0.0),
    ("zamik za pol širine", A, (50, 0, 100, 100), 50 * 100 / (2 * 100 * 100 - 50 * 100)),
    ("manjši okvir v sredini", A, (25, 25, 50, 50), 50 * 50 / (100 * 100)),
]
print("Preizkus IoU:")
for name, a, b, expected in tests:
    got = iou(a, b)
    ok = abs(got - expected) < 1e-9
    print(f"  {name:24s} IoU = {got:.3f}   (pričakovano {expected:.3f})  {'OK' if ok else 'NAPAKA'}")
    assert ok

# Kvadrat, ki se idealno prilega pokončnemu GT okvirju (razmerje 1.36):
gt = (0, 0, 100, 136)
sq = (0, 18, 100, 100)
print(f"  {'kvadrat v GT (h/w=1.36)':24s} IoU = {iou(gt, sq):.3f}   <- zgornja meja za VJ kvadrat")

# ---------- A2: GT okvirji na primerih ----------
df = load_annotations()
raw = load_raw_annotations()
multi_idx = raw.idx.value_counts().idxmax()  # slika z največ okvirji

samples = list(df.sample(8, random_state=0).itertuples())
fig, axes = plt.subplots(3, 3, figsize=(9, 9))
for ax, row in zip(axes.flat, samples):
    img = draw_box(load_image(row.idx), gt_box(row), GREEN)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{row.idx}.jpg  oseba {row.identity}  ({row.split})", fontsize=8)
    ax.axis("off")

# zadnja: slika z več okvirji (vsi iz CSV)
img = load_image(multi_idx)
for r in raw[raw.idx == multi_idx].itertuples():
    img = draw_box(img, gt_box(r), GREEN)
axes.flat[-1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes.flat[-1].set_title(f"{multi_idx}.jpg  – več okvirjev v CSV", fontsize=8)
axes.flat[-1].axis("off")

plt.tight_layout()
out = ROOT / "results" / "figs" / "gt_examples.png"
plt.savefig(out, dpi=110)
print(f"\nShranjeno: {out.relative_to(ROOT)}")
