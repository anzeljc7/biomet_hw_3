"""Demo celotnega cevovoda (src/pipeline.py) na TEST delu.

1) Galerija = vseh 395 test slik. Vsako sliko prepoznamo z leave-one-out (sebe izpustimo)
   -> rezultat mora biti ENAK kot v s07_recognition.py (preverba pravilnosti).
2) Napovedi za vsako sliko zapišemo v results/tables/predictions_{EKSTRAKTOR}.csv
   (prava oseba, napovedana oseba, rang, razdalja, najbližja slika).
3) Slika z nekaj primeri: probe z okvirjem | najbližja slika napovedane osebe.

Uporaba: python scripts/pipeline/s11_pipeline_demo.py [EKSTRAKTOR]
         EKSTRAKTOR = LBP | HOG | DSIFT | FaceNet (privzeto FaceNet)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.boxes import BLUE, GREEN, draw_box
from src.data import ROOT, load_annotations, load_image
from src.evaluation import cmc, rank_k
from src.pipeline import FaceRecognizer

EXTRACTOR = next((a for a in sys.argv[1:] if not a.startswith("--")), "FaceNet")
_rec = None


def _locate(idx):
    global _rec
    if _rec is None:
        _rec = FaceRecognizer(EXTRACTOR)
    return idx, _rec.locate(load_image(idx))


def main():
    df = load_annotations()
    test = df[df.split == "test"].reset_index(drop=True)
    rec = FaceRecognizer(EXTRACTOR)

    # korak 1 (detekcija) vzporedno, nato značilke in galerija
    with Pool(16) as pool:
        located = dict(tqdm(pool.imap(_locate, test.idx, chunksize=4), total=len(test), desc="detekcija"))
    imgs = [load_image(i) for i in tqdm(test.idx, desc="nalaganje")]
    locs = [located[i] for i in test.idx]
    rec.enroll(imgs, test.identity.values, located=locs)

    # leave-one-out prepoznava vsake test slike
    rows = []
    for k, r in enumerate(test.itertuples()):
        res = rec.identify_vector(rec.gallery_F[k], locs[k], exclude=k)
        pred, dist = res.ranking[0]
        rows.append(dict(idx=r.idx, true_identity=r.identity, predicted_identity=pred,
                         correct=pred == r.identity, rank=res.rank_of(r.identity), distance=dist,
                         nearest_gallery_idx=int(test.idx[res.nearest_index[pred]]),
                         detected=locs[k].detected))
    pred = pd.DataFrame(rows)
    tag = EXTRACTOR
    out = ROOT / "results" / "tables" / f"predictions_{tag}.csv"
    pred.to_csv(out, index=False)

    curve = cmc(pred["rank"].values, 50)
    print(f"\n{tag}: Rank-1 = {rank_k(curve, 1):.3f}, Rank-5 = {rank_k(curve, 5):.3f} "
          f"({pred.correct.sum()}/{len(pred)} pravilno na prvem mestu)")
    print(f"Napovedi shranjene: {out.relative_to(ROOT)}")

    # primerjava z s07 (isti protokol, VJ + kalibracija)
    ref = pd.read_csv(ROOT / "results" / "tables" / "recognition.csv")
    ref = ref[(ref.feature == EXTRACTOR) & (ref.input == "vj_cal")
              & (ref.variant == "base")]
    if len(ref):
        r1 = ref.rank1.iloc[0]
        same = abs(r1 - rank_k(curve, 1)) < 1e-9
        print(f"s07_recognition.py za isto nastavitev: Rank-1 = {r1:.3f} -> "
              f"{'UJEMA SE' if same else 'RAZLIKA!'}")

    # slika primerov: 3 pravilni, 3 napačni
    picks = pd.concat([pred[pred.correct].sample(3, random_state=0),
                       pred[~pred.correct].sample(min(3, (~pred.correct).sum()), random_state=0)])
    fig, axes = plt.subplots(len(picks), 2, figsize=(5, 2.6 * len(picks)))
    pos = {i: k for k, i in enumerate(test.idx)}
    for row_ax, p in zip(np.atleast_2d(axes), picks.itertuples()):
        probe = draw_box(load_image(p.idx), locs[pos[p.idx]].box, BLUE, thickness=10)
        match = draw_box(load_image(p.nearest_gallery_idx), locs[pos[p.nearest_gallery_idx]].box,
                         GREEN if p.correct else (0, 0, 230), thickness=10)
        for ax, im, title in ((row_ax[0], probe, f"probe {p.idx}.jpg\nprava oseba {p.true_identity}"),
                              (row_ax[1], match, f"najbližja: {p.nearest_gallery_idx}.jpg\n"
                               f"napoved {p.predicted_identity} ({'OK' if p.correct else f'rang prave = {p.rank}'})")):
            ax.imshow(cv2.cvtColor(cv2.resize(im, (256, 256)), cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=8); ax.axis("off")
    plt.tight_layout()
    fig_out = ROOT / "results" / "figs" / f"pipeline_demo_{tag}.png"
    plt.savefig(fig_out, dpi=110)
    print(f"Slika primerov: {fig_out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
