"""Celoten cevovod za prepoznavo obrazov: slika -> detekcija -> izrez -> značilke -> identiteta.

Dve fazi:
  1) PRIPRAVA (enkrat, na train delu): parametri VJ in kalibracija sta v
     results/tables/vj_best.json (s03_tune_vj.py).
  2) UPORABA: enroll() vpiše galerijo znanih oseb, identify() za novo sliko vrne
     razvrščene identitete.

Primer:
    rec = FaceRecognizer("FaceNet")
    rec.enroll(galerija_slik, galerija_oseb)
    result = rec.identify(slika)
    result.ranking[0]  # (identiteta, razdalja) najbolj podobne osebe
"""
import json
from dataclasses import dataclass, field

import numpy as np

from src.data import ROOT
from src.detection import calibrate_box, detect, pick_face
from src.features import REGISTRY, extract_cnn_batch
from src.matching import chi2_dist, cosine_dist
from src.preprocess import crop

CFG_PATH = ROOT / "results" / "tables" / "vj_best.json"


@dataclass
class Located:
    """Rezultat detekcije za eno sliko."""
    box: tuple          # okvir, ki ga uporabimo za izrez (x, y, w, h)
    raw_box: tuple      # okvir VJ pred kalibracijo (ali prior)
    detected: bool      # False -> VJ ni našel obraza, uporabljen je prior okvir
    n_detections: int


@dataclass
class Identification:
    """Rezultat prepoznave za eno sliko."""
    located: Located
    ranking: list = field(default_factory=list)  # [(identiteta, razdalja), ...] od najboljše
    nearest_index: dict = field(default_factory=dict)  # identiteta -> indeks najbližje slike v galeriji

    @property
    def identity(self):
        return self.ranking[0][0]

    def rank_of(self, identity):
        """Rang dane identitete (1 = prva). Enako pravilo kot evaluation.ranks_loo."""
        d = dict(self.ranking)[identity]
        return 1 + sum(1 for _, v in self.ranking if v < d)


class FaceRecognizer:
    def __init__(self, extractor="FaceNet", calibrate=True, cfg_path=CFG_PATH):
        if extractor not in REGISTRY:
            raise ValueError(f"Neznan ekstraktor {extractor}; izberi med {list(REGISTRY)}")
        self.extractor = extractor
        self.extract_fn, self.metric = REGISTRY[extractor]
        self.calibrate = calibrate
        cfg = json.load(open(cfg_path))
        self.vj_params = cfg["best"]
        self.calibration = cfg["calibration"]
        self.prior_box = tuple(cfg["prior_box"])
        self.gallery_F = None
        self.gallery_ids = None

    # ---------- korak 1: detekcija ----------
    def locate(self, img):
        dets = detect(img, **self.vj_params)
        face = pick_face(dets)
        raw = face if face else self.prior_box
        box = calibrate_box(face, self.calibration) if (face and self.calibrate) else raw
        return Located(box=box, raw_box=raw, detected=face is not None, n_detections=len(dets))

    # ---------- korak 2: značilke ----------
    def embed_many(self, imgs, located=None):
        """Vektorji značilk za seznam slik (BGR). located: že izračunane detekcije (opcijsko)."""
        located = located or [self.locate(im) for im in imgs]
        crops = [crop(im, loc.box) for im, loc in zip(imgs, located)]
        if self.extractor == "FaceNet":
            F = np.concatenate([extract_cnn_batch(crops[s:s + 32]) for s in range(0, len(crops), 32)])
        else:
            F = np.stack([self.extract_fn(c) for c in crops])
        return F, located

    def _distances(self, F):
        if self.metric == "cosine":
            return cosine_dist(F, self.gallery_F)
        return chi2_dist(F, self.gallery_F)

    # ---------- korak 3: galerija in prepoznava ----------
    def enroll(self, imgs, ids, located=None):
        """Vpiše galerijo znanih oseb (več slik na osebo je dovoljenih)."""
        self.gallery_F, _ = self.embed_many(imgs, located)
        self.gallery_ids = np.asarray(ids)

    def identify(self, img, located=None, exclude=None):
        """Za sliko vrne razvrščene identitete. exclude: indeks galerijske slike, ki jo izpustimo
        (za leave-one-out, ko je slika sama v galeriji)."""
        F, (loc,) = self.embed_many([img], [located] if located else None)
        return self.identify_vector(F[0], loc, exclude)

    def identify_vector(self, vec, located, exclude=None):
        d = self._distances(vec[None])[0].astype(float)
        if exclude is not None:
            d[exclude] = np.inf
        ranking, nearest = [], {}
        for c in np.unique(self.gallery_ids):
            idx = np.where(self.gallery_ids == c)[0]
            j = idx[np.argmin(d[idx])]          # 1-NN: najbližja slika te osebe
            ranking.append((c, float(d[j])))
            nearest[c] = int(j)
        ranking.sort(key=lambda t: t[1])
        return Identification(located=located, ranking=ranking, nearest_index=nearest)
