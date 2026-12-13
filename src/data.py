"""Nalaganje anotacij in slik iz CelebA-HQ-small."""
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "CelebA-HQ-small.csv"
IMG_DIR = ROOT / "CelebA-HQ-small"

# izhodne mape (ob svežem prenosu kode še ne obstajajo)
for _d in ("figs", "tables", "cache"):
    (ROOT / "results" / _d).mkdir(parents=True, exist_ok=True)


def load_raw_annotations(csv_path=CSV_PATH) -> pd.DataFrame:
    """Vse vrstice iz CSV, tudi več okvirjev na sliko."""
    return pd.read_csv(csv_path)


def load_annotations(csv_path=CSV_PATH) -> pd.DataFrame:
    """Ena vrstica na sliko: obdržimo največji okvir (glavni obraz).

    Nekatere slike imajo v CSV več okvirjev (majhni obrazi v ozadju),
    zato za vsak `idx` vzamemo okvir z največjo ploščino.
    """
    df = load_raw_annotations(csv_path)
    df["area"] = df["width"] * df["height"]
    df = (df.sort_values("area", ascending=False)
            .drop_duplicates("idx", keep="first")
            .drop(columns="area")
            .sort_values("idx")
            .reset_index(drop=True))
    return df


def image_path(idx) -> Path:
    return IMG_DIR / f"{idx}.jpg"


def load_image(idx, gray=False):
    """Prebere sliko (BGR ali sivinsko). OpenCV bere v BGR!"""
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    img = cv2.imread(str(image_path(idx)), flag)
    if img is None:
        raise FileNotFoundError(image_path(idx))
    return img


def gt_box(row):
    """GT okvir kot (x, y, w, h)."""
    return (int(row.x_1), int(row.y_1), int(row.width), int(row.height))
