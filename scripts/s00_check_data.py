"""A1: preverimo, koliko je slik, oseb in kako se ujemata CSV in mapa slik."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import IMG_DIR, ROOT, load_annotations, load_raw_annotations

raw = load_raw_annotations()
df = load_annotations()
files = {int(p.stem) for p in IMG_DIR.glob("*.jpg")}

print(f"Vrstic v CSV:            {len(raw)}")
print(f"Slik v mapi:             {len(files)}")
print(f"Unikatnih idx v CSV:     {raw.idx.nunique()}")
print(f"Manjkajoče slike:        {len(set(df.idx) - files)}")
print(f"Slike brez anotacije:    {len(files - set(df.idx))}")

counts = raw.groupby("idx").size()
multi = counts[counts > 1]
print(f"Slik z več okvirji:      {len(multi)}  (porazdelitev: {multi.value_counts().to_dict()})")

print("\nPo deduplikaciji (1 slika = 1 vrstica, največji okvir):")
for split, g in df.groupby("split"):
    per_id = g.groupby("identity").size()
    print(f"  {split:5s}: {len(g)} slik, {g.identity.nunique()} oseb, "
          f"slik na osebo min/med/max = {per_id.min()}/{int(per_id.median())}/{per_id.max()}")

overlap = set(df[df.split == "train"].identity) & set(df[df.split == "test"].identity)
print(f"Skupne osebe train/test: {len(overlap)}")

neg = df[(df.x_1 < 0) | (df.y_1 < 0)]
print(f"Okvirji z negativnimi koordinatami: {len(neg)}")
print(f"Razmerje h/w (mediana):  {(df.height / df.width).median():.2f}")

out = ROOT / "results" / "tables" / "multi_box_images.csv"
raw[raw.idx.isin(multi.index)].sort_values("idx").to_csv(out, index=False)
print(f"\nShranjeno: {out.relative_to(ROOT)}")
