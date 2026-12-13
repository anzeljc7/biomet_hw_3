# IBB Assignment #3 – Face Recognition Pipeline

Viola-Jones detekcija → izrez → značilke (LBP, HOG, Dense SIFT, FaceNet) → 1-NN prepoznava, evalvirano na CelebA-HQ-small.

## Struktura projekta

| Mapa / datoteka | Vsebina |
|---|---|
| `CelebA-HQ-small/`, `CelebA-HQ-small.csv` | podatki naloge (niso priloženi) – postavi ju v koren projekta |
| `src/` | funkcije (detekcija, kalibracija, izrez, značilke, razdalje, CMC, `FaceRecognizer`) |
| `scripts/train/` | učenje na train delu |
| `scripts/experiments/` | eksperimenti (I), (II), (III) – številke v poročilu |
| `scripts/report/` | slike in tabele za poročilo |
| `scripts/pipeline/` | celoten cevovod od slike do identitete |
| `scripts/checks/` | preverjanja in vizualizacije (za rezultate niso potrebna) |
| `results/tables/` | rezultati (CSV), naučene nastavitve `vj_best.json`, `feat_best.json` |
| `results/cache/` | vmesni rezultati (okvirji, vektorji značilk) – ustvarijo jih skripte |
| `results/figs/` | delovne slike za ogled |
| `Report/` | poročilo (LaTeX, slike, tabele, PDF) |

## Namestitev (Windows, CPU)

| Korak | Ukaz |
|---|---|
| okolje | `python -m venv .venv` |
| osnovne knjižnice | `.venv\Scripts\python -m pip install -r requirements.txt` |
| PyTorch (CPU) | `.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| FaceNet | `.venv\Scripts\python -m pip install requests` in `.venv\Scripts\python -m pip install facenet-pytorch --no-deps` |

Podrobnosti za FaceNet so v komentarjih v `requirements-cnn.txt`. OpenCV mora biti 4.x (v 5.x Haar kaskade niso več v glavnem paketu).

## Zagon

Skripte poganjaš iz korena projekta, npr. `.venv\Scripts\python scripts\experiments\s05_eval_detection.py`.
Rezultati za poročilo nastanejo, če poženeš korake po vrsti: 1a → 2 → 1b → 3 → 4 → 5 (1b potrebuje okvirje iz 2).

| # | Skripta | Kaj naredi | Izhod |
|---|---|---|---|
| 1a | `train/s03_tune_vj.py` | grid search VJ na **train** (~10 min) + kalibracija okvirja | `results/tables/vj_grid_train.csv`, `vj_best.json` |
| 1b | `train/s03b_tune_features.py` | nastavitev parametrov LBP/HOG/DSIFT na **train** (LOO Rank-1 na izrezih VJ + kalibracija; potrebuje 2) | `results/tables/feat_grid_train.csv`, `feat_best.json` |
| 2 | `experiments/s05_eval_detection.py` | **eksperiment (I)**: IoU na test | `results/tables/detection.csv`, `results/cache/vj_boxes.csv` |
| 3 | `experiments/s06_extract_features.py` | značilke za vse slike in vhode (`--no-cnn` brez FaceNet) | `results/cache/feat_*.npz` |
| 4 | `experiments/s07_recognition.py` | **eksperimenta (II), (III)** + kontroli (GT izrezi, stroga varianta) | `results/tables/recognition.csv`, `results/cache/cmc.npz` |
| 5 | `report/s09_report_figs.py` | slike (PDF) in tabele za poročilo | `Report/figs/`, `Report/tables/` |
| – | `pipeline/s11_pipeline_demo.py [EKSTRAKTOR]` | celoten cevovod (`src/pipeline.py`) na test delu; preveri ujemanje s s07 (potrebuje korak 1) | `results/tables/predictions_*.csv`, `results/figs/pipeline_demo_*.png` |
| – | `checks/s00_check_data.py` | pregled podatkov, slike z več okvirji | izpis, `results/tables/multi_box_images.csv` |
| – | `checks/s01_show_gt.py` | GT okvirji na slikah, testi IoU, zgornja meja IoU za kvadrat pri medianskem okvirju (0.75) | `results/figs/gt_examples.png` |
| – | `checks/s04_test_cmc.py` | testi rangov/CMC na umetnih podatkih z znanim odgovorom | izpis |
| – | `checks/s08_show_features.py` | vizualizacija LBP/HOG/DSIFT | `results/figs/features_example.png` |

## Uporaba cevovoda v kodi

| Klic | Kaj naredi |
|---|---|
| `rec = FaceRecognizer("FaceNet")` | izbira ekstraktorja (`LBP`, `HOG`, `DSIFT`, `FaceNet`); nastavitve VJ in kalibracija iz `vj_best.json` |
| `rec.enroll(galerija_slik, galerija_oseb)` | vpiše znane osebe (več slik na osebo) |
| `res = rec.identify(slika)` | nova slika (BGR, `cv2.imread`) → razvrščene osebe |
| `res.identity`, `res.ranking[:5]`, `res.located.box` | napovedana oseba, 5 najbližjih oseb z razdaljami, uporabljeni okvir |

```python
from src.pipeline import FaceRecognizer
rec = FaceRecognizer("FaceNet")
rec.enroll(galerija_slik, galerija_oseb)
res = rec.identify(slika)
```

## Protokol

| Del | Slike | Osebe | Uporaba |
|---|---|---|---|
| Train | 461 | 50 | izbira VJ parametrov, kalibracija okvirja, parametri LBP/HOG/DSIFT |
| Test | 395 | 50 drugih | leave-one-out, rang po identitetah (1-NN), CMC, Rank-1/Rank-5 |

Test del ni bil uporabljen za nobeno izbiro.

## Poročilo

| Datoteka | Vsebina |
|---|---|
| `Report/report.pdf` | končno poročilo |
| `Report/report.tex`, `report.bib` | izvorna koda (naloži v Overleaf ali `tectonic -X compile report.tex`) |
| `Report/figs/`, `Report/tables/` | slike in tabele, ki jih ustvari `s09_report_figs.py` |
