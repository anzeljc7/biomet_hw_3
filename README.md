# IBB Assignment #3 – Face Recognition Pipeline

Viola-Jones detekcija → izrez → značilke (LBP, HOG, Dense SIFT, FaceNet) → 1-NN prepoznava, evalvirano na CelebA-HQ-small.

## Namestitev (Windows, CPU)
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# CNN (FaceNet) – glej komentarje v requirements-cnn.txt:
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install requests
.venv\Scripts\python -m pip install facenet-pytorch --no-deps
```
OpenCV mora biti 4.x (v 5.x Haar kaskade niso več v glavnem paketu).

## Zagon (po vrsti)
| Skripta | Kaj naredi | Izhod |
|---|---|---|
| `s00_check_data.py` | preverba podatkov, deduplikacija okvirjev | izpis, `results/tables/multi_box_images.csv` |
| `s01_show_gt.py` | GT okvirji na slikah + testi IoU | `results/figs/gt_examples.png` |
| `s02_detect_one.py` | VJ na nekaj slikah | `results/figs/vj_examples_default.png` |
| `s03_tune_vj.py` | grid search VJ na **train** (~10 min) + kalibracija okvirja | `results/tables/vj_grid_train.csv`, `vj_best.json` |
| `s04_test_cmc.py` | testi rangov/CMC na umetnih podatkih | izpis |
| `s05_eval_detection.py` | **eksperiment (I)**: IoU na test | `results/tables/detection.csv`, `results/cache/vj_boxes.csv` |
| `s06_extract_features.py` | značilke za vse slike in vhode (`--no-cnn` brez FaceNet) | `results/cache/feat_*.npz` |
| `s07_recognition.py` | **eksperimenta (II), (III)** + GT izrezi + WPCA | `results/tables/recognition.csv`, `results/cache/cmc.npz` |
| `s08_show_features.py` | vizualizacija LBP/HOG/DSIFT | `results/figs/features_example.png` |
| `s09_report_figs.py` | slike (PDF) in tabele za poročilo | `Report/figs/`, `Report/tables/` |
| `s10_ablation_lda.py` | ablacija PCA+LDA (Fisherfaces) | izpis |

Primer: `.venv\Scripts\python scripts\s05_eval_detection.py`

## Poročilo
`Report/` je samostojen (report.tex, report.bib, figs/, tables/) – naloži v Overleaf ali prevedi lokalno (`tectonic -X compile report.tex`).

## Protokol
- Train (461 slik, 50 oseb): izbira VJ parametrov, kalibracija okvirja, WPCA (dimenzija s CV po osebah).
- Test (395 slik, 50 drugih oseb): leave-one-out, rang po identitetah (1-NN), CMC, Rank-1/Rank-5.
- Test del ni bil uporabljen za nobeno izbiro.
