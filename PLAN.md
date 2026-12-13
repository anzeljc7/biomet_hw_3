# Načrt: Assignment #3 – Face Recognition Pipeline

## 0. Podatki (ugotovitve)
- CSV: 887 vrstic, 856 slik. 28 slik ima več okvirjev (dodatni so majhni obrazi v ozadju, z napačno istim `identity`).
  **Pravilo:** glavni obraz = največji okvir.
- Po deduplikaciji: **461 train / 50 identitet**, **395 test / 50 identitet**, identitete disjunktne.
- GT okvirji so pokončni (h/w ≈ 1,36: čelo + brada), VJ vrača kvadrate → surovi IoU sistematično nizek (→ nadgradnja N1).
- Nekateri GT okvirji imajo negativne koordinate → obrezati na meje slike.

## 1. Okolje
- `.venv` + `requirements.txt` (opencv-python, numpy, pandas, scikit-image, scikit-learn, matplotlib, tqdm).
- CNN ločeno (`requirements-cnn.txt`, torch CPU + facenet-pytorch; fallback: `--no-deps` ali torchvision ResNet).

## 2. Struktura
```
src/      data.py, boxes.py, detection.py, preprocess.py, features.py, matching.py, evaluation.py, plots.py
scripts/  train/, experiments/, report/, pipeline/, checks/ (en korak = ena skripta)
results/  figs/ tables/ cache/
Report/   report.tex, figs/
```

## 3. Metodološke odločitve
- **Protokol prepoznave:** leave-one-out na test delu (vsaka slika je enkrat probe, ostale so galerija),
  rangiranje po identitetah (najmanjša razdalja do slik identitete). CMC(k), k=1..50; Rank-1, Rank-5.
- **VJ v pipelinu:** več detekcij → največja; brez detekcije → prior okvir (povprečni GT s train) + stroga varianta (napaka).
- **Predobdelava:** grayscale, 128×128 (ročne značilke); RGB 160×160 (CNN). Cela slika (II) → enako 128×128.
- **Ekstraktorji:** LBP (P=8,R=1, uniform, mreža 8×8, χ²), HOG (9 or., 16 px celice, kosinusna),
  Dense SIFT (mreža 7×7, korak 16, RootSIFT, kosinusna), FaceNet (nadgradnja, kosinusna).
- **Brez uhajanja podatkov:** vse izbire (VJ parametri, kalibracija, pad, PCA/LDA) samo na train.

## 4. Koraki
**A – detekcija:** A1 podatki → A2 risanje GT → A3 IoU (+ testi) → A4 VJ na eni sliki → A5 grid search na train → A6 eval na test (eksp. I)
**B – prepoznava:** B1 CMC/rank (+ sanity testi) → B2 LBP → B3 HOG, DSIFT → B4 izračun značilk (whole / vj / gt) → B5 eksp. II → B6 eksp. III → B7 CNN
**C – poročilo:** C1 skripta za vse grafe/tabele → C2 pisanje

**Stanje (izvedeno):** vsi koraki A, B in C so narejeni; vrstni red skript je v README.md.
Sprememba glede na plan: N5 je namesto PCA+LDA postal **WPCA** (PCA z beljenjem), ker se LDA
pri ~9 slikah na osebo preveč prilagodi train osebam (glej `s10_ablation_lda.py`).

Nadgradnje (po prioriteti): **N1** kalibracija VJ okvirja na GT slog, **N2** GT izrezi kot zgornja meja,
**N3** CNN, N4 analiza napak, N5 PCA/LDA na train, N6 padding izreza, N7 fuzija/zrcaljenje.

## 5. Poročilo – pravila (IBBLabs_WritingPapers)
**Struktura (IMRAD):** Introduction → Related Work → Methodology → Experiments → Results & Discussion → Conclusion.
**Vrstni red pisanja:** najprej rezultati, nato Methodology → Experiments/Results → Discussion/Conclusion → Introduction → Abstract (zadnji).

**Jezik in slog**
- Preprosti izrazi, kratki stavki, brez prislovov tipa "very".
- Vsako kratico razloži ob prvi uporabi (VJ, IoU, LBP, HOG, SIFT, CMC, CNN …).
- Aktivni glas: "We use …" namesto "… is performed".
- Pretekli čas za sorodna dela, naše delo in rezultate ("We found …"); sedanjik za zaključke ("The results show …").
- Brez ponavljanja.

**Sekcije**
- *Abstract:* en odstavek, motivacija → pristop → ugotovitve; brez citatov in (večinoma) brez kratic. Za nalogo je opcijski.
- *Introduction:* stanje področja → problem → naša rešitev; **pregledni diagram pipelina** (lasten, vektorski).
- *Related Work:* kratko, citiraj originalna dela (VJ 2001, Ahonen LBP 2006, Dalal & Triggs HOG 2005, Lowe SIFT 2004, FaceNet 2015, VGGFace2 2018, CelebA-HQ) + vsaj nekaj novejšega SOTA (npr. ArcFace).
- *Methodology:* najpomembnejša; od splošnega k specifičnemu, ena ideja na odstavek, diagram, **brez eksperimentalnih številk**.
- *Experiments / Results & Discussion:* opis mora omogočati ponovitev (vsi parametri, protokol LOO, delitve); grafi za pregled, tabele za točne vrednosti; diskusija trendov in razlogov ("zakaj").
- *Conclusion:* povzetek → prednosti in **omejitve** → prihodnje delo.

**Slike in tabele**
- Vsaka slika/tabela/enačba je referencirana v besedilu; dosledno "Fig. X" in "Table X".
- Grafi v **vektorski obliki (PDF)**, velikost za en stolpec (≈3,5 in), **pisava v grafih enaka/podobna besedilu** (serif, ~8 pt), berljive oznake.
- Ne preveč grafov naenkrat (en CMC graf za II+III namesto mnogih majhnih).
- Napisi (captions) morajo stati sami zase.
- Tabele z malo črtami (booktabs), več belega prostora.
- Brez tujih slik/diagramov; vse lastno izdelano.

**Viri**
- Samo resnični viri, BibTeX iz enega vira (npr. Google Scholar) za enoten slog; nič izmišljenega.
- Pred oddajo preveri, da v PDF ni "?" (manjkajoči citati/reference).
- Omejitev: **2 strani** (+ citati na 3. strani).

## 6. Grafi in tabele v poročilu
- Fig. 1: diagram pipelina (VJ → izrez → značilke → ujemanje → CMC).
- Fig. 2: primeri detekcij (GT / VJ / kalibriran) + histogram IoU.
- Fig. 3: CMC za vse ekstraktorje (barva = ekstraktor, slog črte = cele slike / VJ / GT).
- Table I: detekcija (privzeti / uglašen / kalibriran VJ): povp. IoU, IoU ≥ 0,5, brez detekcije.
- Table II: Rank-1 / Rank-5 za vsak ekstraktor × {cela slika, VJ, VJ-strogo, GT}.
