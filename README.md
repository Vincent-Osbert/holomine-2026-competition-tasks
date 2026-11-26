# HoloMine Data Science Competition 2026 — Two Tasks

Two small, CPU-only solutions for the HoloMine Data Science Competition (September 2026). The notebooks share one rule: choose everything on out-of-fold scores from a development split, then look at a locked internal holdout exactly once.

| | Task 1: mammogram classification | Task 2: property price from listing text |
|---|---|---|
| Problem | Normal / Benign / Malignant from one mammogram | Listing price from the sales description |
| Data | 212 train images, 54 test images | 14,640 train listings, 3,659 test listings |
| Metric used here | Macro F1 | MAE (price scale) |
| Model | ResNet-18 (ImageNet weights), temperature-scaled | Word + character TF-IDF, Ridge on `log1p(price)` |
| Development OOF | macro F1 0.581 | MAE 429,457 |
| Locked holdout | macro F1 0.383 (60 images) | MAE 411,764 (2,091 listings) |

No leaderboard score is recorded in this repository; the numbers above are internal validation only. The competition data is not included.

## Ringkasan untuk HR dan pembaca non-IT

**Masalahnya.** Dua tugas: (1) mengelompokkan foto mamografi menjadi normal, jinak, atau ganas; (2) menebak harga properti hanya dari teks iklannya.

**Yang saya kerjakan.** Untuk keduanya, saya mengunci sebagian data sebagai ujian akhir yang hanya dibuka sekali, lalu memilih model hanya dari validasi silang. Tugas 1 memakai ResNet-18; tugas 2 memakai TF-IDF dan regresi Ridge.

**Hasilnya.** Tidak ada peringkat tercatat. Skor internal: macro F1 0,58 (validasi) dan 0,38 (ujian akhir) untuk mamografi; galat rata-rata sekitar 412 ribu untuk harga properti. Selisih validasi dan ujian akhir dilaporkan apa adanya.

**Gunanya di perusahaan.** Menaksir harga dari deskripsi teks berlaku juga untuk mobil bekas, agunan, atau properti jaminan kredit. Klasifikasi citra dipakai untuk skrining dokumen dan foto. Kebiasaan menyimpan data ujian akhir membuat laporan performa model tidak menipu.

**Kemampuan yang terbukti.** Klasifikasi citra · regresi dari teks · protokol validasi dengan holdout terkunci · pelaporan jujur.

## Task 1: mammogram classification

**Data audit.** All 266 images were read without errors, with no exact or near duplicates. Images are large (median 3540 × 4740 px) and about a third of each image is black border. Classes: 80 Normal, 52 Benign, 80 Malignant.

**Preprocessing**, chosen by written rules from the audit: crop the largest foreground component, normalise each image between its 1st and 99th intensity percentiles, and resize to 320 px keeping the aspect ratio with black padding. Flips and orientation changes stay off because they were not tested.

**Protocol.**
1. Lock 60 stratified images as a holdout.
2. On the other 152, run 5-fold CV for three pretrained backbones: ResNet-18, EfficientNet-B0 and MobileNet-V3-Large. Each trains the head for 4 epochs, then the full network, with early stopping on macro F1.
3. Add a model to the ensemble only if it raises OOF macro F1 by at least 0.002 without dropping any class by more than 0.02.
4. Score the holdout once, then retrain the locked setup with 5-fold CV on all 212 images and predict test.

| Model | OOF macro F1 | F1 Normal | F1 Benign | F1 Malignant |
|---|---|---|---|---|
| **ResNet-18** | **0.581** | 0.709 | 0.412 | 0.624 |
| EfficientNet-B0 | 0.473 | 0.544 | 0.357 | 0.518 |
| MobileNet-V3-Large | 0.479 | 0.620 | 0.361 | 0.455 |

Both extra backbones lowered the ensemble's OOF score, so the final model is ResNet-18 alone. On the holdout it scored macro F1 0.383 (bootstrap 95% CI 0.278–0.494), 0.20 below OOF. The final 5-fold run on all data gave OOF macro F1 0.560.

![Out-of-fold confusion matrices for the three backbones](assets/task1_oof_confusion_matrices.png)

Benign is the hardest class: most Benign images are predicted as Normal or Malignant.

## Task 2: property price from listing text

**Data.** Each row is a free-text sales description and a list price. Prices are heavily skewed (median 499,900, skewness 15.3 raw and −0.63 after `log1p`). Numbers can be read from the text for some listings only: bedrooms in 39%, bathrooms in 30%, square feet in 18%.

**Protocol.** One seventh of train (2,091 listings) is locked as a holdout. On the rest, group-aware 5-fold CV keeps duplicate descriptions in one fold and compares a fixed list of candidates:

| Candidate (best calibration) | OOF MAE |
|---|---|
| **Word + char TF-IDF, Ridge α=30, `log1p` target** | **429,457** |
| Word + char + numbers from text, Ridge, Yeo-Johnson target | 445,193 |
| Word TF-IDF, Ridge α=20, `log1p` target (baseline) | 456,242 |
| 50/50 blend of a `log1p` model and the Yeo-Johnson model | 461,863 |

Character n-grams beat words alone by about 27,000 in MAE. Numbers pulled from the text did not help. Predictions are multiplied by a median-based factor (1.0098) learned on OOF, because back-transforming from the log scale predicts slightly low. On the holdout the winner scored MAE 411,764, with a median absolute error of 149,327.

## Limitations

- **Task 1 is weak and unstable.** With 212 images, the fold-to-fold standard deviation of macro F1 is 0.08–0.11, and the holdout lands 0.20 below OOF. Its confidence interval is wide, so the true level is unclear, but it is far from clinical use.
- **No patient-level split.** The data has no patient ID, so views of the same patient may sit in both train and validation, which would inflate the scores.
- **Test predictions drift in Task 1.** The model predicts Normal for 48% of test images, against 38% in train.
- **Task 2 has a heavy tail.** MAE in currency hides large misses on expensive listings: the 90th-percentile absolute error on the holdout is 652,911. Text alone cannot price a property reliably.
- **Not re-run for this repository.** The outputs are from the original runs: Task 1 trained on CPU for about 13 hours in total. Task 2 reads some saved intermediate results instead of recomputing them.

## Repository structure

```
task1-mammogram-classification/holomine-task1-mammogram-classification.ipynb
task2-property-price-from-text/holomine-task2-property-price-from-text.ipynb
assets/                    figure exported from the Task 1 notebook
requirements.txt
```

The notebook text is in Indonesian.

## How to run

1. Get the competition files and set `DATA_ROOT` (Task 1) or the project folder (Task 2) to where they are; Task 1 also auto-detects common locations.
2. Install `requirements.txt` (Python 3.12). Task 1 downloads ImageNet weights from torchvision on first use.
3. Run the notebook from the top. In Task 1, `QUICK_TEST = True` runs a short smoke test first.

## Credits

Notebooks and pipeline by Vincent Osbert. The competition, data and leaderboard belong to the HoloMine organisers.
