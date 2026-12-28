# Data Preprocessing

> **Notebook:** [`notebooks/preprocess.ipynb`](../notebooks/preprocess.ipynb) · **Full run with outputs:** [`main.ipynb`](../main.ipynb), sections 3–7
> **Owner:** Verril Savero Nathannael

This stage prepares the data for both sides of the project. For the **generators**, it selects balanced real photos from Imagenette and pairs them with text captions and class indices. For the **detectors**, it prepares real and AI-generated images from the GenImage Stable Diffusion V1.4 subset, removing the obvious differences in image format and resolution.

The preprocessing stage trains nothing. It explores the raw datasets, creates reproducible splits, exports standardized images and metadata, and defines the PyTorch datasets and data loaders. All recorded counts and checks on this page come from the full run in `main.ipynb`.

---

## Contents

1. [Summary](#1-summary)
2. [Data](#2-data)
3. [Exploratory data analysis](#3-exploratory-data-analysis)
4. [Dataset splitting](#4-dataset-splitting)
5. [Image preprocessing](#5-image-preprocessing)
6. [Caption generation](#6-caption-generation)
7. [Datasets and data loaders](#7-datasets-and-data-loaders)
8. [Discussion](#8-discussion)
9. [Output files](#9-output-files)
10. [Reproducing](#10-reproducing)

---

## 1. Summary

| | |
|---|---|
| **Generator data** | Imagenette: 13,394 raw images, 10 classes; 3,000 training images and 3,925 real reference images |
| **Detector data** | GenImage SD V1.4: 335,997 raw images; 36,000 training, 4,000 validation and 2,000 test images |
| **Standardization** | EXIF correction, RGB, aspect-ratio-preserving resize and center crop; JPEG quality 95 |
| **Generator inputs** | SD 1.5: 512 × 512 · BigGAN-deep-256: 256 × 256 |
| **Detector inputs** | Formatted at 256 × 256, cropped to 224 × 224 during loading |
| **Seed** | 42 |
| **Outputs** | Five split CSVs, two raw metadata caches and formatted training / detector images |

**Key result:** the generator training split contains exactly 300 images per class, and every detector split is balanced between real and fake. Before formatting, all GenImage reals are JPEGs and all fakes are PNGs. After formatting, a check of 200 images per label confirms that every sampled image is a 256 × 256 JPEG.

## 2. Data

### 2.1 Imagenette

Imagenette provides real photos from 10 ImageNet classes. Its original `train` folder supplies generator training images; its `val` folder is kept separate as the real reference for generator evaluation.

| Class ID | Class | Train | Val | Total |
|---|---|---:|---:|---:|
| `n01440764` | tench | 963 | 387 | 1,350 |
| `n02102040` | English springer spaniel | 955 | 395 | 1,350 |
| `n02979186` | cassette player | 993 | 357 | 1,350 |
| `n03000684` | chain saw | 858 | 386 | 1,244 |
| `n03028079` | church | 941 | 409 | 1,350 |
| `n03394916` | French horn | 956 | 394 | 1,350 |
| `n03417042` | garbage truck | 961 | 389 | 1,350 |
| `n03425413` | gas pump | 931 | 419 | 1,350 |
| `n03445777` | golf ball | 951 | 399 | 1,350 |
| `n03888257` | parachute | 960 | 390 | 1,350 |
| **Total** | | **9,469** | **3,925** | **13,394** |

All 13,394 images are JPEGs. The raw class distribution is nearly balanced, except for the slightly smaller chain saw class.

### 2.2 GenImage

Only the **Stable Diffusion V1.4** subset is used to train the detectors. Labels come from the source folder: `nature` = real (0), `ai` = fake (1).

| Source split | Real | Fake | Total |
|---|---:|---:|---:|
| `train` | 162,000 | 161,997 | 323,997 |
| `val` | 6,000 | 6,000 | 12,000 |
| **Total** | **168,000** | **167,997** | **335,997** |

The metadata contains no unknown labels. The full raw dataset is almost perfectly balanced; only a subset is used for detector training and evaluation.

## 3. Exploratory data analysis

### 3.1 Image metadata

The notebook recursively scans `.jpg`, `.jpeg`, `.png`, `.webp` and `.bmp` files and records one row per readable image: path, parent folder, format, width, height, aspect ratio and file size in KB. Unreadable images that raise `OSError` are reported and skipped.

The metadata is cached in `imagenette_all.csv` and `genimage_all.csv`, so a second run does not have to scan hundreds of thousands of images again. Class names, labels and source splits are derived from the folder structure.

### 3.2 Imagenette dimensions and aspect ratios

| Statistic | Width (px) | Height (px) | File size (KB) |
|---|---:|---:|---:|
| Mean | 470.8 | 407.6 | 114.4 |
| Median | 500 | 375 | 107.2 |
| Minimum | 50 | 27 | 0.9 |
| Maximum | 4,288 | 4,368 | 7,124.3 |

The most common resolution is **500 × 375** (3,134 images), followed by 500 × 333 (1,174) and 375 × 500 (1,041).

| Orientation | Images | Share |
|---|---:|---:|
| Portrait | 3,503 | 26.15% |
| Square | 514 | 3.84% |
| Landscape | 9,377 | 70.01% |

The notebook groups aspect ratios around 1 using cut points of 0.999 and 1.001. Most images are non-square, so stretching them to a square would distort their content.

### 3.3 GenImage format distribution

| Label | JPEG | PNG |
|---|---:|---:|
| Real | 168,000 (100%) | 0 (0%) |
| Fake | 0 (0%) | 167,997 (100%) |

**The format shortcut:** file format alone separates real and fake perfectly in this dataset. Without a shared preprocessing pipeline, a detector could learn JPEG-vs-PNG compression traces rather than generation artifacts.

### 3.4 GenImage image dimensions and file size

| Statistic | Real | Fake |
|---|---|---|
| Width (min / max) | 25 / 9,331 px | 512 / 512 px |
| Height (min / max) | 23 / 5,405 px | 512 / 512 px |
| Mean width × height | 472.0 × 405.3 | 512 × 512 |
| Median width × height | 500 × 375 | 512 × 512 |
| File size (min / max) | 0.6 / 8,340.0 KB | 149.0 / 704.4 KB |
| Mean file size | 112.3 KB | 449.1 KB |
| Median file size | 105.9 KB | 449.8 KB |

All fake images are 512 × 512. Real images have many resolutions; the most frequent are 500 × 375 (39,579), 500 × 333 (15,586) and 375 × 500 (11,374).

The difference in resolution gives the detector another possible shortcut. Both labels therefore receive the same square image standardization and JPEG encoding.

### 3.5 RGB intensity distribution

For each histogram, 300 images are randomly sampled (seed 42), converted to RGB and reduced to thumbnails of at most 256 × 256. Pixel counts for each channel are accumulated over 256 intensity levels and normalized to relative frequencies.

The notebook plots one histogram for Imagenette and separate histograms for GenImage real and fake images. This is a diagnostic step only; it does not change the training images.

## 4. Dataset splitting

### 4.1 Generator splits

| Split | Source | Images | Purpose |
|---|---|---:|---|
| `gen_train` | Imagenette `train`, 300 sampled per class | 3,000 | SD 1.5 and BigGAN fine-tuning |
| `gen_val` | All Imagenette `val` images | 3,925 | Real reference for FID / KID and CLIP Score |

Sampling is without replacement (seed 42). An assertion checks that the training and reference paths do not overlap. The full run uses `gen_val` directly as the reference, rather than creating a separate `fid_ref` split.

### 4.2 Detector splits

The notebook samples 20,000 real and 20,000 fake images from the GenImage `train` folder, then splits them into 90% training and 10% validation, stratified by label. A separate sample of 1,000 images per label comes from the source `val` folder.

| Split | Source | Real | Fake | Total |
|---|---|---:|---:|---:|
| `det_train` | GenImage `train` (90%) | 18,000 | 18,000 | 36,000 |
| `det_val` | GenImage `train` (10%) | 2,000 | 2,000 | 4,000 |
| `det_test` | GenImage `val` | 1,000 | 1,000 | 2,000 |

The five split CSVs are saved once and loaded on subsequent runs so every teammate uses the same split.

### 4.3 Unseen-generator test and selection sets

The generator stage later chooses **SD 1.5 + LoRA** as the best generator. Its 2,000 generated PNGs are shuffled once (seed 42) and split into two non-overlapping parts.

| Set | Real images | Fake images | Purpose |
|---|---|---|---|
| Test (`sd15_lora`) | 1,000 real from `det_test` | First 1,000 generated | Test on an unseen generator |
| Selection | 1,000 real sampled from `det_val` | Next 1,000 generated | Choose the best detector |

These sets are prepared when the downstream detector stage needs them. Generated fakes go through the same standardization and JPEG encoding as the GenImage images. The test sets share the same real images, and the selection set does not reuse the test fakes.

See [`detector_finetune.md`](detector_finetune.md), section 2, for the downstream use of these splits.

## 5. Image preprocessing

### 5.1 Standardization and JPEG debiasing

```
Raw image ─► EXIF correction ─► RGB ─► Resize + center crop ─► JPEG q95
                                         512 or 256 px         (subsampling=0)
```

`standardize_image()` corrects EXIF orientation and uses `ImageOps.fit()` with LANCZOS resampling. The image is resized and center-cropped without stretching its aspect ratio.

`debias_image()` re-encodes the image as JPEG at quality 95 with chroma subsampling disabled. This removes the obvious JPEG-vs-PNG distinction, although earlier compression traces may remain.

`export_images()` combines these steps when writing standardized JPEGs to disk and adds the output path to `formatted_path`. Existing output files are skipped so an interrupted export can resume.

| Split | Formatted size | Records processed by export |
|---|---|---:|
| `gen_train` | 512 × 512 | 3,000 |
| `det_train` | 256 × 256 | 36,000 |
| `det_val` | 256 × 256 | 4,000 |
| `det_test` | 256 × 256 | 2,000 |
| **Total** | | **45,000** |

`gen_val` stays in its original location. The generator evaluation applies its own common 256 × 256 metric transform to these reference images and generated images.

### 5.2 Verification after formatting

The full run samples 200 real and 200 fake images from the formatted detector training split and reads their actual format and dimensions.

| Label | JPEG, 256 × 256 |
|---|---:|
| Real | 200 |
| Fake | 200 |
| **Total** | **400** |

All sampled images have the same format and resolution. This check verifies the intended standardization for the sample, not the complete absence of compression or other dataset shortcuts.

### 5.3 Generator transforms

| | SD 1.5 | BigGAN |
|---|---|---|
| Stored image | 512 × 512 JPEG | 512 × 512 JPEG |
| Training resize | 512 × 512 | 256 × 256 |
| Interpolation | BICUBIC, antialiasing | Same |
| Augmentation | Random horizontal flip (p = 0.5) | Same |
| Tensor conversion | `ToTensor()` | Same |
| Normalization | Mean / std = 0.5 per channel | Same |
| Pixel range | [−1, 1] | [−1, 1] |

Only a horizontal flip is used. Rotation is avoided because black corners introduced by rotation could become artifacts the generator learns. Augmentation runs when a training image is loaded; it does not create additional saved images.

### 5.4 Detector transforms

| | Training | Validation / test / selection |
|---|---|---|
| Stored image | 256 × 256 JPEG | Same |
| Crop | Random 224 × 224 | Center 224 × 224 |
| Flip | Random horizontal flip (p = 0.5) | None |
| Tensor conversion | `ToTensor()` | Same |
| Normalization | CLIP or ImageNet mean/std | Same |

| Normalization | Mean (RGB) | Std (RGB) |
|---|---|---|
| CLIP | 0.4815, 0.4578, 0.4082 | 0.2686, 0.2613, 0.2758 |
| ImageNet | 0.485, 0.456, 0.406 | 0.229, 0.224, 0.225 |

CLIP + LoRA and UnivFD use CLIP normalization; ResNet-50 + BiLSTM uses ImageNet normalization. The detector transform crops the already formatted image without another resize, to preserve as much of its high-frequency information as possible.

## 6. Caption generation

SD 1.5 is conditioned on a text caption; BigGAN is conditioned on an ImageNet class index. Both are derived from the class mapping in `CONFIG['IMAGENETTE_CLASSES']`.

| Class | Caption | Local index | ImageNet index |
|---|---|---:|---:|
| tench | a photo of a tench fish | 0 | 0 |
| English springer spaniel | a photo of an English springer spaniel | 1 | 217 |
| cassette player | a photo of a cassette player | 2 | 482 |
| chain saw | a photo of a chain saw | 3 | 491 |
| church | a photo of a church | 4 | 497 |
| French horn | a photo of a French horn | 5 | 566 |
| garbage truck | a photo of a garbage truck | 6 | 569 |
| gas pump | a photo of a gas pump | 7 | 571 |
| golf ball | a photo of a golf ball | 8 | 574 |
| parachute | a photo of a parachute | 9 | 701 |

The captions are added to `gen_train` and `gen_val`, and the split CSVs are saved again. An assertion checks for missing captions in both splits. The recorded output confirms **3,000 training images and 10 unique captions**.

BigGAN maps the local indices to the original ImageNet indices in its training stage.

## 7. Datasets and data loaders

### 7.1 PyTorch datasets

| Dataset | Returned fields | Image tensor |
|---|---|---|
| `GeneratorDataset` | `pixel_values`, `caption`, `class_idx` | 3 × 512 × 512 (SD) or 3 × 256 × 256 (GAN) |
| `DetectorDataset` | `pixel_values`, `labels` | 3 × 224 × 224 |

Both datasets read the images from `formatted_path` and apply the selected transform. `DetectorDataset` returns a floating-point binary label (real = 0, fake = 1), matching the binary cross-entropy training loss.

### 7.2 Loader settings

| Loader | Batch size | Normalization |
|---|---:|---|
| `sd_train_loader` | 4 | [−1, 1] |
| `gan_train_loader` | 16 | [−1, 1] |
| CLIP + LoRA | 32 | CLIP |
| ResNet-50 + BiLSTM | 64 | ImageNet |
| UnivFD | 64 | CLIP |

The full run uses 8 workers and pins memory on CUDA. Training loaders shuffle and drop the last incomplete batch. Validation, test and selection loaders do not shuffle or drop the last batch.

`make_loaders()` creates detector train / validation loaders for a given normalization and batch size. `make_test_loaders()` creates the seen and unseen test loaders, and `make_select_loader()` creates the held-out selection loader.

### 7.3 Batch checks

| Check | Recorded image shape | Other recorded output |
|---|---|---|
| SD 1.5 | `(4, 3, 512, 512)` | Captions and local class indices |
| BigGAN | `(16, 3, 256, 256)` | Captions and local class indices |
| Detector (CLIP, debug batch size 8) | `(8, 3, 224, 224)` | Eight binary labels |

The detector debug run reports 4,500 training batches and 500 validation batches. These checks confirm that the formatted images can be loaded into tensors of the expected sizes.

## 8. Discussion

**Class balance.** Sampling exactly 300 images per Imagenette class avoids favoring larger classes during generator training. Stratified sampling keeps the detector's real and fake labels balanced.

**Removing shortcuts.** Raw GenImage has a perfect format-label association and a large resolution difference. Shared RGB conversion, center cropping and JPEG encoding remove these obvious differences without stretching non-square real images.

**Preserving generation artifacts.** The detector uses 224 px crops from the formatted 256 px images rather than another resize. This avoids additional interpolation at training time, although the initial resize and JPEG encoding can still alter high-frequency traces.

**Fair evaluation.** The original Imagenette validation folder is never used for generator training. The detector uses a separate GenImage source folder for seen-generator testing and held-out generated fakes for model selection.

**Limitations.** The format check covers 400 sampled images, not every formatted file. A shared JPEG encoding cannot guarantee that previous compression traces disappear. No content-hash duplicate check across source splits is implemented. Fixed captions describe classes rather than individual scenes, and the detector training data comes from only one generator.

## 9. Output files

All paths are relative to the repository root.

| Path | Content |
|---|---|
| `data/formatted/metadata/imagenette_all.csv` | Cached raw Imagenette metadata |
| `data/formatted/metadata/genimage_all.csv` | Cached raw GenImage metadata |
| `data/formatted/metadata/gen_train.csv` | 3,000 generator training records, formatted paths and captions |
| `data/formatted/metadata/gen_val.csv` | 3,925 real reference records and captions |
| `data/formatted/metadata/det_train.csv` | 36,000 detector training records |
| `data/formatted/metadata/det_val.csv` | 4,000 detector validation records |
| `data/formatted/metadata/det_test.csv` | 2,000 seen-generator test records |
| `data/formatted/generator/train/<class>/` | Standardized 512 × 512 training JPEGs |
| `data/formatted/detector/{train,val,test}/<label>/` | Standardized 256 × 256 detector JPEGs |
| `data/formatted/detector/{test,select}_<generator>/fake/` | Formatted generated fakes, written later when needed |

EDA plots, preprocessing previews and batch checks are displayed in `main.ipynb`. The formatted images and split metadata are consumed by the generator, detector and [evaluation](evaluation.md) stages.

## 10. Reproducing

1. From the repository root, prepare Imagenette in `data/raw/imagenette2/` and GenImage SD V1.4 in `data/raw/genimage/sd14/`, or update the corresponding paths in `CONFIG`. The project refers to `utils/download_data.py --data-dir data/raw` for dataset preparation.
2. Open [`main.ipynb`](../main.ipynb), run the imports, configuration and seed cells, then run sections 3–4 to scan the data and create or reload the splits.
3. Run section 5 to export the standardized JPEGs, check their format / resolution and define the transforms.
4. Run sections 6–7 to add captions, build the data loaders and verify batch shapes.
5. Continue to the generator stage (section 9) and detector stage (section 10). The unseen-generator test and selection loaders require the generator stage's output.

Existing metadata caches, split CSVs and formatted JPEGs are reused. If the raw data or preprocessing settings change, rebuild the affected caches and formatted outputs before training.

> **Note:** the results and pipeline on this page follow `main.ipynb`, sections 3–7. The standalone [`notebooks/preprocess.ipynb`](../notebooks/preprocess.ipynb) is an earlier implementation: it writes six split CSVs under `data/processed/metadata/`, uses a separate `fid_ref`, applies direct resizing for detector images and random rotation for generator training, and performs transforms in memory rather than exporting formatted JPEGs. Its data-loader settings also differ. Use the full notebook to reproduce the results documented here.
