# Pascal VOC Semantic Segmentation: U-Net vs. DeepLabV3+ vs. SAM 2

A comparison of three segmentation architectures on 21-class **Pascal VOC 2007** semantic segmentation, all trained on just ~200 images: a classic encoder–decoder (**U-Net**), a multi-scale context model (**DeepLabV3+**), and Meta's foundation model (**SAM 2**) with a custom segmentation head. It includes ablations on encoder depth and data augmentation, and per-class failure analysis.

**Author:** Radhika Sonthalia  
**Context:** Mini Project 2, graduate computer vision coursework at Harvard (Fall 2025). All experiments run in Google Colab.

---

## Highlights

- **Best model: DeepLabV3+ (ResNet-34), mean IoU 0.486**, mean Dice 0.471 and pixel accuracy 0.882.
- **U-Net (ResNet-50) gives the sharpest boundaries**, with the lowest HD95 (165 px vs. 243–257 px for the other two).
- **SAM 2 has the highest pixel accuracy (0.897) but the lowest mean IoU (0.333).** It segments background and people well, but scores zero IoU on three classes (bottle, potted plant, sheep). A strong pretrained encoder alone doesn't overcome a 209-image training set.
- **Augmentation helps the larger models most**: +19.9% mean IoU for DeepLabV3+ and +10.3% for U-Net with a ResNet-50 encoder.

## Results

Evaluated on the 213-image VOC 2007 segmentation validation split (also used as the test set; see [Data](#data)).

| Model | Encoder | Mean IoU | Mean Dice | Pixel Acc. | HD95 (px) ↓ |
|---|---|---:|---:|---:|---:|
| U-Net | ResNet-50 | 0.426 | 0.443 | 0.872 | **165.5** |
| **DeepLabV3+** | ResNet-34 | **0.486** | **0.471** | 0.882 | 256.6 |
| SAM 2 + custom head | Hiera-Tiny | 0.333 | 0.432 | **0.897** | 242.9 |

<p align="center">
  <img src="results/DeepLabV3plus/deeplabv3plus_with_aug_best_mosaic.png" width="820" alt="DeepLabV3+ best predictions overlaid on test images: a person, a cat and a train, with IoU between 0.97 and 0.98">
  <br><em>DeepLabV3+: best test predictions (IoU 0.97–0.98).</em>
</p>

<p align="center">
  <img src="results/DeepLabV3plus/deeplabv3plus_with_aug_worst_mosaic.png" width="820" alt="DeepLabV3+ worst predictions overlaid on test images">
  <br><em>DeepLabV3+: worst test predictions, mostly small, cluttered or thin objects.</em>
</p>

### Ablation studies

**U-Net: encoder depth × augmentation**

| Encoder | Augmentation | Mean IoU | Mean Dice | Pixel Acc. | HD95 (px) |
|---|---|---:|---:|---:|---:|
| ResNet-34 | ✓ | 0.418 | 0.420 | 0.862 | 137.4 |
| ResNet-34 | ✗ | 0.429 | 0.361 | 0.864 | 146.2 |
| ResNet-50 | ✓ | 0.426 | **0.443** | **0.872** | 165.5 |
| ResNet-50 | ✗ | 0.386 | 0.301 | 0.845 | 146.1 |

**DeepLabV3+: augmentation**

| Augmentation | Mean IoU | Mean Dice | Pixel Acc. | HD95 (px) |
|---|---:|---:|---:|---:|
| ✓ | **0.486** | **0.471** | **0.882** | **256.6** |
| ✗ | 0.406 | 0.396 | 0.862 | 260.6 |

<p align="center">
  <img src="results/U-Net/all_experiments_comparison.png" width="720" alt="U-Net ablations: bar charts of best validation IoU, mean Dice and pixel accuracy for four configurations, plus validation IoU over 100 epochs">
  <br><em>U-Net ablations: final metrics and validation IoU over training.</em>
</p>

<details>
<summary><b>Per-class IoU for all three models</b></summary>

| Class | U-Net (R50) | DeepLabV3+ | SAM 2 |
|---|---:|---:|---:|
| background | 0.882 | 0.897 | **0.942** |
| aeroplane | 0.677 | **0.682** | 0.548 |
| bicycle | 0.092 | **0.302** | 0.138 |
| bird | **0.650** | 0.648 | 0.159 |
| boat | 0.363 | **0.574** | 0.287 |
| bottle | 0.183 | **0.441** | 0.000 |
| bus | 0.584 | **0.689** | 0.543 |
| car | **0.632** | 0.487 | 0.523 |
| cat | 0.798 | **0.841** | 0.518 |
| chair | 0.071 | 0.160 | **0.255** |
| cow | **0.291** | 0.265 | 0.216 |
| dining table | **0.361** | 0.322 | 0.143 |
| dog | **0.566** | 0.391 | 0.173 |
| horse | 0.482 | **0.491** | 0.318 |
| motorbike | 0.353 | **0.604** | 0.545 |
| person | 0.720 | 0.732 | **0.793** |
| potted plant | 0.062 | **0.298** | 0.000 |
| sheep | **0.395** | 0.007 | 0.000 |
| sofa | 0.132 | **0.226** | 0.214 |
| train | 0.224 | **0.629** | 0.330 |
| tv/monitor | 0.428 | **0.524** | 0.339 |

</details>

## Methods

### Data

**Pascal VOC 2007 segmentation**, 21 classes (20 objects + background), downloaded with `kagglehub` (`zaraks/pascal-voc-2007`) and loaded through `torchvision.datasets.VOCSegmentation`. The segmentation subset has only **209 training** and **213 validation** images (about 10 images per class). With so little data, the validation split doubles as the test set rather than carving a smaller validation set out of the training images. Boundary pixels (label 255) are ignored in the loss and metrics.

### Models

| | U-Net | DeepLabV3+ | SAM 2 + custom head |
|---|---|---|---|
| **Library** | `segmentation_models_pytorch` | `segmentation_models_pytorch` | `facebookresearch/sam2` |
| **Encoder** | ResNet-34 / ResNet-50 (ImageNet), frozen | ResNet-34 (ImageNet), frozen | Hiera-Tiny (`sam2_hiera_tiny.pt`) |
| **Decoder / head** | U-Net upsampling path with skip connections | ASPP + DeepLabV3+ decoder | 3 × (Conv-BN-ReLU) head (512 → 256 → 128) → 21 classes, bilinear upsampling |
| **Input size** | 256 × 256 | 512 × 512 | 512 × 512 |
| **Loss** | Cross-entropy | Cross-entropy | Cross-entropy + Dice |
| **Optimizer** | Adam, lr 1e-2 | Adam, lr 1e-3 | AdamW (wd 0.01) + OneCycleLR |
| **Batch / epochs** | 32 / 100 | 1 / 50 | 2 / 50 |
| **Training strategy** | Train decoder + head | Train decoder + head | 10 warm-up epochs with frozen encoder (lr 1e-5), then full fine-tuning (lr 1e-6) |

All models keep the checkpoint with the best validation IoU.

**Augmentation** ([Albumentations](https://albumentations.ai/), training set only): resize and random crop, horizontal flip and colour jitter. For SAM 2, also shift / scale / rotate and Gaussian blur.

**Metrics:** pixel accuracy, mean IoU, mean Dice, HD95 (95th-percentile Hausdorff distance, a boundary-error measure in pixels), per-class IoU and accuracy, plus per-image metrics used to pick the best and worst examples.

## Key takeaways

1. **Multi-scale context wins in the low-data regime.** DeepLabV3+'s atrous spatial pyramid pooling gave the best region overlap and the most even per-class performance.
2. **U-Net's skip connections preserve boundaries.** It had the lowest HD95, even though its mean IoU was lower than DeepLabV3+'s.
3. **Foundation models still need data, or a smarter head.** SAM 2's encoder features are rich, but a convolutional head trained on 209 images collapsed on several rare classes, and its high pixel accuracy mostly reflects the dominant background class.
4. **Pixel accuracy is misleading on its own.** SAM 2 ranks first on pixel accuracy but last on mean IoU, because background pixels dominate the count.

**Possible next steps:** class-balanced or focal losses, oversampling rare classes, adding the VOC 2012 / SBD training images, and higher-resolution (1024 × 1024) inputs for SAM 2.

## Repository structure

```
├── notebooks/
│   ├── 01_UNet_and_DeepLabV3plus.ipynb   # data exploration, U-Net ablations, DeepLabV3+
│   └── 02_SAM2_segmentation_head.ipynb   # SAM 2 encoder + custom segmentation head
├── results/
│   ├── U-Net/          # 4 configurations: metrics, training history, best/worst prediction mosaics
│   ├── DeepLabV3plus/  # with / without augmentation + ablation comparison
│   └── SAM2/
├── report/
│   └── Report_PascalVOC_Semantic_Segmentation.pdf   # full write-up
└── requirements.txt
```

Each `*_overall_metrics.csv` holds the run's hyperparameters, summary metrics and per-class IoU and accuracy. `*_per_image_metrics.csv` has IoU, Dice and HD95 for every test image.

## Running the notebooks

The notebooks were written for **Google Colab** with a GPU runtime.

| Notebook | Open |
|---|---|
| U-Net & DeepLabV3+ | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radhikasonthalia/PascalVOC-Semantic-Segmentation/blob/main/notebooks/01_UNet_and_DeepLabV3plus.ipynb) |
| SAM 2 + segmentation head | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radhikasonthalia/PascalVOC-Semantic-Segmentation/blob/main/notebooks/02_SAM2_segmentation_head.ipynb) |

1. The first cell downloads Pascal VOC 2007 with `kagglehub`. Set `dataset_root` to the path it prints (on Kaggle, `/kaggle/input/pascal-voc-2007/voctrainval_06-nov-2007`).
2. The SAM 2 notebook installs SAM 2 from GitHub and downloads the `sam2_hiera_tiny.pt` checkpoint.
3. Run all cells. Results are written to `results/` and zipped for download.

Trained model weights (90–170 MB each) are not included in this repository. The U-Net/DeepLabV3+ notebook is large because it keeps its output figures. If GitHub's preview doesn't load, open it in Colab or [nbviewer](https://nbviewer.org/github/radhikasonthalia/PascalVOC-Semantic-Segmentation/blob/main/notebooks/01_UNet_and_DeepLabV3plus.ipynb).

To run locally instead: `pip install -r requirements.txt`.
