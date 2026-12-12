# Hue-Selective Defensive Color Correction Benchmark on SUIM (Binary RI Segmentation)

Official code, evaluation logs, per-image CSVs, and statistical reproduction scripts for:

> **Defensive Color Correction Does Not Improve Lightweight Binary RI Segmentation on SUIM**  
> Nafaul Hernanda Romadlona\*, Wahyudi Setiawan  
> *Information Systems Study Program, Faculty of Engineering, Universitas Trunojoyo Madura, Indonesia*

## Overview

This repository provides the full experimental notebooks, dataset-level and per-image evaluation logs (across 5 random seeds `42–46` and ablations), and deterministic statistical reproduction scripts supporting our empirical negative-result study on binary Reefs and Invertebrates (`RI`) semantic segmentation on the [SUIM](https://irvlab.cs.umn.edu/resources/suim-dataset) benchmark using a lightweight **MobileNetV3-Large U-Net** (4.55M parameters, 3.88 GFLOPs at 320 × 256).

### Key Findings
- **RQ1 (Color Correction):** Hue-selective, warm-locked color correction (`defensive`, $\alpha = 1.0$, $\Delta E_{\text{warm}} = 0.00$) did not improve segmentation over raw RGB across five random seeds (`0.6511 ± 0.0173` vs. `0.6685 ± 0.0236`; mean paired seed difference `-0.0175`, paired $t = -1.16$, $p = 0.3108$), while paired per-image Wilcoxon tests on 5-seed averaged predictions indicated small image-level reductions (Holm $p = 0.0025$ for IoU; $p < 0.0001$ for BF1). Half-strength (`def_a050`: `0.6624 ± 0.0264`) and CLAHE (`0.6811 ± 0.0090`, weak cross-domain transfer `0.5505–0.5944`) similarly failed to yield consistent improvements.
- **RQ2 (Loss Functions):** Under validation-based selection, composite hybrid losses (BCE+Dice, Focal+Dice, Focal+Dice+Boundary, Batch Dice) did not consistently outperform plain BCE (`0.6688 ± 0.0191`, BF1 `0.2628 ± 0.0057`).
- **Efficiency:** MobileNetV3-Large U-Net achieved comparable test IoU to ResNet34 U-Net (`0.6688 ± 0.0191` vs. `0.6735 ± 0.0264` on matched seeds `42–44`) at 5.37× fewer parameters and 5.03× fewer FLOPs.

## Repository Structure

```
.
├── notebooks/
│   ├── RI_segmentation_SUIM.ipynb      # Main Colab experiment & evaluation notebook
│   └── 00_audit_dataset_SUIM.ipynb     # SUIM dataset audit & inspection notebook
├── results/
│   ├── results.csv                     # All training & evaluation runs (73 rows, val & test metrics)
│   ├── summary.csv                     # Aggregated variant/loss summary
│   ├── stat_tests.csv                  # 3-seed paired Wilcoxon test output
│   ├── color_preservation.csv          # Warm-pixel CIE76 Delta-E measurements
│   ├── efficiency.csv                  # Params, GFLOPs (2xMACs), and Tesla T4 fp16 FPS
│   ├── audit/
│   │   └── manual_review.csv           # Manual inspection log
│   ├── report_assets/                  # Summary tables, alpha ablations, cross-eval matrices & run_config.json
│   └── per_image/                      # Per-image IoU and BF1 CSVs (73 runs x 110 test images)
├── scripts/
│   └── reproduce_stats.py              # Reproduces 5-seed summaries, seed-level & per-image tests from CSVs
├── figures/                            # Publication figures used in the manuscript
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing Summary & Statistical Tables Without GPU Retraining

All quantitative tables and statistical tests (5-seed summary, seed-level paired *t*-tests and exact Wilcoxon tests, per-image Holm-corrected Wilcoxon tests with 10,000-resample bootstrap 95% CIs, and matched 3-seed baselines) can be reproduced directly from the included CSV logs:

```bash
pip install -r requirements.txt
python scripts/reproduce_stats.py
```

## Dataset Access (SUIM)

Raw SUIM images are **not** redistributed in this repository. Download the official dataset from the [Minnesota Interactive Robotics and Vision Lab (SUIM)](https://irvlab.cs.umn.edu/resources/suim-dataset) and cite:

> M. J. Islam et al., "Semantic segmentation of underwater imagery: Dataset and benchmark," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2020, pp. 1769–1776, doi: 10.1109/IROS45743.2020.9340821.

Train/validation splitting uses a fixed deterministic permutation (`numpy.random.RandomState(0)`, 80/20 split: 1,220 train / 305 val) locked identically across all seeds (`42–46`).

## License

Code and evaluation logs are released under the [MIT License](LICENSE).
