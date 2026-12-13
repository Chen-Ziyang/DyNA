# DyNA

This is the official PyTorch implementation of our Pattern Recognition 2026 paper
"[Day–Night Adaptation: A domain adaptation framework for medical image segmentation without source data](https://doi.org/10.1016/j.patcog.2026.114576)".

## Environment

Use Python with PyTorch and a compatible CUDA installation. Install dependencies with
`pip install -r requirements.txt`. The dependency list is an inventory, not a validated
version-locked environment. Launch scripts require Bash (Linux or WSL).

## Data Preparation

Follow [VPTTA](https://github.com/Chen-Ziyang/VPTTA) for data preparation and source models.
Place data under `data/Fundus` or `data/Polyp`, or set `DATASET_ROOT`.
Each root must contain `SFDA-<domain>_test.csv`, with `image` and `mask` columns
containing paths relative to that root.

Domains: OPTIC uses RIM_ONE_r3, REFUGE, ORIGA, REFUGE_Valid, Drishti_GS;
POLYP uses BKAI, CVC-ClinicDB, ETIS-LaribPolypDB, Kvasir-SEG.
Datasets and checkpoints are excluded from Git and must be provided separately.

## Pre-trained Models

Download the source models linked in the [VPTTA repository](https://github.com/Chen-Ziyang/VPTTA#pre-trained-models)
and arrange them as follows, or set `MODEL_ROOT` to your model directory:

- OPTIC: `OPTIC/models/<source>/last-Res_Unet.pth`
- POLYP: `POLYP/models/<source>/pretrain-PraNet.pth`

## How to Run

```bash
bash DyNA_OPTIC.sh
bash DyNA_POLYP.sh
DATASET_ROOT=/path/to/Fundus SOURCE=REFUGE CUDA_VISIBLE_DEVICES=0 bash DyNA_OPTIC.sh
bash DyNA_POLYP.sh --Target_Dataset Kvasir-SEG --Day_Test_Ratio 0.5
```

Each launch evaluates one source against the other target domains separately,
resetting the model for each target. Use `SOURCE` to select each source for a full
benchmark. Additional arguments are forwarded to Python and override defaults.
`MODEL_ROOT`, `LOG_ROOT`, `RESULT_ROOT`, and `PYTHON` can also be set.
Relative paths resolve from the repository root. Python no longer overrides GPU
selection, source selection, or hyperparameters after parsing arguments.

## Default parameters and verification status

Defaults were checked against Section 4.2 (pp. 6–7) of the final journal
[paper](https://www.sciencedirect.com/science/article/pii/S0031320326015402),
Pattern Recognition 180 (2026), 114576, using the author-provided PDF.

| Parameter | OPTIC | POLYP |
| --- | --- | --- |
| Day optimizer / learning rate | Adam / 0.05 | Adam / 0.01 |
| Day batch size / iterations | 1 / 1 | 1 / 1 |
| Prompt size / memory / neighbors / warm-up | 0.01 / 40 / 16 / 5 | 0.01 / 40 / 16 / 5 |
| Night optimizer / learning rate | SGD / 0.001 | SGD / 0.0003 |
| Night batch size / epochs | 4 / 10 | 4 / 10 |
| Teacher EMA | 0.995 | 0.999 |
| Supervision filtering threshold | 0.5 | 0.5 (fixed in code) |

Existing parser defaults for daily test fraction are retained: 0.1 (OPTIC),
0.2 (POLYP). The paper evaluates 0.1, 0.2 and 0.5; choose with `--Day_Test_Ratio`.
Align_Loss and Teacher_Loss have weight 1.0. Custom weights can be supplied as JSON
with `--self_training_loss '{"Align_Loss": 1.0, "Teacher_Loss": 1.0}'`.

Full GPU experiments have not been rerun as part of release preparation.

## Citation

If this code is helpful for your research, please cite:

```bibtex
@article{chen2026dyna,
  title={Day--Night Adaptation: A domain adaptation framework for medical image segmentation without source data},
  author={Chen, Ziyang and Ye, Yiwen and Pan, Yongsheng and Zhang, Jingfeng and Xia, Yong},
  journal={Pattern Recognition},
  volume={180},
  pages={114576},
  year={2026},
  doi={10.1016/j.patcog.2026.114576}
}
```

## Acknowledgements

The project follows [VPTTA](https://github.com/Chen-Ziyang/VPTTA) and uses ResUNet
and PraNet backbones. Please retain upstream attribution when redistributing.
