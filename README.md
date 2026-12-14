# :page_facing_up: DyNA

This is the official PyTorch implementation of our Pattern Recognition 2026 paper
"[Day–Night Adaptation: A domain adaptation framework for medical image segmentation without source data](https://doi.org/10.1016/j.patcog.2026.114576)".

![DyNA alternates online prompt adaptation during the day with teacher–student fine-tuning at night.](github/overview.png)

## Environment

Use Python with PyTorch and a compatible CUDA installation. Install dependencies with
`pip install -r requirements.txt`. The dependency list is an inventory, not a validated
version-locked environment. Launch scripts require Bash (Linux or WSL).

## Data Preparation

Follow [VPTTA](https://github.com/Chen-Ziyang/VPTTA) for data preparation and source models.
The split CSVs are in [data/Optic](data/Optic) and [data/Polyp](data/Polyp).
Place the images and masks under the corresponding directory, following the
relative paths in the `image` and `mask` columns. DyNA reads `SFDA-<target>_test.csv`.
If you set `DATASET_ROOT`, copy the corresponding CSVs into that directory.

- OPTIC domains: RIM_ONE_r3, REFUGE, ORIGA, REFUGE_Valid, Drishti_GS.
- POLYP domains: BKAI, CVC-ClinicDB, ETIS-LaribPolypDB, Kvasir-SEG.

## Pre-trained Models

Download the source models linked in the [VPTTA repository](https://github.com/Chen-Ziyang/VPTTA#pre-trained-models)
and arrange them as follows, or set `MODEL_ROOT` to your model directory:

- OPTIC: `OPTIC/models/<source>/last-Res_Unet.pth`
- POLYP: `POLYP/models/<source>/pretrain-PraNet.pth`

## How to Run

```bash
DATASET_ROOT=/path/to/Fundus SOURCE=REFUGE CUDA_VISIBLE_DEVICES=0 bash DyNA_OPTIC.sh --Target_Dataset RIM_ONE_r3 --Day_Test_Ratio 0.5
DATASET_ROOT=/path/to/Polyp  SOURCE=BKAI CUDA_VISIBLE_DEVICES=0 bash DyNA_POLYP.sh --Target_Dataset Kvasir-SEG --Day_Test_Ratio 0.5
```

## Citation ✏️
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

## Contact
Ziyang Chen (zychen@mail.nwpu.edu.cn)
