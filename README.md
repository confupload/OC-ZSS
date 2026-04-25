# Object-Centric Refinement for Enhanced Zero-Shot Segmentation

[![Paper](https://img.shields.io/badge/Paper-OpenReview-red)](https://openreview.net/pdf?id=oeWqDrTb38)
[![Venue](https://img.shields.io/badge/ICLR-2026-blue)](https://iclr.cc/)

Official code release for **Object-Centric Refinement for Enhanced Zero-Shot Segmentation (ICLR 2026)**.

This repository builds on top of [OTSeg](https://github.com/cubeyoung/OTSeg) and extends it with object-centric refinement modules for stronger zero-shot dense prediction.

## Highlights

- Accepted at **ICLR 2026**
- Object-centric refinement for zero-shot semantic segmentation
- Canonical configs for **COCO Stuff**, **Pascal Context**, and **Pascal VOC 2012**
- Support for **inductive**, **transductive**, and **full-supervision** training settings
- Model weights will be released soon

## Overview

Zero-shot semantic segmentation aims to segment categories that are not explicitly annotated during training by transferring vision-language knowledge from pretrained models such as CLIP. While vision-language priors are powerful, patch-level features are often noisy and insufficiently aligned with object structure. Our method introduces **object-centric refinement** into the segmentation pipeline to improve region-level grouping, strengthen object-aware interactions, and produce more discriminative features for dense zero-shot prediction.

The codebase in this repository is organized as a compact research release around the final training setups used in the paper.

## Method

Our framework builds on the OTSeg formulation and introduces refinement components that encourage object-aware reasoning before segmentation decoding. In particular, the repository includes:

- an object-centric visual refinement backbone built on CLIP features
- region-level bridging between patch features and object-level structure
- refined text-region interaction in the decoder
- unified training configs for inductive, transductive, and full settings

## Repository Structure

```text
OCZSS/
├── configs/
│   ├── coco/
│   ├── context/
│   ├── voc12/
│   └── _base_/
├── dataset/
├── dino/
├── models/
├── train.py
└── test.py
```

## Supported Configs

The release keeps one canonical config per dataset and training setting:

### COCO Stuff

- `configs/coco/inductive.py`
- `configs/coco/transductive.py`
- `configs/coco/full.py`

### Pascal Context

- `configs/context/inductive.py`
- `configs/context/transductive.py`
- `configs/context/full.py`

### Pascal VOC 2012

- `configs/voc12/inductive.py`
- `configs/voc12/transductive.py`
- `configs/voc12/full.py`

## Installation

This repository follows the general environment conventions of OTSeg and MMSegmentation.

Please refer to:

- [OTSeg](https://github.com/cubeyoung/OTSeg)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)

After installing the required dependencies, update the pretrained CLIP checkpoint path inside the config you want to use.

Example:

```python
pretrained = 'Path/to/pretrained/ViT-B-16.pt'
```

## Dataset Preparation

The repository currently supports:

- **COCO Stuff 164K**
- **Pascal Context**
- **Pascal VOC 2012**

Dataset-related base configs are provided in:

- `configs/_base_/datasets/cocostuff_512x512.py`
- `configs/_base_/datasets/context59.py`
- `configs/_base_/datasets/voc12_20_aug_512x512.py`

Please prepare datasets following the conventions used by MMSegmentation and OTSeg.

## Training

### Inductive Setting

```bash
python train.py --config configs/coco/inductive.py --work-dir work_dirs/coco_inductive
python train.py --config configs/context/inductive.py --work-dir work_dirs/context_inductive
python train.py --config configs/voc12/inductive.py --work-dir work_dirs/voc12_inductive
```

### Transductive Setting

```bash
python train.py --config configs/coco/transductive.py --work-dir work_dirs/coco_transductive --load-from path/to/coco_inductive_checkpoint.pth
python train.py --config configs/context/transductive.py --work-dir work_dirs/context_transductive --load-from path/to/context_inductive_checkpoint.pth
python train.py --config configs/voc12/transductive.py --work-dir work_dirs/voc12_transductive --load-from path/to/voc12_inductive_checkpoint.pth
```

### Full-Supervision Setting

```bash
python train.py --config configs/coco/full.py --work-dir work_dirs/coco_full
python train.py --config configs/context/full.py --work-dir work_dirs/context_full
python train.py --config configs/voc12/full.py --work-dir work_dirs/voc12_full
```

## Evaluation

```bash
python test.py path/to/config.py path/to/checkpoint.pth --eval mIoU
```

## Checkpoints

Pretrained and trained model weights are **not included in the current release**.

We will release:

- pretrained initialization files used in the final pipeline
- trained checkpoints for the reported settings
- additional evaluation details for reproducibility

## Acknowledgements

This repository is built upon several excellent open-source projects:

- [OTSeg](https://github.com/cubeyoung/OTSeg)
- [CLIP](https://github.com/openai/CLIP)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- [DINO](https://github.com/facebookresearch/dino)

We thank the authors of these projects for making their code publicly available.

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@inproceedings{nandam2026objectcentric,
  title={Object-Centric Refinement for Enhanced Zero-Shot Segmentation},
  author={Nandam, Srinivasa Rao and Atito, Sara and Feng, Zhenhua and Kittler, Josef and Awais, Muhammad},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

## License

This project inherits parts of its implementation structure from OTSeg. Please also review the licensing terms of the upstream projects used by this repository.
