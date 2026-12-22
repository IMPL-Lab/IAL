<p align="center">
  <img src="assets/PanDA.jpg" width="540" alt="PanDA logo">
</p>

# PanDA: Unsupervised Domain Adaptation for Multimodal 3D Panoptic Segmentation in Autonomous Driving

[![arXiv:2604.19379](https://img.shields.io/badge/arXiv-2604.19379-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.19379)

The first study on Unsupervised Domain Adaptation (UDA) for multimodal 3D panoptic segmentation (mm-3DPS).

## Framework Diagram

![PanDA framework showing asymmetric multimodal drop and dual-expert pseudo-label refinement](assets/framework.png)

The architecture overview of our PanDA framework. Our model follows a teacher–student paradigm for UDA in multimodal 3D panoptic segmentation. On the labeled source domain (green block), Asymmetric Multi-modal Drop (AMD) selectively removes instance-interior and boundary regions from either the LiDAR or image modality. This encourages cross-modal recovery and improves robustness to modality imbalance and domain shifts. On the unlabeled target domain (purple block), Dual-Expert Pseudo-Label Refinement (DualRefine) leverages 3D geometric constraints to refine masks and exploits 2D semantic knowledge to correct category predictions.
## Preparation

Follow IAL for the [Conda environment](https://github.com/IMPL-Lab/IAL#environments), [nuScenes data preparation](https://github.com/IMPL-Lab/IAL#data-structure) and [Grounded SAM 2D proposals](https://github.com/IMPL-Lab/IAL#2d-proposal-generation). PanDA also uses `albumentations==1.4.18`.

### Domain splits

Run the following commands from the repository root with the IAL data under `data/nuscenes_full/`.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/prepare_uda.py --from-full SG rain night
```

This step creates source training and target validation indices in `data/nuscenes_full/pkl_files_UDA/`. Target training reads only sensor records from `work_dirs/unlabeled/`. Target annotations are reserved for evaluation.

## Train & Inference

Choose a target domain (`singapore`, `rainy` or `night`) and an image encoder (`swiftnet`, `dinov2-b` or `dinov2-l`). Run training on four GPUs.

```bash
domain=singapore
encoder=swiftnet
bash 1-train.sh "$domain" "$encoder"

bash 2-val.sh "$domain" "$encoder"
```
## Citation
```bash
@InProceedings{pan_2026_panda,
  title={PanDA: Unsupervised Domain Adaptation for Multimodal 3D Panoptic Segmentation in Autonomous Driving},
  author={Pan, Yining and Li, Shijie and Wu, Yuchen and Yang, Xulei and Zhao, Na},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month={June},
  year={2026}
}
```
