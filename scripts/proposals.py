"""Create IAL Grounded SAM point proposals using sensor paths and calibration only."""

import argparse
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.prepare_uda import sensors
from tools.projection import lidar2img_single, proj_lidar2img
from ial.uda.recipe import PROPOSALS

VIEWS = [
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_FRONT_LEFT',
    'CAM_BACK',
    'CAM_BACK_LEFT',
    'CAM_BACK_RIGHT',
]
PROMPTS = [
    'barrier',
    'bicycle',
    'bus',
    'car',
    'construction_vehicle',
    'motorcycle',
    'person',
    'safty-cone',
    'trailer',
    'truck',
]


def predict_view(detector, predictor, path):
    from groundingdino.util import box_ops
    from groundingdino.util.inference import load_image, predict
    from torchvision.ops import nms

    raw, image = load_image(str(path))
    h, w = raw.shape[:2]
    all_boxes, scores, labels = [], [], []
    for cls, prompt in enumerate(PROMPTS, 1):
        boxes, logits, _ = predict(
            model=detector,
            image=image,
            caption=prompt,
            box_threshold=0.35,
            text_threshold=0.25,
            device='cuda',
        )
        if not len(boxes):
            continue
        boxes = box_ops.box_cxcywh_to_xyxy(boxes) * boxes.new_tensor([w, h, w, h])
        keep = nms(boxes, logits, 0.3)
        boxes, conf = boxes[keep], logits[keep]
        all_boxes.append(boxes)
        scores.append(conf)
        labels.extend([cls] * len(boxes))
    if not labels:
        return []
    predictor.set_image(raw)
    boxes = predictor.transform.apply_boxes_torch(torch.cat(all_boxes), (h, w)).cuda()
    masks, quality, _ = predictor.predict_torch(
        point_coords=None, point_labels=None, boxes=boxes, multimask_output=False
    )
    masks = masks[:, 0].cpu()
    scores = torch.cat(scores).cpu()
    quality = quality.cpu().flatten()
    keep = filter_overlap(masks, scores)
    return [(masks[i], scores[i], labels[i], quality[i]) for i in keep]


def filter_overlap(masks, scores):
    """Apply IAL's pairwise mask suppression in prompt order."""
    if len(masks) < 2:
        return list(range(len(masks)))
    flat = masks.flatten(1).float()
    intersection = flat @ flat.T
    area = flat.sum(1)
    iou = intersection / (area[:, None] + area[None, :] - intersection + 1e-8)
    removed = set()
    for i, j in torch.triu(iou > 0.8, diagonal=1).nonzero().tolist():
        if i not in removed and j not in removed:
            removed.add(j if scores[i] >= scores[j] else i)
    return [i for i in range(len(masks)) if i not in removed]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'Example: python scripts/proposals.py '
            'data/nuscenes_full/pkl_files_UDA/nuscenes_infos_train_USA.pkl '
            'work_dirs/unlabeled/SG.pkl '
            'data/nuscenes_full/pkl_files_UDA/nuscenes_infos_val_SG.pkl. '
            'Place SAM ViT-H at checkpoints/sam/sam_vit_h_4b8939.pth.'
        ),
    )
    p.add_argument('indices', nargs='+', type=Path)
    p.add_argument('--root', type=Path, default=Path('data/nuscenes_full'))
    args = p.parse_args()
    from groundingdino.util.inference import load_model
    from huggingface_hub import hf_hub_download
    from segment_anything import sam_model_registry, SamPredictor

    repo = 'ShilongLiu/GroundingDINO'
    detector = load_model(
        hf_hub_download(repo, 'GroundingDINO_SwinB.cfg.py'),
        hf_hub_download(repo, 'groundingdino_swinb_cogcoor.pth'),
    )
    predictor = SamPredictor(
        sam_model_registry['vit_h'](checkpoint='checkpoints/sam/sam_vit_h_4b8939.pth').cuda()
    )
    dest = args.root / PROPOSALS
    dest.mkdir(parents=True, exist_ok=True)
    for index in args.indices:
        with index.open('rb') as f:
            rows = [sensors(r) for r in pickle.load(f)['data_list']]
        for row in rows:
            name = Path(row['lidar_points']['lidar_path']).name
            path = dest / name.replace('.pcd.bin', '.h5')
            if path.exists():
                continue
            raw = np.fromfile(args.root / 'samples/LIDAR_TOP' / name, np.float32).reshape(-1, 5)
            points = torch.from_numpy(raw[:, :3])
            data = {
                key: np.zeros(len(raw), dtype=dtype)
                for key, dtype in [
                    ('mask', np.uint16),
                    ('classes', np.uint8),
                    ('class_score', np.float32),
                    ('mask_score', np.float32),
                ]
            }
            instance = 0
            for view in VIEWS:
                info = row['images'][view]
                image = args.root / 'samples' / view / Path(info['img_path']).name
                matrix = lidar2img_single(
                    np.asarray(info['lidar2cam']), np.asarray(info['cam2img'])
                )
                xy, visible = proj_lidar2img(points, torch.as_tensor(matrix))
                x, y = xy.long().unbind(1)
                ids = torch.where(visible)[0]
                for mask, score, label, quality in predict_view(detector, predictor, image):
                    hit = ids[mask[y, x].bool()].numpy()
                    if not len(hit):
                        continue
                    instance += 1
                    data['mask'][hit] = instance
                    data['classes'][hit] = label
                    data['class_score'][hit] = score.item()
                    data['mask_score'][hit] = quality.item()
            with h5py.File(path.with_suffix('.tmp'), 'w') as f:
                for key, value in data.items():
                    f.create_dataset(key, data=value, compression='gzip')
            path.with_suffix('.tmp').replace(path)


if __name__ == '__main__':
    main()
