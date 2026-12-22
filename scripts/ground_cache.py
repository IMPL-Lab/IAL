"""Generate near-field ground consensus from a fixed teacher on sensor-only frames."""

import argparse
from pathlib import Path
import pickle

import numpy as np
import torch

from ial.uda.recipe import BASE, build, dataset, domain_config


def consensus(frames):
    """Vote across a sequence in world coordinates, excluding the current frame."""
    ground = np.arange(11, 15)
    origin = np.min([f['xy'].min(axis=0) for f in frames], axis=0)
    for f in frames:
        cell = np.floor((f['xy'] - origin) / 0.4).astype(np.int64)
        f['key'] = cell[:, 0] * 10000000 + cell[:, 1]
        f['vote'] = np.isin(f['sem'], ground) & (f['range'] >= 6) & (f['range'] <= 25)
    keys = np.unique(np.concatenate([f['key'][f['vote']] for f in frames]))
    total = np.zeros((len(keys), len(ground)), np.float32)
    for f in frames:
        f['positions'] = (
            np.searchsorted(keys, f['key'][f['vote']]),
            np.searchsorted(ground, f['sem'][f['vote']]),
        )
        np.add.at(total, f['positions'], 1)
    for f in frames:
        near = f['range'] < 6
        fused = np.zeros(len(near), dtype=np.uint8)
        fused[near] = 255
        if len(keys):
            np.add.at(total, f['positions'], -1)
            idx = np.searchsorted(keys, f['key']).clip(max=len(keys) - 1)
            votes = total[idx]
            count = votes.sum(1)
            valid = near & (keys[idx] == f['key']) & (count >= 5) & (votes.max(1) >= 0.8 * count)
            fused[valid] = ground[votes.argmax(1)[valid]]
            np.add.at(total, f['positions'], 1)
        yield f['name'], fused


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher', type=Path, help='Frozen DINOv2-B IAL teacher')
    parser.add_argument('--root', default='data/nuscenes_full')
    args = parser.parse_args()
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.utils import register_all_modules
    from mmdet3d.registry import MODELS, DATASETS

    register_all_modules()
    domain = domain_config('singapore')
    config = build('singapore', 'dinov2-b', 'uda')
    import_modules_from_strings(**config.custom_imports)
    from ial.uda.teacher import student_weights, set_mode

    base = Config.fromfile(str(BASE / '_base_/models/ial_nusc.py'))
    cfg = dataset(base, domain, 'cache', args.root, 'work_dirs/unlabeled')
    ds = DATASETS.build(cfg)
    with open(cfg['ann_file'], 'rb') as f:
        rows = pickle.load(f)['data_list']
    if len(rows) != domain.target_size:
        raise ValueError('Unexpected training split size')
    model = MODELS.build(config.model.student)
    payload = torch.load(args.teacher, map_location='cpu')
    model.load_state_dict(student_weights(payload.get('state_dict', payload)), strict=True)
    del payload
    model.cuda().eval()
    dest = Path(domain.ground_cache)
    dest.mkdir(exist_ok=True, parents=True)
    timestamps = np.asarray([r['timestamp'] for r in rows])
    order = timestamps.argsort(kind='stable')
    dt = np.diff(timestamps[order])
    for seq in np.split(order, np.flatnonzero((dt <= 0) | (dt >= 1.0)) + 1):
        frames = []
        for i in seq:
            sample = ds[int(i)]
            row = rows[i]
            xyz = sample['inputs']['points'][:, :3].numpy().astype(np.float64)
            transform = np.asarray(row['ego2global']) @ np.asarray(row['lidar_points']['lidar2ego'])
            world = xyz @ transform[:3, :3].T + transform[:3, 3]
            batch = model.data_preprocessor(set_mode(pseudo_collate([sample]), 'test'), False)
            pred = model(**batch, mode='predict')[0].pred_pts_seg.pts_semantic_mask
            frames.append(
                dict(
                    xy=world[:, :2],
                    range=np.linalg.norm(xyz[:, :2], axis=1),
                    sem=pred,
                    name=Path(row['lidar_points']['lidar_path']).name,
                )
            )
        for name, fused in consensus(frames):
            np.savez_compressed(dest / (name.replace('.pcd.bin', '') + '.npz'), fused=fused)
        print('Cached', len(frames), 'frames', flush=True)


if __name__ == '__main__':
    main()
