"""Prepare sensor-only target training indices.

Run as a separate preprocessing job before starting the training processes.
Never open a target annotation file. Do not copy annotation fields from the
nuScenes split indices, which may also contain boxes and paths to masks.
"""

import argparse
import json
import pickle
from pathlib import Path


def keep(row, keys):
    return {k: row[k] for k in keys}


def sensors(row):
    data = keep(row, ('sample_idx', 'timestamp', 'token', 'ego2global'))
    data['lidar_points'] = keep(row['lidar_points'], ('num_pts_feats', 'lidar_path', 'lidar2ego'))
    data['images'] = {
        cam: keep(
            img, ('img_path', 'cam2img', 'cam2ego', 'sample_data_token', 'timestamp', 'lidar2cam')
        )
        for cam, img in row['images'].items()
    }
    return data


SOURCES = {'SG': 'USA', 'night': 'day', 'rain': 'sunny'}


def write_index(path, meta, rows):
    if not rows or len({r['token'] for r in rows}) != len(rows):
        raise ValueError(f'{path} is empty or contains duplicate tokens')
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix('.tmp').open('wb') as f:
        pickle.dump(dict(metainfo=meta, data_list=rows), f, protocol=4)
    path.with_suffix('.tmp').replace(path)
    print(path, len(rows), 'frames', flush=True)


def from_full(root, splits, dest):
    """Partition standard IAL infos using public scene descriptions and log locations."""
    tables = root / 'v1.0-trainval'

    def read(name):
        with (tables / (name + '.json')).open() as f:
            return json.load(f)

    locations = {r['token']: r['location'] for r in read('log')}
    scenes = {r['token']: r for r in read('scene')}
    by_sample = {r['token']: scenes[r['scene_token']] for r in read('sample')}

    def matches(row, split):
        scene = by_sample[row['token']]
        if split == 'SG':
            return 'singapore' in locations[scene['log_token']]
        return split in scene['description'].lower()

    for part in ('train', 'val'):
        with (root / f'nuscenes_infos_{part}.pkl').open('rb') as f:
            info = pickle.load(f)
        for split in splits:
            targets = [r for r in info['data_list'] if matches(r, split)]
            if part == 'train':
                source = [r for r in info['data_list'] if not matches(r, split)]
                write_index(dest / f'{split}.pkl', info['metainfo'], [sensors(r) for r in targets])
                name = f'nuscenes_infos_train_{SOURCES[split]}.pkl'
                write_index(root / 'pkl_files_UDA' / name, info['metainfo'], source)
                del source
            else:
                name = f'nuscenes_infos_val_{split}.pkl'
                write_index(root / 'pkl_files_UDA' / name, info['metainfo'], targets)
            del targets
        del info


def prepare(root, split, dest):
    src = SOURCES[split]
    with (root / f'pkl_files_UDA/nuscenes_infos_train_{src}.pkl').open('rb') as f:
        meta = pickle.load(f)['metainfo']
    with (root / f'pkl_files_UDA/nuscenes_infos_train_{split}.pkl').open('rb') as f:
        rows = [sensors(r) for r in pickle.load(f)['data_list']]
    write_index(dest / f'{split}.pkl', meta, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/nuscenes_full'))
    parser.add_argument('--dest', type=Path, default=Path('work_dirs/unlabeled'))
    parser.add_argument(
        '--from-full', action='store_true', help='Partition standard IAL train/val infos'
    )
    parser.add_argument('splits', nargs='+', choices=['SG', 'rain', 'night'])
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    if args.from_full:
        return from_full(args.root, args.splits, args.dest)
    for split in args.splits:
        prepare(args.root, split, args.dest)


if __name__ == '__main__':
    main()
