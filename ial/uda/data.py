"""Sensor-only target input and point-aligned IAL proposals."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from mmdet3d.models.data_preprocessors.voxelize import dynamic_scatter_3d
from mmdet3d.registry import DATASETS, MODELS, TRANSFORMS
from mmdet3d.structures import PointData
from torch_scatter import scatter_max

from datasets.nuscenes_dataset_seg import NuScenesSegDataset
from datasets.transforms.formating import Pack3DMMInputs
from datasets.transforms.loading import _LoadAnnotations3D
from ial.data_preprocessors.data_preprocessor_ial import Seg3DDataPreprocessor
from scripts.prepare_uda import sensors


@DATASETS.register_module()
class SensorDataset(NuScenesSegDataset):
    def parse_data_info(self, info):
        allowed = sensors(info)
        for original, subset in [
            (info, allowed),
            (info['lidar_points'], allowed['lidar_points']),
        ] + [(img, allowed['images'][key]) for key, img in info['images'].items()]:
            if original.keys() != subset.keys():
                raise ValueError('Unexpected target metadata. Run scripts/prepare_uda.py first.')
        if self.test_mode:
            raise ValueError('SensorDataset must have test_mode=False')
        return super().parse_data_info(allowed)


def load_proposals(results, folder, ground_cache=None, require_classes=False):
    lidar = results['lidar_points']['lidar_path']
    root = Path(lidar).parents[2]
    filename = Path(lidar).name.replace('.pcd.bin', '.h5')
    folders = (folder, 'gsam/pred_inst_pts_xcluster', 'gsam/pred_inst_pts')
    candidates = [root / name / filename for name in folders]
    path = next((p for p in candidates if p.is_file()), candidates[0])
    count = len(results['points'])
    with h5py.File(path, 'r') as f:
        mask = f['mask'][:].astype(np.int64)
        score = f['score'][:] if 'score' in f else (mask > 0).astype(np.float32)
        if require_classes and 'classes' not in f:
            raise ValueError(f'{path} lacks point classes. Use the xcluster proposals.')
        extra = dict(sam_sem=f['classes'][:]) if require_classes else {}
    if ground_cache:
        stem = Path(lidar).name.replace('.pcd.bin', '')
        with np.load(Path(ground_cache) / (stem + '.npz')) as data:
            extra['tfuse_sem'] = data['fused']
    if any(v.shape != (count,) for v in [mask, score, *extra.values()]):
        raise ValueError(f'Misaligned predictions for {lidar}')
    results.update(sam_pmask_2d=mask, sam_pscore_2d=score, new_sam=extra)
    return results


@TRANSFORMS.register_module()
class SourceAnnotations(_LoadAnnotations3D):
    def _load_2d_inst_cand(self, results):
        return load_proposals(results, self.cand_2d_folder)


@TRANSFORMS.register_module()
class TargetProposals:
    def __init__(self, folder, ground_cache=None, require_classes=False):
        self.folder = folder
        self.ground_cache = ground_cache
        self.require_classes = require_classes

    def __call__(self, results):
        return load_proposals(results, self.folder, self.ground_cache, self.require_classes)


@TRANSFORMS.register_module()
class PackSensors(Pack3DMMInputs):
    def transform(self, results):
        # The near-sensor filter only needs the transformed origin and range scale.
        if 'pcd_trans' in results:
            matrix = torch.eye(4)
            matrix[:3, :3] *= float(results['pcd_scale_factor'])
            matrix[:3, 3] = torch.as_tensor(results['pcd_trans'])
            results['lidar_aug_matrix'] = matrix
        packed = super().transform(results)
        packed['data_samples'].new_sam = results.get('new_sam', {})
        return packed


def joint_voxel_pl(sem, ins, score, point_to_voxel, num_voxels):
    """Select a single point per voxel for both labels. Ignore ranks last."""
    valid = sem != 0
    weight = score.float().masked_fill(~valid, -1)
    _, idx = scatter_max(weight, point_to_voxel.long(), dim=0, dim_size=num_voxels)
    return sem[idx], ins[idx].masked_fill(~valid[idx], 0)


@MODELS.register_module()
class UDAPreprocessor(Seg3DDataPreprocessor):
    def get_voxel_seg(self, res_coors, data_sample):
        if data_sample.get('mt_mode') == 'source':
            return super().get_voxel_seg(res_coors, data_sample)
        ones = res_coors.new_ones((len(res_coors), 1)).float()
        sizes, coords, index = dynamic_scatter_3d(ones, res_coors, 'mean', True)
        data_sample.gt_pts_seg = PointData(
            point2voxel_map=index.long(), voxel_len=sizes, s_voxel_coor=coords
        )
        if 'UDA_pseudo_label' in data_sample:
            label = data_sample.UDA_pseudo_label
            sem, ins = joint_voxel_pl(
                label.pts_semantic_mask,
                label.pts_instance_mask,
                label.pts_sem_score,
                index,
                len(coords),
            )
            label.voxel_semantic_mask = sem.long()
            label.voxel_instance_mask = ins.long()
            label.point2voxel_map = index.long()

    def get_hm_bin(self, data_sample, points):
        if data_sample.get('mt_mode') == 'source':
            return super().get_hm_bin(data_sample, points)
        if 'UDA_pseudo_label' in data_sample:
            label = SimpleNamespace(gt_pts_seg=data_sample.UDA_pseudo_label)
            return super().get_hm_bin(label, points)
        h, w = self.grid_shape[:2]
        return np.zeros((1, h, w), np.float32), np.zeros((h, w), bool)
