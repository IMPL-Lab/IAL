# Copyright (c) OpenMMLab. All rights reserved.
# Modified from mmdetection3d.
from typing import Dict, List, Optional, Sequence
from mmengine.logging import MMLogger
from ..functional.panoptic_seg_eval import panoptic_seg_eval
from mmdet3d.registry import METRICS
from mmdet3d.evaluation import SegMetric
import numpy as np


@METRICS.register_module()
class _PanopticSegMetric(SegMetric):
    def __init__(self,
                 thing_class_inds: List[int],
                 stuff_class_inds: List[int],
                 min_num_points: int,
                 id_offset: int,
                 dataset_type: str,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 **kwargs):
        self.thing_class_inds = thing_class_inds
        self.stuff_class_inds = stuff_class_inds
        self.min_num_points = min_num_points
        self.id_offset = id_offset
        self.dataset_type=dataset_type
        super(_PanopticSegMetric, self).__init__(
            prefix=prefix,
            collect_device=collect_device,
            **kwargs)

    def compute_metrics(self, results: list) -> Dict[str, float]:
        """Compute the metrics from processed results.

        Args:
            results (list): The processed results of each batch.

        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()

        label2cat = self.dataset_meta['label2cat']
        ignore_index = self.dataset_meta['ignore_index']
        classes = self.dataset_meta['classes']
        thing_classes = [classes[i] for i in self.thing_class_inds]
        stuff_classes = [classes[i] for i in self.stuff_class_inds]
        include = self.thing_class_inds + self.stuff_class_inds

        gt_labels = []
        seg_preds = []
        
        for i, (eval_ann, sinlge_pred_results) in enumerate(results):
            gt_labels.append(eval_ann) # includes: pts_semantic_mask, pts_instance_mask
            seg_preds.append(sinlge_pred_results)

        ret_dict = panoptic_seg_eval(gt_labels, seg_preds, classes,
                                     thing_classes, stuff_classes, include, self.dataset_type,
                                     self.min_num_points, self.id_offset,
                                     label2cat, ignore_index, logger)
        return ret_dict

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Replace  pts_semantic/instance_mask with its point-sampled results.
        """
        for data_sample in data_samples:
            pred_3d = data_sample['pred_pts_seg']
            
            if 'gt_pts_seg' in data_sample and 'pts_instance_mask' in data_sample['gt_pts_seg']: # for evaluation
                eval_info = data_sample['eval_ann_info']
                eval_info['pts_instance_mask'] = np.array(data_sample['gt_pts_seg']['pts_instance_mask'].cpu())
                eval_info['pts_semantic_mask'] = np.array(data_sample['gt_pts_seg']['pts_semantic_mask'].cpu())
            else:
                eval_info = dict() # for submission, no gt provided.
            eval_info['token'] = data_sample['sample_token']
            
            cpu_pred_3d = dict()
            for k, v in pred_3d.items():
                if hasattr(v, 'to'):
                    cpu_pred_3d[k] = v.to('cpu').numpy()
                else:
                    cpu_pred_3d[k] = v
            self.results.append((eval_info, cpu_pred_3d))
