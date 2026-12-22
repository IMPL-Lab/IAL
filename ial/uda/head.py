"""IAL with aligned image supervision and shared teacher queries."""

import torch
from torch import nn
from torch.nn import functional as F
from mmdet3d.registry import MODELS
from mmdet3d.structures import PointData

from ial.segmentors.ial import IAL
from ial.decode_heads.ial_head import IALHead


class ImageHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.BatchNorm2d(128), nn.ReLU(), nn.Dropout2d(0.1), nn.Conv2d(128, 17, 1)
        )

    def forward(self, features):
        return F.interpolate(self.head(features), (360, 640), mode='bilinear', align_corners=False)


@MODELS.register_module()
class UDAStudent(IAL):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.img_head = ImageHead()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Earlier heatmap and foreground blocks stored their convolutions directly.
        for key in list(state_dict):
            if key.startswith(prefix + 'backbone.shared_conv') and '.conv.conv' in key:
                state_dict[key.replace('.conv.conv', '.conv.0.conv')] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def on_image_features(self, batch_inputs, samples, features, pixels, masks):
        b, v, c, h, w = features.shape
        logits = self.img_head(features.reshape(b * v, c, h, w)).reshape(b, v, 17, 360, 640)
        aligned = []
        for sample, views, coords, visible in zip(samples, logits, pixels, masks):
            count = torch.stack(visible).reshape(v, -1).sum(0).clamp_min(1)
            points = views.new_zeros((len(count), 17))
            for view, xy, valid in zip(views, coords, visible):
                y, x = (xy * float(sample.scale_factor[0])).floor().long().unbind(-1)
                points[valid.reshape(-1) > 0] += view[:, y, x].T
            aligned.append(points / count[:, None])
        batch_inputs.update(view_img_logits=aligned, batch_valid_masks=masks)


@MODELS.register_module()
class UDAHead(IALHead):
    def __init__(self, thing_filter=None, **kwargs):
        super().__init__(**kwargs)
        self.thing_filter = thing_filter
        self.loss_imgseg_ce = MODELS.build(dict(type='mmdet.CrossEntropyLoss'))
        self.loss_imgseg_lv = MODELS.build(dict(type='LovaszLoss', reduction='none'))
        self._valid = None
        self.runner_up = False

    def mm_init_query(self, coords, instances, semantics, points, samples, inputs):
        if samples[0].get('mt_mode') == 'student':
            return tuple(map(list, zip(*(s.teacher_init for s in samples))))
        result = super().mm_init_query(coords, instances, semantics, points, samples, inputs)
        if samples[0].get('mt_mode') == 'teacher':
            for sample, values in zip(samples, zip(*result)):
                sample.teacher_init = values
        return result

    def on_query_update(self, samples, queries, layer):
        for sample, query in zip(samples, queries):
            mode = sample.get('mt_mode')
            if mode in ('teacher', 'student'):
                key = mode + '_queries'
                if layer == 0:
                    setattr(sample, key, [])
                getattr(sample, key).append(query.clone())

    def bipartite_matching(self, class_preds, mask_preds, pos_mask_preds, batch_data_samples):
        labels, masks, weights = super().bipartite_matching(
            class_preds, mask_preds, pos_mask_preds, batch_data_samples
        )
        if self._valid is not None:
            # Unmatched queries dominated by ignored voxels are unreliable negatives.
            for layer, predictions in enumerate(mask_preds):
                for i, valid in enumerate(self._valid):
                    area = predictions[i].detach() > 0
                    ignored = (area & ~valid[None]).sum(1) > 0.5 * area.sum(1)
                    negative = labels[layer][i] == self.num_classes
                    weights[layer][i][negative & ignored] = 0
        return labels, masks, weights

    def loss_single_layer(
        self,
        class_preds,
        mask_preds,
        pos_mask_preds,
        class_targets,
        mask_targets,
        label_weights,
        layer,
        reduction_override=None,
    ):
        if self._valid is not None:
            keep = [v if v.any() else torch.ones_like(v) for v in self._valid]
            mask_preds = [p[:, k] for p, k in zip(mask_preds, keep)]
            mask_targets = [p[:, k] for p, k in zip(mask_targets, keep)]
            if self.use_pa_seg and pos_mask_preds is not None:
                pos_mask_preds = [p[:, k] for p, k in zip(pos_mask_preds, keep)]
        return super().loss_single_layer(
            class_preds,
            mask_preds,
            pos_mask_preds,
            class_targets,
            mask_targets,
            label_weights,
            layer,
            reduction_override,
        )

    @staticmethod
    def visible_mean(logits, label, masks):
        visible = torch.stack(masks).reshape(len(masks), -1).gt(0).any(0)
        weight = visible.to(logits.dtype)[:, None]
        index = label.point2voxel_map.long()
        gt = label.voxel_semantic_mask
        total = logits.new_zeros((len(gt), logits.shape[1])).index_add_(0, index, logits * weight)
        count = logits.new_zeros((len(gt), 1)).index_add_(0, index, weight)
        return total / count.clamp_min(1), gt.masked_fill(count[:, 0] == 0, 0)

    def loss(self, batch_inputs, batch_data_samples, train_cfg):
        target = batch_data_samples[0].get('mt_mode') == 'student'
        if target:
            for sample in batch_data_samples:
                sample.gt_pts_seg = sample.UDA_pseudo_label
            self._valid = [
                s.gt_pts_seg.voxel_semantic_mask != self.ignore_index for s in batch_data_samples
            ]
        try:
            losses = super().loss(batch_inputs, batch_data_samples, train_cfg)
        finally:
            self._valid = None
        if target:

            def stack(key):
                return torch.stack([torch.stack(getattr(s, key)) for s in batch_data_samples])

            losses['loss_query_consistency'] = 0.1 * F.mse_loss(
                stack('student_queries'), stack('teacher_queries')
            )
        pooled = [
            self.visible_mean(x, s.gt_pts_seg, m)
            for x, s, m in zip(
                batch_inputs['view_img_logits'],
                batch_data_samples,
                batch_inputs['batch_valid_masks'],
            )
        ]
        logits, labels = (torch.cat(values) for values in zip(*pooled))
        losses['loss_ce_2d'] = self.loss_imgseg_ce(logits, labels, ignore_index=self.ignore_index)
        losses['loss_lovasz_2d'] = self.loss_imgseg_lv(
            logits.softmax(-1), labels, ignore_index=self.ignore_index
        )
        return losses

    def decode(self, classes, masks, pseudo):
        """Rank instance queries with the IAL boost, retain unboosted confidence."""
        n = self.num_queries
        thing, index = classes[:n, self.thing_class].sigmoid().max(1)
        index = index + self.thing_class[0]
        if not pseudo and self.thing_filter:
            for cls in self.thing_filter['classes']:
                thing = thing.masked_fill(
                    (index == cls) & (thing < self.thing_filter['min_prob']), 0.0
                )
        stuff = classes[n:, self.stuff_class].diag().sigmoid()
        labels = torch.cat((index, index.new_tensor(self.stuff_class)))
        confidence = torch.cat((thing, stuff))
        scores, order = torch.cat((thing * 2, stuff)).sort(descending=True)
        keep = (scores > self.score_thr) & (labels[order] != self.ignore_index)
        order = order[keep]
        labels, confidence = labels[order], confidence[order]
        probs = masks[order].sigmoid()
        sem = labels.new_full((masks.size(1),), self.ignore_index)
        ins = torch.zeros_like(sem)
        score = masks.new_zeros(sem.shape)
        alt, alt_score = sem.clone(), score.clone()
        if len(labels):
            winners = (probs * scores[keep, None]).argmax(0)
            score = probs.gather(0, winners[None])[0] * confidence[winners]
            instance = 0
            for k, cls in enumerate(labels.tolist()):
                region = winners == k
                size, original = int(region.sum()), int((probs[k] >= 0.5).sum())
                if original and size and size / original >= self.iou_thr:
                    sem[region] = cls
                    if cls in self.thing_class:
                        instance += 1
                        ins[region] = instance
            if pseudo and self.runner_up:
                calibrated = probs * confidence[:, None]
                for cls in labels.unique().tolist():
                    competing = calibrated[labels == cls].max(0).values
                    better = (sem != cls) & (competing > alt_score)
                    alt[better], alt_score[better] = cls, competing[better]
        return sem, ins, score, alt, alt_score

    def predict(self, batch_inputs, batch_data_samples):
        classes, masks, _, _ = self.forward(batch_inputs, batch_data_samples)
        semantic, instance = [], []
        for sample, cls, mask in zip(batch_data_samples, classes[-1], masks[-1]):
            pseudo = sample.get('mt_mode') == 'pseudo'
            mapping = sample.gt_pts_seg.point2voxel_map.long()
            sem, ins, score, alt, alt_score = (x[mapping] for x in self.decode(cls, mask, pseudo))
            if pseudo:
                sample.UDA_pseudo_label = PointData(
                    pts_semantic_mask=sem,
                    pts_instance_mask=ins,
                    pts_sem_score=score,
                    pts_alt_cls=alt,
                    pts_alt_score=alt_score,
                )
            semantic.append(sem.cpu().numpy())
            instance.append(ins.cpu().numpy())
        return semantic, instance
