"""Online pseudo-labels, target augmentation and EMA updates for IAL."""

from copy import deepcopy

import albumentations as A
import torch
from mmdet3d.registry import MODELS
from mmdet3d.structures import PointData
from mmengine.model import BaseModel, MMDistributedDataParallel
from mmengine.registry import MODEL_WRAPPERS

from . import pseudo as pl
from .augment import StudentImgStrongAug


def split_batch(data):
    """Split before preprocessing so raw targets can be checked for labels."""
    if 'is_labeled' not in data:
        return data, None
    flags = data['is_labeled']

    def select(source):
        indices = [i for i, flag in enumerate(flags) if bool(flag) == source]
        if not indices:
            raise ValueError('Each UDA step needs both domains')
        return dict(
            inputs={k: [v[i] for i in indices] for k, v in data['inputs'].items()},
            data_samples=[data['data_samples'][i] for i in indices],
        )

    source, target = select(True), select(False)
    if set(target['inputs']) != {'imgs', 'points'}:
        raise ValueError('Unexpected target input')
    for sample in target['data_samples']:
        if sample.get('eval_ann_info') is not None or any(
            len(sample.get(k, {})) for k in ('gt_pts_seg', 'gt_instances', 'gt_instances_3d')
        ):
            raise ValueError('Target training sample contains annotations')
    return source, target


def set_mode(batch, mode):
    for sample in batch['data_samples']:
        sample.mt_mode = mode
    return batch


def student_weights(state):
    """Use an EMA checkpoint when present, otherwise the source IAL weights."""
    weights = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    for prefix in ('teac_model.', 'stud_model.'):
        if any(k.startswith(prefix) for k in weights):
            weights = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
            break
    return weights


class TargetViews:
    def __init__(
        self,
        brightness_max,
        sensor_radius=None,
        class_pairs=None,
        ground_classes=None,
        dark_threshold=None,
        cross_modal=False,
        margins=None,
        intensity_probability=None,
    ):
        self.dark = pl.PLDarkStuff(max_gray=dark_threshold) if dark_threshold else None
        self.cross_modal = cross_modal
        self.transforms = []
        if sensor_radius:
            self.transforms.append(pl.PLIgnoreNearSensor(radius=sensor_radius))
        if class_pairs:
            self.transforms.append(pl.PLSAMPairArbiter(pairs=class_pairs))
        if ground_classes:
            self.transforms.append(pl.PLTemporalGround(also_relabel_to=ground_classes))
        if self.dark:
            self.transforms.append(self.dark)
        self.transforms.append(pl.filter_confidence)
        if cross_modal:
            self.transforms.append(pl.PLCrossModalFilter())
        if margins:
            self.transforms.append(pl.PLAmbiguityFilter(margin=margins[0], thing_margin=margins[1]))
        if intensity_probability:
            self.transforms.append(pl.PLIntensityJitter(prob=intensity_probability))
        self.transforms.append(pl.PLPointStrongAug())
        self.color = A.Compose(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=(-0.5, brightness_max), contrast_limit=(0.1, 0.3), p=1.0
                )
            ]
        )
        self.strong = StudentImgStrongAug()

    def images(self, images):
        array = images.cpu().permute(0, 1, 3, 4, 2).numpy().copy()
        for cameras in array:
            for view in cameras:
                low, high = view.min(), view.max()
                if high > low:
                    result = self.color(image=(view - low) / (high - low))
                    view[:] = result['image'] * (high - low) + low
        return self.strong(
            torch.from_numpy(array).permute(0, 1, 4, 2, 3).contiguous().to(images.device)
        )

    def refine(self, raw, weak, lidar):
        def array(t):
            return t.detach().cpu().numpy() if torch.is_tensor(t) else t

        for i, sample in enumerate(weak['data_samples']):
            label = sample.UDA_pseudo_label
            pseudo = {k: array(v).copy() for k, v in label.items()}
            if self.cross_modal:
                logits = weak['inputs']['view_img_logits'][i]
                masks = weak['inputs']['batch_valid_masks'][i]
                cls = logits.float().softmax(-1).argmax(-1)
                pseudo.update(
                    img2d_cls=array(cls),
                    img2d_vis=array(torch.stack(masks).reshape(len(masks), -1).gt(0).any(0)),
                )
            if i in lidar:
                pseudo.update(
                    pts_lidar_cls=array(lidar[i].pts_semantic_mask),
                    pts_lidar_score=array(lidar[i].pts_sem_score),
                )
            frame = dict(
                points=array(raw['inputs']['points'][i]),
                pseudo_label=pseudo,
                lidar_aug_matrix=sample.get('lidar_aug_matrix'),
                new_sam={k: array(v) for k, v in sample.new_sam.items()},
                sam_pmask_2d=array(sample.cand_2d['sam_pmask_2d']),
                sam_pscore_2d=array(sample.cand_2d['sam_pscore_2d']),
            )
            for transform in self.transforms:
                frame = transform(frame)
            raw['inputs']['points'][i] = torch.from_numpy(frame['points']).float()
            dst = raw['data_samples'][i]
            dst.cand_2d = {k: frame[k] for k in ('sam_pmask_2d', 'sam_pscore_2d')}
            dst.new_sam = frame['new_sam']
            dst.UDA_pseudo_label = PointData(
                **{
                    k: torch.as_tensor(frame['pseudo_label'][k], device=label.pts_sem_score.device)
                    for k in ('pts_semantic_mask', 'pts_instance_mask', 'pts_sem_score')
                }
            )


@MODELS.register_module()
class MeanTeacher(BaseModel):
    def __init__(self, student, checkpoint=None, adaptation=None):
        super().__init__(data_preprocessor=student['data_preprocessor'])
        self.stud_model = MODELS.build(student)
        self.teac_model = deepcopy(self.stud_model).requires_grad_(False).eval()
        self.checkpoint = checkpoint
        self.source_only = adaptation is None
        self.decay = 0.999 if self.source_only else adaptation['decay']
        self.freeze_bn = False if self.source_only else adaptation['freeze_bn']
        self.register_buffer('ema_num_updates', torch.zeros((), dtype=torch.long))
        if adaptation:
            settings = dict(adaptation)
            settings.pop('decay')
            settings.pop('freeze_bn')
            self.teac_model.decode_head.runner_up = bool(settings.get('margins'))
            self.views = TargetViews(**settings)

    def init_weights(self):
        super().init_weights()
        if self.checkpoint:
            payload = torch.load(self.checkpoint, map_location='cpu')
            weights = student_weights(payload.get('state_dict', payload))
            missing, unexpected = self.stud_model.load_state_dict(weights, strict=False)
            # A source IAL checkpoint may precede the auxiliary image head or use SwiftNet.
            allowed = ('img_head.',) if self.source_only else ()
            if self.source_only and hasattr(self.stud_model.img_backbone, 'vit'):
                allowed += ('img_backbone.',)
            errors = [k for k in missing + unexpected if not k.startswith(allowed)]
            if errors:
                raise ValueError(f'Incompatible IAL checkpoint: {errors[:10]}')
        self.teac_model.load_state_dict(self.stud_model.state_dict())

    def train(self, mode=True):
        super().train(mode)
        self.teac_model.eval()
        if self.freeze_bn:
            for m in self.stud_model.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    @torch.no_grad()
    def teacher_pass(self, raw, mode):
        batch = self.teac_model.data_preprocessor(set_mode(raw, mode), True)
        self.teac_model(**batch, mode='predict')
        return batch

    @torch.no_grad()
    def target_batch(self, raw):
        weak = self.teacher_pass(deepcopy(raw), 'pseudo')
        lidar = {}
        if self.views.dark:
            dark = [
                i for i, img in enumerate(raw['inputs']['imgs']) if self.views.dark.is_dark(img)
            ]
            if dark:
                masked = deepcopy(raw)
                for i in dark:
                    masked['inputs']['imgs'][i].zero_()
                second = self.teacher_pass(masked, 'pseudo')
                lidar = {i: second['data_samples'][i].UDA_pseudo_label for i in dark}
                del second
        self.views.refine(raw, weak, lidar)
        del weak, lidar
        # Recompute shared queries on exactly the points retained for the student.
        target = self.teacher_pass(raw, 'teacher')
        target['inputs']['imgs'] = self.views.images(target['inputs']['imgs'])
        return set_mode(target, 'student')

    def forward(self, source, target=None, mode='loss'):
        losses = {}
        for name, batch in [('labeled', source), ('unlabeled', target)]:
            if batch is not None:
                values = self.stud_model(**batch, mode=mode)
                losses.update({f'{name}_{k}': v for k, v in values.items()})
        return losses

    @torch.no_grad()
    def test_step(self, data):
        samples = []
        for original in data['data_samples']:
            sample = type(original)(metainfo=original.metainfo)
            for key in ('sample_token', 'lidar_path', 'cand_2d', 'img_metas', 'aug_result'):
                if hasattr(original, key):
                    setattr(sample, key, getattr(original, key))
            samples.append(sample)
        sensors = dict(
            inputs={k: data['inputs'][k] for k in ('points', 'imgs')}, data_samples=samples
        )
        inputs = self.data_preprocessor(set_mode(sensors, 'test'), False)
        outputs = self.teac_model(**inputs, mode='predict')
        for output, original in zip(outputs, data['data_samples']):
            if 'gt_pts_seg' in original:
                output.gt_pts_seg = original.gt_pts_seg
                output.eval_ann_info = original.get('eval_ann_info')
        return outputs

    @torch.no_grad()
    def update_teacher(self):
        n = int(self.ema_num_updates)
        decay = min(self.decay, (1 + n) / (10 + n)) if self.source_only else self.decay
        for teacher, student in zip(self.teac_model.parameters(), self.stud_model.parameters()):
            if student.requires_grad:
                teacher.mul_(decay).add_((1 - decay) * student)
        for teacher, student in zip(self.teac_model.buffers(), self.stud_model.buffers()):
            if teacher.is_floating_point():
                teacher.mul_(decay).add_((1 - decay) * student)
            else:
                teacher.copy_(student)
        self.ema_num_updates += 1


@MODEL_WRAPPERS.register_module()
class MeanTeacherDDP(MMDistributedDataParallel):
    def __init__(self, module, **kwargs):
        kwargs.update(find_unused_parameters=True, broadcast_buffers=False)
        super().__init__(module, **kwargs)

    def train_step(self, data, optim_wrapper):
        source, target = split_batch(data)
        if self.module.source_only != (target is None):
            raise ValueError('Unexpected training domains')
        source = self.module.data_preprocessor(set_mode(source, 'source'), True)
        if target is not None:
            target = self.module.target_batch(target)
        with optim_wrapper.optim_context(self):
            losses = self(source, target, mode='loss')
        weight = min(1.0, int(self.module.ema_num_updates) / 1000.0)
        for name, value in losses.items():
            if name.startswith('unlabeled_'):
                losses[name] = (
                    [v * weight for v in value]
                    if isinstance(value, (list, tuple))
                    else value * weight
                )
        loss, logs = self.module.parse_losses(losses)
        optim_wrapper.update_params(loss)
        if not self.module.freeze_bn:
            self._average_student_bn()
        self.module.update_teacher()
        step = int(self.module.ema_num_updates)
        if step == 1 or step % 250 == 0:
            self._check_replicas(step)
        return logs

    @torch.no_grad()
    def _average_student_bn(self):
        """Keep EMA running stats identical on all ranks, even with local BN."""
        buffers = [
            buf
            for name, buf in self.module.stud_model.named_buffers()
            if name.endswith(('running_mean', 'running_var'))
        ]
        if not buffers:
            return
        flat = torch.cat([b.reshape(-1) for b in buffers])
        torch.distributed.all_reduce(flat, group=self.process_group)
        flat.div_(torch.distributed.get_world_size(self.process_group))
        for buf, synced in zip(buffers, flat.split([b.numel() for b in buffers])):
            buf.copy_(synced.view_as(buf))

    @torch.no_grad()
    def _check_replicas(self, updates):
        """Compare a sample from every trainable tensor and its EMA across ranks."""
        parts = []
        for s, t in zip(self.module.stud_model.parameters(), self.module.teac_model.parameters()):
            if s.requires_grad:
                parts.extend((s.reshape(-1)[:8], t.reshape(-1)[:8]))
        parts.extend(
            b.reshape(-1)[:8]
            for name, b in self.module.teac_model.named_buffers()
            if name.endswith(('running_mean', 'running_var'))
        )
        values = torch.cat(parts)
        ref = values.clone()
        torch.distributed.broadcast(ref, 0, group=self.process_group)
        diff = (values - ref).abs().max()
        torch.distributed.all_reduce(
            diff, op=torch.distributed.ReduceOp.MAX, group=self.process_group
        )
        if diff.item() != 0:
            raise RuntimeError(f'Mean-teacher replicas diverged at step {updates}: {diff.item()}')
        if torch.distributed.get_rank() == 0:
            print(
                f'[MT sync] step {updates}, {values.numel()} sampled values, max delta 0',
                flush=True,
            )
