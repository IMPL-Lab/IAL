"""Refine pointwise teacher predictions before joint voxelization."""

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS

STUFF = (11, 12, 13, 14, 15, 16)


def ignore(pl, mask):
    pl['pts_semantic_mask'][mask] = 0
    pl['pts_instance_mask'][mask] = 0


def confirm(pl, mask, clear):
    pl['pts_sem_score'][mask] = np.maximum(pl['pts_sem_score'][mask], 0.5)
    pl['pts_alt_cls'][clear] = 0
    pl['pts_alt_score'][clear] = 0


def filter_confidence(frame):
    """Ignore weak instances and low confidence stuff points without changing geometry."""
    pl = frame['pseudo_label']
    sem, ins, score = (pl[k] for k in ('pts_semantic_mask', 'pts_instance_mask', 'pts_sem_score'))
    keep = np.zeros(len(sem), dtype=bool)
    for instance in np.unique(ins):
        mask = ins == instance
        classes, counts = np.unique(sem[mask], return_counts=True)
        majority = classes[counts.argmax()]
        if majority == 0 or majority in STUFF or score[mask].mean() >= 0.4:
            keep[mask] = True
    if keep.any():
        keep &= ~(np.isin(sem, STUFF) & (score < 0.5))
        ignore(pl, ~keep)
    return frame


class PLIgnoreNearSensor:
    def __init__(self, radius):
        self.radius = radius

    def __call__(self, frame):
        matrix = frame['lidar_aug_matrix']
        origin = matrix[:2, 3].cpu().numpy()
        radius = self.radius * float(matrix[0, 0])
        close = np.linalg.norm(frame['points'][:, :2].astype(np.float64) - origin, axis=1) < radius
        ignore(frame['pseudo_label'], close)
        return frame


class PLSAMPairArbiter:
    """Vote within a candidate class pair using projected Grounded SAM predictions."""

    def __init__(self, pairs):
        self.partner = {a: b for x, y in pairs for a, b in ((x, y), (y, x))}

    def __call__(self, frame):
        pl = frame['pseudo_label']
        sem, ins = pl['pts_semantic_mask'], pl['pts_instance_mask']
        projected = frame['new_sam']['sam_sem']
        candidates = np.isin(sem, list(self.partner)) & (ins > 0)
        for instance in np.unique(ins[candidates]):
            mask = ins == instance
            labels, counts = np.unique(sem[mask], return_counts=True)
            cls = labels[counts.argmax()]
            if cls not in self.partner:
                continue
            other = self.partner[cls]
            current = (projected[mask] == cls).sum()
            alternative = (projected[mask] == other).sum()
            if max(current, alternative) >= max(3, 0.2 * mask.sum()):
                if alternative > current:
                    sem[mask] = other
                confirm(pl, mask, mask & np.isin(pl['pts_alt_cls'], (cls, other)))
        return frame


class PLTemporalGround:
    """Resolve near-field ground with votes from other frames."""

    def __init__(self, also_relabel_to):
        self.also = also_relabel_to

    def __call__(self, frame):
        pl = frame['pseudo_label']
        sem = pl['pts_semantic_mask']
        votes = frame['new_sam']['tfuse_sem']
        selected = np.isin(sem, (12, 13)) & (votes != 0)
        additional = np.isin(sem, (11, 12, 13, 14)) & np.isin(votes, self.also) & (sem != votes)
        valid = (selected & (votes != 255)) | additional
        sem[valid] = votes[valid]
        ignore(pl, selected & (votes == 255))
        confirm(pl, valid, valid)
        return frame


class PLDarkStuff:
    """Use the zero-image teacher where both predictions are stuff."""

    def __init__(self, max_gray):
        self.max_gray = max_gray

    def is_dark(self, imgs):
        values = imgs.detach().float().cpu().numpy()
        mean = values.reshape(-1, 3, values.shape[-2] * values.shape[-1]).mean(axis=(0, 2))
        rgb = mean * np.array([58.395, 57.12, 57.375], np.float32) + np.array(
            [123.675, 116.28, 103.53], np.float32
        )
        return float(rgb @ [0.299, 0.587, 0.114]) < self.max_gray

    def __call__(self, frame):
        pl = frame['pseudo_label']
        if 'pts_lidar_cls' in pl:
            sem = pl['pts_semantic_mask']
            lidar = pl.pop('pts_lidar_cls')
            both = np.isin(sem, STUFF) & np.isin(lidar, STUFF)
            sem[both] = lidar[both]
            pl['pts_sem_score'][both] = pl.pop('pts_lidar_score')[both]
            pl['pts_alt_cls'][both] = 0
            pl['pts_alt_score'][both] = 0
            pl['pts_settled'] = both
        return frame


class PLCrossModalFilter:
    """Compare visible points with in-model image predictions after a histogram warmup."""

    def __init__(self):
        self.hist_pl = np.zeros(17)
        self.hist_2d = np.zeros(17)
        self.num_frames = 0

    def __call__(self, frame):
        pl = frame['pseudo_label']
        sem, ins = pl['pts_semantic_mask'], pl['pts_instance_mask']
        cls, vis = pl.pop('img2d_cls'), pl.pop('img2d_vis')
        self.hist_pl = 0.995 * self.hist_pl + np.bincount(sem[vis], minlength=17)
        self.hist_2d = 0.995 * self.hist_2d + np.bincount(cls[vis], minlength=17)
        self.num_frames += 1
        if self.num_frames <= 50:
            return frame
        reliable = self.hist_2d >= 0.2 * self.hist_pl
        veto = vis & (sem != 0) & (cls != sem) & reliable[sem]
        if 'pts_settled' in pl:
            veto &= ~pl['pts_settled']
        thing = (sem != 0) & ~np.isin(sem, STUFF) & (ins > 0)
        drop = veto & ~thing
        key = ins * 17 + sem
        for k in np.unique(key[thing]):
            instance = thing & (key == k)
            visible = instance & vis
            if visible.sum() >= 5 and veto[visible].mean() > 0.5:
                drop |= instance
        ignore(pl, drop)
        return frame


class PLAmbiguityFilter:
    """Suppress contested points or whole instances using the best competing class."""

    def __init__(self, margin, thing_margin):
        self.margin = margin
        self.thing_margin = thing_margin

    def __call__(self, frame):
        pl = frame['pseudo_label']
        sem, ins = pl['pts_semantic_mask'], pl['pts_instance_mask']
        thing = (sem != 0) & ~np.isin(sem, STUFF) & (ins > 0)
        margin = np.where(thing, np.float32(self.thing_margin), np.float32(self.margin))
        alt = pl.pop('pts_alt_score')
        contested = (
            (sem != 0)
            & (pl.pop('pts_alt_cls') != 0)
            & (alt >= 0.1)
            & (alt >= margin * pl['pts_sem_score'])
        )
        drop = contested & ~thing
        key = ins * 17 + sem
        for k in np.unique(key[thing]):
            instance = thing & (key == k)
            if contested[instance].mean() > 0.5:
                drop |= instance
        ignore(pl, drop)
        return frame


def _log_uniform(lo, hi, size=None):
    return np.exp(np.random.uniform(np.log(lo), np.log(hi), size=size))


def jitter_intensity(
    intensity,
    sem=None,
    z=None,
    rho=None,
    modes=('none', 'global', 'class', 'ground'),
    probs=(0.2, 0.25, 0.3, 0.25),
    global_gain=(0.4, 2.5),
    gamma=(0.6, 1.6),
    class_gain=(0.25, 4.0),
    ground_gain=(0.08, 0.7),
    ground_class_gain=(0.6, 1.6),
    ground_classes=(11, 12, 13, 14),
    ground_margin=0.3,
    max_val=255.0,
):
    out = np.asarray(intensity, dtype=np.float32).copy()
    probs = np.asarray(probs, dtype=np.float64)
    mode = modes[np.random.choice(len(modes), p=probs / probs.sum())]
    if mode == 'class' and sem is None:
        mode = 'global'
    if mode == 'none':
        return (mode, out)
    if mode == 'global':
        g, gm = (_log_uniform(*global_gain), _log_uniform(*gamma))
        out = max_val * np.power(np.clip(out / max_val, 0.0, 1.0), gm) * g
    elif mode == 'class':
        sem = np.asarray(sem)
        classes = np.unique(sem)
        lut = np.ones(int(classes.max()) + 1, dtype=np.float32)
        lut[classes] = _log_uniform(*class_gain, size=len(classes))
        out = out * lut[sem]
    elif mode == 'ground':
        g = _log_uniform(*ground_gain)
        if sem is not None:
            sem = np.asarray(sem)
            lut = np.ones(int(max(sem.max(), max(ground_classes))) + 1, dtype=np.float32)
            lut[list(ground_classes)] = g * _log_uniform(
                *ground_class_gain, size=len(ground_classes)
            )
            out = out * lut[sem]
        elif z is not None and rho is not None:
            near = (rho > 4.0) & (rho < 20.0)
            if near.sum() > 200:
                ground = z < np.percentile(z[near], 10) + ground_margin
                out[ground] = out[ground] * g
        else:
            out = out * g
    return (mode, np.clip(out, 0.0, max_val))


@TRANSFORMS.register_module()
class RandomIntensityJitter(BaseTransform):

    def __init__(self, prob=1.0, intensity_dim=3, **kwargs):
        self.prob = prob
        self.intensity_dim = intensity_dim
        self.kwargs = kwargs

    def transform(self, results):
        if np.random.rand() > self.prob:
            return results
        points = results['points']
        tensor = points.tensor if hasattr(points, 'tensor') else points
        is_torch = isinstance(tensor, torch.Tensor)
        arr = tensor.numpy() if is_torch else tensor
        sem = results.get('pts_semantic_mask', None)
        if sem is not None:
            sem = np.asarray(sem)
            if sem.shape[0] != arr.shape[0]:
                sem = None
        mode, new = jitter_intensity(
            arr[:, self.intensity_dim],
            sem=sem,
            z=arr[:, 2],
            rho=np.hypot(arr[:, 0], arr[:, 1]),
            **self.kwargs,
        )
        if is_torch:
            tensor[:, self.intensity_dim] = torch.from_numpy(new).to(tensor.dtype)
        else:
            arr[:, self.intensity_dim] = new
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(prob={self.prob}, {self.kwargs})'


class PLIntensityJitter(BaseTransform):

    def __init__(self, prob=0.7, intensity_dim=3, **kwargs):
        self.prob = prob
        self.intensity_dim = intensity_dim
        self.kwargs = kwargs

    def transform(self, input_dict):
        if np.random.rand() > self.prob:
            return input_dict
        points = input_dict['points']
        assert isinstance(points, np.ndarray), 'Expected an array of points'
        sem = None
        pseudo_label = input_dict.get('pseudo_label', None)
        if pseudo_label and pseudo_label.get('pts_semantic_mask', None) is not None:
            sem = pseudo_label['pts_semantic_mask']
            sem = sem.detach().cpu().numpy() if isinstance(sem, torch.Tensor) else np.asarray(sem)
            sem = sem.reshape(-1).astype(np.int64)
            if sem.shape[0] != points.shape[0]:
                sem = None
        mode, new = jitter_intensity(
            points[:, self.intensity_dim],
            sem=sem,
            z=points[:, 2],
            rho=np.hypot(points[:, 0], points[:, 1]),
            **self.kwargs,
        )
        points = points.copy()
        points[:, self.intensity_dim] = new
        input_dict['points'] = points
        input_dict.setdefault('debug', {})
        input_dict['debug']['pl_intensity_jitter'] = {'mode': mode}
        return input_dict

    def __repr__(self):
        return f'{self.__class__.__name__}(prob={self.prob}, {self.kwargs})'


class PLPointStrongAug(BaseTransform):

    def __init__(
        self,
        prob=0.8,
        modes=('uniform', 'sector', 'beam', 'range'),
        keep_ratio=(0.5, 0.9),
        max_sectors=3,
        sector_width=(15.0, 45.0),
        beam_bins=32,
        beam_drop=(0.2, 0.5),
        pitch_range=(-31.0, 11.0),
        range_drop=(0.3, 0.9),
        max_range=50.0,
        min_points=4000,
    ):
        for m in modes:
            assert m in ('uniform', 'sector', 'beam', 'range'), f'unknown mode {m!r}'
        self.prob = prob
        self.modes = tuple(modes)
        self.keep_ratio = keep_ratio
        self.max_sectors = max_sectors
        self.sector_width = sector_width
        self.beam_bins = beam_bins
        self.beam_drop = beam_drop
        self.pitch_range = pitch_range
        self.range_drop = range_drop
        self.max_range = max_range
        self.min_points = min_points

    def sample_keep_mask(self, xyz):
        n = xyz.shape[0]
        mode = self.modes[np.random.randint(len(self.modes))]
        rho = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
        if mode == 'uniform':
            keep = np.random.rand(n) < np.random.uniform(*self.keep_ratio)
        elif mode == 'sector':
            azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
            keep = np.ones(n, dtype=bool)
            for _ in range(np.random.randint(1, self.max_sectors + 1)):
                center = np.random.uniform(-np.pi, np.pi)
                half_width = np.deg2rad(np.random.uniform(*self.sector_width)) / 2.0
                diff = np.abs((azimuth - center + np.pi) % (2 * np.pi) - np.pi)
                keep &= diff > half_width
        elif mode == 'beam':
            pitch = np.rad2deg(np.arctan2(xyz[:, 2], np.maximum(rho, 1e-06)))
            lo, hi = self.pitch_range
            bins = np.clip(
                ((pitch - lo) / (hi - lo) * self.beam_bins).astype(np.int64), 0, self.beam_bins - 1
            )
            num_drop = int(round(np.random.uniform(*self.beam_drop) * self.beam_bins))
            drop_bins = np.random.choice(self.beam_bins, size=num_drop, replace=False)
            keep = ~np.isin(bins, drop_bins)
        else:
            strength = np.random.uniform(*self.range_drop)
            keep = np.random.rand(n) >= strength * np.clip(rho / self.max_range, 0.0, 1.0)
        return (mode, keep)

    def transform(self, frame):
        if np.random.rand() > self.prob:
            return frame
        points = frame['points']
        _, keep = self.sample_keep_mask(points[:, :3])
        if keep.sum() < self.min_points:
            return frame
        for key in ('points', 'sam_pmask_2d', 'sam_pscore_2d'):
            frame[key] = frame[key][keep]
        for group in ('new_sam', 'pseudo_label'):
            frame[group] = {k: v[keep] for k, v in frame[group].items()}
        return frame
