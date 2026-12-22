from mmengine.registry import DATASETS, DATA_SAMPLERS
from mmengine.dataset import ConcatDataset
from mmengine.dist import get_dist_info, sync_random_seed

import math
import torch
from torch.utils.data import Sampler


@DATASETS.register_module()
class SemiDataset(ConcatDataset):
    """Preserve domain identity when concatenating source and target frames."""

    def __init__(self, datasets, **kwargs):
        super().__init__(datasets, **kwargs)
        if len(self.datasets) != 2:
            raise ValueError(
                "SemiDataset requires exactly two datasets: "
                "labeled (source) and unlabeled (target)."
            )
        self.labeled_dataset = self.datasets[0]
        self.unlabeled_dataset = self.datasets[1]

    def __getitem__(self, idx):
        """Get a sample, distinguishing between labeled and unlabeled data."""
        sample = super().__getitem__(idx)
        sample['is_labeled'] = idx < len(self.labeled_dataset)
        return sample


@DATA_SAMPLERS.register_module()
class SemiPairedBatchSampler(Sampler):
    """Independent shuffled source and target streams with a global step offset."""

    def __init__(self, sampler, batch_size, target_per_step, start_step=0):
        self.sampler = sampler
        self.seed = sampler.seed if sampler.seed is not None else sync_random_seed()
        self.rank, self.world_size = get_dist_info()
        self.num_labeled = len(sampler.dataset.labeled_dataset)
        self.num_unlabeled = len(sampler.dataset.unlabeled_dataset)
        self.target_per_step = target_per_step
        self.start_step = start_step
        self.batch_size = batch_size
        if min(self.num_labeled, self.num_unlabeled, target_per_step) < 1:
            raise ValueError('Need non-empty source and target streams')
        if start_step < 0 or batch_size != 1 + target_per_step:
            raise ValueError('Invalid batch size or offset')
        self.steps = max(
            math.ceil(self.num_labeled / self.world_size),
            math.ceil(self.num_unlabeled / (self.world_size * target_per_step)),
        )

    def __len__(self):
        return self.steps

    def _stream(self, size, count, offset, salt):
        # Build one shared permutation, then shard *positions* across ranks.
        step = self.start_step + self.sampler.epoch * self.steps
        start = step * count * self.world_size + self.rank
        cycle, pos = divmod(start, size)
        while True:
            generator = torch.Generator().manual_seed(self.seed + salt + cycle)
            order = torch.randperm(size, generator=generator).tolist()
            while pos < size:
                yield offset + order[pos]
                pos += self.world_size
            pos -= size
            cycle += 1

    def __iter__(self):
        src = self._stream(self.num_labeled, 1, 0, 1000003)
        tgt = self._stream(self.num_unlabeled, self.target_per_step, self.num_labeled, 2000003)
        for _ in range(self.steps):
            yield [next(src)] + [next(tgt) for _ in range(self.target_per_step)]
