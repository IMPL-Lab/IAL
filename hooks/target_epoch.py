"""Save a checkpoint after each target-domain epoch."""

from mmengine.hooks import CheckpointHook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class TargetEpochCheckpointHook(CheckpointHook):
    def __init__(self, epoch_steps, target_size, target_batch, start_step, **kwargs):
        super().__init__(**kwargs)
        self.boundaries = set(epoch_steps)
        self.target_size = target_size
        self.target_batch = target_batch
        self.start_step = start_step
        assert not self.by_epoch and self.max_keep_ckpts == -1 and self.save_best is None

    def before_train(self, runner):
        super().before_train(runner)
        sampler = runner.train_dataloader.batch_sampler
        assert sampler.num_unlabeled == self.target_size
        assert sampler.target_per_step * sampler.world_size == self.target_batch
        assert runner.iter == self.start_step == sampler.start_step
        assert runner.max_iters == max(self.boundaries)
        assert int(runner.model.module.ema_num_updates) == runner.iter
        runner.logger.info(
            f'UDA start step {runner.iter}, target frames {self.target_size}, '
            f'global target batch {self.target_batch}'
        )

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        step = runner.iter + 1
        if step in self.boundaries:
            assert step == int(runner.model.module.ema_num_updates)
            runner.logger.info(f'Saving target epoch checkpoint at {step} iterations')
            self._save_checkpoint(runner)
