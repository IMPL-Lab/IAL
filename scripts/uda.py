"""Train one PanDA stage or evaluate a fixed EMA checkpoint."""

import argparse
import json
import os
from pathlib import Path

from ial.uda.recipe import build, ENCODERS, GPUS, EPOCHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['source', 'uda', 'test'])
    parser.add_argument('domain', choices=['singapore', 'rainy', 'night'])
    parser.add_argument('encoder', choices=ENCODERS)
    parser.add_argument('--root', default='data/nuscenes_full')
    parser.add_argument('--work', default='work_dirs')
    parser.add_argument('--init', help='Source IAL checkpoint')
    parser.add_argument('--resume', help='Intermediate UDA checkpoint')
    parser.add_argument('--epoch', type=int, default=EPOCHS, help='EMA epoch to evaluate')
    parser.add_argument('--dump', help='Write the resolved MMEngine config and exit')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    args = parser.parse_args()
    cfg = build(
        args.domain,
        args.encoder,
        args.stage,
        args.root,
        args.work,
        args.init,
        args.resume,
        args.epoch,
    )
    if args.dump:
        cfg.dump(args.dump)
        return
    world = int(os.environ.get('WORLD_SIZE', 1))
    if args.stage != 'test' and world != GPUS:
        parser.error(f'Train with torchrun --nproc_per_node={GPUS}')
    cfg.launcher = 'pytorch' if world > 1 else 'none'
    path = Path(cfg.load_from or cfg.model.checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    from mmengine.utils import import_modules_from_strings
    from mmengine.runner import Runner
    from mmdet3d.utils import register_all_modules

    register_all_modules(init_default_scope=False)
    import_modules_from_strings(**cfg.custom_imports)
    runner = Runner.from_cfg(cfg)
    if args.stage == 'test':
        metrics = runner.test()
        from mmengine.dist import is_main_process

        if is_main_process():
            result = dict(epoch=args.epoch, pq=100 * float(metrics['pq']))
            dest = Path(cfg.work_dir) / f'epoch_{args.epoch:02d}.json'
            dest.write_text(json.dumps(result, indent=2) + '\n')
    else:
        runner.train()


if __name__ == '__main__':
    main()
