"""Build a single stage from the public IAL nuScenes model and a domain config."""

from copy import deepcopy
from pathlib import Path

from mmengine.config import Config

BASE = Path(__file__).resolve().parents[2] / 'configs'
ENCODERS = ('swiftnet', 'dinov2-b', 'dinov2-l')
GPUS = 4
EPOCHS = 10
PROPOSALS = 'gsam_uda/pred_inst_pts_xcluster'


def milestones(domain):
    batch = GPUS * domain.target_per_gpu
    return [(epoch * domain.target_size + batch - 1) // batch for epoch in range(1, EPOCHS + 1)]


def domain_config(name):
    return Config.fromfile(str(BASE / 'uda' / f'{name}.py'))


def build_student(base, encoder, initialize, thing_filter=None):
    model = deepcopy(base.model)
    model.type = 'UDAStudent'
    model.data_preprocessor.type = 'UDAPreprocessor'
    model.decode_head.update(type='UDAHead', thing_filter=thing_filter)
    if encoder == 'swiftnet':
        if not initialize:
            model.img_backbone.pop('init_cfg')
    else:
        arch, layers = {
            'dinov2-b': ('vitb14', (2, 5, 8, 11)),
            'dinov2-l': ('vitl14', (5, 11, 17, 23)),
        }[encoder]
        model.img_backbone = dict(
            type='DinoV2FPN',
            arch=arch,
            out_indices=layers,
            checkpoint=f'checkpoints/dinov2_{arch}_pretrain.pth' if initialize else None,
        )
    return model


def dataset(base, domain, role, root, sensor_dir):
    inference = role in ('test', 'cache')
    target = role in ('target', 'cache')
    pipeline = deepcopy(base.test_pipeline if inference else base.train_pipeline)
    if target:
        # Construct a sensor pipeline from a whitelist. No annotation transform is built.
        pipeline = pipeline[:4] + [
            dict(
                type='TargetProposals',
                folder=PROPOSALS,
                ground_cache=domain.get('ground_cache') if role == 'target' else None,
                require_classes=role == 'target' and bool(domain.adaptation.get('class_pairs')),
            )
        ]
        if not inference:
            pipeline.extend(deepcopy(base.train_pipeline[-3:-1]))
        pipeline.append(
            dict(
                type='PackSensors',
                keys=['imgs', 'points'],
                meta_keys=['scale_factor', 'pcd_trans', 'pcd_scale_factor', 'lidar_aug_matrix'],
            )
        )
        ann_file = str((Path(sensor_dir) / f'{domain.target}.pkl').resolve())
    else:
        name = 'val_' + domain.target if inference else 'train_' + domain.source
        ann_file = 'pkl_files_UDA/nuscenes_infos_' + name + '.pkl'

        def configure(ops):
            for op in ops:
                if op.type == '_LoadAnnotations3D':
                    op.update(type='SourceAnnotations', cand_2d_folder=PROPOSALS)
                if op.type == 'RandomChoice':
                    for branch in op.transforms:
                        configure(branch[0].pre_transform)

        configure(pipeline)
        if not inference and domain.get('source_intensity_jitter'):
            pipeline.insert(-3, dict(type='RandomIntensityJitter'))
    prefix = deepcopy(base.data_prefix)
    if target:
        prefix.pop('pts_semantic_mask')
        prefix.pop('pts_panoptic_mask')
    return dict(
        type='SensorDataset' if target else 'NuScenesSegDataset',
        data_root=str(Path(root).resolve()),
        data_prefix=prefix,
        test_mode=role == 'test',
        ann_file=ann_file,
        pipeline=pipeline,
    )


def build(
    name,
    encoder,
    stage,
    root='data/nuscenes_full',
    work='work_dirs',
    init=None,
    resume=None,
    epoch=EPOCHS,
):
    if init and stage != 'source':
        raise ValueError('Only the source stage accepts --init')
    if resume and stage != 'uda':
        raise ValueError('Only the UDA stage accepts --resume')
    d = domain_config(name)
    base = Config.fromfile(str(BASE / '_base_/models/ial_nusc.py'))
    cfg = Config.fromfile(str(BASE / '_base_/default_runtime.py'))
    runtime = Config.fromfile(str(BASE / '_base_/runtime.py'))
    cfg.randomness = runtime.randomness
    cfg.custom_imports = runtime.custom_imports
    if stage != 'test':
        cfg.custom_imports.imports.remove('evaluation.metrics.panoptic_seg_metric')
    cfg.custom_imports.imports.extend(
        [
            'ial.backbones.dinov2_fpn',
            'ial.uda.data',
            'ial.uda.head',
            'ial.uda.teacher',
            'ial.uda.sampling',
            'hooks.target_epoch',
        ]
    )
    cfg.visualizer = dict(
        type='Det3DLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer'
    )
    folder = Path(work) / name / encoder
    sensors = Path(work) / 'unlabeled'
    source = stage == 'source'
    steps = milestones(d)
    interval = d.source_steps_per_epoch
    source_end = interval * d.source_epochs
    source_ema = folder / 'source' / f'iter_{source_end}.pth'
    cfg.work_dir = str(folder / stage)
    cfg.model = dict(
        type='MeanTeacher',
        student=build_student(
            base, encoder, source and not resume, d.get('thing_filter') if stage == 'test' else None
        ),
    )
    cfg.model_wrapper_cfg = dict(type='MeanTeacherDDP')
    if stage == 'test':
        if not 0 <= epoch <= EPOCHS:
            raise ValueError(f'Expected epoch 0 through {EPOCHS}')
        cfg.load_from = str(
            source_ema if epoch == 0 else folder / 'uda' / f'iter_{steps[epoch-1]}.pth'
        )
        cfg.test_cfg = dict(type='TestLoop')
        cfg.test_dataloader = dict(
            batch_size=2,
            num_workers=2,
            persistent_workers=True,
            sampler=dict(type='DefaultSampler', shuffle=False),
            dataset=dataset(base, d, 'test', root, sensors),
        )
        cfg.test_evaluator = deepcopy(base.test_evaluator)
        cfg.test_evaluator.thing_class_inds = d.things
        return Config(cfg.to_dict())

    if stage not in ('source', 'uda'):
        raise ValueError(stage)
    start = 0
    if resume:
        path = Path(resume).resolve()
        start = int(path.stem.split('_')[-1])
        if source or path.parent != (folder / 'uda').resolve() or start not in steps[:-1]:
            raise ValueError('Resume from an intermediate UDA epoch of the same experiment')
        cfg.resume = True
        cfg.load_from = str(path)
    else:
        cfg.model.checkpoint = str(
            (init or f'checkpoints/{d.source}.pth') if source else source_ema
        )
    train_set = dataset(base, d, 'source', root, sensors)
    batch_sampler = None
    end = source_end if source else steps[-1]
    save = dict(type='CheckpointHook', by_epoch=False, interval=interval, max_keep_ckpts=1)
    if not source:
        cfg.model.adaptation = d.adaptation
        train_set = dict(
            type='SemiDataset', datasets=[train_set, dataset(base, d, 'target', root, sensors)]
        )
        batch_sampler = dict(
            type='SemiPairedBatchSampler', target_per_step=d.target_per_gpu, start_step=start
        )
        save.update(
            type='TargetEpochCheckpointHook',
            interval=-1,
            max_keep_ckpts=-1,
            epoch_steps=steps,
            target_size=d.target_size,
            target_batch=d.target_per_gpu * GPUS,
            start_step=start,
        )
    cfg.train_dataloader = dict(
        batch_size=2 if source else 1 + d.target_per_gpu,
        num_workers=4,
        persistent_workers=True,
        sampler=dict(type='DefaultSampler', shuffle=True),
        batch_sampler=batch_sampler,
        dataset=train_set,
    )
    cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=end, val_interval=end)
    cfg.default_hooks.checkpoint = save
    cfg.default_hooks.logger.interval = 20
    cfg.log_processor.by_epoch = False
    cfg.optim_wrapper = dict(
        type='OptimWrapper', optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01)
    )
    cfg.param_scheduler = [
        dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=500),
        dict(
            type='CosineAnnealingLR',
            by_epoch=False,
            begin=500,
            end=end,
            T_max=end - 500,
            eta_min=2e-6,
        ),
    ]
    return Config(cfg.to_dict())
