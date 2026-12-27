# ==============================================================================
# UAVDet V1 - DOTA v1.0 stage-2 fine-tuning (train split only)
# ==============================================================================
# Starts automatically from the latest checkpoint of the 100-epoch DOTA run
# (work_dirs/uavdet_fast_multigpu_dota, found next to this run's work dir; see
# `finetune_from` below and tools/train.py) and fine-tunes it with the recipe
# that worked on VisDrone (uavdet_finetune_stage2.py):
#
#   1. Clean images only: no Mosaic / MixUp from the first iteration (the
#      100-epoch run only had them off for its last 10 epochs).
#   2. Low learning rate: AdamW 3e-4, 500-iteration warm-up, cosine decay to 1e-6.
#   3. Class-balanced sampling (repeat-factor sampling, LVIS style): tiles that
#      contain rare classes (helicopter, soccer-ball field, roundabout, ...) are
#      repeated up to ~sqrt(0.1 / class frequency) times per epoch.
#
# The train split only is used here, so DOTA val numbers stay valid. For the
# test-server submission use uavdet_dota_finetune_stage2_trainval.py, which also
# trains on val (as Mask OBB and most published DOTA Task 2 entries do).
# ==============================================================================

_base_ = './uavdet_fast_multigpu_dota.py'

max_epochs = 20
oversample_thr = 0.1

dota_train_set = dict(
    type={{_base_.dataset_type}},
    metainfo={{_base_.metainfo}},
    data_root={{_base_.data_root}},
    ann_file='annotations/instances_train.json',
    data_prefix=dict(img='train/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=2),
    pipeline={{_base_.train_pipeline_stage2}},
    backend_args=None)

train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='ClassBalancedDataset',
        oversample_thr=oversample_thr,
        dataset=dota_train_set))

optim_wrapper = dict(optimizer=dict(lr=0.0003))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=500),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-06,
        begin=1,
        end=max_epochs,
        T_max=max_epochs - 1,
        by_epoch=True,
        convert_to_iter_based=True),
]

train_cfg = dict(max_epochs=max_epochs, val_interval=2)

# Same hooks as the 100-epoch run minus PipelineSwitchHook: the clean pipeline
# is used from the start.
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PeriodicBatchVisualizationHook',
        interval=0,
        warmup_iters=(10, 25, 50, 100, 200, 400, 700, 1000),
        num_samples=4,
        score_thr=0.3,
        iou_thr=0.5,
        out_dir='sanity_vis',
        input_size={{_base_.img_size}},
        priority=51),
]

# Weights to start from: the latest checkpoint (last_checkpoint pointer) of the
# 100-epoch run's work dir, a sibling of this run's work dir. Weights only: the
# fine-tune schedule starts at epoch 0. --cfg-options load_from=X.pth overrides it.
# After a crash, --resume continues this fine-tune from its own last checkpoint
# (or, if it crashed before saving one, starts again from these weights).
finetune_from = 'uavdet_fast_multigpu_dota'
load_from = None
resume = False

work_dir = './work_dirs/uavdet_dota_finetune_stage2'
