# ==============================================================================
# Baseline for the paper: RTMDet-tiny (Lyu et al., 2022) on DOTA v1.0 (HBB)
# ==============================================================================
# Everything except the model is inherited from our DOTA config
# (configs/uavdet/uavdet_fast_multigpu_dota.py): the same 1024 px tiles with
# 200 px overlap, augmentation (mosaic/mixup, switched off at epoch 90),
# 100-epoch schedule, optimizer, EMA, effective batch and evaluation. Like
# BASS-Det, it is trained from scratch (no ImageNet backbone), so the
# comparison differs only in the architecture.
#
# The model is the standard RTMDet-tiny (rtmdet_tiny_8xb32-300e_coco.py:
# CSPNeXt-P5, deepen 0.167, widen 0.375, CSPNeXtPAFPN 96 ch, strides 8/16/32)
# with 15 classes and the same test settings as ours (score 0.001, NMS 0.65,
# up to 1000 boxes per tile).
#
#   python3 launch_train.py --dataset dota1.0 --config configs/rtmdet/rtmdet_tiny_scratch_dota.py ...
# ==============================================================================

_base_ = '../uavdet/uavdet_fast_multigpu_dota.py'

model = dict(
    _delete_=True,
    type='RTMDet',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[103.53, 116.28, 123.675],
        std=[57.375, 57.12, 58.395],
        bgr_to_rgb=False,
        batch_augments=None),
    backbone=dict(
        type='CSPNeXt',
        arch='P5',
        expand_ratio=0.5,
        deepen_factor=0.167,
        widen_factor=0.375,
        channel_attention=True,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)),  # no init_cfg: from scratch
    neck=dict(
        type='CSPNeXtPAFPN',
        in_channels=[96, 192, 384],
        out_channels=96,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)),
    bbox_head=dict(
        type='RTMDetSepBNHead',
        num_classes=15,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,
        anchor_generator=dict(type='MlvlPointGenerator', offset=0, strides=[8, 16, 32]),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        loss_cls=dict(type='QualityFocalLoss', use_sigmoid=True, beta=2.0, loss_weight=1.0),
        loss_bbox=dict(type='GIoULoss', loss_weight=2.0),
        with_objectness=False,
        exp_on_reg=False,
        share_conv=True,
        pred_kernel_size=1,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)),
    train_cfg=dict(
        assigner=dict(type='DynamicSoftLabelAssigner', topk=13),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=30000,
        min_bbox_size=0,
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.65),
        max_per_img=1000))

work_dir = './work_dirs/rtmdet_tiny_scratch_dota'
