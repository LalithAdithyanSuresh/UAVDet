# ==============================================================================
# UAVDet V1 - DOTA v1.0 stage-2 fine-tuning on train + val (for the test server)
# ==============================================================================
# Same as uavdet_dota_finetune_stage2.py (clean pipeline, low LR, class-balanced
# sampling), but trains on the train AND val tiles, which is how Mask OBB and
# most published DOTA Task 2 entries train their final test-server model.
#
# Because val is now part of training, the val numbers this run logs are NOT a
# held-out score: use this model only for the DOTA test-server submission
# (launch_train.py --eval-split test). Report it in the paper as
# "stage-2 fine-tune, trained on train+val", separately from the train-only rows.
# ==============================================================================

_base_ = './uavdet_dota_finetune_stage2.py'

dota_val_set = dict(
    type={{_base_.dataset_type}},
    metainfo={{_base_.metainfo}},
    data_root={{_base_.data_root}},
    ann_file='annotations/instances_val.json',
    data_prefix=dict(img='val/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=2),
    pipeline={{_base_.train_pipeline_stage2}},
    backend_args=None)

train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[
            dict(type='ClassBalancedDataset', oversample_thr={{_base_.oversample_thr}},
                 dataset={{_base_.dota_train_set}}),
            dict(type='ClassBalancedDataset', oversample_thr={{_base_.oversample_thr}},
                 dataset=dota_val_set),
        ]))

# val is trained on, so validate only at the end (a sanity check, not a score).
train_cfg = dict(val_interval={{_base_.max_epochs}})

work_dir = './work_dirs/uavdet_dota_finetune_stage2_trainval'
