# v3 — MinkUNet (pooling-based encoder + decoder, paired architecture)
voxel_size = .05
n_points = 8000

# =========================================================
# 模型核心配置 — MinkUNet (pooling-based encoder + decoder)
# =========================================================
model = dict(
    type='MinkSingleStage3DDetector',
    voxel_size=voxel_size,

    # Encoder: MaxPooling 下采样保留坐标映射
    backbone=dict(
        type='MinkUNetBackbone',
        in_channels=3,
        max_channels=128,
        layer_channels=(64, 128, 128, 128),
        layer_blocks=(3, 4, 6, 3),
        norm='batch'
    ),

    neck=None,

    # Decoder: 4× PoolingTranspose + skip connections
    head=dict(
        type='MinkUNetSegHead',
        in_channels_list=(64, 128, 128, 128),
        decoder_planes=(128, 128, 128, 64),
        voxel_size=voxel_size,
        num_classes=20,
        ignore_index=20,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            class_weight=None,
            loss_weight=1.0)
    ),

    train_cfg=dict(),
    test_cfg=dict()
)

# =========================================================
# 训练与运行配置
# =========================================================
optimizer = dict(type='AdamW', lr=.001, weight_decay=.0001)
optimizer_config = dict(grad_clip=dict(max_norm=10, norm_type=2))
lr_config = dict(policy='step', warmup=None, step=[8, 11])
runner = dict(type='EpochBasedRunner', max_epochs=6)
custom_hooks = [dict(type='EmptyCacheHook', after_iter=True)]

checkpoint_config = dict(interval=1, max_keep_ckpts=1)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/tr3d_scannet_seg_20class'
load_from = None
resume_from = None
workflow = [('train', 1)]

# =========================================================
# 数据集配置 (ScanNet 语义分割 20 类)
# =========================================================
dataset_type = 'ScanNetSegDataset'
data_root = './data/scannet/'
class_names = ('wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table',
               'door', 'window', 'bookshelf', 'picture', 'counter', 'desk',
               'curtain', 'refrigerator', 'showercurtrain', 'toilet', 'sink',
               'bathtub', 'otherfurniture')

train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='DEPTH', shift_height=False,
         use_color=True, load_dim=6, use_dim=[0, 1, 2, 3, 4, 5]),
    dict(type='LoadAnnotations3D', with_bbox_3d=False, with_label_3d=False,
         with_mask_3d=False, with_seg_3d=True),
    dict(type='PointSegClassMapping',
         valid_cat_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                        14, 16, 24, 28, 33, 34, 36, 39),
         max_cat_id=40),
    dict(type='PointSample', num_points=n_points),
    dict(type='GlobalAlignment', rotation_axis=2),
    dict(type='GlobalRotScaleTrans', rot_range=[-.02, .02],
         scale_ratio_range=[.9, 1.1],
         translation_std=[0.1, 0.1, 0.1], shift_height=False),
    dict(type='NormalizePointsColor', color_mean=None),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['points', 'pts_semantic_mask'])
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='DEPTH', shift_height=False,
         use_color=True, load_dim=6, use_dim=[0, 1, 2, 3, 4, 5]),
    dict(type='GlobalAlignment', rotation_axis=2),
    dict(type='MultiScaleFlipAug3D', img_scale=(1333, 800), pts_scale_ratio=1,
         flip=False,
         transforms=[
             dict(type='NormalizePointsColor', color_mean=None),
             dict(type='DefaultFormatBundle3D', class_names=class_names,
                  with_label=False),
             dict(type='Collect3D', keys=['points'])
         ])
]

data = dict(
    samples_per_gpu=36,
    workers_per_gpu=4,
    train=dict(
        type='RepeatDataset',
        times=5,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=data_root + 'scannet_infos_train.pkl',
            pipeline=train_pipeline,
            classes=class_names,
            scene_idxs=data_root + 'seg_info/train_resampled_scene_idxs.npy')),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'scannet_infos_val.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        test_mode=True),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'scannet_infos_val.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        test_mode=True))
