_base_ = '../slowonly/slowonly_kinetics400-pretrained-r101_8xb16-8x8x1-20e_ava21-rgb.py'

# Model settings - 14 classes sem background (IDs 0-13)
model = dict(
    roi_head=dict(
        bbox_head=dict(
            background_class=False,  # Desabilitar classe background
            num_classes=14)))  # 14 ações de fábrica (0-13)

# Dataset settings - usar nosso dataset customizado
dataset_type = 'AVADataset'
data_root = 'data/input/annoted/'
anno_root = 'data/input/annoted/converted/'

ann_file_train = f'{anno_root}train.csv'
ann_file_val = f'{anno_root}val.csv'
label_file = f'{anno_root}label_map.txt'
proposal_file_train = f'{anno_root}train_proposals.pkl'
proposal_file_val = f'{anno_root}val_proposals.pkl'

# Custom pipeline para gerar proposals dummy (full frame bbox)
train_pipeline = [
    dict(type='SampleAVAFrames', clip_len=20, frame_interval=8),
    dict(type='RawFrameDecode', io_backend='disk'),
    dict(type='RandomRescale', scale_range=(256, 320)),
    dict(type='RandomCrop', size=256),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCTHW', collapse=True),
    dict(type='PackActionInputs')
]

val_pipeline = [
    dict(type='SampleAVAFrames', clip_len=20, frame_interval=8, test_mode=True),
    dict(type='RawFrameDecode', io_backend='disk'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='FormatShape', input_format='NCTHW', collapse=True),
    dict(type='PackActionInputs')
]

# Atualizar pipelines para usar nosso data_root
train_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        label_file=label_file,
        exclude_file=None,
        proposal_file=proposal_file_train,  # Usar proposals full-frame
        num_classes=14,  # 14 ações de fábrica
        data_prefix=dict(img=data_root),
        pipeline=train_pipeline))

val_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        label_file=label_file,
        exclude_file=None,
        proposal_file=proposal_file_val,  # Usar proposals full-frame
        num_classes=14,  # 14 ações de fábrica
        data_prefix=dict(img=data_root),
        pipeline=val_pipeline))

test_dataloader = val_dataloader

# Evaluation
val_evaluator = dict(
    ann_file=ann_file_val,
    label_file=label_file,
    exclude_file=None,
    num_classes=14)  # 14 ações de fábrica

test_evaluator = val_evaluator

# Training settings - reduzir epochs para teste
train_cfg = dict(max_epochs=10, val_begin=1, val_interval=1)

# Log a cada 1 iteração para acompanhamento em tempo real
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=1),
    timer=dict(type='IterTimerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, save_best='auto'),
    sampler_seed=dict(type='DistSamplerSeedHook'))

# Fine-tuning: carregar pesos pré-treinados do SlowOnly R101 no AVA
# O modelo aprenderá suas 14 classes mantendo conhecimento do AVA como base
load_from = 'https://download.openmmlab.com/mmaction/v1.0/detection/slowonly/slowonly_kinetics400-pretrained-r101_8xb16-8x8x1-20e_ava21-rgb/slowonly_kinetics400-pretrained-r101_8xb16-8x8x1-20e_ava21-rgb_20220906-43f16877.pth'
