# Copyright (c) OpenMMLab. All rights reserved.
import torch

from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    CLIPImageProcessor,
    CLIPVisionModel,
    CLIPTextModel,
    CLIPTokenizer
)

from mmengine.config import read_base
from mmengine.dataset import DefaultSampler
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from mmengine.hooks import (
    CheckpointHook,
    DistSamplerSeedHook,
    IterTimerHook,
    LoggerHook,
    ParamSchedulerHook,
)

from xtuner.dataset import ConcatDataset
from xtuner.dataset.map_fns import llava_map_fn, template_map_fn_factory
from xtuner.dataset.samplers import LengthGroupedSampler
from xtuner.engine.hooks import DatasetInfoHook
from xtuner.utils import PROMPT_TEMPLATE

from peft import EvoAlignConfig

from gcltuner.dataset.llava import LLaVADataset
from gcltuner.dataset import mm_collate_fn, UcitBaseEvalDataset, UcitCaptionEvalDataset
from gcltuner.engine.runner.loops import TrainLoop, TestLoop

from gcltuner.engine.hooks import ContinualLearningHook
from projects.evoalign.model.llava import EvoAlignLLaVAModel

with read_base():
    from .....gcltuner.data import (
        clip_vit_large_p14_336, vicuna_v15_7b, data_root_ucit,
        data_root_ucit_offline, image_folder_ucit
    )

# Resolve sibling checkpoints relative to this server's Vicuna directory.
hf_root = vicuna_v15_7b.rsplit("/", 1)[0]
llava_v15_7b = hf_root + "/llava-v1.5-7b-xtuner"
llava_v15_7b_projector = llava_v15_7b + "/mm_projector_xtuner_type.pth"
vicuna_v15_7b_llava_pretrain_projector = (
    hf_root + "/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5/mm_projector_xtuner.pt"
)

task_orders = []
router = dict(
    feature_dir="~/mydata/features/ucit_clip_vit_large_patch14_336",
    feature_type="both",  # both / vision / text
    text_feature="pooled",  # pooled / first
    feature_batch_size=16,
    clusters=10,
    batch_size=512,
    epochs=100,
    lr=0.001,
    weight_decay=0.001,
)

llm_name_or_path = vicuna_v15_7b
visual_encoder_name_or_path = clip_vit_large_p14_336
# Specify the pretrained pth
pretrained_pth = vicuna_v15_7b_llava_pretrain_projector

# Data
data_root = data_root_ucit
data_root_offline = data_root_ucit_offline
image_folder = image_folder_ucit
prompt_template = PROMPT_TEMPLATE.vicuna
# max_length = int(2048 - (336 / 14) ** 2)
max_length = 2048
SYSTEM = ""
sample_ratio = 1

# Scheduler & Optimizer
batch_size = 8  # per_device
accumulative_counts = 1
dataloader_num_workers = 4
max_epochs = 1
optim_type = AdamW
lr = 2e-4
betas = (0.9, 0.999)
weight_decay = 0
max_norm = 1  # grad clip
warmup_ratio = 0.03

# Save
save_steps = 1000
save_total_limit = 2  # Maximum checkpoints to keep (-1 means unlimited)

#######################################################################
#            PART 2  Model & Tokenizer & Image Processor              #
#######################################################################
tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=llm_name_or_path,
    trust_remote_code=True,
    padding_side="right",
)

image_processor = dict(
    type=CLIPImageProcessor.from_pretrained,
    pretrained_model_name_or_path=visual_encoder_name_or_path,
    trust_remote_code=True,
)

model = dict(
    type=EvoAlignLLaVAModel,
    freeze_llm=True,
    freeze_visual_encoder=True,
    pretrained_pth=pretrained_pth,
    llm=dict(
        type=AutoModelForCausalLM.from_pretrained,
        pretrained_model_name_or_path=llm_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    ),
    llm_lora=dict(
        type=EvoAlignConfig,
        expert_num=6,
        r=96,
        lora_alpha=192,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    ),
    visual_encoder=dict(
        type=CLIPVisionModel.from_pretrained,
        pretrained_model_name_or_path=visual_encoder_name_or_path,
    ),
    text_encoder=dict(
        type=CLIPTextModel.from_pretrained,
        pretrained_model_name_or_path=visual_encoder_name_or_path,
    ),
    text_tokenizer=dict(
        type=CLIPTokenizer.from_pretrained,
        pretrained_model_name_or_path=visual_encoder_name_or_path,
    ),
    stage=0,
    feature_type=router["feature_type"],
    text_feature=router["text_feature"],
    layers=[3, 8, 23],
    top_k=3,
    temperature_v=0.001,
    temperature_l=0.001,
    router_path=None,
    previous_path=None,
)

#######################################################################
#                      PART 3  Dataset & Dataloader                   #
#######################################################################
train_dataset = [
    dict(
        type=LLaVADataset,
        data_path=data_root+"ImageNet-R/train.json",
        offline_processed_text_folder=data_root_offline+"ImageNet-R",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    ),
    dict(
        type=LLaVADataset,
        data_path=data_root+"ArxivQA/train_4w.json",
        offline_processed_text_folder=data_root_offline+"ArxivQA",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    ),
    dict(
        type=LLaVADataset,
        data_path=data_root+"VizWiz/train.json",
        offline_processed_text_folder=data_root_offline+"VizWiz",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    ),
    dict(
        type=LLaVADataset,
        data_path=data_root+"IconQA/train.json",
        offline_processed_text_folder=data_root_offline+"IconQA",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    ),
    dict(
        type=LLaVADataset,
        data_path=data_root+"CLEVR-Math/train_4w.json",
        offline_processed_text_folder=data_root_offline+"CLEVR-Math",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    ),
    dict(
        type=LLaVADataset,
        data_path=data_root+"Flickr30k/train_brief_4w.json",
        offline_processed_text_folder=data_root_offline+"Flickr30k",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        dataset_map_fn=llava_map_fn,
        template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
        max_length=max_length,
        pad_image_to_square=True
    )
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    pin_memory=True,
    dataset=dict(type=ConcatDataset, datasets=train_dataset),
    sampler=dict(
        type=LengthGroupedSampler,
        length_property="modality_length",
        per_device_batch_size=batch_size * accumulative_counts,
    ),
    collate_fn=dict(type=mm_collate_fn, extra_collate_keys=['text']),
)

test_dataset = [
    dict(
        type=UcitBaseEvalDataset,
        metainfo=dict(name='ImageNet-R'),
        data_path=data_root+"ImageNet-R/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    ),
    dict(
        type=UcitBaseEvalDataset,
        metainfo=dict(name='ArxivQA'),
        data_path=data_root+"ArxivQA/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    ),
    dict(
        type=UcitCaptionEvalDataset,
        metainfo=dict(name='VizWiz', coco_anno_file=data_root+'VizWiz/val_coco_type_3000.json'),
        data_path=data_root+"VizWiz/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    ),
    dict(
        type=UcitBaseEvalDataset,
        metainfo=dict(name='IconQA'),
        data_path=data_root+"IconQA/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    ),
    dict(
        type=UcitBaseEvalDataset,
        metainfo=dict(name='CLEVR-Math'),
        data_path=data_root+"CLEVR-Math/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    ),
    dict(
        type=UcitCaptionEvalDataset,
        metainfo=dict(name='Flickr30k', coco_anno_file=data_root+'Flickr30k/val_coco_type_3000.json'),
        data_path=data_root+"Flickr30k/test_3000.json",
        image_folder=image_folder,
        tokenizer=tokenizer,
        image_processor=image_processor,
        system=SYSTEM,
        prompt_template=prompt_template,
        max_length=max_length,
        pad_image_to_square=True,
    )
]

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    drop_last=False,
    sampler=dict(type=DefaultSampler, shuffle=False),
    dataset=dict(type=ConcatDataset, datasets=test_dataset),
    collate_fn=dict(type=mm_collate_fn, extra_collate_keys=['index', 'text'])
)

test_evaluator = dict()
test_cfg = dict(type=TestLoop, select_metric='first')


#######################################################################
#                    PART 4  Scheduler & Optimizer                    #
#######################################################################
# optimizer
optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale="dynamic",
    dtype="float16",
    paramwise_cfg=dict(
        bypass_duplicate=True,
        custom_keys={
            'projector.model': dict(lr_mult=0.1),
            # 'projector.mm_projectors.': dict(lr_mult=0.1)
        },
    )
)

# learning policy
# More information: https://github.com/open-mmlab/mmengine/blob/main/docs/en/tutorials/param_scheduler.md  # noqa: E501
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=warmup_ratio * max_epochs,
        convert_to_iter_based=True,
    ),
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=warmup_ratio * max_epochs,
        end=max_epochs,
        convert_to_iter_based=True,
    ),
]

# train, val, test setting
train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

#######################################################################
#                           PART 5  Runtime                           #
#######################################################################
# Log the dialogue periodically during the training process, optional
custom_hooks = [
    dict(type=ContinualLearningHook),
    dict(type=DatasetInfoHook, tokenizer=tokenizer)
]

# configure default hooks
default_hooks = dict(
    # record the time of every iteration.
    timer=dict(type=IterTimerHook),
    # print log every 10 iterations.
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
    # enable the parameter scheduler.
    param_scheduler=dict(type=ParamSchedulerHook),
    # save checkpoint per `save_steps`.
    checkpoint=dict(
        type=CheckpointHook,
        by_epoch=False,
        interval=save_steps,
        max_keep_ckpts=save_total_limit,
    ),
    # set sampler seed in distributed evrionment.
    sampler_seed=dict(type=DistSamplerSeedHook),
)

# configure environment
env_cfg = dict(
    # whether to enable cudnn benchmark
    cudnn_benchmark=False,
    # set multi process parameters
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    # set distributed parameters
    dist_cfg=dict(backend="nccl"),
)

from mmengine.visualization import Visualizer
from swanlab.integration.mmengine import SwanlabVisBackend
visualizer = dict(
    type=Visualizer,
    vis_backends=[dict(type=SwanlabVisBackend, init_kwargs=dict(project="gcltuner"))],
)

# set log level
log_level = "INFO"

# load from which checkpoint
load_from = None

# whether to resume training from the loaded checkpoint
resume = False

# Defaults to use random seed and disable `deterministic`
randomness = dict(seed=None, deterministic=False)

# set log processor
log_processor = dict(by_epoch=False)
