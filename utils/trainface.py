import os
import copy
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence
import random

import torch

import transformers

from models import LocLLMModel
from datasets import FACETASKDataset
from utils.llavasimple_trainer import LLaVASimpleTrainer

from PIL import Image
import torch.nn as nn
import io

# 训练中的忽略索引，计算 Loss 时会跳过这个索引
IGNORE_INDEX = -100
# 定义默认的特殊 Token 占位符
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
# FIXME: seems wrong?
# DEFAULT_BOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


def disabled_train(self, mode=True):
    """
    覆盖 model.train 方法，确保模型（如 ViT）在训练过程中始终保持 eval 模式，不更新 BatchNorm 等统计量。
    """
    return self


@dataclass
class ModelArguments:
    """
    模型相关参数配置
    """
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m") # LLM 基座路径
    ft_model_name_or_path: Optional[str] = field(default=None)             # 微调后的 Checkpoint 路径
    llama_path: Optional[str] = field(default="")                         # LLM 权重路径（如果与 model_name 不同）
    dino_path: Optional[str] = field(default=None)                         # DinoV2 权重路径
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)           # 预训练的多模态投影层权重路径
    tune_mm_mlp_adapter: bool = field(default=True)                       # 是否训练投影层
    freeze_vit: bool = field(default=True)                                # 是否冻结视觉编码器 (ViT)
    freeze_llm: bool = field(default=True)                                # 是否冻结语言模型 (LLM)
    save_mm_projector: bool = field(default=False)                        # 是否单独保存投影层权重

@dataclass
class DataArguments:
    """
    数据集相关参数配置
    """
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."}) # 训练列表文件路径 (txt)
    image_token_len: int = 0                                                # 图像 Token 的长度
    image_size: int = field(default=224)                                    # 输入图像尺寸
    crop_size: int = field(default=224)                                     # 裁剪尺寸
    data_augmentation: bool = field(default=False)                          # 是否开启数据增强
    conv_format: str = field(default="keypoint")                            # 对话模版格式
    question_index: int = field(default=-1) # 1 for first box + random other, 0 for only box, 2 for random all

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    """
    HuggingFace 训练相关参数扩展
    """
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")                              # 优化器
    remove_unused_columns: bool = field(default=False)
    force_fsdp: bool = field(default=False)
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )

@dataclass
class LoRAArguments:
    """
    LoRA 微调参数配置
    """
    lora_vision_r: int = field(default=8)           # 视觉部分 LoRA 秩
    lora_vision_alpha: float = field(default=16)    # 视觉部分 LoRA Alpha
    lora_vision_dropout: float = field(default=0.05)# 视觉部分 LoRA Dropout
    lora_vision_enable: bool = field(default=False) # 是否开启视觉 LoRA
    lora_llm_r: int = field(default=8)              # LLM 部分 LoRA 秩
    lora_llm_alpha: float = field(default=16)       # LLM 部分 LoRA Alpha
    lora_llm_dropout: float = field(default=0.05)   # LLM 部分 LoRA Dropout
    lora_llm_enable: bool = field(default=False)    # 是否开启 LLM LoRA


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """
    安全保存模型权重，将显存中的权重转移到 CPU 并保存。
    """
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa

@dataclass
class DataCollatorForSupervisedDataset(object):
    """
    数据整理器：将多个样本打包成一个 Batch，并进行 Padding 补齐。
    """

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # 提取 input_ids 和 labels
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        
        # 对文本序列进行补齐，使其长度一致
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        
        # 对标签进行补齐，忽略位填充 IGNORE_INDEX
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        # 如果样本中有图像，则堆叠图像张量
        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]
            assert all(x is not None and x.shape == images[0].shape for x in images)
            batch['images'] = torch.stack(images)

        # 记录样本是否包含图像
        assert 'has_image' in instances[0].keys()
        has_images = [instance['has_image'] for instance in instances]
        batch['has_images'] = has_images

        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                 data_args) -> Dict:
    """
    创建数据集模块：初始化 Dataset 和 DataCollator。
    """
    dataset_cls = FACETASKDataset
    train_dataset = dataset_cls(tokenizer=tokenizer,
                                data_path=data_args.data_path,
                                multimodal_cfg=dict(
                                    data_augmentation=data_args.data_augmentation,
                                    image_size=data_args.image_size,
                                    crop_size=data_args.crop_size,
                                    conv_format=data_args.conv_format,
                                    question_index=data_args.question_index,))
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def train():
    """
    训练主函数
    """
    # 1. 解析命令行参数
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, LoRAArguments))
    model_args, data_args, training_args, lora_args = parser.parse_args_into_dataclasses()

    # 2. 初始化模型
    if model_args.ft_model_name_or_path is not None and os.path.exists(model_args.ft_model_name_or_path):
        # 情况 A：从现有的 Checkpoint 或二阶段微调的基础模型加载
        ft_model_name = os.path.expanduser(model_args.ft_model_name_or_path)
        model = LocLLMModel.from_pretrained(ft_model_name, use_cache=True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(ft_model_name, use_fast=False, padding_side='right', model_max_length=training_args.model_max_length)
        
        # 将非 LoRA 参数转换为 bfloat16 以节省显存
        for name, param in model.model.named_parameters():
            if "lora_" not in name:
                param.data = param.data.bfloat16()
        model.lm_head.to(torch.bfloat16)
        # model.config.use_cache = False
        tokenizer.pad_token = tokenizer.unk_token
        # 初始化视觉相关的 Token（如 <im_patch>）
        model.initialize_vision_tokenizer(tokenizer=tokenizer)
        torch.cuda.empty_cache()

    else:
        # 情况 B：从原始权重（如 Vicuna-7B + DinoV2）开始训练
        model = LocLLMModel.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            llama_path=model_args.llama_path,
            dino_path=model_args.dino_path,
            lora_vision_r=lora_args.lora_vision_r,
            lora_vision_alpha=lora_args.lora_vision_alpha,
            lora_vision_dropout=lora_args.lora_vision_dropout,
            lora_vision_enable=lora_args.lora_vision_enable,
            lora_llm_enable=lora_args.lora_llm_enable,
            lora_llm_r=lora_args.lora_llm_r,
            lora_llm_alpha=lora_args.lora_llm_alpha,
            lora_llm_dropout=lora_args.lora_llm_dropout,
            crop_size=data_args.crop_size)
        
        # 加载预训练的多模态投影层 (Projector)
        if model_args.pretrain_mm_mlp_adapter is not None:
            print('Load pretrained mm_projector from: ', model_args.pretrain_mm_mlp_adapter)
            mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
            update_state = {} # TODO check if this is correct, seems name wrong
            update_state['weight'] = mm_projector_weights['model.mm_projector.weight']
            update_state['bias'] = mm_projector_weights['model.mm_projector.bias']
            model.mm_projector.load_state_dict(update_state, strict=True)

        model.config.use_cache = False

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

        tokenizer.pad_token = tokenizer.unk_token

        model.initialize_vision_tokenizer(tokenizer=tokenizer)

        # 各层转换为 bfloat16
        dtype = torch.bfloat16
        model.model.to(dtype)
        model.lm_head.to(dtype)


    # 3. 设置可训练参数
    # 默认锁定所有参数
    for param in model.parameters():
        param.requires_grad_(False)

    # 是否微调投影层
    if model_args.tune_mm_mlp_adapter:
        for p in model.mm_projector.parameters():
            p.requires_grad = True


    data_args.image_token_len = model.config.num_patches

    # 4. 加载数据模块
    data_module = make_supervised_data_module(tokenizer=tokenizer,
                                               data_args=data_args)

    # 处理视觉编码器 (ViT) 的可训练性 (LoRA)
    if not model_args.freeze_vit:
        assert model.config.lora_vision_enable
        for name, param in model.vision_model.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False
            else:
                param.data = param.data.float() # LoRA 参数通常用 float32
                param.requires_grad = True
    else:
        # 完全冻结 ViT 并在训练时保持 eval 模式
        model.vision_model.train = disabled_train
        model.vision_model.eval()

    # 处理 LLM 的可训练性 (LoRA)
    if not model_args.freeze_llm:
        assert model.config.lora_llm_enable
        for name, param in model.model.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False
            else:
                param.data = param.data.float()
                param.requires_grad = True

    # 打印最终参与训练的所有参数名（调试用）
    params_grad = [n for n, p in model.named_parameters() if p.requires_grad]
    print("******************\n\n\nparam_grad: {}".format(params_grad))
    # NOTE: enable grad on embedding for gradient checkpoint
    # for p in model.get_input_embeddings().parameters():
    #     p.requires_grad = True
    
    # 5. 初始化训练器
    trainer = LLaVASimpleTrainer(model=model,
                    tokenizer=tokenizer,
                    args=training_args,
                    **data_module)

    # 6. 开始训练
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        # 如果保存目录已有 checkpoint，则断点续训
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    # 7. 保存结果
    if model_args.save_mm_projector:
        torch.save(model.mm_projector.state_dict(), os.path.join(training_args.output_dir, "mm_projector.pth"))
    
    trainer.save_state()
    # 最终保存模型
    safe_save_model_for_hf_trainer(trainer=trainer,
                                    output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
_name__ == "__main__":
    train()