import argparse
from transformers import AutoTokenizer, AutoConfig
import torch
import os
import json
from tqdm import tqdm
from transformers import StoppingCriteria
from torch.utils.data import DataLoader
import numpy as np
import torch.nn.functional as F
import pickle as pk
import time

import math
from models import LocLLMModel
from datasets import FACETASKDataset
# 导入对话模版
from datasets.convsersation import conv_face_task 
from dataclasses import dataclass
import re
from datasets.constants import FaceTaskDescription, FaceTaskQuestion, TASK_NAME

def disable_torch_init():
    """
    禁用冗余的 Torch 默认初始化，提高大模型加载速度。
    """
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

# 特殊标记定义
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
PREFIX_IMAGE = "Image: "

@dataclass
class DataCollatorForSupervisedDataset(object):
    """
    数据整理器：将验证集样本包装成单轮对话格式。
    """
    def __init__(self, image_token_len, conv_format):
        self.image_token_len = image_token_len
        self.conv_format = conv_format

    def __call__(self, instances):
        """
        核心逻辑：构建“图像 + 问题”的 Prompt 结构。
        """
        batch_prompts = []
        batch_images = []
        batch_has_images = []
        result_dicts = []

        for i, line in enumerate(instances):
            images = line['image'].unsqueeze(0)
            label = line['label']
            offset = line['offset']

            # 只处理 'emo' 类型，即纯表情分类任务
            qtypes = ['emo'] 
            for qtype in qtypes:
                if label[qtype] is None:
                    continue

                result_dict = {}
                conv = conv_face_task.copy()
                task_name = TASK_NAME[qtype]
                
                # 构建单轮对话：问分类问题，不提供参考答案
                conv.append_message(conv.roles[0], FaceTaskDescription[task_name])
                conv.append_message(conv.roles[1], FaceTaskQuestion[task_name])
                conv.append_message(conv.roles[2], None)

                # 将图像占位符插在 Prompt 中
                text_inputs = conv.get_prompt()
                text_parts = text_inputs.split("\nTASK: ") 
                assert len(text_parts) == 2, "text_parts should be 2"
                text_inputs = text_parts[0] + "\n" + PREFIX_IMAGE + self.image_token_len * DEFAULT_IMAGE_PATCH_TOKEN + "\nTASK: " + text_parts[1]
                
                has_images = True

                # 保存元信息用于结果统计
                result_dict['task'] = task_name 
                result_dict['gt'] = label[qtype] # 真实标签
                result_dict['offset'] = offset 
                result_dict['img_path'] = line['img_path']
                
                batch_prompts.append(text_inputs)
                batch_images.append(images)
                batch_has_images.append(has_images)
                result_dicts.append(result_dict)

        assert len(result_dicts) != 0 , "result_dicts should not be empty"
        return result_dicts, batch_prompts, batch_images, batch_has_images


@torch.no_grad()
def worker(model, tokenizer, dataset, args, output_dir):
    """
    分布式推理工作函数。
    """
    crop_size = model.config.crop_size
    image_token_len = model.config.num_patches

    # 获取当前 GPU 编号和总数
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    # 分片处理数据
    indices = list(range(rank, len(dataset), world_size))
    print("==>" + " Worker {} Started, responsible for {} images".format(rank, len(indices)))

    sub_dataset = torch.utils.data.Subset(dataset, indices)
    batch_size = 8 
    data_loader = DataLoader(sub_dataset, batch_size=batch_size, shuffle=False, num_workers=4, 
                             collate_fn=DataCollatorForSupervisedDataset(image_token_len, args.conv_format))

    all_preds = []
    for result_dicts, batch_prompts, batch_images, batch_has_images in tqdm(data_loader):

        tokenized_output = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        )
        batch_images = torch.cat(batch_images, dim=0).cuda() 

        input_ids = torch.as_tensor(tokenized_output.input_ids).cuda()
        attention_mask = torch.as_tensor(tokenized_output.attention_mask).cuda()

        # 模型生成
        with torch.inference_mode():
            output_dict = model.generate(
                input_ids,
                images=batch_images,
                has_images=batch_has_images,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=100, # 分类任务输出很短，设为 100 足够
                output_scores=True,
                return_dict_in_generate=True
            )
            output_ids = output_dict['sequences']

        # 批量解码生成的结果
        assert input_ids[0].equal(input_ids[-1]), "input_ids should be the same"
        input_id = input_ids[0]
        input_token_len = input_id.shape[0]
        
        # 截取新生成的文字部分并还原成单词
        outputs = tokenizer.batch_decode(output_ids[:,input_token_len:], skip_special_tokens=True)
        outputs = [output.strip() for output in outputs]

        for pred, gt in zip(outputs, result_dicts):
            pred_gt = gt.copy()
            pred_gt.update({'pred': pred})
            all_preds.append(pred_gt)
    
    # 结果分片保存
    sub_result_dir = os.path.join(output_dir,"sub_results")
    if not os.path.exists(sub_result_dir):
        os.makedirs(sub_result_dir, exist_ok=True)
    with open(os.path.join(sub_result_dir, f'result_{rank}.json'), 'w') as f:
        json.dump(all_preds, f)

    print("==>" + " Worker {} Finished".format(rank))
    torch.distributed.barrier()

    # 主显卡汇总所有结果
    if rank == 0:
        while True:
            ready = True
            for r in range(world_size):
                if not os.path.exists(os.path.join(sub_result_dir, f'result_{r}.json')):
                    ready = False
            if ready: 
                break
            else:
                time.sleep(20)
        time.sleep(20)
        all_preds = []
        for r in range(world_size):
            with open(os.path.join(sub_result_dir, f'result_{r}.json'), 'r') as fr:
                all_preds.extend(json.load(fr))
        with open(os.path.join(output_dir, 'result_all.json'), 'w') as f:
            json.dump(all_preds, f, indent=4)

def eval_model(args):
    """
    初始化环境并启动验证。
    """
    torch.distributed.init_process_group(backend='nccl')
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    print('Init process group: world_size: {}, rank: {}'.format(world_size, rank))
    torch.cuda.set_device(rank)

    disable_torch_init()
    model_name = os.path.expanduser(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, padding_side='left')

    model = LocLLMModel.from_pretrained(model_name, use_cache=True)
    for name, param in model.model.named_parameters():
        if "lora_" not in name:
            param.data = param.data.bfloat16()
    model.lm_head.to(torch.bfloat16)
    model = model.cuda()

    # 加载数据集
    dataset = FACETASKDataset(tokenizer=None,
                        data_path=os.path.join(args.question_file),
                        multimodal_cfg=dict(
                            image_size=224,
                            crop_size=224,
                            conv_format=args.conv_format),
                            is_train=False)

    worker(model, tokenizer, dataset, args, args.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="checkpoints/ckpts/facetask_pretrain_on_ALL_data")
    parser.add_argument("--question-file", type=str, default="datasets/tools/training_list/test_facedetect.txt")
    parser.add_argument("--conv-format", type=str, default="facetask")
    parser.add_argument("--output-dir", type=str, default="checkpoints/ckpts/facetask_pretrain_on_ALL_data/eval")
    args = parser.parse_args()

    eval_model(args)
