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
# 导入对话模版逻辑，由于是表情识别任务，这里主要使用 conv_face_task
from datasets.convsersation import conv_face_task 
from dataclasses import dataclass
import re
from datasets.constants import FaceTaskDescription, FaceTaskQuestion, TASK_NAME

def disable_torch_init():
    """
    禁用冗余的 Torch 默认初始化，以加快大型模型（如 Vicuna）的加载速度。
    """
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

# 图像标记定义
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
PREFIX_IMAGE = "Image: "

@dataclass
class DataCollatorForSupervisedDataset(object):
    """
    验证集的数据整理器：负责将 Dataset 中的原始数据包装成模型可理解的 Prompt 格式。
    """
    def __init__(self, image_token_len, conv_format):
        self.image_token_len = image_token_len # 图像占位符的长度 (如 576)
        self.conv_format = conv_format

    def __call__(self, instances):
        """
        核心逻辑：为验证集中的每一个样本构建对话 Pormpt。
        """
        batch_prompts = []
        batch_images = []
        batch_has_images = []
        result_dicts = []

        for i, line in enumerate(instances):
            images = line['image'].unsqueeze(0)
            label = line['label']
            offset = line['offset']
            # 这里是该脚本的核心：只测试 'description' 任务（即思维链 CoT 描述）
            qtypes = ['description'] 
            for qtype in qtypes:
                if label[qtype] is None:
                    continue

                result_dict = {}
                conv = conv_face_task.copy()
                task_name = TASK_NAME[qtype]
                
                # 构建两个阶段的对话：
                # 第一阶段：先给模型提供一个已知的表情标签（为了后续生成对应的描述）
                conv.append_message(conv.roles[0], FaceTaskDescription["emo_estim"])
                conv.append_message(conv.roles[1], FaceTaskQuestion["emo_estim"])
                conv.append_message(conv.roles[2], label['emo']) 
                
                # 第二阶段：要求模型针对上述表情给出详细的细节分析描述
                conv.append_message(conv.roles[0], FaceTaskDescription[task_name])
                conv.append_message(conv.roles[1], FaceTaskQuestion[task_name])
                # ASSISTANT 的回答设为空，等待模型生成
                conv.append_message(conv.roles[2], None)

                # 获取完整的 Prompt 字符串
                text_inputs = conv.get_prompt()
                
                # 将图像占位符插在系统指令之后，任务说明之前
                text_parts = text_inputs.split("\nTASK: ") 
                assert len(text_parts) == 2, "text_parts should be 2"
                text_inputs = text_parts[0] + "\n" + PREFIX_IMAGE + self.image_token_len * DEFAULT_IMAGE_PATCH_TOKEN + "\nTASK: " + text_parts[1]
                
                has_images = True

                # 保存元数据，用于后续指标对比
                result_dict['task'] = task_name 
                result_dict['gt'] = label[qtype] # 真实的描述内容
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
    实际执行推理的工作函数，支持分布式并行推理。
    """
    crop_size = model.config.crop_size
    image_token_len = model.config.num_patches

    # 获取当前显卡的 Rank 编号
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    # 根据显卡数量对数据集进行分片，每个 Rank 只处理一部分图片
    indices = list(range(rank, len(dataset), world_size))
    print("==>" + " Worker {} Started, responsible for {} images".format(rank, len(indices)))

    sub_dataset = torch.utils.data.Subset(dataset, indices)
    batch_size = 8 
    # 初始化 DataLoader
    data_loader = DataLoader(sub_dataset, batch_size=batch_size, shuffle=False, num_workers=4, 
                             collate_fn=DataCollatorForSupervisedDataset(image_token_len, args.conv_format))

    all_preds = []
    # 开始循环推理
    for result_dicts, batch_prompts, batch_images, batch_has_images in tqdm(data_loader):

        # 对 Prompt 进行 Tokenize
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

        # 调用模型的 generate 方法生成文本描述
        with torch.inference_mode():
            output_dict = model.generate(
                input_ids,
                images=batch_images,
                has_images=batch_has_images,
                attention_mask=attention_mask,
                do_sample=False,        # 使用 Greedy Search，保证结果可复现
                max_new_tokens=800,     # 限制生成长度，描述任务通常较长
                output_scores=True,
                return_dict_in_generate=True
            )
            output_ids = output_dict['sequences']

        # 将生成的 Token ID 转换回文字
        outputs = []
        for input_id, output_id in zip(input_ids, output_ids):
            input_token_len = input_id.shape[0]
            # 仅截取模型新生成的文字部分（跳过输入的 Prompt 部分）
            output = tokenizer.batch_decode(output_id[input_token_len:].unsqueeze(0), skip_special_tokens=True)[0]
            output = output.strip()
            outputs.append(output)
        
        # 汇总当前 Batch 的预测结果
        for pred, gt in zip(outputs, result_dicts):
            pred_gt = gt.copy()
            pred_gt.update({'pred': pred})
            all_preds.append(pred_gt)
    
    # 1. 保存当前显卡处理的小结果文件 (result_rank.json)
    sub_result_dir = os.path.join(output_dir,"sub_results")
    if not os.path.exists(sub_result_dir):
        os.makedirs(sub_result_dir, exist_ok=True)
    with open(os.path.join(sub_result_dir, f'result_{rank}.json'), 'w') as f:
        json.dump(all_preds, f)

    print("==>" + " Worker {} Finished".format(rank))
    # 等待所有显卡全部处理完毕
    torch.distributed.barrier()

    # 2. Rank 0 负责将所有显卡的小结果汇总成一个大 JSON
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
        
        # 保存最终汇总结果
        with open(os.path.join(output_dir, 'result_all.json'), 'w') as f:
            json.dump(all_preds, f, indent=4)

def eval_model(args):
    """
    初始化分布式环境并启动推理
    """
    # 初始化分布式通信后端 (Linux 通常用 NCCL)
    torch.distributed.init_process_group(backend='nccl')
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    print('Init process group: world_size: {}, rank: {}'.format(world_size, rank))
    torch.cuda.set_device(rank)

    disable_torch_init()
    model_name = os.path.expanduser(args.model_name)
    # 验证推理通常将补齐放在左侧 (padding_side='left')
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, padding_side='left')

    # 加载模型并转换为混合精度 bfloat16
    model = LocLLMModel.from_pretrained(model_name, use_cache=True)
    for name, param in model.model.named_parameters():
        if "lora_" not in name:
            param.data = param.data.bfloat16()
    model.lm_head.to(torch.bfloat16)
    model = model.cuda()

    # 初始化测试数据集
    dataset = FACETASKDataset(tokenizer=None,
                        data_path=os.path.join(args.question_file),
                        multimodal_cfg=dict(
                            image_size=224,
                            crop_size=224,
                            conv_format=args.conv_format),
                            is_train=False)

    # 进入推理工作流
    worker(model, tokenizer, dataset, args, args.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 命令行参数：模型路径、测试列表路径、推理结果保存路径等
    parser.add_argument("--model-name", type=str, default="checkpoints/ckpts/facetask_pretrain_on_ALL_data")
    parser.add_argument("--question-file", type=str, default="datasets/tools/training_list/test_facedetect.txt")
    parser.add_argument("--conv-format", type=str, default="facetask")
    parser.add_argument("--output-dir", type=str, default="checkpoints/ckpts/facetask_pretrain_on_ALL_data/eval")
    args = parser.parse_args()

    eval_model(args)
