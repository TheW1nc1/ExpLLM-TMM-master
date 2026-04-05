# 【策略三：大容量版】结论先行 (Label-First CoT) 训练脚本
!pip install git+https://github.com/huggingface/transformers.git --upgrade
!pip install accelerate --upgrade
!pip install huggingface_hub --upgrade

import os
# 跳过 LLaMA-Factory 的 transformers 版本检查
os.environ["DISABLE_VERSION_CHECK"] = "1"

# 1. 必须在导入 transformers 之前打补丁
import huggingface_hub
try:
    from huggingface_hub import is_offline_mode
except ImportError:
    from huggingface_hub.constants import HF_HUB_OFFLINE
    huggingface_hub.is_offline_mode = lambda: HF_HUB_OFFLINE

import transformers.image_utils

# 2. 为兼容 LLaMA-Factory，动态修补 make_flat_list_of_images
if not hasattr(transformers.image_utils, "make_flat_list_of_images"):
    def make_flat_list_of_images(images):
        if isinstance(images, (list, tuple)):
            flat_images = []
            for img in images:
                flat_images.extend(make_flat_list_of_images(img))
            return flat_images
        return [images]
    transformers.image_utils.make_flat_list_of_images = make_flat_list_of_images

from llamafactory.train.tuner import run_exp

BASE_PATH = "/content/drive/MyDrive/ExpLLM-TMM-master"

def run_qwen3_train_labelfirst_rank128():
    args = {
        "stage": "sft",
        "do_train": True,
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "preprocessing_num_workers": 1,
        "finetuning_type": "lora",
        "template": "qwen3_vl_nothink",
        "flash_attn": "auto",
        "dataset_dir": f"{BASE_PATH}/data_list/anno_json",
        "dataset": "rafdb_qwen3_labelfirst",
        "cutoff_len": 2048,
        "learning_rate": 3e-4,
        "num_train_epochs": 20.0,
        "max_samples": 100000,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 8,
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "logging_steps": 5,
        "save_steps": 200,
        "warmup_ratio": 0.03,
        "packing": False,
        "enable_thinking": False,
        "report_to": "none",
        # 【修改1】指向新的保存目录，隔离实验结果
        "output_dir": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/train_qwen3_labelfirst_rank128",
        "bf16": True,
        "trust_remote_code": True,
        "ddp_timeout": 180000000,
        
        # LoRA 配置
        # 【修改2】增加 Rank 到 128，提升多任务存储能力
        "lora_rank": 128,
        # 【修改3】Alpha 同步翻翻到 256，保持训练步长稳定
        "lora_alpha": 256,
        "lora_dropout": 0.05,
        "lora_target": "all",
        
        "image_max_pixels": 1048576,
        "image_min_pixels": 1024,
    }

    print(">>> 启动 Qwen3-VL-2B [大容量版 Rank 128] 结论先行精度冲刺...")
    run_exp(args)

if __name__ == "__main__":
    run_qwen3_train_labelfirst_rank128()
