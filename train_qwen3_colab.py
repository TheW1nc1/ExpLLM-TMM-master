#训练脚本（使用rafdb_qwen_cot_train_sft.json）
#首次训练，"overwrite_cache": True,
import os
import json
from llamafactory.train.tuner import run_exp

# 将预处理后的数据集永久保存在 Google Drive
BASE_PATH = "/content/drive/MyDrive/ExpLLM-TMM-master"
os.environ["HF_DATASETS_CACHE"] = f"{BASE_PATH}/.cache/huggingface"

def run_qwen3_sft():
    # 路径对齐 Colab Drive，参数 100% 对齐 D 盘源文件
    args = {
        "stage": "sft",
        "do_train": True,
        "overwrite_cache": True,           # 第一次运行建议开启，确保生成全新的永久缓存
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "preprocessing_num_workers": 1,    # 使用单线程防止 Colab A100 环境死锁
        "finetuning_type": "lora",
        "template": "qwen3_vl_nothink",
        "flash_attn": "auto",
        "dataset_dir": f"{BASE_PATH}/data_list/anno_json",
        "dataset": "rafdb_qwen3_cot",
        "cutoff_len": 2048,
        "learning_rate": 3e-4,             # 对齐你的源文件
        "num_train_epochs": 5.0,           # 对齐你要求的 5
        "max_samples": 100000,
        "per_device_train_batch_size": 16, # 对齐你的源文件
        "gradient_accumulation_steps": 8,  # 对齐你的源文件
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "logging_steps": 5,
        "save_steps": 200,
        "warmup_ratio": 0.03,
        "packing": False,
        "enable_thinking": False,
        "report_to": "none",
        "output_dir": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/train_qwen3_val",
        "bf16": True,
        "plot_loss": True,
        "trust_remote_code": True,
        "ddp_timeout": 180000000,
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "lora_target": "all",
        "image_max_pixels": 1048576,
        "image_min_pixels": 1024,
    }

    print(">>> 启动 Qwen3-VL-2B-Instruct 专家思维链微调...")
    print(f">>> 预处理缓存目录: {os.environ['HF_DATASETS_CACHE']}")
    run_exp(args)

if __name__ == "__main__":
    run_qwen3_sft()
