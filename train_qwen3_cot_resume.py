import os
from llamafactory.train.tuner import run_exp

def run_qwen3_cot_resume_15():
    # 路径配置
    BASE_PATH = "/content/drive/MyDrive/ExpLLM-TMM-master"
    
    # 环境变量设置
    os.environ["HF_DATASETS_CACHE"] = f"{BASE_PATH}/.cache/huggingface"

    # 【100% 对齐参数】从 5 轮断点续传，再追加 15 轮（总计 20 轮）
    args = {
        "stage": "sft",
        "do_train": True,
        "overwrite_cache": False,          # 沿用之前的缓存提升启动速度
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "preprocessing_num_workers": 1,
        "finetuning_type": "lora",
        "template": "qwen3_vl_nothink",
        "flash_attn": "auto",
        "dataset_dir": f"{BASE_PATH}/data_list/anno_json",
        
        # --- 维持使用 CoT 思维链数据集 ---
        "dataset": "rafdb_qwen3_cot", 
        
        "cutoff_len": 2048,
        "learning_rate": 3e-4,              # 保持原始学习率
        "num_train_epochs": 20.0,            # 👈 设为 20 (5+15)，脚本会自动计算剩下需跑的量
        "max_samples": 100000,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 8,
        "max_grad_norm": 1.0,
        "logging_steps": 5,
        "save_steps": 200,
        "warmup_ratio": 0.03,
        "packing": False,
        "enable_thinking": False,
        "report_to": "none",
        
        # --- 这里的路径必须指向您 checkpoint-480 所在的父目录 ---
        "output_dir": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/train_qwen3_val",
        
        "bf16": True,
        "plot_loss": True,
        "trust_remote_code": True,
        "ddp_timeout": 180000000,
        
        # --- docx 参数像素级对齐 ---
        "include_num_input_tokens_seen": True,
        "optim": "adamw_torch",
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "lora_target": "all",
        "image_max_pixels": 1048576,
        "image_min_pixels": 1024,
    
        
        # --- 【核心】断点续传机制 ---
        "resume_from_checkpoint": True, 
    }

    print(">>> 正在检索历史进度 (Checkpoint-480)...")
    print(">>> 启动后续 15 轮强化训练 (CoT 版本)...")
    run_exp(args)

if __name__ == "__main__":
    run_qwen3_cot_resume_15()
