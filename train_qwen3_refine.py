import os
from llamafactory.train.tuner import run_exp

def run_qwen3_label_refine():
    # 路径配置
    BASE_PATH = "/content/drive/MyDrive/ExpLLM-TMM-master"
    
    # 【像素级还原】docx 里的全部参数 (Epoch 按你说的设为 10)
    args = {
        "stage": "sft",
        "do_train": True,
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "preprocessing_num_workers": 1,
        "finetuning_type": "lora",
        "template": "qwen3_vl_nothink",
        "flash_attn": "auto",
        "dataset_dir": f"{BASE_PATH}/data_list/anno_json",
        "dataset": "rafdb_qwen3_label",         # 对应已注册标签训练集
        "eval_dataset": "rafdb_qwen3_label_val", # 对应已注册标签验证集
        "cutoff_len": 2048,
        "learning_rate": 3e-4,
        "num_train_epochs": 10.0,            # 👈 仅此一项按你要求改为 10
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
        "output_dir": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/train_qwen3_label",
        "bf16": True,
        "plot_loss": True,
        "trust_remote_code": True,
        "ddp_timeout": 180000000,
        "include_num_input_tokens_seen": True, # docx 里有
        "optim": "adamw_torch",                # docx 里有
        "lora_rank": 64,                       # docx 里有
        "lora_alpha": 128,                     # docx 里有
        "lora_dropout": 0.05,                  # docx 里有
        "lora_target": "all",                  # docx 里有
        "image_max_pixels": 1048576,           # docx 里有
        "image_min_pixels": 1024,              # docx 里有
        "video_max_pixels": 65536,             # docx 里有
        "video_min_pixels": 256,               # docx 里有
        "resume_from_checkpoint": True,        # --- 断点续传核心参数 ---
    }

    # 自动检测是否需要从 Checkpoint 恢复
    output_dir = args["output_dir"]
    if os.path.exists(output_dir) and any("checkpoint-" in d for d in os.listdir(output_dir)):
        print(f">>> 检测到已有 Checkpoint，正在从上次进度【续传】...")
    else:
        print(">>> 未检测到历史备份，正在启动【全新训练】...")

    print(">>> 启动 Qwen3-VL-2B 标签精准度强化训练 (100% docx 参数对齐版)...")
    run_exp(args)

if __name__ == "__main__":
    run_qwen3_label_refine()
