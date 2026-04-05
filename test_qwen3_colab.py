import os
# 修复版本兼容性并执行测评脚本 (针对 Colab 环境适配)
os.environ["DISABLE_VERSION_CHECK"] = "1"

import transformers.image_utils
import huggingface_hub

# 如果 huggingface_hub 仍然没有 is_offline_mode，手动打补丁
if not hasattr(huggingface_hub, 'is_offline_mode'):
    from huggingface_hub.constants import HF_HUB_OFFLINE
    huggingface_hub.is_offline_mode = lambda: HF_HUB_OFFLINE

# 为兼容 LLaMA-Factory，动态修补 make_flat_list_of_images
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

# 针对 Colab 环境中的 Drive 挂载路径
BASE_PATH = "/content/drive/MyDrive/ExpLLM-TMM-master"

def run_qwen3_predict_official():
    args = {
        "stage": "sft",
        "do_predict": True,
        "overwrite_cache": True,     # 强制重写缓存，防止卡死
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "adapter_name_or_path": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/train_qwen3_val",
        "preprocessing_num_workers": 1,
        "template": "qwen3_vl_nothink",
        "flash_attn": "auto",
        "dataset_dir": f"{BASE_PATH}/data_list/anno_json",
        "eval_dataset": "rafdb_qwen3_cot_val",
        "cutoff_len": 2048,
        "max_samples": 100000,
        "per_device_eval_batch_size": 32,
        "predict_with_generate": True,
        "max_new_tokens": 1024,      # 仅保留长度到 1024 保证话能说完
        "do_sample": False,           # ── 严格按原样设为 False
        "output_dir": f"{BASE_PATH}/saves/Qwen3-VL-2B-Instruct/lora/predict_qwen3_val",
        "bf16": True,
        "trust_remote_code": True,
    }

    print(">>> 启动 Qwen3-VL-2B 官方测评流程 (严格还原原始参数，适配 Colab)...")
    run_exp(args)

if __name__ == "__main__":
    run_qwen3_predict_official()
