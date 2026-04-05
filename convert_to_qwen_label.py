import json
import os

def convert_data(input_file, output_file, id_prefix):
    if not os.path.exists(input_file):
        print(f"跳过：文件 {input_file} 不存在。")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    new_data = []
    # 保持与 sft.py 一致的路径前缀逻辑
    image_dir_prefix = "RAF-DB/basic/Image/aligned/"

    for i, item in enumerate(data):
        file_name = item["file_name"]
        emotion = item["emo"]
        
        # 统一图片路径
        image_path = os.path.join(image_dir_prefix, file_name).replace("\\", "/")
        
        # 构造符合 qwen3_vl_nothink 模版的回复：仅标签（对齐 docx 参数）
        gpt_response = f"Conclusion: {emotion}."
        
        new_item = {
            "id": f"{id_prefix}_{i:05d}",
            "images": [image_path],
            "conversations": [
                {
                    "from": "human",
                    "value": "<image>\nAnalyze the facial expressions in the image and provide the final emotion label."
                },
                {
                    "from": "gpt",
                    "value": gpt_response
                }
            ]
        }
        new_data.append(new_item)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(new_data, f, indent=2, ensure_ascii=False)
    
    print(f"转换成功：{len(new_data)} 条数据 -> {output_file}")

if __name__ == "__main__":
    # 任务列表：将原始 rafdb json 转换为 qwen 标签版 sft 格式
    tasks = [
        {
            "input": "data_list/anno_json/rafdb_train.json",
            "output": "data_list/anno_json/rafdb_qwen_label_train_sft.json",
            "prefix": "rafdb_label_train"
        },
        {
            "input": "data_list/anno_json/rafdb_valid.json",
            "output": "data_list/anno_json/rafdb_qwen_label_val_sft.json",
            "prefix": "rafdb_label_val"
        }
    ]

    for t in tasks:
        convert_data(t["input"], t["output"], t["prefix"])
