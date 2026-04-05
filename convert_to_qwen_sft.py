import json
import os

def convert_data(input_file, output_file, id_prefix):
    if not os.path.exists(input_file):
        print(f"跳过：文件 {input_file} 不存在。")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    new_data = []
    image_dir_prefix = "RAF-DB/basic/Image/aligned/"

    for i, item in enumerate(data):
        file_name = item["file_name"]
        emotion = item["emo"]
        description = item["description"]
        
        # 统一路径格式
        image_path = os.path.join(image_dir_prefix, file_name).replace("\\", "/")
        
        # 构造符合 qwen3_vl_nothink 模版的回复：描述 + 结论（不含 <think> 标签）
        gpt_response = f"{description}\n\nConclusion: {emotion}."
        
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
    tasks = [
        {
            "input": "data_list/anno_json/rafdb_emo_au_train_mini_description.json",
            "output": "data_list/anno_json/rafdb_qwen_cot_train_sft.json",
            "prefix": "rafdb_cot_train"
        },
        {
            "input": "data_list/anno_json/rafdb_emo_au_val_mini_description.json",
            "output": "data_list/anno_json/rafdb_qwen_cot_val_sft.json",
            "prefix": "rafdb_cot_val"
        }
    ]

    for t in tasks:
        convert_data(t["input"], t["output"], t["prefix"])
