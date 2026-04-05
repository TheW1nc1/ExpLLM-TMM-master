import json
import re
import os

def transform_json(input_path, output_path):
    print(f">>> Processing {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    transformed_count = 0
    for item in data:
        for conv in item.get("conversations", []):
            if conv.get("from") == "gpt":
                original_text = conv.get("value", "")
                
                # 匹配结尾的 Conclusion: Emotion.
                # 注意处理可能存在的换行符
                match = re.search(r"(Conclusion: \w+\.)$", original_text.strip())
                if match:
                    label = match.group(1)
                    # 移除原文本末尾的标签
                    body = original_text.strip()[:match.start()].strip()
                    # 构造“结论先行”的新文本
                    new_text = f"{label}\n\n{body}"
                    conv["value"] = new_text
                    transformed_count += 1
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f">>> Done! Transformed {transformed_count} samples. Saved to {output_path}")

BASE_DIR = r"d:\ExpLLM-TMM-master\data_list\anno_json"

# 转换训练集
transform_json(
    os.path.join(BASE_DIR, "rafdb_qwen_cot_train_sft.json"),
    os.path.join(BASE_DIR, "rafdb_qwen_labelfirst_train_sft.json")
)

# 转换验证集
transform_json(
    os.path.join(BASE_DIR, "rafdb_qwen_cot_val_sft.json"),
    os.path.join(BASE_DIR, "rafdb_qwen_labelfirst_val_sft.json")
)
