import os
import json
import argparse
import sys
# 将当前目录添加到系统路径，确保可以导入 datasets
sys.path.append('.')
from datasets.constants import TASK_NAME

def get_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser()
    # 结果 JSON 所在的目录偏移路径
    parser.add_argument("--eval_dir", type=str, default="checkpoints/ckpts/RAF_DB/eval")
    return parser.parse_args()

def main():
    """
    评估主逻辑：读取推理结果并计算指标
    """
    args = get_args()
    # 默认推理结果文件名为 result_all.json
    json_path = os.path.join(args.eval_dir, "result_all.json")
    
    # 加载推理结果 (List of Dict)
    with open(json_path, "r") as f:
        results = json.load(f)
    
    # 根据任务库定义初始化任务容器
    tasks = dict()
    for k,v in TASK_NAME.items():
        tasks.update({v:[]})

    # 将推理结果按任务类型归类
    for res in results:
        task_type = res["task"]
        tasks[task_type].append(res)

    # 遍历每个任务，计算具体的评价指标
    for k,v in tasks.items():
        # 如果该任务下没有数据，则跳过
        if len(v) == 0:
            continue
            
        print(f"Task: {k}, Total: {len(v)}")

        # 处理表情估计任务 (Emotion Estimation)
        if k == "emo_estim":
            acc = 0       # 正确计数
            dismatch = 0  # 异常预测计数（预测出了未定义的单词）
            
            # RAF-DB 标准的 8 类表情标签
            emo_id_list = ["Neutral", "Happiness", "Sadness", "Surprise", "Fear", "Disgust", "Anger", "Contempt"]
            # 建立标签到数字索引的映射，方便比对
            emo_id_dict = {emo_id_list[i]:i for i in range(len(emo_id_list))}
            
            for res in v:
                # 检查模型的预测结果是否在预定义的 8 类标签中
                if res["pred"] not in emo_id_list:
                    dismatch += 1 
                    continue

                # 获取真实标签和预测标签对应的索引
                gt_number = emo_id_dict[res["gt"]]
                pred_number = emo_id_dict[res["pred"]]
                
                # 如果索引一致，则判定为正确
                if gt_number == pred_number:
                    acc += 1

            # 计算准确率 Accuracy
            if len(v) > 0:
                acc = acc / len(v)
            
            print(f"Exp dismatch number: {dismatch} \nExp Accuracy: {acc}")        

if __name__ == "__main__":
    main()