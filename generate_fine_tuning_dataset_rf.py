import csv
import json
import random
from collections import Counter, defaultdict

# Extract the prompt from tishici.txt
prompt = """请执行以下任务：
1. **分析输入图片**：这是一张即时战略游戏画面。识别并理解画面中的所有动态元素，尤其是玩家控制的角色和其周围环境。
2. **预测轨迹**：根据你对游戏画面的理解，预测玩家控制的角色在接下来1秒内可能执行的移动路径。
3. **生成输出**：你的输出必须是清晰、简洁的文本，准确描述预测的运动轨迹。避免任何多余的解释或对话。
4. **输出格式**：输出应直接为预测的轨迹描述文本。

请直接输出最终的预测结果:"""

def analyze_and_balance_dataset():
    """
    分析并平衡数据集
    """
    # Read the training data from train.csv
    with open('train.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        training_data = list(reader)
    
    # 统计动作分布
    actions = [row['action'] for row in training_data]
    action_counts = Counter(actions)
    
    print(f"原始数据集统计:")
    print(f"总样本数: {len(training_data)}")
    print(f"不同动作类别数: {len(action_counts)}")
    
    # 找到最大和最小频率
    max_count = max(action_counts.values())
    min_count = min(action_counts.values())
    
    print(f"\n数据不平衡情况:")
    print(f"最高频动作样本数: {max_count}")
    print(f"最低频动作样本数: {min_count}")
    print(f"最大差异: {max_count - min_count}")
    
    # 平衡数据集
    balanced_data = []
    target_count = min(max_count, 50)  # 限制最大样本数以避免过度扩增
    
    for action, count in action_counts.items():
        # 获取该动作的所有样本
        action_samples = [row for row in training_data if row['action'] == action]
        
        if count < target_count:
            # 上采样：复制样本直到达到目标数量
            multiplier = target_count // count
            remainder = target_count % count
            
            # 添加完整的复制
            balanced_data.extend(action_samples * multiplier)
            # 添加剩余需要的样本
            balanced_data.extend(random.sample(action_samples, remainder))
        else:
            # 下采样：随机选择目标数量的样本
            balanced_data.extend(random.sample(action_samples, target_count))
    
    print(f"\n平衡后数据集统计:")
    print(f"总样本数: {len(balanced_data)}")
    
    # 重新统计平衡后的分布
    balanced_actions = [row['action'] for row in balanced_data]
    balanced_counts = Counter(balanced_actions)
    
    print("\n平衡后的动作分布:")
    sorted_balanced = sorted(balanced_counts.items(), key=lambda x: x[1], reverse=True)
    for action, count in sorted_balanced:
        print(f"{action:<30} {count:>3}")
    
    return balanced_data

def generate_standard_fine_tuning_dataset():
    """
    生成标准的微调数据集
    """
    # Read the training data from train.csv
    with open('train.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        training_data = list(reader)
    
    # Generate the fine-tuning dataset
    with open('swift_fine_tuning_dataset.jsonl', 'w', encoding='utf-8') as output_file:
        for row in training_data:
            image_name = row['image']
            action = row['action']
            
            # Create the JSON object in the required format
            data_entry = {
                "query": prompt,
                "response": action,
                "image_path": f"./dataset/{image_name}"
            }
            
            # Write to file as JSON line
            output_file.write(json.dumps(data_entry, ensure_ascii=False) + '\n')
    
    print("标准微调数据集已生成: swift_fine_tuning_dataset.jsonl")

def generate_balanced_fine_tuning_dataset():
    """
    生成平衡的微调数据集
    """
    balanced_data = analyze_and_balance_dataset()
    
    # Generate the balanced fine-tuning dataset
    with open('swift_balanced_fine_tuning_dataset.jsonl', 'w', encoding='utf-8') as output_file:
        for row in balanced_data:
            image_name = row['image']
            action = row['action']
            
            # Create the JSON object in the required format
            data_entry = {
                "query": prompt,
                "response": action,
                "image_path": f"./dataset/{image_name}"
            }
            
            # Write to file as JSON line
            output_file.write(json.dumps(data_entry, ensure_ascii=False) + '\n')
    
    print("平衡微调数据集已生成: swift_balanced_fine_tuning_dataset.jsonl")

def generate_rlhf_dataset():
    """
    生成用于RLHF的偏好数据集
    """
    # Read the training data from train.csv
    with open('train.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        training_data = list(reader)
    
    # 按动作类别组织数据
    action_to_samples = defaultdict(list)
    for row in training_data:
        action_to_samples[row['action']].append(row)
    
    # 为RLHF生成偏好数据集
    with open('swift_rlhf_dataset.jsonl', 'w', encoding='utf-8') as output_file:
        for row in training_data:
            image_name = row['image']
            correct_action = row['action']
            
            # 为每个正样本生成多个负样本，涵盖所有其他动作类别
            other_actions = [action for action in action_to_samples.keys() if action != correct_action]
            
            # 为每个其他动作类别选择一个负样本
            for negative_action in other_actions:
                negative_samples = action_to_samples[negative_action]
                negative_sample = random.choice(negative_samples)
                negative_response = negative_sample['action']
                
                # Create the JSON object for RLHF
                # 包含提示、正确答案和负例答案
                data_entry = {
                    "query": prompt,
                    "response": correct_action,  # 正确答案
                    "rejected_response": negative_response,  # 负例答案
                    "image_path": f"./dataset/{image_name}"
                }
                
                # Write to file as JSON line
                output_file.write(json.dumps(data_entry, ensure_ascii=False) + '\n')
    
    print("RLHF数据集已生成: swift_rlhf_dataset.jsonl")

def generate_negative_example(correct_action):
    """
    生成负例样本（用于RLHF）
    """
    # Read the training data from train.csv
    with open('train.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        training_data = list(reader)
    
    # 从训练数据中获取不同于正确答案的动作
    negative_candidates = [row['action'] for row in training_data if row['action'] != correct_action]
    
    if negative_candidates:
        return random.choice(negative_candidates)
    else:
        # 如果没有合适的负例，返回一个通用动作
        return "向右移动"

def main():
    """
    主函数：生成不同类型的数据集
    """
    print("游戏轨迹预测微调数据集生成器")
    print("=" * 50)
    
    # 生成标准数据集
    print("\n1. 生成标准微调数据集...")
    generate_standard_fine_tuning_dataset()
    
    # 生成平衡数据集
    print("\n2. 生成平衡微调数据集...")
    generate_balanced_fine_tuning_dataset()
    
    # 生成RLHF数据集
    print("\n3. 生成RLHF数据集...")
    generate_rlhf_dataset()
    
    print("\n所有数据集生成完成!")

if __name__ == "__main__":
    main()