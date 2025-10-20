import csv
import json

# Extract the prompt from tishici.txt
prompt = """请执行以下任务：
1. **分析输入图片**：这是一张即时战略游戏画面。识别并理解画面中的所有动态元素，尤其是玩家控制的角色和其周围环境。
2. **预测轨迹**：根据你对游戏画面的理解，预测玩家控制的角色在接下来1秒内可能执行的移动路径。
3. **生成输出**：你的输出必须是清晰、简洁的文本，准确描述预测的运动轨迹。避免任何多余的解释或对话。
4. **输出格式**：输出应直接为预测的轨迹描述文本。

请直接输出最终的预测结果:"""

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

print("Fine-tuning dataset for Swift framework has been generated successfully!")