## 科大讯飞xDatawhale
## 画面指令策略游戏挑战赛 第二名方案

### 使用模型

```
##使用的是书生的InternVL3_5-38B模型，可使用
CUDA_VISIBLE_DEVICES=0 VLLM_USE_MODELSCOPE=true vllm serve OpenGVLab/InternVL3_5-38B --port 8080 --trust-remote-code --tensor-parallel-size 2 #--max-model-len 32768
得到OpenGVLab/InternVL3_5-38B模型
```

### 训练框架  ms-swift

# 1. 模型微调

## 1.1 sft微调

### 1.1.1 **初始数据集构建**

### 基于脚本 generate_fine_tuning_dataset.py （如下）可获得sft微调数据集swift_fine_tuning_dataset.jsonl

```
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
            "image_path": f"./dataset/{image_name}"  # dataset为原始数据集图片路径
        }
        
        # Write to file as JSON line
        output_file.write(json.dumps(data_entry, ensure_ascii=False) + '\n')

print("Fine-tuning dataset for Swift framework has been generated successfully!")
```

1.1.2 sft 微调

### 1.1.2 sft微调

使用以下参数进行微调

```
CUDA_VISIBLE_DEVICES=4,5 \
swift sft \
    --model /home/shmtu/.cache/modelscope/hub/models/OpenGVLab/InternVL3_5-38B \   #  需修改
    --dataset /data/haishi/chy/bisai/xunfei_game/swift_fine_tuning_dataset.jsonl \  # 需修改
    --train_type lora \
    --model_type internvl \
    --torch_dtype bfloat16 \
    --num_train_epochs 20 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --device_map balanced_low_0 \
    --lora_alpha 32 \
    #--target_modules all-linear \
    --freeze_vit false \
    --gradient_accumulation_steps 16 \
    --eval_steps 50 \
    --save_steps 200 \
    --save_total_limit 5 \
    --logging_steps 200 \
    --max_length 4096 \
    --output_dir output_InternVL3_5-32B \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    > train1.log 2>&1 &
    #--deepspeed zero3_offload # 启用 Zero3 Offload
```

获得模型的checkpoint，可见百度网盘 sft_output  

通过网盘分享的文件：sft_output
链接: https://pan.baidu.com/s/13fovwnLzG32nfqAN8YKMhQ?pwd=aaif 提取码: aaif 
--来自百度网盘超级会员v6的分享

### 1.1.3 模型合并 

```
swift export --adapters ./sft_output/InternVL3_5-38B/v0-20250911-211959/checkpoint-260 --merge_lora true --output_dir InternVL3_5_38B_SFT_merged
```

获得InternVL3_5_38B_SFT_merged模型

## 1.2 RLHF微调

### 1.2.1  RLHF数据集构建

鉴于只是使用sft性能不佳，且数据样本有限，故构建RLHF数据集swift_rlhf_dataset.jsonl

首先使用generate_fine_tuning_dataset_rf.py的 generate_rlhf_dataset() 函数生成 swift_rlhf_dataset.jsonl数据集，具体而言就是鉴于有的样本只有一例，样本过于稀少，故将所有样本类别罗列，对于train.csv中的每一个例子，将原始动作作为正例（chosen）并将其他不同类别的动作状态均作为负例（rejected），即如共有43个类别，那么对于某个只有一个或多个样本的类别，每个例子可以生成42个用于RLHF的例子。

```
# generate_fine_tuning_dataset_rf.py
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
```

### 1.2.2  RLHF模型训练

基于上述得到的数据集进行微调

```
CUDA_VISIBLE_DEVICES=6,7 \
nohup swift rlhf \
    --model ./InternVL3_5_38B_RL_merged \   #需修改路径
    --dataset /data/haishi/chy/bisai/xunfei_game/swift_rlhf_dataset.jsonl \    #需修改路径
    --train_type lora \
    --model_type internvl \
    --torch_dtype bfloat16 \
    --num_train_epochs 10 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --device_map auto \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit false \
    --gradient_accumulation_steps 16 \
    --eval_steps 10 \
    --save_steps 400 \
    --save_total_limit 5 \
    --logging_steps 10 \
    --max_length 4096 \
    --output_dir rlhf_output \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4
    > train2.log 2>&1 &
    #--deepspeed zero3_offload # 启用 Zero3 Offload
```

获得模型的checkpoint，可见百度网盘 rlhf_output

通过网盘分享的文件：rlhf_output
链接: https://pan.baidu.com/s/1_x8YpujgvAt1sW3RErrI2Q?pwd=ayvf 提取码: ayvf 
--来自百度网盘超级会员v6的分享

之后将模型进行合并

```
swift export --adapters ./rlhf_output/v0-20250918-142849/checkpoint-3940 --merge_lora true --output_dir InternVL3_5_38B_RL_merged
```

# 3. 模型推理

首先使用vllm部署InternVL3_5_38B_RL_merged

```
CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_USE_MODELSCOPE=true vllm serve ./InternVL3_5_38B_RL_merged --port 8070 --trust-remote-code --tensor-parallel-size 4 #--max-model-len 32768
```

使用下述test.py进行推理，而且通过测试发现temperature以及top_p的影响较大，特别是temperature较大（如0.8、0.9）时，分数只有47.故使用

temperature=0.3

top_p=0.9

```
import openai
import base64
import csv
import json
import os
from PIL import Image

# 配置客户端以连接到您的vLLM部署
client = openai.OpenAI(
    base_url="http://localhost:8070/v1",
    api_key="not-needed"
)

def get_available_models():
    """
    获取可用的模型列表
    """
    try:
        models = client.models.list()
        model_names = [model.id for model in models.data]
        return model_names
    except Exception as e:
        print(f"获取模型列表时发生错误: {e}")
        return []

def encode_image_to_base64(image_path):
    """
    将图像文件转换为base64编码
    """
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"图像编码过程中发生错误: {e}")
        return None

def predict_single_trajectory(image_path, model_name="default"):
    """
    预测单个游戏图像的轨迹
    """
    # 检查图像文件是否存在
    if not os.path.exists(image_path):
        print(f"图像文件不存在: {image_path}")
        return None
    
    # 将图像转换为base64
    base64_image = encode_image_to_base64(image_path)
    if not base64_image:
        return None
    
    # 定义提示词
    prompt = """请执行以下任务：
1. **分析输入图片**：这是一张即时战略游戏画面。识别并理解画面中的所有动态元素，尤其是玩家控制的角色和其周围环境。
2. **预测轨迹**：根据你对游戏画面的理解，预测玩家控制的角色在接下来1秒内可能执行的移动路径。
3. **生成输出**：你的输出必须是清晰、简洁的文本，准确描述预测的运动轨迹。避免任何多余的解释或对话。
4. **输出格式**：输出应直接为预测的轨迹描述文本。

请直接输出最终的预测结果:"""
    
    try:
        # 创建聊天完成请求
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ],
            max_tokens=200,
            temperature= 0.3, #0.3 0_57149
            top_p=0.9
             #0.9 0.58667
      
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"推理过程中发生错误 ({image_path}): {e}")
        return None

def predict_test_set(model_name="default"):
    """
    对测试集中的所有图像进行轨迹预测
    """
    # 读取测试集CSV文件
    test_images = []
    try:
        with open('test.csv', 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            test_images = [row['image'] for row in reader]
    except Exception as e:
        print(f"读取test.csv时发生错误: {e}")
        return
    
    # 创建结果文件
    with open('predictions.csv', 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['image', 'action']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # 对每个测试图像进行预测
        for i, image_name in enumerate(test_images):
            print(f"处理进度: {i+1}/{len(test_images)} - {image_name}")
            
            image_path = f"dataset/{image_name}"
            prediction = predict_single_trajectory(image_path, model_name)
            
            if prediction:
                writer.writerow({'image': image_name, 'action': prediction})
            else:
                # 如果预测失败，使用默认值
                writer.writerow({'image': image_name, 'action': "向右移动"})
    
    print("所有测试图像的轨迹预测已完成，结果保存在 predictions.csv")

def predict_sample_image():
    """
    预测单个样本图像的轨迹
    """
    # 获取可用模型
    print("正在获取可用模型列表...")
    available_models = get_available_models()
    
    if not available_models:
        print("未找到可用模型，请确保vLLM服务器正在运行")
        return
    
    print(f"可用模型: {available_models}")
    # 使用第一个可用模型
    model_name = available_models[0]
    print(f"将使用模型: {model_name}")
    
    # 从训练集中选择一个样本图像
    sample_image = "dataset/3c54e314-fc8d-443e-bf5d-e7f04c04843e.png"
    
    if os.path.exists(sample_image):
        print(f"正在对样本图像进行轨迹预测: {sample_image}")
        prediction = predict_single_trajectory(sample_image, model_name)
        
        if prediction:
            print("预测结果:")
            print(prediction)
        else:
            print("预测失败")
    else:
        print(f"样本图像不存在: {sample_image}")
        print("请确保在dataset目录中有图像文件")

if __name__ == "__main__":
    print("游戏轨迹预测系统")
    print("=" * 30)
    
    # 首先测试单个样本
    print("1. 测试单个样本图像:")
    predict_sample_image()
    
    print("\n" + "=" * 30)
    
    # 然后询问是否要对整个测试集进行预测
    user_input = input("是否要对整个测试集进行轨迹预测? (y/n): ")
    if user_input.lower() in ['y', 'yes']:
        # 获取可用模型
        available_models = get_available_models()
        if available_models:
            model_name = available_models[0]
            print("2. 对测试集进行轨迹预测:")
            predict_test_set(model_name)
        else:
            print("未找到可用模型，无法进行测试集预测")
    else:
        print("跳过测试集预测")
```



# 4. 结果提交

predictions.csv
