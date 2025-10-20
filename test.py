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
            temperature= 0.3,
            top_p=0.9
             #0.9 0.58667
             #0.3 0_57149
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