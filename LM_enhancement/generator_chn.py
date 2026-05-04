import os
import json
import torch
import random
import argparse
import numpy as np
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers import AutoProcessor, AutoModelForCausalLM
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

def set_seed(seed):
    # 设置随机种子以确保结果可复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 如果使用的是GPU（CUDA），则还需要设置CUDA的随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 如果有多个GPU

def model_load(model_id):
    if 'Qwen3' not in model_id:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype="auto", device_map="auto"
        )

        processor = AutoProcessor.from_pretrained(model_id)
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype="auto", device_map="auto"
        )

        processor = AutoProcessor.from_pretrained(model_id)        
    return model, processor

def model_inference(model, processor, news_text, question, image_url, check_type, args=None):
    image_path = image_url  # 替换为你的图片路径
    if not args.model_name=='gemma-3n-E4B-it':
        image = Image.open(image_path)
    elif args.model_name=='gemma-3n-E4B-it':
        image=Image.open(image_path).convert("RGB")
    
    messages = [
        {
            "role": "system",
            "content": [
                    {
                        "type": "text", 
                        "text": check_type
                    }
                ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image", "image": image},
                {
                    "type": "text", "text": f"这是一个新闻帖子中的文本和图片，文本描述为： \n{news_text}。问题： {question}"}
            ]
        }
    ]

    # Preparation for inference
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=512)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    return output_text[0]

def deep_merge(a, b):
    result = a.copy()
    
    for key, value in b.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result

system_dict = {
    'consistency_check': '''你是一个专注于虚假新闻检测的专家。请你检查文字内容与图片所展示的场景是否一致：如果文字描述的是某个特定事件或地点，而图片却显示了不符的背景或场景；文字与图像组合起来呈现的故事是否合乎常理。如果文本中描述的是无法在图片中合理体现的事件或情况。例如：新闻报道描述某地发生了自然灾害，而图片显示的却是一个平静的环境，可能就存在问题。''',
    'Emotion_check': '''你是一个专注于虚假新闻检测的专家。请你检查新闻帖子的情感倾向：虚假新闻往往使用过于激烈的情感色彩来引发读者的情绪反应，例如通过煽动愤怒、恐惧或焦虑来吸引关注。如果文本和图像组合传递出过于极端或不平衡的情感，可能是虚假新闻的一种迹象。''',
    'Internal_logic_check': '''你是一个专注于虚假新闻检测的专家。请你检查文本是否有逻辑：虚假新闻常常使用夸张或不合常理的词汇来吸引注意，例如使用极端的词汇（如“唯一的”，“最严重的”），或者在事件描述中缺乏实际的证据支持。
                        如果文本充斥着过度修饰的语言，或者对事实的描述过于绝对，也可能是虚假的标志。有些虚假新闻中的事件情节往往缺乏合理性或真实性。
                        如果新闻中描述的事件在时间、地点、人物等方面有明显的瑕疵，或者事件本身听起来不可信，那么新闻的真实性就值得怀疑。'''
}

question_dict = {
    'consistency_check': '''图文描述的内容是否完全不相关，如果结果是给出“yes_01”, 否则给出“no_02”的回答，并简要说明理由。''',
    'Emotion_check': '''这条新闻帖子的情感是否非常激烈和极端，如果结果是给出“yes_01”, 否则给出“no_02”的回答，并简要说明理由。''',
    'Internal_logic_check': '''这条新闻是否完全没有逻辑，如果结果是给出“yes_01”, 否则给出“no_02”的回答，并简要说明理由。'''
}

file_dict = {
    'consistency_check': 'consistency',
    'Emotion_check': 'emotion',
    'Internal_logic_check': 'internal_logic'
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--check_type", type=str, default="consistency_check", 
                        choices=['consistency_check', 'Emotion_check', 'Internal_logic_check'], 
                        help="The type of check to perform.")
    parser.add_argument("--dataset_name", type=str, default="weibo", help="Name of the dataset.")
    parser.add_argument("--model_name", type=str, default="gemma-4-E2B-it", help="Name of the model.")

    args = parser.parse_args()
    
    seed_number = 42
    print('seed_number: ', seed_number)
    set_seed(seed_number)
    print('run_file_name: gemma_chn.py')

    model_name = args.model_name
    model_id = '/data3/xupin/1_FakeNewsOnLLM/0_LMs/{}'.format(model_name)
    print('model_id: ', model_id)
    model, processor = model_load(model_id)
    
    dataset_name = args.dataset_name
    print('dataset_name: ', dataset_name)
    for dataset_split in ['val', 'test', 'train']:
        new_dict = {}
        with open('/data3/xupin/2_Last/DataModule/datasets/{}/data_json/{}.json'.format(dataset_name, dataset_split), 'r', encoding='utf-8') as file:
            data = json.load(file)

        for key, value in tqdm(data.items(), desc="Processing...", ncols=100):
            true_label = value['tweet_label']
            news_text = value['tweet_content']
            
            question = question_dict[args.check_type]
            answer_text = model_inference(model, processor, news_text, question, value['tweet_image_local'], system_dict[args.check_type], args)
            
            new_value = value
            new_value['{}_{}'.format(args.check_type, args.model_name)] = answer_text
            new_dict[key] = new_value

        #@ 没有文件
        if not os.path.exists('/data3/xupin/2_Last/LM_enhancement/dataset_result/{}_{}_{}.json'.format(dataset_name, file_dict[args.check_type], dataset_split)):
            with open('/data3/xupin/2_Last/LM_enhancement/dataset_result/{}_{}_{}.json'.format(dataset_name, file_dict[args.check_type], dataset_split), 'w', encoding='utf-8') as file:
                json.dump(new_dict, file, ensure_ascii=False, indent=4)
        #@ 追加数据
        else:
            with open('/data3/xupin/2_Last/LM_enhancement/dataset_result/{}_{}_{}.json'.format(dataset_name, file_dict[args.check_type], dataset_split), 'r', encoding='utf-8') as file:
                former_data = json.load(file)
            with open('/data3/xupin/2_Last/LM_enhancement/dataset_result/{}_{}_{}.json'.format(dataset_name, file_dict[args.check_type], dataset_split), 'w', encoding='utf-8') as file:             
                new_dict = deep_merge(former_data, new_dict)
                json.dump(new_dict, file, ensure_ascii=False, indent=4)

# nohup python -u consistency_check_en_2_final.py > consistency_check_pheme_3.log 2>&1 &
# nohup python -u consistency_check_en_2_final.py > consistency_check_pheme_4.log 2>&1 &