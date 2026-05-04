import os
import json
import torch
import random
import argparse
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, Qwen3VLForConditionalGeneration
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
os.environ["CUDA_VISIBLE_DEVICES"] = "1, 2"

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

def model_inference(model, processor, news_text, question, image_url, check_type):
    image_path = image_url  # 替换为你的图片路径
    image = Image.open(image_path)
    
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
                    "type": "text", "text": f"This is the text and image from a news post. The text describes: \n{news_text}. Question: {question}"}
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
    'consistency_check': '''You are an expert focused on fake news detection. Please check whether the text content is consistent with the scene shown in the image: If the text describes a specific event or location, but the image displays an inconsistent background or scene; whether the story presented by the combination of text and image makes sense. For example, if the text describes a natural disaster occurring in a certain place, but the image shows a calm environment, there might be an issue.''',
    'Emotion_check': '''You are an expert focused on detecting fake news. Please analyze the emotional tone of a news post: Fake news often uses overly intense emotional language to provoke an emotional reaction from the reader, such as inciting anger, fear, or anxiety to attract attention. If the combination of text and images conveys excessively extreme or imbalanced emotions, it may be a sign of fake news.''',
    'Internal_logic_check': '''You are an expert focused on detecting fake news. Please check if the text is logical: Fake news often uses exaggerated or illogical language to attract attention, such as using extreme words like "the only," "the most severe," or lacking actual evidence to support event descriptions. If the text is filled with overly embellished language or presents facts in an overly absolute manner, it may be a sign of falsity. Some fake news events often lack reasonableness or authenticity in their plots. If the events described in the news have obvious flaws in terms of time, place, people, or if the event itself sounds unbelievable, the authenticity of the news is worth questioning.'''
}

question_dict = {
    'consistency_check': '''Is the content of the text and image completely unrelated? If the answer is yes, respond with 'yes_01'; otherwise, respond with 'no_02'. And briefly explain why.''',
    'Emotion_check': '''Is the emotional tone of this news post very intense and extreme? If the answer is yes, respond with "yes_01"; otherwise, respond with "no_02". And briefly explain the reason.''',
    'Internal_logic_check': '''Is this news completely illogical? If the answer is yes, respond with "yes_01"; otherwise, respond with "no_02". And briefly explain the reason.'''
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
    print('run_file_name: gemma.py')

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
            answer_text = model_inference(model, processor, news_text, question, value['tweet_image_local'], system_dict[args.check_type])
            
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