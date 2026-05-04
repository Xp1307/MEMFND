import os
import re
import json
import torch
from transformers import AutoModel, AutoTokenizer, AutoFeatureExtractor
from PIL import Image

from tqdm import tqdm

def get_text_and_image_embeddings(args):
    '''
        该函数产生的预训练文件包含文本和图像的特征, 以及对应的标签, 以供后续的多模态分类任务使用
        
        @param args: 预处理参数, 包含数据集路径、预训练模型路径、特征提取方式等
        @return: 无, 直接将提取的文本和图像特征保存为 .pt 文件
    '''
    pretrained_models_dir = args.pretrained_models_dir
    image_pretrained_model_name = args.image_pretrained_model_name
    text_pretrained_model_name = args.text_pretrained_model_name

    image_pretrained_model = AutoModel.from_pretrained(pretrained_models_dir + image_pretrained_model_name)
    feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_models_dir + image_pretrained_model_name)    
    
    text_pretrained_model = AutoModel.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
        
    for param in image_pretrained_model.parameters():
        param.requires_grad = False
    for param in text_pretrained_model.parameters():
        param.requires_grad = False    

    for dataset_split in ['train', 'val', 'test']:
        result_list = []
        dataset_dir = args.dataset_dir.format(args.dataset_name, dataset_split)
        
        if os.path.exists('DataModule/data_features/{}_{}_{}.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice)):
            print('DataModule/data_features/{}_{}_{}.pt already exists, skipping ...'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))
            continue
        
        with open(dataset_dir, 'r', encoding='utf-8') as file:
            raw_dataset = json.load(file)
    
        for _, value in tqdm(raw_dataset.items(), 
                             desc='Extracting embeddings of text & image from {}/{} ...'.format(args.dataset_name, dataset_split),
                             ncols=125):
            text = value['tweet_content']
            image_path = value['tweet_image_local']
            image = Image.open(image_path).convert('RGB')  # (224, 224, 3)
            label = value['tweet_label']
            
            image_inputs = feature_extractor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = image_pretrained_model(**image_inputs).last_hidden_state  # (1, seq_len, 768)
                if args.roberta_feature_choice == 'cls':
                    image_feature = outputs[:, 0, :]  # (1, 768)
                elif args.roberta_feature_choice == 'mean':
                    image_feature = outputs.mean(dim=1)  # (1, 768)
                elif args.roberta_feature_choice == 'max':
                    image_feature = outputs.max(dim=1).values  # (1, 768)
                image_feature = image_feature.squeeze(0)  # (768)
            
            text_inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                outputs = text_pretrained_model(**text_inputs).last_hidden_state  # (1, seq_len, 768)
                if args.roberta_feature_choice == 'cls':
                    text_feature = outputs[:, 0, :]  # (1, 768)
                elif args.roberta_feature_choice == 'mean':
                    text_feature = outputs.mean(dim=1)  # (1, 768)
                elif args.roberta_feature_choice == 'max':
                    text_feature = outputs.max(dim=1).values  # (1, 768)
                text_feature = text_feature.squeeze(0)  # (768)
                
            result_list.append((text_feature, image_feature, label))        # (768), (768), (1)
            

        torch.save(result_list, 'DataModule/data_features/{}_{}_{}.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))

def get_intent_embeddings(args):
    '''
        该函数专门用于生成初始的意图特征, 以供后续的意图分类任务使用
        
        @param args: 预处理参数, 包含数据集路径、预训练模型路径、特征提取方式等
        @return: 无, 直接将提取的文本和图像特征保存为 .pt 文件
    '''
    
    # 预训练模型的根目录和模型名
    pretrained_models_dir = args.pretrained_models_dir
    text_pretrained_model_name = args.text_pretrained_model_name
 
    # 加载预训练模型
    text_pretrained_model = AutoModel.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
            
    for param in text_pretrained_model.parameters():
        param.requires_grad = False    
        
    for dataset_split in ['train', 'val', 'test']:
        result_list = []
        intent_dir = args.intent_dir.format(args.dataset_name, dataset_split)
        
        if os.path.exists('DataModule/data_features/{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice)):
            print('DataModule/data_features/{}_{}_{}_intent.pt already exists, skipping ...'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))
            continue
        
        with open(intent_dir, 'r', encoding='utf-8') as file:
            raw_dataset = json.load(file)
    
        for _, value in tqdm(raw_dataset.items(), 
                             desc='Extracting embeddings of text & image from {}/{} ...'.format(args.dataset_name, dataset_split),
                             ncols=125):
            
            intent_list = []
            for intent_type in ['consistency_check', 'Emotion_check', 'Internal_logic_check']:
                # 根据意图类型和使用的多模态模型名称选择对应的生成文本
                text = value['{}_{}'.format(intent_type, args.intent_lm)]
                text_inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                with torch.no_grad():
                    try:
                        outputs = text_pretrained_model(**text_inputs).last_hidden_state  # (1, seq_len, 768)
                        if args.roberta_feature_choice == 'cls':
                            text_feature = outputs[:, 0, :]  # (1, 768)
                        elif args.roberta_feature_choice == 'mean':
                            text_feature = outputs.mean(dim=1)  # (1, 768)
                        elif args.roberta_feature_choice == 'max':
                            text_feature = outputs.max(dim=1).values  # (1, 768)
                        text_feature = text_feature.squeeze(0)  # (768)
                    except:
                        print("Text length exceeds maximum, text: {}, using zero vector instead.".format(text))
                
                # [(768), (768), (768)]
                intent_list.append((text_feature))        
            result_list.append(intent_list)
            
        torch.save(result_list, 'DataModule/data_features/{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))

def get_intent_embeddings_others(args):
    '''
        该函数专门用于生成初始的意图特征, 以供后续的意图分类任务使用
        
        @param args: 预处理参数, 包含数据集路径、预训练模型路径、特征提取方式等
        @return: 无, 直接将提取的文本和图像特征保存为 .pt 文件
    '''
    
    # 预训练模型的根目录和模型名
    pretrained_models_dir = args.pretrained_models_dir
    text_pretrained_model_name = args.text_pretrained_model_name
 
    # 加载预训练模型
    text_pretrained_model = AutoModel.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_models_dir + text_pretrained_model_name)
            
    for param in text_pretrained_model.parameters():
        param.requires_grad = False    
        
    for dataset_split in ['train', 'val', 'test']:
        result_list = []
        intent_dir = args.intent_dir.format(args.dataset_name, dataset_split)
        
        if os.path.exists('DataModule/data_features/{}_{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice, args.intent_lm)):
            print('DataModule/data_features/{}_{}_{}_{}_intent.pt already exists, skipping ...'.format(args.dataset_name, dataset_split, args.roberta_feature_choice, args.intent_lm))
            continue
        
        with open(intent_dir, 'r', encoding='utf-8') as file:
            raw_dataset = json.load(file)
    
        for _, value in tqdm(raw_dataset.items(), 
                             desc='Extracting embeddings of text & image from {}/{} ...'.format(args.dataset_name, dataset_split),
                             ncols=125):
            
            intent_list = []
            for intent_type in ['consistency_check', 'Emotion_check', 'Internal_logic_check']:
                # 根据意图类型和使用的多模态模型名称选择对应的生成文本
                text = value['{}_{}'.format(intent_type, args.intent_lm)]
                text_inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                with torch.no_grad():
                    try:
                        outputs = text_pretrained_model(**text_inputs).last_hidden_state  # (1, seq_len, 768)
                        if args.roberta_feature_choice == 'cls':
                            text_feature = outputs[:, 0, :]  # (1, 768)
                        elif args.roberta_feature_choice == 'mean':
                            text_feature = outputs.mean(dim=1)  # (1, 768)
                        elif args.roberta_feature_choice == 'max':
                            text_feature = outputs.max(dim=1).values  # (1, 768)
                        text_feature = text_feature.squeeze(0)  # (768)
                    except:
                        print("Text length exceeds maximum, text: {}, using zero vector instead.".format(text))
                
                # [(768), (768), (768)]
                intent_list.append((text_feature))        
            result_list.append(intent_list)
            
        torch.save(result_list, 'DataModule/data_features/{}_{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice, args.intent_lm))
