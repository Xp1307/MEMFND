import torch
from torch.utils.data import DataLoader

#@ 读取文本特征和图像特征的函数
def load_text_and_image_features(args, dataset_split):
    text_and_image_features = torch.load('DataModule/data_features/{}_{}_{}.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))
    return text_and_image_features

#@ 读取三项意图特征的函数    
def load_intent_features(args, dataset_split, lm_model_id=None):
    '''
        @param args: 包含数据集名称、预训练模型名称、特征提取方式等参数
        @param dataset_split: 数据集划分, 可选值为 'train', 'val', 'test'
        @return: 加载的意图特征列表, 每个元素为一个包含三个意图特征的列表, 每个意图特征为一个维度为 (768,) 的张量
    '''
    if lm_model_id == None or lm_model_id == 'Qwen3-VL-8B-Instruct':
        intent_features = torch.load('DataModule/data_features/{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice))
    else:
        intent_features = torch.load('DataModule/data_features/{}_{}_{}_{}_intent.pt'.format(args.dataset_name, dataset_split, args.roberta_feature_choice, lm_model_id))
    return intent_features

#@ 创建 DataLoader 的函数, 方便后续的 batch size 的读取
def create_dataloader(args, dataset_split, shuffle=False):
    # [(),(),(),()], list 中每个 item 是一个 tuple, 包含文本特征、图像特征和标签, 分别为 (768), (768), (1)
    text_and_image_features = load_text_and_image_features(args, dataset_split)
    intent_features = load_intent_features(args, dataset_split)

    dataset_list = []
    # 合并到一个 list 中
    for text_and_image, intents in zip(text_and_image_features, intent_features):
        text_feature, image_feature, label = text_and_image
        consistency_check_feature, emotion_check_feature, internal_logic_check_feature = intents[0], intents[1], intents[2]
        dataset_list.append((text_feature, image_feature, label, consistency_check_feature, emotion_check_feature, internal_logic_check_feature))
    dataset_dataloader = DataLoader(dataset_list, batch_size=args.batch_size, shuffle=shuffle)

    return dataset_dataloader
