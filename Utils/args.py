import argparse

def weibo_args():
    parser = argparse.ArgumentParser(description="Arguments...")
    ## 数据集所在的路径
    parser.add_argument('--dataset_dir', type=str, 
                        default='DataModule/datasets/{}/data_json/{}.json', 
                        help="Root directory of datasets.")
    ## 意图数据所在的路径
    parser.add_argument('--intent_dir', type=str, 
                    default='DataModule/datasets_intent/{}_merged_{}_cleaned.json', 
                    help="Root directory of datasets.")
    parser.add_argument('--intent_lm', type=str, 
                    default='Qwen3-VL-8B-Instruct', 
                    help="Root directory of datasets.")
    parser.add_argument('--dataset_name', type=str, default='weibo', help="Name of the dataset.") 
    ## 设置随机种子
    parser.add_argument('--seed', type=int, default=114514, help="Random Seed.")
    ## 特征提取参数
    parser.add_argument('--roberta_feature_choice', type=str, 
                        choices=["cls", "mean", "max"], default="cls", 
                        help='Available roberta feature extraction choices: "cls", "mean", or "max".')
    ## 预训练模型参数
    parser.add_argument('--pretrained_models_dir', type=str, 
                        default='/PretrainedModels/', 
                        help="Root directory of pretrained models.")
    parser.add_argument('--text_pretrained_model_name', 
                        type=str, default='chinese-roberta-wwm-ext', 
                        help="Name of text pretrained model.")
    parser.add_argument('--image_pretrained_model_name', 
                        type=str, default='vit-base-patch16-224-in21k', 
                        help="Name of image pretrained model.")
    ## 训练参数
    parser.add_argument('--lr', type=float, default=2e-3, help="Learning rate.")
    parser.add_argument('--weight_decay', type=float, default=1e-5, help="Weight decay.")
    parser.add_argument('--num_epochs', type=int, default=100, help="Number of training epochs.")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size.")
    
    ## 超参数
    parser.add_argument('--lamda', type=float, default=0.1, help="Hyper parameter lambda")
    parser.add_argument('--alpha', type=float, default=0.1, help="Hyper parameter alpha.")    
    return parser.parse_args()

def pheme_args():
    parser = argparse.ArgumentParser(description="Arguments...")
    ## 数据集所在的路径
    parser.add_argument('--dataset_dir', type=str, 
                        default='/DataModule/datasets/{}/data_json/{}.json', 
                        help="Root directory of datasets.")
    ## 意图数据所在的路径
    parser.add_argument('--intent_dir', type=str, 
                    default='/DataModule/datasets_intent/{}_merged_{}_cleaned.json', 
                    help="Root directory of datasets.")
    parser.add_argument('--intent_lm', type=str, 
                    default='Qwen3-VL-8B-Instruct', 
                    help="Root directory of datasets.")
    parser.add_argument('--dataset_name', type=str, default='pheme', help="Name of the dataset.") 
    ## 设置随机种子
    parser.add_argument('--seed', type=int, default=114514, help="Random Seed.")
    ## 特征提取参数
    parser.add_argument('--roberta_feature_choice', type=str, 
                        choices=["cls", "mean", "max"], default="cls", 
                        help='Available roberta feature extraction choices: "cls", "mean", or "max".')
    ## 预训练模型参数
    parser.add_argument('--pretrained_models_dir', type=str, 
                        default='/PretrainedModels/', 
                        help="Root directory of pretrained models.")
    parser.add_argument('--text_pretrained_model_name', 
                        type=str, default='roberta-base', 
                        help="Name of text pretrained model.")
    parser.add_argument('--image_pretrained_model_name', 
                        type=str, default='vit-base-patch16-224-in21k', 
                        help="Name of image pretrained model.")
    ## 训练参数
    parser.add_argument('--lr', type=float, default=5e-5, help="Learning rate.")
    parser.add_argument('--weight_decay', type=float, default=1e-6, help="Weight decay.")
    parser.add_argument('--num_epochs', type=int, default=300, help="Number of training epochs.")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size.")

    ## 超参数
    parser.add_argument('--lamda', type=float, default=0.1, help="Hyper parameter lambda")
    parser.add_argument('--alpha', type=float, default=0.1, help="Hyper parameter alpha.")  
    return parser.parse_args()
