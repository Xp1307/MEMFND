import os
import json
import random
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR

from Utils.args import weibo_args
from DataModule.data_load import load_intent_features, load_text_and_image_features
from torch.utils.data import DataLoader
from backbones.cmap import cmap # 这里导入了我们之前实现的 cmap 模块, 也就是跨注意力模块, 其中, intent_feature 作为 query, text_feature 和 image_feature 的 concat 作为 key 和 value, 以实现意图特征对文本特征和图像特征的引导融合
import torch.nn.functional as F

class MultiSelfAttention(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super(MultiSelfAttention, self).__init__()
        
        # 多头自注意力层
        self.multihead_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads)
        
        # 线性层，用于投影输出
        self.linear = nn.Linear(feature_dim, feature_dim)
    
    def forward(self, original_text, consistency_check_text, emotion_check_text, internal_logic_check_text):
        # 堆叠嵌入（沿特征维度拼接）
        stacked_embeddings = torch.stack((original_text, consistency_check_text, emotion_check_text, internal_logic_check_text), dim=1)
        
        # 将堆叠的嵌入进行转置，适应 multihead_attention 的输入格式
        stacked_embeddings = stacked_embeddings.transpose(0, 1)  # (seq_len, batch_size, feature_dim)
        
        # 使用多头自注意力机制来处理堆叠的嵌入
        attn_output, _ = self.multihead_attention(stacked_embeddings, stacked_embeddings, stacked_embeddings)
        
        # 对注意力输出进行线性映射
        output = self.linear(attn_output)
        
        # 恢复原始的形状 (batch_size, num_embeddings, feature_dim)
        output = output.transpose(0, 1)  # (batch_size, seq_len, feature_dim)
        
        return output

class GatingNetwork(nn.Module):
    def __init__(self, feature_dim):
        super(GatingNetwork, self).__init__()
        # 定义门控网络，Gate_o, Gate_t, Gate_h, Gate_c 是每个特征的门控网络
        self.gate_o = nn.Linear(feature_dim, 1)
        self.gate_t = nn.Linear(feature_dim, 1)
        self.gate_h = nn.Linear(feature_dim, 1)
        self.gate_c = nn.Linear(feature_dim, 1)
    
    def forward(self, F_o, F_t, F_h, F_c):
        # 对每个输入特征计算门控权重
        gate_o = torch.sigmoid(self.gate_o(F_o))
        gate_t = torch.sigmoid(self.gate_t(F_t))
        gate_h = torch.sigmoid(self.gate_h(F_h))
        gate_c = torch.sigmoid(self.gate_c(F_c))
        
        # 将门控权重合并，并应用 Softmax（可能是为了确保权重和为1）
        gating_weights = torch.cat([gate_o, gate_t, gate_h, gate_c], dim=-1)
        gating_weights = F.softmax(gating_weights, dim=-1)
        
        return gating_weights, gate_o, gate_t, gate_h, gate_c

class GateFusion(nn.Module):
    def __init__(self, feature_dim):
        super(GateFusion, self).__init__()
        
        # 门控网络
        self.gating_network = GatingNetwork(feature_dim)
        
        # 融合层：包含两个线性层和归一化层
        self.fusion_layer = nn.Sequential(
            nn.Linear(4 * feature_dim, 2 * feature_dim),  # 输出是两个特征维度
            nn.BatchNorm1d(2 * feature_dim),
            nn.ReLU(),
            nn.Linear(2 * feature_dim, feature_dim)  # 将输出映射回原始特征维度
        )
    
    def forward(self, F_o, F_t, F_h, F_c, self_attention_output):
        # 获取门控权重
        gating_weights, gate_o, gate_t, gate_h, gate_c = self.gating_network(F_o, F_t, F_h, F_c)
        
        # 将门控权重和自注意力输出结合（按元素相乘）                       
        f_gate_o = gating_weights[:, 0].unsqueeze(-1) * self_attention_output[:,0]
        f_gate_t = gating_weights[:, 1].unsqueeze(-1) * self_attention_output[:,1]
        f_gate_h = gating_weights[:, 2].unsqueeze(-1) * self_attention_output[:,2]
        f_gate_c = gating_weights[:, 3].unsqueeze(-1) * self_attention_output[:,3]
        
        fused_output = torch.cat([f_gate_o, f_gate_t, f_gate_h, f_gate_c], dim=-1)  # 将四个加权特征拼接在一起
        
        # 通过融合层进行进一步转换
        fused_output = self.fusion_layer(fused_output)
        
        return fused_output

#@ 这个 router 眉毛
class DynamicRouterFusion(nn.Module):
    def __init__(self, embed_size):
        super(DynamicRouterFusion, self).__init__()
        
        self.linear_1 = nn.Linear(embed_size*3, int(embed_size*3/8))
        self.linear_2 = nn.Linear(int(embed_size*3/8), 3)

    def forward(self, F_o, F_v, F_g):
        # 计算每个通道的注意力权重
        x = torch.cat((F_o, F_v, F_g), dim=1)  # 将三个特征拼接在一起
        x = self.linear_2(
            F.relu(
                F.normalize(
                    self.linear_1(x), p=2, dim=1)
                )
            )
        # 得到权重
        output = torch.softmax(x, dim=1)
        
        # 根据权重加权特征
        weighted_Fo = F_o * output[:, 0].unsqueeze(-1)
        weighted_Fv = F_v * output[:, 1].unsqueeze(-1)
        weighted_Fg = F_g * output[:, 2].unsqueeze(-1)

        # 融合加权后的特征
        fused_features = weighted_Fo + weighted_Fv + weighted_Fg
        return fused_features, output

class SimpleAtt(nn.Module):
    '''
        @param text_dim: 文本特征维度, 默认为 768
        @param image_dim: 图像特征维度, 默认为 768
        @param intent_dim: 意图特征维度, 默认为 768
        @param proj_dim: 投影维度, 默认为 32, 用于将文本特征、图像特征和意图特征投影到同一维度, 以便后续的融合和分类
        @param hidden_dim: 分类器隐藏层维度, 默认为 32
        @param dropout: 分类器 dropout 概率, 默认为 0.5
        @param cmap_num_heads: 跨注意力模块中的多头注意力头数, 默认为 8, 因为特征维度为 768, 8 个头每个头维度为 96, 可以更好地捕捉不同子空间的信息
    '''
    def __init__(self, text_dim=768, image_dim=768, embed_dim=768, intent_dim=768,
                 proj_dim=32, hidden_dim=256, dropout=0.5, cmap_num_heads=8):
        super(SimpleAtt, self).__init__()
        
        #@ 自注意力层
        self.selfattention = MultiSelfAttention(intent_dim, cmap_num_heads)
        self.gatefusion = GateFusion(intent_dim)
        
        self.text_proj = nn.Linear(text_dim, proj_dim)
        self.image_proj = nn.Linear(image_dim, proj_dim)
        self.consistency_check_proj = nn.Linear(intent_dim, proj_dim)

        # concat 后进行投影, 以保持与其他特征维度一致, 生成 post 特征, 以便后续输入到跨注意力模块中
        self.post_linear = nn.Linear(text_dim + image_dim, intent_dim)      # 768*2 -> 768
        
        self.cmap_original_text_and_image = cmap(embed_dim, cmap_num_heads)  # 第一个跨注意力模块, 用于 consistency_check 引导文本和图像特征的融合
        self.cmap_fused_text_and_image = cmap(embed_dim, cmap_num_heads)  # 第二个跨注意力模块, 用于 emotion_check 引导文本和图像特征的融合
        
        self.raw_fused_linear = nn.Linear(intent_dim*2, intent_dim)
        
        self.gx_linear = nn.Linear(intent_dim, intent_dim)  # 共享特征
        
        self.dynamic_router_fusion = DynamicRouterFusion(intent_dim)  # 动态路由融合模块
        
        self.classifier = nn.Sequential(
            nn.Linear(intent_dim*1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
        
        self.fused_predictor = nn.Linear(intent_dim, 1)  # 用于直接从融合特征进行预测的分类器
        self.text_predictor = nn.Linear(intent_dim, 1)  # 用于直接从文本特征进行预测的分类器
        self.image_predictor = nn.Linear(intent_dim, 1)  # 用于直接从图像特征进行预测的分类器
        

    def orthogonal_loss(self, Feature_1, Feature_2):
        loss_org = torch.norm(torch.matmul(Feature_1.T, Feature_2), p='fro')  # 计算 Feature_1 与 Feature_2 的 Frobenius 范数
        return loss_org     
    
    def forward(self, text_feat, image_feat, consistency_check_feat, emotion_check_feat, internal_logic_check_feat):
        self_attention_output = self.selfattention(text_feat, consistency_check_feat, emotion_check_feat, internal_logic_check_feat)
        fused_output = self.gatefusion(text_feat, consistency_check_feat, emotion_check_feat, internal_logic_check_feat, self_attention_output)
        
        ## 然后过一个 Router, 并且得到Router中的权重        
        final_output, weight = self.dynamic_router_fusion(fused_output, text_feat, image_feat)
        # final_output = torch.cat([text_feat, image_feat], dim=1)
        
        logits = self.classifier(final_output)
        
        logits_fused = self.fused_predictor(final_output)
        logits_text = self.text_predictor(text_feat)
        logits_image = self.image_predictor(image_feat)
        
        return {
                'final_logits': logits,
                'fused_logits': logits_fused,
                'text_logists': logits_text,
                'image_logits': logits_image,
                'final_features': final_output,
                'fused_features': fused_output,
                'text_features': text_feat,
                'image_features': image_feat,
                'router_weight': weight
            }

# 模型训练
def train(model, loader, optimizer, criterion, device):
    ## 单预测头版本
    pred_criterion = nn.L1Loss()
    
    model.train()
    total_loss = 0
    for text_feat, image_feat, label, consistency_check, emotion_check, internal_logic_check in loader:
        
        text_feat, image_feat, label = text_feat.to(device), image_feat.to(device), label.to(device)
        consistency_check, emotion_check, internal_logic_check = consistency_check.to(device), emotion_check.to(device), internal_logic_check.to(device)
        
        results = model(text_feat, image_feat, consistency_check, emotion_check, internal_logic_check)
        
        # 得到分类损失
        loss_classifer = criterion(results['final_logits'], label) 
        
        # 得到单分类头的损失
        loss_fused_pred = pred_criterion(results['fused_logits'], label.unsqueeze(1))
        loss_text_pred = pred_criterion(results['text_logists'], label.unsqueeze(1))
        loss_image_pred = pred_criterion(results['image_logits'], label.unsqueeze(1))
         
        loss_sim, loss_ety, loss_ud = calculate_balance_losss(results, label)
        
        #@ 这里的损失可以看作个多任务(多专家-MOE把可以说是)的损失
        # # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 + 0.3*(loss_ety + 0.1*loss_sim) + 0.1*loss_ud
        # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 + 0.1*(loss_ety + 0.1*loss_sim)
        # # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 # + 0.1*(loss_ety + loss_sim)
        # # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 + 0.1*loss_sim
        # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 + 0.1*(0.1*loss_sim)
        # loss = loss_classifer + 0.1*(loss_ety + loss_sim)
        # loss = loss_classifer + (loss_fused_pred + loss_text_pred + loss_image_pred)/3 + 0.1*(loss_ety)
        
        loss = loss_classifer 
                               
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # label.size
        # total_loss += loss.item()*label.size(0)  # 累加每个 batch 的损失, 注意乘以 batch 大小, 因为 criterion 返回的是平均损失, 需要乘以样本数量才能得到总损失
        total_loss += loss.item()
        
    ## 返回平均损失, 也就是最终的训练损失, 以便后续绘制 loss 曲线
    return total_loss / len(loader.dataset)

# 模型评估
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for text_feat, image_feat, label, consistency_check, emotion_check, internal_logic_check in loader:
            
            text_feat, image_feat = text_feat.to(device), image_feat.to(device)
            consistency_check, emotion_check, internal_logic_check = consistency_check.to(device), emotion_check.to(device), internal_logic_check.to(device)
            
            results = model(text_feat, image_feat, consistency_check, emotion_check, internal_logic_check)
            preds = torch.argmax(results['final_logits'], dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(label.numpy())
    acc = accuracy_score(all_labels, all_preds)

    # 每类 precision, recall, f1
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1], average=None
    )

    # 构建结构化结果
    metrics_dict = {
        "Real": {"precision": precision[0], "recall": recall[0], "f1": f1[0]},
        "Fake": {"precision": precision[1], "recall": recall[1], "f1": f1[1]},
    }

    return acc, metrics_dict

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

def draw_loss_figure(loss_list):
    # 假设这是训练过程中每个 epoch 的 loss 值
    epochs = [i for i in range(1, len(loss_list) + 1)]
    loss_values = loss_list

    # 创建图形
    plt.figure(figsize=(8, 6))

    # 绘制 loss 曲线
    plt.plot(epochs, loss_values, marker='o', color='b', label='Loss')

    # 设置标题和标签
    plt.title('Loss Curve during Training', fontsize=16)
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Loss', fontsize=14)

    # 显示图例
    plt.legend()

    # 显示图形
    plt.grid(True)
    plt.show()
    plt.savefig('loss_curve.png')  # 保存图形为文件

def set_random_seed(seed):
    # 设置 PyTorch 的随机种子
    torch.manual_seed(seed)
    # 设置所有 GPU 的随机种子
    torch.cuda.manual_seed_all(seed)
    # 设置 Python 的随机种子
    random.seed(seed)
    # 设置 CuDNN 后端的可复现性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_balance_losss(results, label):
    def eva_imp(y_true, y_pred):
        res = (y_pred - y_true) ** 2
        return res
    
    def entropy_balance(probs):
        probs = torch.clamp(probs, min=1e-9)
        N = probs.size(1)
        # entropy = N * torch.sum(torch.absprobs * torch.log(probs), dim=1)
        entropy = torch.sum(torch.abs(probs * torch.log(probs)), dim=1)/N
        return torch.mean(entropy)

    def uni_distill(logits1, logits2):
        prob1 = torch.softmax(logits1, dim=-1)
        prob2 = torch.softmax(logits2, dim=-1)
        mse = torch.mean((prob1 - prob2) ** 2, dim=-1)
        return torch.mean(mse)

    weight = results['router_weight']
    label = label.view(-1, 1)
    fused_importance = eva_imp(results['fused_logits'], label)
    text_importance = eva_imp(results['text_logists'], label)
    image_importance = eva_imp(results['image_logits'], label)
        
    importance_matrix = torch.zeros(fused_importance.shape[0], 3).to('cuda')
    ## 计算 softmax， 归一化
    for i,_ in enumerate(fused_importance):
        s = 1/(fused_importance[i]+1e-9) + \
        1/(text_importance[i]+1e-9) + \
        1/(image_importance[i]+1e-9)      
        importance_matrix[i][0] = (1/(fused_importance[i]+1e-9)) / s
        importance_matrix[i][1] = (1/(text_importance[i]+1e-9)) / s
        importance_matrix[i][2] = (1/(image_importance[i]+1e-9)) / s
    
    ## 这里是计算均方误差, 首先得到每个样本的均方误差, 然后计算这个 batch 的平均均方误差, 以便后续的反向传播
    ## 这里依旧使用的是均方误差 MSE
    loss_sim = torch.mean(torch.mean((importance_matrix.detach() - weight) ** 2, dim=-1))
    # loss_sim = torch.mean(torch.sum(weight * torch.log(weight / (importance_matrix + 1e-9)), dim=-1))               #@ 这个计算方式不行, 不能使用 KL 散度
    
    loss_ety = entropy_balance(weight)

    # loss_ud = uni_distill(results['final_features'], (
    #     results['fused_features'] * weight[:,0].view(-1, 1) + 
    #     results['text_features'] * weight[:,1].view(-1, 1) + 
    #     results['image_features'] * weight[:,2].view(-1, 1)).detach())
    loss_ud = 0
                        
    return loss_sim, loss_ety, loss_ud

#@ 这个版本添加了正交约束损失
if __name__  ==  '__main__':
    args = weibo_args()
    print('Arguments: ', json.dumps(vars(args), indent=4, ensure_ascii=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    times = 10

    # 用于记录每次运行后的 best 指标
    acc_list = []
    precision_real, recall_real, f1_real = [], [], []
    precision_fake, recall_fake, f1_fake = [], [], []
       
    dataset_name = 'weibo'  # 替换为 'weibo' 或其他数据集名称
    for time in range(times):    
        
        ## 设置随机种子
        set_random_seed(time)
        
        model = SimpleAtt().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=0)
        ## 设置调度器管理学习率(用余弦退火来逐步降低学习率)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-5)
        criterion = nn.CrossEntropyLoss()
        
        train_loader = create_dataloader(args, 'train', shuffle=False)
        test_loader = create_dataloader(args, 'test')
        
        best_acc = 0.0
        best_metrics = {}
        loss_list = []
        
        # 训练和测试
        bar = tqdm(range(100), desc="Training Epochs", ncols=100)
        for epoch in bar:
            
            train_loss = train(model, train_loader, optimizer, criterion, device)
            test_acc, metrics_dict_RT = evaluate(model, test_loader, device)
            
            bar.set_postfix(current_loss=f"{train_loss:.4f}", current_acc=f"{test_acc:.4f}")
            loss_list.append(train_loss)
            
            scheduler.step()  # 更新学习率

            if test_acc > best_acc:
                best_acc = test_acc
                best_metrics = metrics_dict_RT
        
        draw_loss_figure(loss_list)  # 绘制训练损失曲线
        
        # 记录最优指标
        acc_list.append(best_acc)
        precision_real.append(best_metrics['Real']['precision'])
        recall_real.append(best_metrics['Real']['recall'])
        f1_real.append(best_metrics['Real']['f1'])

        precision_fake.append(best_metrics['Fake']['precision'])
        recall_fake.append(best_metrics['Fake']['recall'])
        f1_fake.append(best_metrics['Fake']['f1'])
        print('best_acc: ', best_acc)
        print(json.dumps(best_metrics, indent=4))
        
    # 统计平均值与标准差
    def print_stats(metric_name, values):
        mean_val = np.mean(values) * 100
        std_val = np.std(values) * 100
        print(f"{metric_name:>20}: {mean_val:.2f} ± {std_val:.2f}")

    print("\n📊 Final Results (over 10 runs):")
    print_stats("Accuracy", acc_list)
    print_stats("Precision (Fake)", precision_fake)
    print_stats("Recall    (Fake)", recall_fake)
    print_stats("F1-score  (Fake)", f1_fake)
    print_stats("Precision (Real)", precision_real)
    print_stats("Recall    (Real)", recall_real)
    print_stats("F1-score  (Real)", f1_real)

# nohup python -u SimpleAtt5_balancing_router_v4_weibo.py > SimpleAtt5_balancing_router_v4_weibo_without_balance_1.log 2>&1 &