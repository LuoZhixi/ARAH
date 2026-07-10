import torch
import torch.nn as nn
import torch.nn.functional as F
from model.clip_model.model import Transformer


###########################################
# ########## 跨模态可靠性感知增强 ######### #
###########################################

class CrossModalReliabilityFusion(nn.Module):
    def __init__(self, dim=512, transformer_layers=2, heads=8):
        super().__init__()
        self.dim = dim

        self.image_RAF = ReliabilityAwareFusion(dim)
        self.text_RAF = ReliabilityAwareFusion(dim)

        self.te_i = Transformer(heads=heads, layers=transformer_layers, width=dim)
        self.te_t = Transformer(heads=heads, layers=transformer_layers, width=dim)

    def forward(self, img_dict, txt_dict, m1, m2):
        # ===== 原始 =====
        img_cls = img_dict["img_cls"]
        img_tokens = img_dict["img_tokens"]
        txt_cls = txt_dict["txt_eos"]
        txt_tokens = txt_dict["txt_tokens"]

        # ===== 生成 =====
        img_cls_gen = img_dict["img_cls_gen"]
        img_tokens_gen = img_dict["img_tokens_gen"]
        txt_cls_gen = txt_dict["txt_eos_gen"]
        txt_tokens_gen = txt_dict["txt_tokens_gen"]

        # ===== 原始/生成数据拼接 =====
        image = torch.cat([img_cls.unsqueeze(1), img_tokens.transpose(0, 1)], dim=1)  # [B, L_i+1, D]
        text = torch.cat([txt_cls.unsqueeze(1), txt_tokens.transpose(0, 1)], dim=1)  # [B, L_t+1, D]
        image_gen = torch.cat([img_cls_gen.unsqueeze(1), img_tokens_gen.transpose(0, 1)], dim=1)
        text_gen = torch.cat([txt_cls_gen.unsqueeze(1), txt_tokens_gen.transpose(0, 1)], dim=1)

        filled_image = image.clone()
        filled_text = text.clone()

        # 1. 构造候选集：[B,2,S,D]，2=原始+生成
        image_k = torch.stack([image, image_gen], dim=1)  # 图像候选
        text_k = torch.stack([text, text_gen], dim=1)    # 文本候选

        # 2. 生成样本有效性掩码（1=有效，0=无效）
        valid_mask = ((m1 == 1) & (m2 == 1)).squeeze(-1)  # 完备样本掩码
        img_missing_mask = ((m1 == 0) & (m2 == 1)).squeeze(-1)  # 图像缺失掩码
        txt_missing_mask = ((m2 == 0) & (m1 == 1)).squeeze(-1)  # 文本缺失掩码

        # 3. 统一路由处理
        # 图像融合：传入掩码，让门控自动处理
        fused_img, route_img = self.image_RAF(text[valid_mask], image_k[valid_mask])
        fused_txt, route_txt = self.text_RAF(image[valid_mask], text_k[valid_mask])

        # 4. 完备样本融合，缺失样本自适应填充
        filled_image[valid_mask] = fused_img
        filled_image[img_missing_mask] = image_gen[img_missing_mask]  # 缺失时用生成数据
        filled_text[valid_mask] = fused_txt
        filled_text[txt_missing_mask] = text_gen[txt_missing_mask]

        # ===== Transformer =====
        img_seq = filled_image.permute(1, 0, 2)
        txt_seq = filled_text.permute(1, 0, 2)

        img_out, _ = self.te_i(img_seq)
        txt_out, _ = self.te_t(txt_seq)

        img_cls_out = img_out[0]
        txt_cls_out = txt_out[0]

        return img_cls_out, img_out[1:], txt_cls_out, txt_out[1:]


class EnergyNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x):
        return torch.relu(self.net(x)).squeeze(-1)  # [B]


class ReliabilityRouter(nn.Module):
    def __init__(self, feat_dim=2):  # 输入特征维度：deltaE(1维) + sim(1维)
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim * 4),
            nn.LayerNorm(feat_dim * 4),
            nn.ReLU(),
            nn.Linear(feat_dim * 4, feat_dim),  # 输出2个权重：原始数据权重 + 生成数据权重
        )

    def forward(self, deltaE, sim):
        # 1. 拼接判别特征
        feat = torch.cat([
            deltaE[:, 0:1],  # 候选0（原始数据）的能量差 → [B,1]
            deltaE[:, 1:2],  # 候选1（生成数据）的能量差 → [B,1]
            sim[:, 0:1],  # 候选0（原始数据）的相似度   → [B,1]
            sim[:, 1:2]  # 候选1（生成数据）的相似度   → [B,1]
        ], dim=-1)  # 最终 feat: [B, c*2=4]
        logits = self.gate(feat)  # [B,c*2] → [B,K]
        routing_weight = F.softmax(logits, dim=1)
        return routing_weight


class ReliabilityAwareFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.energy = EnergyNetwork(dim)  # 能量网络，输入特征维度为dim，输出能量分数

        # 动态门控
        self.router = ReliabilityRouter(feat_dim=2)

    # Representation Quality Estimator
    def Energy(self, x):
        return self.energy(x)

    def forward(self, cond, candidates):
        """
        cond: [B,S,D] 另一模态特征
        candidates: [B,K,S,D] 候选特征（K=2：原始+生成）
        mask: [B] 样本有效性掩码（1=有效，0=无效）
        """
        # 1. 计算均值特征
        cond_mean = cond.mean(dim=1)            # [B,D]
        cand_mean = candidates.mean(dim=2)      # [B,K,D]

        # 2. 计算能量差和余弦相似度
        E_cond = self.Energy(cond_mean).unsqueeze(1)   # [B,1]
        E_cand = self.Energy(cand_mean)                # [B,K]
        deltaE = torch.abs(E_cand - E_cond)             # [B,K]

        sim = F.cosine_similarity(cand_mean, cond_mean.unsqueeze(1).expand_as(cand_mean), dim=-1)  # [B,K]

        # 3. 路由权重
        routing_weight = self.router(deltaE, sim)  # [B,2] → 原始权重w1，生成权重w2

        # 5. 动态融合：权重加权求和
        out = torch.einsum('bksd,bk->bsd', candidates, routing_weight)

        return out, routing_weight
