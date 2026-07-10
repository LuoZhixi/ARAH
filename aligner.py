import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim * 4),
            nn.GELU(),
            nn.Linear(in_dim * 4, in_dim)
        )

    def forward(self, x):
        return self.net(x)


class SharedSpecificAligner(nn.Module):

    def __init__(
            self,
            feat_dim=512,
            temperature=0.07
    ):
        super().__init__()

        self.temperature = temperature

        # shared encoder
        self.img_shared_encoder = MLPEncoder(feat_dim)
        self.txt_shared_encoder = MLPEncoder(feat_dim)

        # specific encoder
        self.img_specific_encoder = MLPEncoder(feat_dim)
        self.txt_specific_encoder = MLPEncoder(feat_dim)

        # reconstruction
        self.img_decoder = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim)
        )
        self.txt_decoder = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim)
        )

    def token_pooling(self, cls_feat, tokens):
        token_feat = tokens.mean(dim=1)
        feat = cls_feat + token_feat

        return feat

    def forward(self, img_cls, img_tokens, txt_eos, txt_tokens):

        img_feat = self.token_pooling(img_cls, img_tokens)
        txt_feat = self.token_pooling(txt_eos, txt_tokens)

        z_img_shared = self.img_shared_encoder(img_feat)
        z_txt_shared = self.txt_shared_encoder(txt_feat)

        z_img_specific = self.img_specific_encoder(img_feat)
        z_txt_specific = self.txt_specific_encoder(txt_feat)

        img_recon = self.img_decoder(torch.cat([z_img_shared, z_img_specific], dim=-1))
        txt_recon = self.txt_decoder(torch.cat([z_txt_shared, z_txt_specific], dim=-1))

        align_outputs = {
            "img_feat": img_feat,
            "txt_feat": txt_feat,

            "z_img_shared": z_img_shared,
            "z_txt_shared": z_txt_shared,

            "z_img_specific": z_img_specific,
            "z_txt_specific": z_txt_specific,

            "img_recon": img_recon,
            "txt_recon": txt_recon
        }

        return align_outputs

    def contrastive_loss(self, z_img, z_txt):
        z_img = F.normalize(z_img, dim=-1)
        z_txt = F.normalize(z_txt, dim=-1)

        logits = (z_img @ z_txt.t()) / self.temperature

        labels = torch.arange(logits.size(0), device=logits.device)

        loss_i = F.cross_entropy(logits, labels)

        loss_t = F.cross_entropy(logits.t(), labels)

        return (loss_i + loss_t) / 2

    def orthogonal_loss(self,z_shared, z_specific):
        z_shared = F.normalize(z_shared, dim=-1)

        z_specific = F.normalize( z_specific, dim=-1)

        loss = (z_shared * z_specific).sum(dim=-1).pow(2).mean()

        return loss

    def compute_loss(self, outputs):

        loss_shared = self.contrastive_loss(outputs["z_img_shared"], outputs["z_txt_shared"])

        loss_orth = (
                self.orthogonal_loss(outputs["z_img_shared"], outputs["z_img_specific"])
                + self.orthogonal_loss(outputs["z_txt_shared"],outputs["z_txt_specific"])
        )

        loss_recon = (
                F.mse_loss(outputs["img_recon"], outputs["img_feat"])
                + F.mse_loss(outputs["txt_recon"], outputs["txt_feat"])
        )

        # total
        total_loss = loss_shared + loss_recon + loss_orth

        return total_loss
