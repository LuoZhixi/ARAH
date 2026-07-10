import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from model.clip_model.model import load_download_clip, Transformer
from FineTuning import CrossModalReliabilityFusion
from aligner import SharedSpecificAligner


class MLPLayer(nn.Module):
    """
    LND - LND or ND - ND
    """

    def __init__(self, dim_list, dropout=0., activation='relu'):
        super().__init__()

        if activation == 'relu':
            self.activation_layer = nn.ReLU()
        elif activation == 'gelu':
            self.activation_layer = nn.GELU()
        else:
            pass

        self.mlp = nn.Sequential()

        for i in range(len(dim_list) - 2):
            _in = dim_list[i]
            _out = dim_list[i + 1]

            self.mlp.add_module(f"linear_{i}", nn.Linear(_in, _out))
            self.mlp.add_module(f"activate_{i}", self.activation_layer)
            self.mlp.add_module(f"dropout_{i}", nn.Dropout(p=dropout))

        self.mlp.add_module(f"linear_final", nn.Linear(dim_list[-2], dim_list[-1]))

    def forward(self, x):
        return self.mlp(x)


class HashingEncoder(nn.Module):
    """
    hashing encoder, linear projection & tach.
    """

    def __init__(self, org_dim, k_bits, ):
        super().__init__()
        self.fc = nn.Linear(org_dim, k_bits)

    def forward(self, x):
        return torch.tanh(self.fc(x))


class HashingDecoder(nn.Module):
    """
    hashing decoder, MLP & tach.
    """

    def __init__(self, org_bit_dim, recon_bit_dim):
        super().__init__()
        self.mlp = MLPLayer(dim_list=[org_bit_dim, recon_bit_dim, recon_bit_dim])

    def forward(self, x):
        return torch.tanh(self.mlp(x))


class HashingModel(nn.Module):
    """
    Hashing model
    """

    def __init__(self, clip_info=None, args=None):
        super().__init__()

        self.auxiliary_bit_dim = auxiliary_bit_dim = args.auxiliary_bit_dim
        
        clip_embed_dim = clip_info['embed_dim']

        self.k_bits_list = list(map(int, args.k_bits_list.split(",")))  # str -> list

        self.extend_bits_list = []
        self.extend_bits_list.extend(self.k_bits_list)
        self.extend_bits_list.append(self.auxiliary_bit_dim)

        # share weight.
        self.hash_encoders = nn.ModuleList(
            HashingEncoder(org_dim=clip_embed_dim, k_bits=one)
            for one in self.extend_bits_list
        )
        # share weight.
        self.hash_decoders = nn.ModuleList(
            HashingDecoder(one, auxiliary_bit_dim)
            for one in self.k_bits_list
        )

    def forward(self, img_cls, txt_eos, m1, m2):

        output_dict = {}

        output_dict['img_cls_hash'] = {}
        output_dict['txt_cls_hash'] = {}

        output_dict['img_cls_hash_recon'] = {}
        output_dict['txt_cls_hash_recon'] = {}

        for i, one in enumerate(self.extend_bits_list):
            img_cls_hash = self.hash_encoders[i](img_cls)
            txt_cls_hash = self.hash_encoders[i](txt_eos)

            output_dict['img_cls_hash'][one] = img_cls_hash
            output_dict['txt_cls_hash'][one] = txt_cls_hash

            if one != self.auxiliary_bit_dim:
                img_cls_hash_recon = self.hash_decoders[i](img_cls_hash)
                txt_cls_hash_recon = self.hash_decoders[i](txt_cls_hash)
                output_dict['img_cls_hash_recon'][one] = img_cls_hash_recon
                output_dict['txt_cls_hash_recon'][one] = txt_cls_hash_recon

        return output_dict


class CMCL(nn.Module):
    def __init__(self, args=None):
        super(CMCL, self).__init__()
        self.args = args
        self.clip, clip_info = load_download_clip(self.args.clip_path)

        # freeze CLIP
        if self.args.is_freeze_clip:
            for n, p in self.clip.named_parameters():
                p.requires_grad = False

        self.FineTuning = CrossModalReliabilityFusion(dim=clip_info['embed_dim'], transformer_layers=2, heads=16)

        self.aligner = SharedSpecificAligner(feat_dim=clip_info['embed_dim'])

        self.hash = HashingModel(clip_info=clip_info, args=args)

    def forward(self, image, text, key_padding_mask, image_gen, text_gen, key_padding_mask_gen, m1, m2):
        img_tokens, _, img_cls = self.clip.encode_image(image)
        img_tokens_gen, _, img_cls_gen = self.clip.encode_image(image_gen)
        txt_tokens, _, new_key_padding_mask, txt_eos = self.clip.encode_text(text, key_padding_mask)
        txt_tokens_gen, _, new_key_padding_mask_gen, txt_eos_gen = self.clip.encode_text(text_gen, key_padding_mask_gen)

        img_dict = {"img_tokens": img_tokens, "img_cls": img_cls, "img_tokens_gen": img_tokens_gen, "img_cls_gen": img_cls_gen}
        txt_dict = {"txt_tokens": txt_tokens, "txt_eos": txt_eos, "txt_tokens_gen": txt_tokens_gen, "txt_eos_gen": txt_eos_gen}

        img_cls_feature, img_tokens_feature, txt_eos_feature, txt_tokens_feature = \
            self.FineTuning(img_dict, txt_dict, m1, m2)

        align_outputs = self.aligner(img_cls_feature, img_tokens_feature.permute(1, 0, 2),
                                     txt_eos_feature, txt_tokens_feature.permute(1, 0, 2))
        total_loss = self.aligner.compute_loss(align_outputs)

        output_dict = self.hash(align_outputs["z_img_shared"], align_outputs["z_txt_shared"], m1, m2)

        # 对齐损失
        output_dict["cmsd_loss"] = total_loss

        return output_dict


