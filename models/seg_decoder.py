# models/seg_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- helpers ----------------
def tokens_to_map(x: torch.Tensor, hw):
    B, L, C = x.shape
    H, W = hw
    assert L == H * W, f"L({L}) != H*W ({H}*{W})"
    return x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

def map_to_tokens(x: torch.Tensor):
    B, C, H, W = x.shape
    return x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)


# ---------------- Attention ----------------
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, xq, xk, xv, attn_bias=None):
        """
        xq: [B, Nq, C]
        xk,xv: [B, Nk, C]
        attn_bias: optional, shape [B, Nk] (per-key bias, e.g. geo prior in [0,1])
        returns: out [B, Nq, C], attn_map_for_logging [B, Nq, Nk] (averaged over heads)
        """
        B, Nq, C = xq.size()
        Nk = xk.size()[1]

        # q,k,v -> [B, heads, N, head_dim]
        q = self.q(xq).reshape(B, Nq, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(xk).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(xv).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        logits = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, Nq, Nk]

        if attn_bias is not None:
            # attn_bias: [B, Nk] -> [B, 1, 1, Nk], add in log-space for stability
            bias = torch.log(attn_bias.unsqueeze(1).unsqueeze(2) + 1e-6)
            logits = logits + bias  # broadcast across heads and queries

        attn = logits.softmax(dim=-1)  # [B, heads, Nq, Nk]
        attn_save = attn.clone()
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # return out and a per-layer attn map for logging: average over heads -> [B, Nq, Nk]
        return x, attn_save.mean(dim=1)


# ---------------- DecoderLayer ----------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward):
        super().__init__()
        self.cross_attn = Attention(d_model, num_heads=nhead, qkv_bias=True, attn_drop=0.1)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(0.0)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.0)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(0.0)

        # per-layer weighting on geo prior bias (learnable)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, tgt, memory, attn_geo=None):
        """
        tgt: [B, Nq, C]
        memory: [B, Nk, C]
        attn_geo: [B, Nk] or None
        """
        # if attn_geo provided, scale it by beta in DecoderLayer (per-layer learnable)
        attn_bias = None
        if attn_geo is not None:
            attn_bias = torch.clamp(attn_geo, min=1e-6, max=1.0)  # ensure safe
            attn_bias = attn_bias * torch.sigmoid(self.beta)  # scale between 0..1 roughly

        # cross attention (incorporates bias before softmax)
        tgt2, attn_map = self.cross_attn(tgt, memory, memory, attn_bias=attn_bias)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # FFN
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        return tgt, attn_map  # attn_map: [B, Nq, Nk]


# ---------------- Decoder ----------------
class Decoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, tgt, memory, attn_geo=None):
        output = tgt
        attns = []
        outputs_per_layer = []
        for layer in self.layers:
            output, attn = layer(output, memory, attn_geo=attn_geo)
            outputs_per_layer.append(output)
            attns.append(attn)
        return outputs_per_layer, attns


# ---------------- SegDecoder ----------------
class SegDecoder(nn.Module):
    def __init__(self, embed_dims=512, num_layers=3, num_heads=8):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layer = DecoderLayer(
                d_model=embed_dims,
                nhead=num_heads,
                dim_feedforward=embed_dims * 4
            )
            layers.append(layer)
        self.decoder = Decoder(layers)

    def forward(self, queries, feat_tokens, attn_geo=None):
        outputs_per_layer, attns_per_layer = self.decoder(queries, feat_tokens, attn_geo=attn_geo)
        return outputs_per_layer, attns_per_layer







# # models/seg_decoder.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# # ---------------- helpers (保持不变) ----------------
# def tokens_to_map(x: torch.Tensor, hw):
#     B, L, C = x.shape
#     H, W = hw
#     assert L == H * W, f"L({L}) != H*W ({H}*{W})"
#     return x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

# def map_to_tokens(x: torch.Tensor):
#     B, C, H, W = x.shape
#     return x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)


# # ---------------- Attention (标准实现) ----------------
# class Attention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = qk_scale or head_dim ** -0.5

#         self.q = nn.Linear(dim, dim, bias=qkv_bias)
#         self.k = nn.Linear(dim, dim, bias=qkv_bias)
#         self.v = nn.Linear(dim, dim, bias=qkv_bias)

#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#          # 新增：可学习 mask bias (head 级别即可)
#         # self.mask_param = nn.Parameter(torch.zeros(1, num_heads, 1, 1))


#     def forward(self, xq, xk, xv):
#         B, Nq, C = xq.size()
#         Nk = xk.size()[1]
        
#         q = self.q(xq).reshape(B, Nq, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
#         k = self.k(xk).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
#         v = self.v(xv).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn_save = attn.clone()
#         # attn = attn + self.mask_param  # 加上 learnable mask bias
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)

#         x = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
        
#         # 返回优化后的Query特征，以及注意力图
#         return x, attn_save.sum(dim=1) / self.num_heads
#         # return x, attn.mean(dim=1)


# # ---------------- DecoderLayer (简洁版) ----------------
# class DecoderLayer(nn.Module):
#     def __init__(self, d_model, nhead, dim_feedforward):
#         super().__init__()
#         # 核心组件1：交叉注意力
#         self.cross_attn = Attention(d_model, num_heads=nhead, qkv_bias=True, attn_drop=0.1)
#         self.norm1 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(0.0)
        
#         # 核心组件2：前馈网络 (FFN)
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.activation = nn.GELU()
#         self.dropout = nn.Dropout(0.0)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout2 = nn.Dropout(0.0)

#     def forward(self, tgt, memory):
#         # 交叉注意力: tgt是Q, memory是K和V
#         tgt2, attn = self.cross_attn(tgt, memory, memory)
#         tgt = tgt + self.dropout1(tgt2)
#         tgt = self.norm1(tgt)
        
#         # 前馈网络
#         tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
#         tgt = tgt + self.dropout2(tgt2)
#         tgt = self.norm2(tgt)


#         return tgt, attn


# # ---------------- Decoder (简洁版) ----------------
# class Decoder(nn.Module):
#     def __init__(self, layers):
#         super().__init__()
#         self.layers = nn.ModuleList(layers)

#     def forward(self, tgt, memory):
#         output = tgt
#         attns = []
#         outputs_per_layer = []
        
#         for layer in self.layers:
#             output, attn = layer(output, memory)
#             outputs_per_layer.append(output)
#             attns.append(attn)
            
#         return outputs_per_layer, attns


# # ---------------- SegDecoder (顶层封装, 简洁版) ----------------
# class SegDecoder(nn.Module):
#     def __init__(self, embed_dims=512, num_layers=3, num_heads=8):
#         super().__init__()
        
#         layers = []
#         for _ in range(num_layers):
#             layer = DecoderLayer(
#                 d_model=embed_dims, 
#                 nhead=num_heads, 
#                 dim_feedforward=embed_dims * 4
#             )
#             layers.append(layer)
            
#         self.decoder = Decoder(layers)

#     def forward(self, queries, feat_tokens):
#         # decoder 返回每一层的输出和注意力图
#         outputs_per_layer, attns_per_layer = self.decoder(queries, feat_tokens)
#         return outputs_per_layer, attns_per_layer