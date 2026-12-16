import torch
import torch.nn as nn
import torch.nn.functional as F

from models.clip import clip
from models.coop import TextEncoder, PromptLearner
from models.seg_decoder import SegDecoder

from peft import get_peft_model, LoraConfig

class KLDivLoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super(KLDivLoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, pred_map, gt_map):
        pred_map_norm = pred_map / (pred_map.sum(dim=(-1, -2), keepdim=True) + self.epsilon)
        gt_map_norm = gt_map / (gt_map.sum(dim=(-1, -2), keepdim=True) + self.epsilon)

        loss = (gt_map_norm * (torch.log(gt_map_norm + self.epsilon) - torch.log(pred_map_norm + self.epsilon))).sum(dim=(-1, -2))

        return loss.mean()

class RegionContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, epsilon=1e-8):
        super().__init__()
        self.temperature = temperature
        self.epsilon = epsilon
        self.cross_entropy_loss = nn.CrossEntropyLoss()

    def forward(self, visual_features, text_features, gt_mask):
        visual_features = F.normalize(visual_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

        B, C, H, W = gt_mask.shape
        _, L, D = visual_features.shape
        patch_h = H // 14
        patch_w = W // 14

        mask_downsampled = F.interpolate(gt_mask, size=(patch_h, patch_w), mode='bilinear', align_corners=False)

        mask_flat = mask_downsampled.view(B, C, -1)
        mask_weights = mask_flat / (mask_flat.sum(dim=-1, keepdim=True) + self.epsilon)

        pooled_visual_features = torch.bmm(mask_weights, visual_features)
        pooled_visual_features = F.normalize(pooled_visual_features, p=2, dim=-1)

        logits = torch.bmm(pooled_visual_features, text_features.transpose(1, 2)) / self.temperature

        labels = torch.arange(C, device=logits.device).long()
        labels = labels.unsqueeze(0).expand(B, -1)

        loss = self.cross_entropy_loss(logits.reshape(-1, C), labels.reshape(-1))

        return loss

class SeedConfidence(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, attn_class):
        attn_norm = (attn_class - attn_class.mean(dim=1, keepdim=True)) / \
                    (attn_class.std(dim=1, keepdim=True) + 1e-6)
        return torch.sigmoid(attn_norm / self.temperature)

class OSDH(nn.Module):
    def __init__(self, dim, top_k=10):
        super().__init__()
        self.top_k = top_k
        self.norm = nn.LayerNorm(dim)
        self.seed_conf = SeedConfidence(temperature=0.15)
        self.propagation_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, dino_dense_tokens, attn_map):
        B, C, L = attn_map.shape

        x = self.norm(dino_dense_tokens)
        x = F.normalize(x, dim=-1)
        sim = torch.bmm(x, x.transpose(1, 2))

        propagated_attn = torch.zeros_like(attn_map)

        for i in range(C):
            attn_i = attn_map[:, i, :]

            _, top_idx = torch.topk(attn_i, self.top_k, dim=-1)

            conf = self.seed_conf(attn_i)
            seed_conf = conf.gather(1, top_idx)

            seed_sim = sim.gather(
                1, top_idx.unsqueeze(-1).expand(-1, -1, L)
            )

            seed_sim = seed_sim * seed_conf.unsqueeze(-1)

            propagated_map, _ = seed_sim.max(dim=1)

            propagated_attn[:, i, :] = attn_i + self.propagation_scale * propagated_map

        return propagated_attn

class HighPassConv2d(nn.Module):
    def __init__(self, c, freeze=True):
        super().__init__()
        self.conv = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
        kernel = torch.tensor([[[[-1, -1, -1],
                                 [-1,  8, -1],
                                 [-1, -1, -1]]]], dtype=torch.float32)
        self.conv.weight.data = kernel.repeat(c, 1, 1, 1)
        if freeze:
            self.conv.requires_grad_(False)
    def forward(self, x):
        return self.conv(x)

class LowPassConv2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)
        kernel = torch.tensor(
            [[ [1, 4, 6, 4, 1],
               [4,16,24,16, 4],
               [6,24,36,24, 6],
               [4,16,24,16, 4],
               [1, 4, 6, 4, 1] ]], dtype=torch.float32)
        kernel = kernel / kernel.sum()
        self.conv.weight.data = kernel.unsqueeze(1).repeat(c, 1, 1, 1)
    def forward(self, x):
        return self.conv(x)

class HFEM(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

        self.spatial = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        ch = x.mean(dim=[2,3])
        ch = self.fc(ch).view(B, C, 1, 1)
        sp = self.spatial(x)
        return x * ch * sp

class LFSM(nn.Module):

    def __init__(self, dim, reduction=8):
        super().__init__()

        self.channel_mlp = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x_map):
        B, D, H, W = x_map.shape

        x_tokens = x_map.flatten(2).transpose(1, 2)
        x_normed_tokens = self.norm(x_tokens)
        x_normed_map = x_normed_tokens.transpose(1, 2).reshape(B, D, H, W)

        w = F.adaptive_avg_pool2d(x_normed_map, 1)

        w = self.channel_mlp(w)

        x_stabilized = x_normed_map * w

        return x_map + x_stabilized

class DASM(nn.Module):

    def __init__(self, embed_dim, num_heads=4, lp_freeze=False):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)

        self.high_pass = HighPassConv2d(embed_dim, freeze=True)
        self.low_pass  = LowPassConv2d(embed_dim)

        self.hfem = HFEM(embed_dim, reduction=4)
        self.lfsm = LFSM(embed_dim, reduction=8)

        if lp_freeze:
            for p in self.low_pass.parameters():
                p.requires_grad = False

        self.high_channel_scale = nn.Parameter(torch.ones(embed_dim) * 0.1)
        self.low_channel_scale  = nn.Parameter(torch.ones(embed_dim) * 0.1)

        self.spatial_gate_conv = nn.Conv2d(embed_dim, 1, kernel_size=3, padding=1)
        self.se_fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.ReLU(),
            nn.Linear(embed_dim // 4, embed_dim),
            nn.Sigmoid()
        )

        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            nn.GELU(),
            nn.Linear(embed_dim*2, embed_dim)
        )
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(self, x, text, h, w):
        B, L, D = x.shape

        injected, _ = self.cross_attn(x, text, text)
        x = self.norm1(x + injected)

        x_map = x.transpose(1,2).reshape(B, D, h, w)

        high = self.high_pass(x_map)
        low  = self.low_pass(x_map)

        high = self.hfem(high)
        low  = self.lfsm(low)

        text_sem = text.mean(dim=1)
        se = self.se_fc(text_sem)

        spatial = torch.sigmoid(self.spatial_gate_conv(x_map))

        se = se.view(B, D, 1, 1)
        gated_high = high * se * spatial * self.high_channel_scale.view(1, D, 1, 1)
        gated_low  = low  * se * spatial * self.low_channel_scale.view(1, D, 1, 1)

        gated_high = gated_high.reshape(B, D, L).transpose(1,2)
        gated_low  = gated_low.reshape(B, D, L).transpose(1,2)

        x = x + gated_high + gated_low

        sa, _ = self.self_attn(x, x, x)
        x = self.norm2(x + sa)
        ff = self.ffn(x)
        x = self.norm3(x + ff)
        return x

def load_clip_to_cpu(backbone_name):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

_LEGACY_STATE_PREFIXES = (
    ("vision_refiner.high_enhance.", "dasm.hfem."),
    ("vision_refiner.low_stabilize.", "dasm.lfsm."),
    ("vision_refiner.", "dasm."),
    ("attn_propagator.", "osdh."),
)

def remap_legacy_state_dict(state_dict):
    if isinstance(state_dict, dict) and isinstance(state_dict.get("model_state_dict"), dict):
        state_dict = state_dict["model_state_dict"]

    remapped = {}
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        for old, new in _LEGACY_STATE_PREFIXES:
            if new_key.startswith(old):
                new_key = new + new_key[len(old):]
                break
        remapped[new_key] = value
    return remapped

class Net(nn.Module):
    def __init__(self, args, input_dim, out_dim, dino_pretrained='dinov2_vitb14'):
        super().__init__()
        self.dino_pretrained = dino_pretrained
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.class_names = args.class_names

        self.embedder = Mlp(in_features=input_dim, hidden_features=int(out_dim), out_features=out_dim, act_layer=nn.GELU, drop=0.)
        self.dino_model = torch.hub.load('facebookresearch/dinov2', dino_pretrained)

        lora_config = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["qkv"],
            lora_dropout=0.05,
            bias="none",
            task_type="FEATURE_EXTRACTION"
        )
        self.dino_model = get_peft_model(self.dino_model, lora_config)
        print("DINOv2 model with LoRA integrated. Trainable parameters:")
        self.dino_model.print_trainable_parameters()

        clip_model = load_clip_to_cpu('ViT-B/16').float()
        classnames = [a.replace('_', ' ') for a in self.class_names]
        self.prompt_learner = PromptLearner(classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.aff_text_encoder = TextEncoder(clip_model)

        self.seg_decoder = SegDecoder(embed_dims=out_dim, num_layers=3,num_heads=8)

        h_feat = args.image_h // 14
        w_feat = args.image_w // 14
        self.dasm = DASM(embed_dim=out_dim)
        self.osdh = OSDH(dim=out_dim,top_k=10)

        self.merge_weight = nn.Parameter(torch.zeros(3))
        self.lln_linear = nn.ModuleList([nn.Linear(input_dim, input_dim) for _ in range(3)])
        self.lln_norm = nn.ModuleList([nn.LayerNorm(input_dim) for _ in range(3)])
        self.lln_norm_1 = nn.LayerNorm(out_dim)
        self.lln_norm_2 = nn.LayerNorm(out_dim)
        self.linear_cls = nn.Linear(input_dim, out_dim)
        self.kld_criterion = KLDivLoss()
        self.contrastive_criterion = RegionContrastiveLoss()

        self._freeze_stages(exclude_key=['embedder', 'ctx', 'seg_decoder', 'lln_', 'lora', 'dasm','osdh'])

    def forward(self, img, label=None, gt_aff=None):
        b, _, h, w = img.shape
        h_feat, w_feat = h // 14, w // 14

        dino_out = self.dino_model.get_intermediate_layers(img, n=3, return_class_token=True)
        dino_dense = dino_out[-1][0]
        dino_dense = self.lln_norm_1(self.embedder(dino_dense))

        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.lln_norm_2(self.aff_text_encoder(prompts, tokenized_prompts))
        text_features = text_features.unsqueeze(0).expand(b, -1, -1)

        dino_cls = dino_out[-1][1]
        dino_cls = self.linear_cls(dino_cls)

        h_feat, w_feat = h // 14, w // 14

        dino_dense = self.dasm(dino_dense, text_features, h=h_feat, w=w_feat)

        text_features, _ = self.seg_decoder(text_features, dino_dense)
        attn = (text_features[-1] @ dino_dense.transpose(-2, -1)) * (self.out_dim ** -0.5)

        attn_1 = self.osdh(dino_dense, attn)
        attn = self.osdh(dino_dense, attn_1)

        logits = F.interpolate(
            attn.reshape(b, -1, h // 14, w // 14),
            size=img.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        if self.training:
            assert label is not None, 'Label should be provided during training'

            pred = torch.sigmoid(logits)

            loss_bce = F.binary_cross_entropy_with_logits(logits, label, reduction='mean')
            loss_kld = self.kld_criterion(pred, label)

            loss_contrastive = self.contrastive_criterion(
                visual_features=dino_dense,
                text_features=text_features[-1],
                gt_mask=label
            )

            loss = loss_bce + 0.7 * loss_kld + 0.5 * loss_contrastive
            loss_dict = {
                'total_loss': loss,
                'bce': loss_bce,
                'kld': loss_kld,
                'contrastive': loss_contrastive,
            }
            return pred, loss_dict

        else:
            pred = torch.sigmoid(logits)
            if gt_aff is not None:
                out = torch.zeros(b, h, w, device=img.device)
                for b_ in range(b):
                    out[b_] = pred[b_, gt_aff[b_]]
                return out
            else:
                return pred

    def _freeze_stages(self, exclude_key=None):
        for n, m in self.named_parameters():
            is_excluded = False
            if exclude_key:
                for key in exclude_key:
                    if key in n:
                        is_excluded = True
                        break
            if not is_excluded:
                m.requires_grad = False

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(remap_legacy_state_dict(state_dict), strict=strict)
