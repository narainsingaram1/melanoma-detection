"""
Stronger backbones for experiments/train_multi.py (timm).

Every model takes the cached square image normalised with the ImageNet mean/std; `Resized` brings it
to the size the backbone expects. PanDerm (Yan et al., Nature Medicine 2025) is CC-BY-NC-ND 4.0, non-commercial
research only: it is a private benchmark here and must not be deployed, shared or used as a distillation teacher.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (timm id, input size or None for the cached size, may be deployed)
TIMM = {
    'convnext_tiny_22k': ('convnext_tiny.fb_in22k_ft_in1k', None, True),
    'convnext_base_22k': ('convnext_base.fb_in22k_ft_in1k', None, True),
    'dinov2_base': ('vit_base_patch14_reg4_dinov2.lvd142m', 280, True),
    'dinov2_base_378': ('vit_base_patch14_reg4_dinov2.lvd142m', 378, True),      # 27 x 27 patches
    'effb0_288': ('efficientnet_b0.ra_in1k', 288, True),                          # small website candidates
    'nano_288': ('convnext_nano.in12k_ft_in1k', 288, True),
    'panderm_large': ('vit_large_patch16_224', 224, False),
}
PANDERM_DRIVE_ID = '1SwEzaOlFV_gBKf2UzeowMC8z9UH7AQbE'


class Resized(nn.Module):
    def __init__(self, net, size):
        super().__init__()
        self.net, self.size = net, size

    def forward(self, x):
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', antialias=True, align_corners=False)
        return self.net(x)


def sincos_pos_embed(dim, h, w):
    """PanDerm's fixed position code, including its axis order (the 'w' half follows the first grid axis)."""
    gw, gh = torch.meshgrid(torch.arange(w, dtype=torch.float32), torch.arange(h, dtype=torch.float32), indexing='ij')
    om = 1.0 / (10000.0 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    a, b = gw.flatten()[:, None] * om, gh.flatten()[:, None] * om
    return torch.cat([torch.zeros(1, 1, dim), torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], 1)[None]], 1)


def convert_panderm(sd, model):
    """PanDerm (BEiT/CAE-style) encoder weights -> timm ViT names. Returns a full state dict except the head."""
    if 'model' in sd and isinstance(sd['model'], dict):
        sd = sd['model']
    enc = {k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')}
    sd = enc or sd
    out = {}
    for k in ('cls_token', 'patch_embed.proj.weight', 'patch_embed.proj.bias'):
        out[k] = sd[k]
    pe = sincos_pos_embed(model.embed_dim, *model.patch_embed.grid_size)
    if 'pos_embed' in sd and sd['pos_embed'].shape == pe.shape:
        assert torch.allclose(sd['pos_embed'].float(), pe, atol=1e-3), 'unexpected position code'
    out['pos_embed'] = pe
    for i in range(len(model.blocks)):
        b = f'blocks.{i}.'
        q, v = sd[b + 'attn.q_bias'], sd[b + 'attn.v_bias']
        out[b + 'attn.qkv.weight'] = sd[b + 'attn.qkv.weight']
        out[b + 'attn.qkv.bias'] = torch.cat([q, torch.zeros_like(q), v])
        out[b + 'ls1.gamma'], out[b + 'ls2.gamma'] = sd[b + 'gamma_1'], sd[b + 'gamma_2']
        for m in ('norm1', 'norm2', 'attn.proj', 'mlp.fc1', 'mlp.fc2'):
            for p in ('weight', 'bias'):
                out[f'{b}{m}.{p}'] = sd[f'{b}{m}.{p}']
        assert not any(k.startswith(b) and 'relative_position_bias_table' in k for k in sd), 'relative positions not supported'
    for p in ('weight', 'bias'):
        out[f'norm.{p}'] = sd[f'norm.{p}']
    return out


def panderm_path():
    return os.environ.get('PANDERM_WEIGHTS', '/tmp/weights/panderm_large.pth')


def build(arch, num_classes=7, pretrained=True, drop_path=0.0):
    import timm
    tid, size, _ = TIMM[arch]
    if arch == 'panderm_large':
        net = timm.create_model(tid, pretrained=False, num_classes=num_classes, init_values=0.1, drop_path_rate=drop_path, class_token=True)
        if pretrained:
            sd = convert_panderm(torch.load(panderm_path(), map_location='cpu', weights_only=True), net)
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert not unexpected and set(missing) == {'head.weight', 'head.bias'}, (missing, unexpected)
        net.pos_embed.requires_grad_(False)
    else:
        kw = {'img_size': size} if size and tid.startswith('vit') else {}
        net = timm.create_model(tid, pretrained=pretrained, num_classes=num_classes, drop_path_rate=drop_path, **kw)
    return Resized(net, size)


def param_groups(model, lr, wd, layer_decay):
    """AdamW groups with the learning rate shrinking towards the input; no decay on norms, biases, tokens."""
    from timm.optim import param_groups_layer_decay
    skip = model.net.no_weight_decay() if hasattr(model.net, 'no_weight_decay') else set()
    gs = param_groups_layer_decay(model.net, weight_decay=wd, no_weight_decay_list=skip, layer_decay=layer_decay)
    return [{'params': g['params'], 'lr': lr * g['lr_scale'], 'weight_decay': g['weight_decay']} for g in gs]
