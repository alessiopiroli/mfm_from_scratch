import torch
import torch.nn as nn


class ViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.image_patcher = ImagePatcher(self.cfg)

    def forward(self, x):
        x = self.image_patcher(x)

        return x


class ImagePatcher(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.img_size = self.cfg.ViT.img_size
        self.patch_size = self.cfg.ViT.patch_size
        self.embed_dim = self.cfg.ViT.embed_dim
        self.lin_in = (self.patch_size**2) * 3
        self.lin_out = self.embed_dim
        self.n_patches = (self.img_size // self.patch_size) ** 2

        self.unfold = nn.Unfold(kernel_size=self.patch_size, stride=self.patch_size)
        self.linear_proj = nn.Linear(self.lin_in, self.lin_out)

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        self.pos_emb = nn.Parameter(
            torch.randn(1, self.n_patches + 1, self.embed_dim) * 0.02
        )

    def forward(self, x):
        x = self.unfold(x).transpose(-2, -1)
        x = self.linear_proj(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=-2)
        x = x + self.pos_emb

        return x


class AttentionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.ViT.embed_dim
        self.n_heads = self.cfg.ViT.n_heads
        self.head_dim = self.embed_dim // self.n_heads

        self.query = nn.Linear(self.embed_dim, self.head_dim)
        self.key = nn.Linear(self.embed_dim, self.head_dim)
        self.value = nn.Linear(self.embed_dim, self.head_dim)

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attn = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / (self.out_dim**0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = attn @ V

        return attn
