from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ViTConfig:
    height: int = 32  # CIFAR-10 images are 32x32
    width: int = 32
    patch_size: int = 4  # each patch is 4x4 pixels -> (32 / 4) ** 2 = 64 patches
    in_channels: int = 3  # RGB
    num_classes: int = 10
    emb_dim: int = 64  # embedding dimension
    n_heads: int = 4  # attention heads
    n_layers: int = 2  # number of transformer blocks
    ff_mult: int = 4  # feed-forward hidden size = ff_mult * emb_dim
    drop_rate: float = 0.1  # dropout probability

    @property
    def n_patches(self) -> int:
        return (self.height // self.patch_size) * (self.width // self.patch_size)


class PatchEmbedding(nn.Module):
    """Cut the image into patches and turn each patch into a vector of size emb_dim."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        # a conv with kernel = stride = patch_size looks at each patch exactly once
        self.proj = nn.Conv2d(
            in_channels=cfg.in_channels,
            out_channels=cfg.emb_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )

    def forward(self, images):
        # images: (batch, in_channels, height, width)
        x = self.proj(images)  # (batch, emb_dim, height / patch_size, width / patch_size)
        x = x.flatten(2)  # (batch, emb_dim, n_patches)
        return x.transpose(1, 2)  # (batch, n_patches, emb_dim)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))  # gamma, (emb_dim,)
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # beta, (emb_dim,)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (batch, seq_len, 1)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)  # (batch, seq_len, emb_dim)
        return self.scale * x_norm + self.shift  # (batch, seq_len, emb_dim)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        emb_dim = cfg.emb_dim
        assert emb_dim % cfg.n_heads == 0, "emb_dim must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.head_dim = emb_dim // cfg.n_heads

        self.W_q = nn.Linear(emb_dim, emb_dim)
        self.W_k = nn.Linear(emb_dim, emb_dim)
        self.W_v = nn.Linear(emb_dim, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.drop = nn.Dropout(cfg.drop_rate)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        B, T, _ = x.shape

        # project, then split heads -> (batch, n_heads, seq_len, head_dim)
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # scores -> (batch, n_heads, seq_len, seq_len); no mask: every patch sees every other patch
        scores = q @ k.transpose(2, 3) / self.head_dim**0.5
        weights = self.drop(torch.softmax(scores, dim=-1))

        # weighted sum of values, then merge heads -> (batch, seq_len, emb_dim)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)  # (batch, seq_len, emb_dim)


class FeedForward(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        hidden = cfg.ff_mult * cfg.emb_dim
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, hidden),  # expand
            nn.GELU(),
            nn.Linear(hidden, cfg.emb_dim),  # project back
        )

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        return self.layers(x)  # (batch, seq_len, emb_dim)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.att = MultiHeadAttention(cfg)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.drop_rate)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        x = x + self.drop(self.att(self.norm1(x)))  # (batch, seq_len, emb_dim)
        x = x + self.drop(self.ff(self.norm2(x)))  # (batch, seq_len, emb_dim)
        return x  # (batch, seq_len, emb_dim)


class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.patch_emb = PatchEmbedding(cfg)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.emb_dim) * 0.02)  # learnable "summary" token
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.n_patches + 1, cfg.emb_dim) * 0.02)  # one vector per position
        self.drop = nn.Dropout(cfg.drop_rate)
        self.blocks = nn.Sequential(*[TransformerEncoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = LayerNorm(cfg.emb_dim)
        self.head = nn.Linear(cfg.emb_dim, cfg.num_classes)

    def forward(self, images):
        # images: (batch, in_channels, height, width)
        batch = images.shape[0]
        x = self.patch_emb(images)  # (batch, n_patches, emb_dim)
        cls = self.cls_token.expand(batch, -1, -1)  # (batch, 1, emb_dim)
        x = torch.cat([cls, x], dim=1)  # (batch, n_patches + 1, emb_dim)
        x = self.drop(x + self.pos_emb)  # (batch, n_patches + 1, emb_dim)
        x = self.blocks(x)  # (batch, n_patches + 1, emb_dim)
        x = self.final_norm(x)  # (batch, n_patches + 1, emb_dim)
        logits = self.head(x[:, 0])  # (batch, num_classes): only the cls token is classified
        return logits


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ViTConfig()
    model = ViT(cfg).to(device)
    images = torch.randn(2, cfg.in_channels, cfg.height, cfg.width).to(device)  # (batch=2, 3, 32, 32)
    logits = model(images)
    print(images.shape, "->", logits.shape)  # (2, 3, 32, 32) -> (2, 10)
