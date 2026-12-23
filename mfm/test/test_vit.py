import pytest
import torch

from mfm.model.vit_model import (
    AttentionHead,
    Head,
    ImagePatcher,
    Reconstruct,
    ViT,
    ViTEncoder,
)
from mfm.utils.misc import load_config


@pytest.fixture
def cfg():
    return load_config("mfm/config/mfm_config.yaml")


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_image_patcher(cfg, bs, img_size, patch_size):
    cfg.ViT.img_size = img_size
    cfg.ViT.patch_size = patch_size
    n_patches = (img_size // patch_size) ** 2
    D = cfg.ViT.embed_dim

    x = torch.randn(bs, 3, img_size, img_size)
    image_patcher = ImagePatcher(cfg)
    out = image_patcher(x)

    assert out.shape == (bs, n_patches + 1, D)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_attention_head(cfg, bs, img_size, patch_size):
    n_patches = (img_size // patch_size) ** 2
    D = cfg.ViT.embed_dim
    n_heads = cfg.ViT.n_heads
    out_dim = D // n_heads

    x = torch.randn(bs, n_patches + 1, D)
    attention_head = AttentionHead(cfg)
    out = attention_head(x)

    assert out.shape == (bs, n_patches + 1, out_dim)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_vit_encoder(cfg, bs, img_size, patch_size):
    n_patches = img_size // patch_size
    D = cfg.ViT.embed_dim

    x = torch.randn(bs, n_patches + 1, D)
    vit_encoder = ViTEncoder(cfg)
    out = vit_encoder(x)

    assert out.shape == x.shape


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_head(cfg, bs, img_size, patch_size):
    n_patches = img_size // patch_size
    D = cfg.ViT.embed_dim
    proj_dim = (patch_size**2) * 3
    cfg.ViT.patch_size = patch_size

    x = torch.randn(bs, n_patches + 1, D)
    head = Head(cfg)
    out = head(x)

    assert out.shape == (bs, n_patches + 1, proj_dim)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_reconstruct(cfg, bs, img_size, patch_size):
    n_patches = (img_size // patch_size) ** 2
    D = (patch_size**2) * 3
    cfg.ViT.img_size = img_size
    cfg.ViT.patch_size = patch_size

    x = torch.randn(bs, n_patches + 1, D)
    reconstruct = Reconstruct(cfg)
    out = reconstruct(x)

    assert out.shape == (bs, 3, img_size, img_size)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 128, 256])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_vit(cfg, bs, img_size, patch_size):
    cfg.ViT.img_size = img_size
    cfg.ViT.patch_size = patch_size

    x = torch.randn(bs, 3, img_size, img_size)
    vit = ViT(cfg)
    out = vit(x)

    assert out.shape == x.shape
