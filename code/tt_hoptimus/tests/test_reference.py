import torch

from tt_hoptimus.reference.arch import HOPTIMUS0
from tt_hoptimus.reference.hoptimus import build_model, randomize_, stages


def test_full_arch_matches_the_upstream_card():
    m = build_model(HOPTIMUS0, init=False)
    n = sum(p.numel() for p in m.parameters())
    assert 1.10e9 < n < 1.15e9, n  # "1.1B parameter vision transformer"
    assert len(m.blocks) == 40 and m.embed_dim == 1536 and m.blocks[0].attn.num_heads == 24
    assert m.num_reg_tokens == 4 and m.pos_embed.shape == (1, 256, 1536)
    assert HOPTIMUS0.tokens == 261


def test_stages_reproduce_the_timm_forward(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=0)
    x = torch.randn(2, 3, tiny_arch.img, tiny_arch.img)
    s = stages(m, x)
    assert s["embeddings"].shape == (2, tiny_arch.tokens, tiny_arch.dim)
    torch.testing.assert_close(s["cls"], m(x), rtol=0, atol=0)
    blk = s["embeddings"]
    for i in range(tiny_arch.depth):
        blk = blk + s[f"block{i:02d}.attn"]
        torch.testing.assert_close(blk + s[f"block{i:02d}.mlp"], s[f"block{i:02d}"], rtol=1e-6, atol=1e-6)
        blk = s[f"block{i:02d}"]


def test_randomize_makes_branches_matter(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=0)
    s = stages(m, torch.randn(1, 3, tiny_arch.img, tiny_arch.img))
    ratio = s["block00.mlp"].norm() / s["embeddings"].norm()
    assert ratio > 0.05, f"branch is {ratio:.3g} of the residual: LayerScale left at init_values"
