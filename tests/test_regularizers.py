"""Unit tests for ZILA non-interference regularizers (offline, CPU-safe, fast)."""

from __future__ import annotations

import torch
import torch.nn as nn

from umcc_kit.regularizers import (
    DEFAULT_UNLABELED_PROSE,
    lora_l2sp_loss,
    usak_lora_kl_loss,
)


class _DummyLoRA(nn.Module):
    def __init__(self, in_f: int = 32, out_f: int = 24, rank: int = 4, scale: float = 2.0):
        super().__init__()
        self.scale = scale
        self.lora_A = nn.Parameter(torch.randn(rank, in_f))
        self.lora_B = nn.Parameter(torch.randn(out_f, rank))


class _DummyPEFTLoRA(nn.Module):
    def __init__(self, in_f: int = 32, out_f: int = 24, rank: int = 4, scale: float = 1.5):
        super().__init__()
        self.scaling = {"default": scale}
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_f, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_f, bias=False)})


class _TinyToggleLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.base = nn.Linear(dim, vocab, bias=False)
        self.lora_A = nn.Parameter(torch.randn(4, dim) * 0.1)
        self.lora_B = nn.Parameter(torch.randn(vocab, 4) * 0.1)
        self.enabled = True

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.emb(input_ids)
        logits = self.base(h)
        if self.enabled:
            logits = logits + (h @ self.lora_A.T) @ self.lora_B.T
        return type("Out", (), {"logits": logits})()


def test_lora_l2sp_matches_bruteforce_custom():
    torch.manual_seed(0)
    mods = [_DummyLoRA(32, 24, 4, scale=2.0), _DummyLoRA(16, 48, 8, scale=0.5)]
    gamma = 1.25
    fast = lora_l2sp_loss(mods, gamma=gamma)
    brute = gamma * torch.stack([((m.lora_B @ m.lora_A) * m.scale).pow(2).sum() for m in mods]).mean()
    assert torch.allclose(fast, brute, atol=1e-4, rtol=1e-4)
    fast.backward()
    assert mods[0].lora_A.grad is not None and mods[0].lora_B.grad is not None


def test_lora_l2sp_matches_bruteforce_peft_style():
    torch.manual_seed(1)
    mods = [_DummyPEFTLoRA(32, 24, 4, scale=1.5), _DummyPEFTLoRA(20, 20, 4, scale=2.0)]
    gamma = 0.75
    fast = lora_l2sp_loss(mods, gamma=gamma)
    brute = gamma * torch.stack([
        ((m.lora_B["default"].weight @ m.lora_A["default"].weight) * m.scaling["default"]).pow(2).sum()
        for m in mods
    ]).mean()
    assert torch.allclose(fast, brute, atol=1e-4, rtol=1e-4)


def test_lora_l2sp_zero_gamma():
    mods = [_DummyLoRA()]
    loss = lora_l2sp_loss(mods, gamma=0.0)
    assert float(loss.item()) == 0.0


def test_usak_lora_kl_loss_gradient_and_zero_at_identity():
    torch.manual_seed(2)
    lm = _TinyToggleLM()
    ids = torch.randint(0, 64, (2, 12))

    def _toggle(flag: bool):
        lm.enabled = flag

    loss = usak_lora_kl_loss(lm, _toggle, ids, kl_lambda=3.0)
    assert loss.item() > 0.0
    loss.backward()
    assert lm.lora_A.grad is not None and lm.lora_B.grad is not None

    with torch.no_grad():
        lm.lora_B.zero_()
    zero_loss = usak_lora_kl_loss(lm, _toggle, ids, kl_lambda=3.0)
    assert zero_loss.item() < 1e-6


def test_default_unlabeled_prose_nonempty():
    assert len(DEFAULT_UNLABELED_PROSE) >= 12
    assert all(len(s) > 80 for s in DEFAULT_UNLABELED_PROSE)
