"""
Core UMCC Plugin Specification (.umcc) & Projectors:
  - BOSProtectedLayer0MLP : Recommended for multi-token sensory transplant (natural non-interference).
  - CachedBOSKVMMProj     : Supported for auditing & extreme k=1 bottleneck readout.
  - UMCCPlugin            : Self-contained manifest + weights bundle for plug-and-play loading.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * n).to(x.dtype) * self.weight


class BOSProtectedLayer0MLP(nn.Module):
    """UMCC standard Layer-0 2-layer MLP projector (compatible with llama.cpp mmproj concept)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 1200):
        super().__init__()
        self.norm = RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.dim() == 2:
            u = u.unsqueeze(1)
        return self.fc2(self.act(self.fc1(self.norm(u))))


class CachedBOSKVMMProj(nn.Module):
    """UMCC Cached-BOS Pre-RoPE Low-Rank All-Layer KV Projector (single batched einsum)."""

    def __init__(self, in_dim: int, num_layers: int, num_kv_heads: int, head_dim: int, rank: int = 64):
        super().__init__()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.norm = RMSNorm(in_dim)
        self.k_A = nn.Parameter(torch.randn(num_layers, in_dim, rank) * (1.0 / math.sqrt(in_dim)))
        self.k_B = nn.Parameter(torch.randn(num_layers, rank, self.kv_dim) * 0.02)
        self.k_bias = nn.Parameter(torch.zeros(num_layers, self.kv_dim))
        self.v_A = nn.Parameter(torch.randn(num_layers, in_dim, rank) * (1.0 / math.sqrt(in_dim)))
        self.v_B = nn.Parameter(torch.randn(num_layers, rank, self.kv_dim) * 0.02)
        self.v_bias = nn.Parameter(torch.zeros(num_layers, self.kv_dim))
        self._bos_k: Optional[List[torch.Tensor]] = None
        self._bos_v: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def precompute_bos(self, llm: AutoModelForCausalLM, bos_id: int, device: str = "cuda"):
        bos_ids = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        bos_cache = llm(input_ids=bos_ids, use_cache=True, logits_to_keep=1).past_key_values
        self._bos_k = [bos_cache.layers[l].keys.detach().clone() for l in range(self.num_layers)]
        self._bos_v = [bos_cache.layers[l].values.detach().clone() for l in range(self.num_layers)]

    def build_cached_bos_cache(self, llm: AutoModelForCausalLM, u: torch.Tensor) -> DynamicCache:
        assert self._bos_k is not None, "Call precompute_bos() first"
        B, M, _ = u.shape
        device, dtype = u.device, u.dtype
        un = self.norm(u)
        k_pre = torch.einsum("lbsr,lro->lbso", torch.einsum("bsd,ldr->lbsr", un, self.k_A), self.k_B) + self.k_bias[:, None, None, :]
        v_all = torch.einsum("lbsr,lro->lbso", torch.einsum("bsd,ldr->lbsr", un, self.v_A), self.v_B) + self.v_bias[:, None, None, :]
        k_pre = k_pre.view(self.num_layers, B, M, self.num_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v_all = v_all.view(self.num_layers, B, M, self.num_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        pos = torch.arange(1, 1 + M, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        cos, sin = llm.model.rotary_emb(torch.empty((B, M, self.head_dim), device=device, dtype=dtype), pos)
        cos, sin = cos.to(dtype), sin.to(dtype)
        half = self.head_dim // 2
        k_rot = torch.cat((-k_pre[..., half:], k_pre[..., :half]), dim=-1)
        k_post = (k_pre * cos[None, :, None, :, :]) + (k_rot * sin[None, :, None, :, :])
        merged = DynamicCache()
        for l in range(self.num_layers):
            bk = self._bos_k[l].expand(B, -1, -1, -1)
            bv = self._bos_v[l].expand(B, -1, -1, -1)
            merged.update(torch.cat([bk, k_post[l]], dim=2), torch.cat([bv, v_all[l]], dim=2), l)
        return merged


@dataclass
class PluginSpec:
    name: str
    modality: str                 # e.g. "vision", "audio", "vibration"
    description: str              # Human- & LLM-readable capability description for autonomous routing
    backbone_id: str              # e.g. "Qwen/Qwen2.5-7B-Instruct"
    encoder_id: str               # e.g. "openai/clip-vit-large-patch14"
    projector_type: str           # "layer0" | "kv"
    in_dim: int
    num_slots: int
    hidden_dim: int = 1200        # for layer0
    rank: int = 64                # for kv
    prompt_prefix: str = "Using the sensor data provided, answer the question."
    default_probes: List[str] = None
    domain_vocab: List[str] = None  # Used by mmproj-audit to detect Modality Override (Echoing)!

    def save(self, plugin_dir: Path, state_dict: Dict[str, torch.Tensor]):
        plugin_dir.mkdir(parents=True, exist_ok=True)
        with open(plugin_dir / "manifest.json", "w") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        torch.save(state_dict, plugin_dir / "weights.pt")

    @classmethod
    def load(cls, plugin_dir: Path) -> Tuple["PluginSpec", Dict[str, torch.Tensor]]:
        with open(plugin_dir / "manifest.json") as f:
            spec = cls(**json.load(f))
        sd = torch.load(plugin_dir / "weights.pt", map_location="cpu")
        return spec, sd


def instantiate_projector(spec: PluginSpec, llm: AutoModelForCausalLM, bos_id: int, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    cfg = llm.config
    if spec.projector_type == "layer0":
        proj = BOSProtectedLayer0MLP(spec.in_dim, cfg.hidden_size, spec.hidden_dim).to(device=device, dtype=dtype)
    elif spec.projector_type == "kv":
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        proj = CachedBOSKVMMProj(spec.in_dim, cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim, rank=spec.rank).to(device=device, dtype=dtype)
        proj.precompute_bos(llm, bos_id, device=device)
    else:
        raise ValueError(f"Unsupported projector_type: {spec.projector_type}")
    return proj


@torch.no_grad()
def generate_with_plugin(
    llm: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_str: str,
    proj: Optional[nn.Module],
    proj_type: str,  # "none" | "layer0" | "kv"
    sensor_feat: Optional[torch.Tensor],  # (1, M, in_dim)
    dtype: torch.dtype = torch.bfloat16,
    max_new_tokens: int = 32,
) -> str:
    device = "cuda"
    eos_ids = {tokenizer.eos_token_id}
    for tok in ("<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid >= 0:
            eos_ids.add(tid)

    full_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    L_full = full_ids.shape[1]

    if proj is None or proj_type == "none" or sensor_feat is None:
        m = torch.ones((1, L_full), dtype=torch.long, device=device)
        out = llm(input_ids=full_ids, attention_mask=m, use_cache=True, logits_to_keep=1)
        past, cur_mask, next_pos = out.past_key_values, m, L_full
    elif proj_type == "layer0":
        bos_ids, rest_ids = full_ids[:, :1], full_ids[:, 1:]
        Lr, M = rest_ids.shape[1], sensor_feat.shape[1]
        emb_l = llm.get_input_embeddings()
        fe = torch.cat([emb_l(bos_ids), proj(sensor_feat.to(device=device, dtype=dtype)), emb_l(rest_ids)], dim=1)
        fm = torch.ones((1, 1 + M + Lr), dtype=torch.long, device=device)
        out = llm(inputs_embeds=fe, attention_mask=fm, use_cache=True, logits_to_keep=1)
        past, cur_mask, next_pos = out.past_key_values, fm, 1 + M + Lr
    else:
        rest_ids = full_ids[:, 1:]
        Lr, M = rest_ids.shape[1], sensor_feat.shape[1]
        cache = proj.build_cached_bos_cache(llm, sensor_feat.to(device=device, dtype=dtype))
        fm = torch.ones((1, 1 + M + Lr), dtype=torch.long, device=device)
        pos = torch.arange(1 + M, 1 + M + Lr, device=device).unsqueeze(0)
        cpos = torch.arange(1 + M, 1 + M + Lr, device=device)
        out = llm(
            input_ids=rest_ids, attention_mask=fm, position_ids=pos,
            past_key_values=cache, cache_position=cpos, use_cache=True, logits_to_keep=1,
        )
        past, cur_mask, next_pos = out.past_key_values, fm, 1 + M + Lr

    gen = []
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tid = nxt.item()
    for _ in range(max_new_tokens):
        if tid in eos_ids:
            break
        gen.append(tid)
        cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        out = llm(
            input_ids=nxt, attention_mask=cur_mask,
            position_ids=torch.tensor([[next_pos]], device=device),
            past_key_values=past, cache_position=torch.tensor([next_pos], device=device),
            use_cache=True, logits_to_keep=1,
        )
        past = out.past_key_values
        next_pos += 1
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = nxt.item()
    return tokenizer.decode(gen, skip_special_tokens=True).strip()
