"""
ZILA (Zero-Interference Latent Adapters) Regularizers for Frozen LLMs.

Provides empirically validated non-interference regularizers guided by the
No-Adapter Identity Principle (see `paper/ZILA_Paper.md`):
  - Prefix-injected adapters (`KV-mmproj` / `Layer-0`): Functional Unlabeled Self-Anchoring KL
    (`usak_prefix_kl_loss`), using only unlabeled 48-token prose and zero extra teacher VRAM.
  - Weight-updated adapters (`LoRA`): Weight-Space L2-SP (`lora_l2sp_loss`) via exact O(r^2 * d)
    trace identity on effective weight displacement ||scale * B @ A||_F^2, optionally combined
    with Chat-Wrapped U-SAK (`usak_lora_kl_loss`) for complete zero-forgetting.
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# Built-in offline fallback unlabeled prose snippets (encyclopedic style, zero QA labels).
DEFAULT_UNLABELED_PROSE: List[str] = [
    "Industrial steam turbines convert thermal energy from pressurized steam into mechanical rotation along a shaft, driving generators across power stations and manufacturing plants worldwide.",
    "Atmospheric circulation distributes solar heat from equatorial latitudes toward polar regions through large-scale Hadley, Ferrel, and polar cells coupled with ocean currents.",
    "The development of interchangeable mechanical parts during the nineteenth century transformed workshop production into standardized assembly lines with tighter dimensional tolerances.",
    "Digital signal processing transforms continuous physical waveforms into discrete numerical sequences, allowing spectral analysis, noise filtering, and real-time fault detection.",
    "Coastal estuaries form transition zones where freshwater rivers meet tidal marine currents, creating nutrient-rich habitats that support diverse migratory species.",
    "Modern suspension bridges distribute deck loads through vertical suspender cables anchored to main catenary cables spanning tall concrete or steel towers.",
    "Lithium-ion electrochemical cells store energy by shuttling ions between layered transition-metal oxide cathodes and graphitic carbon anodes through a liquid electrolyte.",
    "Optical interferometry measures microscopic surface deformations by superimposing coherent light beams and analyzing the resulting constructive and destructive phase patterns.",
    "Archival library catalogs organize printed volumes, manuscripts, and cartographic records using hierarchical subject classifications to ensure long-term scholarly retrieval.",
    "Sedimentary basins accumulate layered mineral deposits over millions of years as rivers transport eroded rock particles from uplifted mountain ranges toward continental margins.",
    "Control theory models feedback loops that regulate physical systems such as aircraft flight surfaces, chemical reactors, and automated robotic manipulators.",
    "Submarine fiber-optic cables transmit high-bandwidth light pulses across ocean floors using erbium-doped optical amplifiers powered by shore-based direct-current feeds.",
    "Metallurgical heat treatment alters the crystalline microstructure of steel alloys through controlled heating and quenching cycles to balance hardness and fracture toughness.",
    "Astronomical spectrographs disperse starlight into narrow wavelength bands, revealing chemical composition, radial velocity, and surface temperature of distant stellar objects.",
    "Urban rail transit networks coordinate signaling blocks, traction power substations, and timetable headways to maintain punctual passenger throughput during peak commuting hours.",
    "Cryogenic refrigeration systems liquefy industrial gases such as nitrogen, oxygen, and argon through multistage compression, heat exchange, and Joule-Thomson expansion.",
]


def get_chat_bos_id(tokenizer: AutoTokenizer) -> int:
    """Returns the exact leading token ID produced by `tokenizer.apply_chat_template`."""
    sample = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(sample, add_special_tokens=False)
    if ids:
        return int(ids[0])
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    raise ValueError("Unable to determine chat BOS token ID from tokenizer.")


def build_unlabeled_anchor_sequences(
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    max_len: int = 48,
    min_len: int = 24,
    chat_wrap: bool = False,
) -> List[torch.Tensor]:
    """
    Tokenizes unlabeled prose into anchor tensors for U-SAK.
      - `chat_wrap=False` (recommended for prefix `KV-mmproj`): `[bos_id] + raw_prose_ids[:max_len]`
      - `chat_wrap=True`  (recommended for `LoRA` + `L2-SP` combo): wraps each unlabeled snippet
        in the tokenizer's native chat template (zero QA labels) to close template-routing shortcuts.
    """
    bos_id = get_chat_bos_id(tokenizer)
    seqs: List[torch.Tensor] = []
    seen = set()
    for raw in texts:
        txt = raw.strip()
        if not txt or txt in seen:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
        if len(ids) < min_len:
            continue
        if not chat_wrap:
            seqs.append(torch.tensor([bos_id] + ids, dtype=torch.long))
        else:
            half = max(1, len(ids) // 2)
            u_txt = tokenizer.decode(ids[:half], skip_special_tokens=True)
            a_txt = tokenizer.decode(ids[half:], skip_special_tokens=True)
            chat_str = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": f"Continue this text naturally:\n{u_txt}"},
                    {"role": "assistant", "content": a_txt},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            c_ids = tokenizer.encode(chat_str, add_special_tokens=False)[: max_len + 48]
            seqs.append(torch.tensor(c_ids, dtype=torch.long))
        seen.add(txt)
    return seqs


def load_unlabeled_anchors(
    tokenizer: AutoTokenizer,
    n_passages: int = 256,
    max_len: int = 48,
    chat_wrap: bool = False,
    custom_texts: Optional[Sequence[str]] = None,
) -> List[torch.Tensor]:
    """
    Loads unlabeled anchor sequences from `custom_texts`, or `rajpurkar/squad` context prose if
    `datasets` is available, falling back cleanly to `DEFAULT_UNLABELED_PROSE` when offline.
    """
    if custom_texts is not None:
        return build_unlabeled_anchor_sequences(tokenizer, custom_texts, max_len=max_len, chat_wrap=chat_wrap)

    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="train")
        passages, seen = [], set()
        for ex in ds:
            c = ex["context"].strip()
            if c not in seen and len(c) >= 180:
                passages.append(c)
                seen.add(c)
            if len(passages) >= n_passages:
                break
        seqs = build_unlabeled_anchor_sequences(tokenizer, passages, max_len=max_len, chat_wrap=chat_wrap)
        if seqs:
            return seqs
    except Exception:
        pass

    return build_unlabeled_anchor_sequences(
        tokenizer, DEFAULT_UNLABELED_PROSE, max_len=max_len, min_len=16, chat_wrap=chat_wrap
    )


def usak_prefix_kl_loss(
    llm: AutoModelForCausalLM,
    proj: nn.Module,
    proj_type: str,
    anchor_full_ids: torch.Tensor,
    sensor_feats: torch.Tensor,
    kl_lambda: float = 2.0,
) -> torch.Tensor:
    """
    Unlabeled Self-Anchoring KL (U-SAK) loss for prefix-injected adapters (`kv` or `layer0`).

    Computes `kl_lambda * KL(P_frozen(anchor_prose) || P_adapter([prefix, anchor_prose]))`
    with ZERO labeled replay data and ZERO extra teacher VRAM.
    `anchor_full_ids` must have shape `(B, 1 + L)` where column 0 is the model's chat BOS token.
    """
    if kl_lambda <= 0.0:
        return torch.zeros((), device=anchor_full_ids.device, dtype=torch.float32)

    device = anchor_full_ids.device
    dtype = next(proj.parameters()).dtype
    B = anchor_full_ids.shape[0]
    a_bos = anchor_full_ids[:, :1]
    a_rest = anchor_full_ids[:, 1:]
    La = a_rest.shape[1]
    M = sensor_feats.shape[1]

    with torch.no_grad():
        t_logits = llm(input_ids=anchor_full_ids, use_cache=False).logits[:, 1:, :]
        t_probs = F.softmax(t_logits.float(), dim=-1).detach()
        del t_logits

    a_fm = torch.ones((B, 1 + M + La), dtype=torch.long, device=device)
    if proj_type == "kv":
        a_cache = proj.build_cached_bos_cache(llm, sensor_feats.to(device=device, dtype=dtype))
        a_pos = torch.arange(1 + M, 1 + M + La, device=device).unsqueeze(0).expand(B, -1)
        a_cpos = torch.arange(1 + M, 1 + M + La, device=device)
        s_logits = llm(
            input_ids=a_rest,
            attention_mask=a_fm,
            position_ids=a_pos,
            past_key_values=a_cache,
            cache_position=a_cpos,
            use_cache=True,
        ).logits
    elif proj_type == "layer0":
        emb_l = llm.get_input_embeddings()
        fe = torch.cat([emb_l(a_bos), proj(sensor_feats.to(device=device, dtype=dtype)), emb_l(a_rest)], dim=1)
        s_logits = llm(inputs_embeds=fe, attention_mask=a_fm, use_cache=False).logits[:, 1 + M :, :]
    else:
        raise ValueError(f"Unsupported proj_type for U-SAK: {proj_type}")

    kl = F.kl_div(F.log_softmax(s_logits.float(), dim=-1), t_probs, reduction="batchmean") / La
    return kl_lambda * kl


def lora_l2sp_loss(
    lora_modules: Iterable[nn.Module],
    gamma: float = 1.0,
) -> torch.Tensor:
    """
    Exact Weight-Space L2-SP penalty on effective LoRA weight displacement:
        gamma * mean_m ||scale_m * (B_m @ A_m)||_F^2
    Uses the trace identity tr(A^T B^T B A) = sum((B^T B) * (A A^T)) in O(r^2 * d) time
    with zero extra forward passes and zero extra VRAM.

    Supports any module exposing `(lora_A, lora_B, scale)` (including pure-PyTorch LoRA wrappers
    and standard PEFT `LoraLayer` modules via `default` adapter).
    """
    terms: List[torch.Tensor] = []
    for m in lora_modules:
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            a_attr, b_attr = m.lora_A, m.lora_B
            if isinstance(a_attr, nn.ModuleDict):
                # PEFT LoraLayer compatibility
                for key in a_attr.keys():
                    A = a_attr[key].weight.float()
                    B = b_attr[key].weight.float()
                    sc = float(m.scaling[key]) if hasattr(m, "scaling") else 1.0
                    btb = B.T @ B
                    aat = A @ A.T
                    terms.append((btb * aat).sum() * (sc ** 2))
            else:
                A = a_attr.weight.float() if isinstance(a_attr, nn.Linear) else a_attr.float()
                B = b_attr.weight.float() if isinstance(b_attr, nn.Linear) else b_attr.float()
                sc = float(getattr(m, "scale", 1.0))
                btb = B.T @ B
                aat = A @ A.T
                terms.append((btb * aat).sum() * (sc ** 2))
    if not terms:
        return torch.zeros(())
    if gamma <= 0.0:
        return torch.zeros((), device=terms[0].device, dtype=torch.float32)
    return gamma * torch.stack(terms).mean()


def usak_lora_kl_loss(
    llm: AutoModelForCausalLM,
    set_lora_enabled: Callable[[bool], None],
    anchor_ids: torch.Tensor,
    kl_lambda: float = 3.0,
) -> torch.Tensor:
    """
    Zero-extra-VRAM Self-Anchoring KL for toggleable LoRA modules.
    Recommended in combination with `lora_l2sp_loss(gamma=1.0)` and `chat_wrap=True` anchors
    for complete zero-forgetting without labeled replay data.
    """
    if kl_lambda <= 0.0:
        return torch.zeros((), device=anchor_ids.device, dtype=torch.float32)

    La = anchor_ids.shape[1]
    set_lora_enabled(False)
    with torch.no_grad():
        t_logits = llm(input_ids=anchor_ids, use_cache=False).logits
        t_probs = F.softmax(t_logits.float(), dim=-1).detach()
        del t_logits

    set_lora_enabled(True)
    s_logits = llm(input_ids=anchor_ids, use_cache=False).logits
    kl = F.kl_div(F.log_softmax(s_logits.float(), dim=-1), t_probs, reduction="batchmean") / La
    return kl_lambda * kl
