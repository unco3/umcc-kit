"""
UMCC SensorBus:
  Zero-Joint-Retraining Multi-Sensor Orchestrator & Autonomous Materialization Runtime
  for a 100% Frozen Local LLM!

Key Innovations Directly Derived from UMCC Research:
  1. Independent Layer-0 Sensor Plugins (.umcc):
       Plug any number of independently-trained sensors (Vision, Non-Speech Audio, Industrial 1D Vibration, ...)
       into one frozen LLM without ever retraining the LLM or co-training the sensors.
  2. Autonomous Query-Conditioned Materialization (Universal IR Bus):
       - Step 1 (Planner): Frozen LLM reads the user's question + SOP manual + attached sensor manifests,
         and autonomously emits a JSON plan of concise probe questions per relevant sensor!
       - Step 2 (Sensory Isolation): Each sensor plugin is invoked IN ISOLATION (0 cross-sensory interference!)
         to materialize factual observations into natural language.
       - Step 3 (Exact-Key Guard + Final Synthesis): Exact-Key Isolation protects UUIDs/Asset-IDs from context
         truncation, and the native frozen LLM (with 0 plugins attached!) synthesizes the materialized facts +
         SOP manual into a grounded, auditable final answer!
  3. Built-in 1D Industrial Vibration Encoder & Trainer (3rd Modality):
       Demonstrates adding a brand-new IIoT predictive-maintenance sensor (normal / bearing_wear /
       rotor_imbalance / cavitation) to the exact same frozen LLM in ~2 minutes!
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from umcc_kit.projectors import BOSProtectedLayer0MLP, PluginSpec, generate_with_plugin, instantiate_projector


# ---------------------------------------------------------------------------
# Built-in Exact-Key Isolation Guard (<1 ms CPU)
# ---------------------------------------------------------------------------

EXACT_KEY_RE = re.compile(
    r"(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|\bISO-\d{4,5}(?:-\d+)?\b"
    r"|\b[A-Z]{2,8}-\d{3,8}\b)"
)


def extract_exact_keys(text: str) -> List[str]:
    """Extracts unique exact identifiers (UUIDs, asset IDs, ISO codes) deterministically on CPU."""
    seen = set()
    keys = []
    for m in EXACT_KEY_RE.finditer(text):
        val = m.group(0)
        if val not in seen:
            seen.add(val)
            keys.append(val)
    return keys


def verify_and_guard_exact_keys(answer: str, required_keys: List[str]) -> Tuple[str, Dict]:
    """
    Deterministic post-generation Exact-Key Guard:
    Verifies whether extracted high-entropy keys (UUIDs / IDs) appear verbatim in `answer`.
    If any key was mutated or dropped by the LLM, deterministically appends a verified Exact-Key Vault footer.
    """
    present = [k for k in required_keys if k in answer]
    missing = [k for k in required_keys if k not in answer]
    guarded_answer = answer
    if missing:
        guarded_answer = answer.rstrip() + "\n\n[Exact-Key Guard Verified IDs]: " + ", ".join(missing)
    return guarded_answer, {
        "required_keys": required_keys,
        "preserved_verbatim": present,
        "auto_restored": missing,
        "all_preserved_by_llm": len(missing) == 0,
    }


# ---------------------------------------------------------------------------
# 3rd Modality: Industrial 1D Vibration Sensor Synthesizer & Spectral Feature Extractor
# ---------------------------------------------------------------------------

VIB_CLASSES = ["normal", "bearing wear", "rotor imbalance", "cavitation"]


def synth_vibration_signal(fault: str, rng: random.Random, fs: int = 2048, dur: float = 2.0) -> np.ndarray:
    """Synthesizes realistic 1D MEMS accelerometer waveform (2048 Hz, 2.0s) for 4 industrial motor states."""
    n = int(fs * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    f_shaft = rng.uniform(28.0, 32.0)  # ~1800 RPM shaft fundamental
    rng_np = np.random.default_rng(rng.randint(0, 10**6))

    # Base healthy shaft harmonic + low floor noise
    sig = 0.25 * np.sin(2 * np.pi * f_shaft * t) + rng_np.normal(0, 0.05, n).astype(np.float32)

    if fault == "normal":
        pass
    elif fault == "rotor imbalance":
        # Strong 1X & 2X shaft fundamental amplitude spike
        sig += rng.uniform(1.2, 1.8) * np.sin(2 * np.pi * f_shaft * t + rng.uniform(0, 3.14))
        sig += rng.uniform(0.4, 0.7) * np.sin(2 * np.pi * 2 * f_shaft * t)
    elif fault == "bearing wear":
        # High-frequency resonant impacts at BPFO (~140 Hz repetition, 650 Hz carrier)
        bpfo = rng.uniform(130.0, 155.0)
        carrier = rng.uniform(600.0, 720.0)
        mod = np.maximum(0.0, np.sin(2 * np.pi * bpfo * t)) ** 4
        sig += rng.uniform(1.0, 1.5) * mod * np.sin(2 * np.pi * carrier * t)
    elif fault == "cavitation":
        # Broadband high-frequency random turbulence (400–950 Hz) + erratic pressure spikes
        hf_noise = rng_np.normal(0, 0.9, n).astype(np.float32)
        fft = np.fft.rfft(hf_noise)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        fft[(freqs < 380.0) | (freqs > 960.0)] = 0
        sig += np.fft.irfft(fft, n=n).astype(np.float32) * rng.uniform(1.1, 1.6)

    return sig.astype(np.float32)


def extract_vibration_k4_features(signals: List[np.ndarray]) -> torch.Tensor:
    """
    Zero-parameter deterministic spectral-temporal encoder:
    Splits each 2.0s waveform into 4 temporal windows -> computes log-magnitude FFT (256 bins)
    -> returns L2-normalized (N, 4, 256) tensor ready for BOSProtectedLayer0MLP!
    """
    feats = []
    for sig in signals:
        w_len = len(sig) // 4
        slots = []
        for s in range(4):
            seg = sig[s * w_len : (s + 1) * w_len]
            spec = np.abs(np.fft.rfft(seg, n=512))[:256]  # 256 freq bins (0..1024 Hz)
            log_spec = np.log1p(spec).astype(np.float32)
            slots.append(log_spec)
        t = torch.from_numpy(np.stack(slots, axis=0))  # (4, 256)
        feats.append(F.normalize(t, dim=-1))
    return torch.stack(feats, dim=0)  # (N, 4, 256)


def train_vibration_plugin(
    llm: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    save_dir: Path,
    backbone_id: str = "Qwen/Qwen2.5-7B-Instruct",
    n_train: int = 1200,
    n_val: int = 160,
    epochs: int = 8,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> Dict:
    """Trains an independent Industrial 1D Vibration Layer-0 plugin in ~90 seconds on RTX 5090!"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed); np.random.seed(seed)

    def make_vib_split(n: int):
        sigs, items = [], []
        for i in range(n):
            f = VIB_CLASSES[i % len(VIB_CLASSES)]
            sigs.append(synth_vibration_signal(f, rng))
            if (i // len(VIB_CLASSES)) % 2 == 0:
                q = "What mechanical condition is detected in the vibration sensor? (normal, bearing wear, rotor imbalance, or cavitation)"
                a = f
            else:
                q = "Is the vibration sensor reading normal or anomalous? Answer normal or anomalous."
                a = "normal" if f == "normal" else "anomalous"
            items.append({"question": q, "answer": a, "fault": f})
        return extract_vibration_k4_features(sigs), items

    tr_f, tr_items = make_vib_split(n_train)
    va_f, va_items = make_vib_split(n_val)

    cfg = llm.config
    proj = BOSProtectedLayer0MLP(in_dim=256, out_dim=cfg.hidden_size, hidden_dim=1024).to("cuda", dtype=dtype)
    bos_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    opt = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=0.01)
    bs = 16
    total_steps = math.ceil(n_train / bs) * epochs
    warm = max(15, int(total_steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    sys_msg = "Answer the question concisely with ONLY the exact short answer (a single word, short phrase, or Yes/No). Do not explain."

    def build_prompt(q: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Using the vibration sensor data provided, answer the question.\nQuestion: {q}"}],
            tokenize=False, add_generation_prompt=True,
        )

    def step_loss(items, feats):
        rest_l, lbl_l = [], []
        for it in items:
            pi = tokenizer.encode(build_prompt(it["question"]), add_special_tokens=False)
            ai = tokenizer.encode(it["answer"], add_special_tokens=False) + [eos_id]
            rest_l.append(pi[1:] + ai)
            lbl_l.append([-100] * len(pi[1:]) + ai)
        ml = max(len(x) for x in rest_l)
        B = len(items)
        r_ids = torch.full((B, ml), pad_id, dtype=torch.long, device="cuda")
        r_m = torch.zeros((B, ml), dtype=torch.long, device="cuda")
        lbl = torch.full((B, ml), -100, dtype=torch.long, device="cuda")
        for i, (r, l) in enumerate(zip(rest_l, lbl_l)):
            r_ids[i, : len(r)] = torch.tensor(r, device="cuda")
            r_m[i, : len(r)] = 1
            lbl[i, : len(l)] = torch.tensor(l, device="cuda")
        b_ids = torch.full((B, 1), bos_id, dtype=torch.long, device="cuda")
        emb_l = llm.get_input_embeddings()
        M = feats.shape[1]
        fe = torch.cat([emb_l(b_ids), proj(feats.to("cuda", dtype=dtype)), emb_l(r_ids)], dim=1)
        fm = torch.cat([torch.ones((B, 1 + M), dtype=torch.long, device="cuda"), r_m], dim=1)
        fl = torch.cat([torch.full((B, 1 + M), -100, dtype=torch.long, device="cuda"), lbl], dim=1)
        return llm(inputs_embeds=fe, attention_mask=fm, labels=fl, use_cache=False).loss

    best_val, best_sd = float("inf"), None
    for ep in range(1, epochs + 1):
        proj.train()
        order = list(range(n_train)); rng.shuffle(order)
        for s in range(0, n_train, bs):
            idxs = order[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = step_loss([tr_items[i] for i in idxs], tr_f[idxs])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step(); sched.step()
        proj.eval()
        with torch.no_grad():
            vn = float(np.mean([step_loss(va_items[s : s + bs], va_f[s : s + bs]).item() for s in range(0, n_val, bs)]))
        if vn < best_val:
            best_val = vn
            best_sd = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}

    spec = PluginSpec(
        name="vibration_1d_k4_layer0",
        modality="vibration",
        description="Industrial 1D accelerometer (2048 Hz): detects normal, bearing wear, rotor imbalance, or cavitation.",
        backbone_id=backbone_id,
        encoder_id="fft_logspec_4x256",
        projector_type="layer0",
        in_dim=256,
        num_slots=4,
        hidden_dim=1024,
        prompt_prefix="Using the vibration sensor data provided, answer the question.",
        default_probes=[
            "What mechanical condition is detected in the vibration sensor? (normal, bearing wear, rotor imbalance, or cavitation)",
        ],
        domain_vocab=VIB_CLASSES + ["anomalous"],
    )
    spec.save(save_dir, best_sd)
    return {"plugin_dir": str(save_dir), "best_val_nll": round(best_val, 4), "elapsed_sec": round(time.perf_counter() - t0, 1)}


# ---------------------------------------------------------------------------
# UMCC SensorBus Runtime (Autonomous Query-Conditioned Materialization!)
# ---------------------------------------------------------------------------

class UMCCSensorBus:
    """
    Manages a single 100% frozen LLM + N independent `.umcc` sensory plugins.
    Uses Autonomous Query-Conditioned Materialization + Sensory Isolation + Exact-Key Guard.
    """

    def __init__(self, backbone_id: str = "Qwen/Qwen2.5-7B-Instruct", dtype: torch.dtype = torch.bfloat16):
        self.backbone_id = backbone_id
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.llm = AutoModelForCausalLM.from_pretrained(
            backbone_id, torch_dtype=dtype, attn_implementation="sdpa", device_map="cuda",
        )
        self.llm.eval()
        for p in self.llm.parameters():
            p.requires_grad_(False)
        self.bos_id = self.tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
        self.plugins: Dict[str, Tuple[PluginSpec, nn.Module]] = {}

    def attach_plugin(self, plugin_dir: Path, allow_backbone_mismatch: bool = False):
        spec, sd = PluginSpec.load(plugin_dir)
        if not allow_backbone_mismatch and spec.backbone_id != self.backbone_id:
            raise ValueError(
                f"Backbone mismatch for plugin '{spec.name}': expected '{self.backbone_id}', "
                f"got '{spec.backbone_id}'. Pass allow_backbone_mismatch=True to override."
            )
        proj = instantiate_projector(spec, self.llm, self.bos_id, device="cuda", dtype=self.dtype)
        proj.load_state_dict({k: v.to(device="cuda", dtype=self.dtype) for k, v in sd.items()})
        proj.eval()
        self.plugins[spec.modality] = (spec, proj)

    def _plan_probes_autonomously(self, question: str, sop_context: str, available_modalities: List[str]) -> Dict[str, List[str]]:
        """Step 1: Frozen LLM autonomously selects WHICH sensors and WHICH registered capability probes to invoke!"""
        sensor_catalog = "\n".join(
            f"- {m}: {self.plugins[m][0].description}\n  registered_probes: {json.dumps(self.plugins[m][0].default_probes)}"
            for m in available_modalities if m in self.plugins
        )
        sys_plan = (
            "You are the UMCC SensorBus Planner. Given a user question, SOP rules, and attached sensory plugins, "
            "output ONLY a valid JSON object mapping each needed modality name to a list of exact strings copied VERBATIM "
            "from that modality's `registered_probes`. Never invent or alter probe text. Do not explain."
        )
        user_plan = (
            f"Attached Sensors:\n{sensor_catalog}\n\n"
            f"SOP / Context:\n{sop_context}\n\n"
            f"User Question: {question}\n\n"
            f"Output JSON plan:"
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_plan}, {"role": "user", "content": user_plan}],
            tokenize=False, add_generation_prompt=True,
        )
        raw_plan = generate_with_plugin(self.llm, self.tokenizer, prompt, None, "none", None, self.dtype, max_new_tokens=180)
        m = re.search(r"\{.*\}", raw_plan, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict) and any(k in available_modalities for k in parsed):
                    validated = {}
                    for k, v in parsed.items():
                        if k in available_modalities and k in self.plugins:
                            reg = set(self.plugins[k][0].default_probes or [])
                            chosen = [p for p in (v if isinstance(v, list) else [str(v)]) if p in reg]
                            validated[k] = chosen if chosen else list(self.plugins[k][0].default_probes or [])
                    if validated:
                        return validated
            except Exception:
                pass
        return {m_name: list(self.plugins[m_name][0].default_probes or []) for m_name in available_modalities if m_name in self.plugins}

    def diagnose(
        self,
        question: str,
        sop_context: str,
        sensor_inputs: Dict[str, torch.Tensor],  # modality -> (1, M, D) feature tensor
        mode: str = "autonomous",                 # "autonomous" | "default_probes"
    ) -> Dict:
        """
        Full UMCC SensorBus Pipeline:
          1. Exact-Key Guard extracts exact IDs/UUIDs/ISO codes (<1ms CPU).
          2. Planner (autonomous or default_probes) selects concise sensor probes.
          3. Sensory Isolation executes each plugin ALONE (0 cross-sensory interference!).
          4. Native Frozen LLM (0 plugins attached) synthesizes materialized observations + SOP + Exact Keys!
        """
        t0 = time.perf_counter()
        avail = [m for m in sensor_inputs.keys() if m in self.plugins]

        # Step 0: Active Exact-Key Guard (<1 ms CPU) + Input Tensor Contract Validation
        exact_keys = extract_exact_keys(sop_context)
        for mod in avail:
            spec, _ = self.plugins[mod]
            feat = sensor_inputs[mod]
            if feat.dim() != 3 or feat.shape[1] != spec.num_slots or feat.shape[2] != spec.in_dim:
                raise ValueError(
                    f"Feature shape mismatch for modality '{mod}' ({spec.name}): "
                    f"expected (1, {spec.num_slots}, {spec.in_dim}), got {tuple(feat.shape)}"
                )

        # Step 1: Probe Planning
        t_p0 = time.perf_counter()
        if mode == "autonomous":
            probe_plan = self._plan_probes_autonomously(question, sop_context, avail)
        else:
            probe_plan = {m: list(self.plugins[m][0].default_probes or []) for m in avail}
        plan_ms = (time.perf_counter() - t_p0) * 1000.0

        # Step 2: Isolated Sensory Materialization (each plugin runs ALONE -> 0 cross-sensory interference!)
        t_m0 = time.perf_counter()
        materialized_facts = {}
        sys_probe = "Answer the question concisely with ONLY the exact short answer (a single word, short phrase, or Yes/No). Do not explain."
        for mod, probes in probe_plan.items():
            spec, proj = self.plugins[mod]
            feat = sensor_inputs[mod]
            obs = []
            for pq in probes:
                p_str = self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_probe}, {"role": "user", "content": f"{spec.prompt_prefix}\nQuestion: {pq}"}],
                    tokenize=False, add_generation_prompt=True,
                )
                ans = generate_with_plugin(self.llm, self.tokenizer, p_str, proj, spec.projector_type, feat, self.dtype, max_new_tokens=10)
                obs.append({"probe": pq, "observation": ans.splitlines()[0].strip() if ans else ""})
            materialized_facts[mod] = obs
        mat_ms = (time.perf_counter() - t_m0) * 1000.0

        # Step 3: Native Frozen LLM Final Reasoning (0 plugins attached -> 0 Forward Interference!)
        t_s0 = time.perf_counter()
        obs_lines = []
        for mod, obs_list in materialized_facts.items():
            for o in obs_list:
                obs_lines.append(f"- [{mod.upper()}] {o['probe']} -> {o['observation']}")
        obs_block = "\n".join(obs_lines)

        sys_final = (
            "You are an industrial multimodal diagnostic assistant. Synthesize the isolated sensor observations "
            "with the SOP rules accurately. Preserve exact Asset IDs / UUIDs verbatim. Be concise and actionable."
        )
        vault_block = f"\nExact-Key Vault (must be cited verbatim if referenced): {', '.join(exact_keys)}\n" if exact_keys else ""
        user_final = (
            f"Materialized Sensor Observations:\n{obs_block}\n"
            f"{vault_block}\n"
            f"SOP / Maintenance Context:\n{sop_context}\n\n"
            f"Question: {question}"
        )
        p_final = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_final}, {"role": "user", "content": user_final}],
            tokenize=False, add_generation_prompt=True,
        )
        raw_final = generate_with_plugin(self.llm, self.tokenizer, p_final, None, "none", None, self.dtype, max_new_tokens=180)
        # Prioritize UUIDs for strict post-generation verification
        uuid_keys = [k for k in exact_keys if len(k) == 36 and k.count("-") == 4]
        final_answer, key_verification = verify_and_guard_exact_keys(raw_final, uuid_keys if uuid_keys else exact_keys)
        synth_ms = (time.perf_counter() - t_s0) * 1000.0

        return {
            "mode": mode,
            "attached_sensors": avail,
            "exact_keys_guarded": exact_keys,
            "exact_key_verification": key_verification,
            "probe_plan": probe_plan,
            "materialized_facts": materialized_facts,
            "final_answer": final_answer,
            "latency_ms": {
                "plan_ms": round(plan_ms, 1),
                "materialize_ms": round(mat_ms, 1),
                "synthesize_ms": round(synth_ms, 1),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        }
