"""
Standalone End-to-End Demo for `umcc_kit`:
  1. Independently trains 3 modular sensory plugins (Vision CLIP, Audio Whisper, 1D Vibration)
     on a 100% frozen LLM (`Qwen/Qwen2.5-7B-Instruct`) — ZERO joint training between sensors!
  2. Runs `mmproj-audit` (Standalone, Forward Interference, Modality Override, Reverse Interference, CF_swap).
  3. Runs `UMCC SensorBus` in Autonomous Materialization mode on a 3-sensor industrial diagnostic SOP.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import CLIPImageProcessor, CLIPVisionModel, WhisperFeatureExtractor, WhisperModel

from umcc_kit.audit import format_audit_markdown, run_plugin_audit
from umcc_kit.projectors import BOSProtectedLayer0MLP, PluginSpec
from umcc_kit.sensorbus import (
    UMCCSensorBus,
    VIB_CLASSES,
    extract_vibration_k4_features,
    synth_vibration_signal,
    train_vibration_plugin,
)
from umcc_kit.synthetic import (
    COLOR_NAMES,
    SHAPES,
    SOUNDS,
    extract_clip_k4,
    extract_whisper_k4,
    generate_audio_benchmark,
    generate_text_audit_qa,
    generate_visual_benchmark,
    make_audio_clip,
    render_scene,
)


def _train_layer0_plugin(
    llm, tokenizer, in_dim: int, items: List[Dict], feats: torch.Tensor,
    prompt_prefix: str, epochs: int = 8, batch_size: int = 16, lr: float = 1e-3, seed: int = 42,
):
    torch.manual_seed(seed); random.seed(seed)
    rng = random.Random(seed)
    dtype = torch.bfloat16
    proj = BOSProtectedLayer0MLP(in_dim, llm.config.hidden_size, hidden_dim=1200).to("cuda", dtype=dtype)
    bos_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=0.01)
    n = len(items)
    total_steps = math.ceil(n / batch_size) * epochs
    warm = max(15, int(total_steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )
    sys_msg = "Answer the question concisely with ONLY the exact short answer (a single word, short phrase, or Yes/No). Do not explain."

    for _ in range(epochs):
        proj.train()
        order = list(range(n)); rng.shuffle(order)
        for s in range(0, n, batch_size):
            idxs = order[s : s + batch_size]
            rest_l, lbl_l = [], []
            for i in idxs:
                p = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{prompt_prefix}\nQuestion: {items[i]['question']}"}],
                    tokenize=False, add_generation_prompt=True,
                )
                pi = tokenizer.encode(p, add_special_tokens=False)
                ai = tokenizer.encode(items[i]["answer"], add_special_tokens=False) + [eos_id]
                rest_l.append(pi[1:] + ai)
                lbl_l.append([-100] * len(pi[1:]) + ai)
            ml = max(len(x) for x in rest_l)
            B = len(idxs)
            r_ids = torch.full((B, ml), pad_id, dtype=torch.long, device="cuda")
            r_m = torch.zeros((B, ml), dtype=torch.long, device="cuda")
            lbl = torch.full((B, ml), -100, dtype=torch.long, device="cuda")
            for bi, (r, l) in enumerate(zip(rest_l, lbl_l)):
                r_ids[bi, : len(r)] = torch.tensor(r, device="cuda")
                r_m[bi, : len(r)] = 1
                lbl[bi, : len(l)] = torch.tensor(l, device="cuda")
            b_ids = torch.full((B, 1), bos_id, dtype=torch.long, device="cuda")
            emb_l = llm.get_input_embeddings()
            fe = torch.cat([emb_l(b_ids), proj(feats[idxs].to("cuda", dtype=dtype)), emb_l(r_ids)], dim=1)
            fm = torch.cat([torch.ones((B, 1 + feats.shape[1]), dtype=torch.long, device="cuda"), r_m], dim=1)
            fl = torch.cat([torch.full((B, 1 + feats.shape[1]), -100, dtype=torch.long, device="cuda"), lbl], dim=1)
            opt.zero_grad(set_to_none=True)
            llm(inputs_embeds=fe, attention_mask=fm, labels=fl, use_cache=False).loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step(); sched.step()
    return {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}


def main():
    t0 = time.perf_counter()
    plug_root = Path("plugins")
    out_root = Path("results")
    plug_root.mkdir(exist_ok=True); out_root.mkdir(exist_ok=True)
    backbone = "Qwen/Qwen2.5-7B-Instruct"

    bus = UMCCSensorBus(backbone, dtype=torch.bfloat16)

    # 1. Train independent Vision, Audio, and Vibration plugins if not already present
    c_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
    c_vis = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.bfloat16).to("cuda").eval()
    vis_tr, vis_te, vis_cf = generate_visual_benchmark(1200, 40, 20, seed=42)
    vis_te_f = extract_clip_k4(c_vis, c_proc, [x["image"] for x in vis_te])

    vis_dir = plug_root / "vision_clip_k4_layer0"
    if not (vis_dir / "weights.pt").exists():
        print("[Train] Training independent Vision Layer-0 plugin...", flush=True)
        vis_tr_f = extract_clip_k4(c_vis, c_proc, [x["image"] for x in vis_tr])
        sd = _train_layer0_plugin(bus.llm, bus.tokenizer, 1024, vis_tr, vis_tr_f, "Using the image provided, answer the question.")
        PluginSpec(
            name="vision_clip_k4_layer0", modality="vision",
            description="Optical camera (CLIP ViT-L/14 2x2 grid): identifies left/right object colors and shapes.",
            backbone_id=backbone, encoder_id="openai/clip-vit-large-patch14",
            projector_type="layer0", in_dim=1024, num_slots=4, hidden_dim=1200,
            prompt_prefix="Using the image provided, answer the question.",
            default_probes=["What color is the object on the left?", "What color is the object on the right?"],
            domain_vocab=COLOR_NAMES + SHAPES,
        ).save(vis_dir, sd)

    w_fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    w_enc = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=torch.bfloat16).encoder.to("cuda").eval()
    aud_dir = plug_root / "audio_whisper_k4_layer0"
    if not (aud_dir / "weights.pt").exists():
        print("[Train] Training independent Audio Layer-0 plugin...", flush=True)
        aud_tr, _ = generate_audio_benchmark(1200, 40, seed=77)
        aud_tr_f = extract_whisper_k4(w_enc, w_fe, [x["audio"] for x in aud_tr])
        sd = _train_layer0_plugin(bus.llm, bus.tokenizer, 768, aud_tr, aud_tr_f, "Using the audio provided, answer the question.")
        PluginSpec(
            name="audio_whisper_k4_layer0", modality="audio",
            description="Acoustic microphone (Whisper-Small 4s temporal slots): identifies non-speech sounds (alarm, bell, drum, bird).",
            backbone_id=backbone, encoder_id="openai/whisper-small",
            projector_type="layer0", in_dim=768, num_slots=4, hidden_dim=1200,
            prompt_prefix="Using the audio provided, answer the question.",
            default_probes=[
                "What sound occurred first in the audio? (alarm, bell, drum, or bird)",
                "What sound occurred second in the audio? (alarm, bell, drum, or bird)",
            ],
            domain_vocab=SOUNDS,
        ).save(aud_dir, sd)

    vib_dir = plug_root / "vibration_1d_k4_layer0"
    if not (vib_dir / "weights.pt").exists():
        print("[Train] Training independent 1D Vibration Layer-0 plugin...", flush=True)
        train_vibration_plugin(bus.llm, bus.tokenizer, vib_dir, backbone_id=backbone)

    # 2. Run `mmproj-audit` on Vision & Vibration plugins
    text_qa = generate_text_audit_qa(40, seed=42)
    vis_eval = [{"feat": vis_te_f[i : i + 1], "question": vis_te[i]["question"], "answer": vis_te[i]["answer"]} for i in range(40)]
    cfa_f = extract_clip_k4(c_vis, c_proc, [x["image_a"] for x in vis_cf])
    cfb_f = extract_clip_k4(c_vis, c_proc, [x["image_b"] for x in vis_cf])
    vis_cf_eval = [{"feat_a": cfa_f[i : i + 1], "feat_b": cfb_f[i : i + 1], "question": vis_cf[i]["question"], "answer_a": vis_cf[i]["answer_a"], "answer_b": vis_cf[i]["answer_b"]} for i in range(20)]
    r_vis = run_plugin_audit(bus.llm, bus.tokenizer, vis_dir, vis_eval, vis_cf_eval, text_qa)
    print(format_audit_markdown([r_vis]), flush=True)

    # 3. Run `UMCC SensorBus` Autonomous 3-Sensor IIoT Diagnostic Demo
    bus.attach_plugin(vis_dir)
    bus.attach_plugin(aud_dir)
    bus.attach_plugin(vib_dir)

    asset_uuid = "f47ac10b-58cc-4372-a567-0e02b2c3d479"
    sop = (
        f"Facility Asset Record: Turbine Unit TURB-4092 (UUID: {asset_uuid}) is governed by ISO-20816-3.\n"
        "Camera Layout: The object on the left is Indicator Lamp A (Coolant Valve), and the object on the right is Indicator Lamp B (Lubrication Pump).\n"
        "Maintenance SOP:\n"
        "- If vibration detects bearing wear AND audio detects an alarm sound, IMMEDIATELY dispatch Level-1 Emergency Shutdown citing the exact Asset UUID and report the color of Indicator Lamp B.\n"
        "- If vibration detects rotor imbalance AND audio detects a bell sound, schedule Routine Balancing during the next shift citing the exact Asset UUID and report the color of Indicator Lamp B.\n"
        "- If vibration is normal, log Status OK."
    )

    f_vis = extract_clip_k4(c_vis, c_proc, [render_scene([("red", "circle", 60, 112, 34), ("blue", "square", 164, 112, 34)], 242)])
    f_aud = extract_whisper_k4(w_enc, w_fe, [make_audio_clip([("alarm", 0.1, 1.6), ("drum", 2.2, 1.6)], 4.0, random.Random(1))])
    f_vib = extract_vibration_k4_features([synth_vibration_signal("bearing wear", random.Random(1))])

    diag = bus.diagnose(
        question="Based on all attached sensors and the Maintenance SOP, what action must be taken for Turbine Unit TURB-4092?",
        sop_context=sop,
        sensor_inputs={"vision": f_vis, "audio": f_aud, "vibration": f_vib},
        mode="autonomous",
    )
    print(json.dumps(diag, indent=2, ensure_ascii=False), flush=True)
    print(f"Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
