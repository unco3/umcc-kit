"""
Complete Reproducible End-to-End Demo for `umcc_kit`:
  1. Independently trains all 4 plugins on 100% frozen `Qwen/Qwen2.5-7B-Instruct` (if not cached):
       - vision_clip_k4_layer0  (recommended Layer-0 MLP)
       - vision_clip_k4_kv      (KV-mmproj contrast demonstrating Modality Override)
       - audio_whisper_k4_layer0
       - vibration_1d_k4_layer0
  2. Runs `mmproj-audit` on ALL 4 plugins (with Counterfactual Swap pairs) and writes `results/audit_report.md`.
  3. Runs `UMCC SensorBus` in Autonomous Materialization mode on BOTH Scenario A (Emergency Shutdown)
     and Scenario B (Routine Balancing), writing `results/sensorbus_demo_output.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import CLIPImageProcessor, CLIPVisionModel, WhisperFeatureExtractor, WhisperModel

from umcc_kit.audit import format_audit_markdown, run_plugin_audit
from umcc_kit.projectors import BOSProtectedLayer0MLP, CachedBOSKVMMProj, PluginSpec
from umcc_kit.regularizers import get_chat_bos_id, load_unlabeled_anchors, usak_prefix_kl_loss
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


def _train_plugin(
    llm, tokenizer, proj_type: str, in_dim: int, items: List[Dict], feats: torch.Tensor,
    prompt_prefix: str, epochs: int = 8, batch_size: int = 16, lr: float = 1e-3, seed: int = 42,
    self_anchor_kl: float = 0.0, anchor_seqs: Optional[List[torch.Tensor]] = None, anchor_bs: int = 4,
):
    torch.manual_seed(seed); random.seed(seed)
    rng = random.Random(seed)
    dtype = torch.bfloat16
    cfg = llm.config
    bos_id = get_chat_bos_id(tokenizer)
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id

    if proj_type == "layer0":
        proj = BOSProtectedLayer0MLP(in_dim, cfg.hidden_size, hidden_dim=1200).to("cuda", dtype=dtype)
    else:
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        proj = CachedBOSKVMMProj(in_dim, cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim, rank=64).to("cuda", dtype=dtype)
        proj.precompute_bos(llm, bos_id, "cuda")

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
            M = feats.shape[1]
            r_ids = torch.full((B, ml), pad_id, dtype=torch.long, device="cuda")
            r_m = torch.zeros((B, ml), dtype=torch.long, device="cuda")
            lbl = torch.full((B, ml), -100, dtype=torch.long, device="cuda")
            for bi, (r, l) in enumerate(zip(rest_l, lbl_l)):
                r_ids[bi, : len(r)] = torch.tensor(r, device="cuda")
                r_m[bi, : len(r)] = 1
                lbl[bi, : len(l)] = torch.tensor(l, device="cuda")
            fm = torch.cat([torch.ones((B, 1 + M), dtype=torch.long, device="cuda"), r_m], dim=1)
            opt.zero_grad(set_to_none=True)
            if proj_type == "layer0":
                b_ids = torch.full((B, 1), bos_id, dtype=torch.long, device="cuda")
                emb_l = llm.get_input_embeddings()
                fe = torch.cat([emb_l(b_ids), proj(feats[idxs].to("cuda", dtype=dtype)), emb_l(r_ids)], dim=1)
                fl = torch.cat([torch.full((B, 1 + M), -100, dtype=torch.long, device="cuda"), lbl], dim=1)
                loss = llm(inputs_embeds=fe, attention_mask=fm, labels=fl, use_cache=False).loss
            else:
                cache = proj.build_cached_bos_cache(llm, feats[idxs].to("cuda", dtype=dtype))
                pos = torch.arange(1 + M, 1 + M + ml, device="cuda").unsqueeze(0).expand(B, -1)
                cpos = torch.arange(1 + M, 1 + M + ml, device="cuda")
                loss = llm(input_ids=r_ids, attention_mask=fm, position_ids=pos, past_key_values=cache, cache_position=cpos, labels=lbl, use_cache=True).loss
            if self_anchor_kl > 0.0 and anchor_seqs:
                a_batch = rng.sample(anchor_seqs, min(anchor_bs, len(anchor_seqs)))
                min_l = min(len(x) for x in a_batch)
                a_full = torch.stack([x[:min_l] for x in a_batch], dim=0).to("cuda")
                a_idx = rng.sample(range(n), a_full.shape[0])
                loss = loss + usak_prefix_kl_loss(llm, proj, proj_type, a_full, feats[a_idx], kl_lambda=self_anchor_kl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step(); sched.step()
    return {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description="UMCC Kit end-to-end training, audit, and SensorBus demo.")
    parser.add_argument(
        "--self-anchor-kl",
        type=float,
        default=0.0,
        help="ZILA U-SAK lambda for KV-mmproj training (e.g. 2.0 eliminates Forward Interference with zero labeled replay).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    plug_root = Path("plugins")
    out_root = Path("results")
    plug_root.mkdir(exist_ok=True); out_root.mkdir(exist_ok=True)
    backbone = "Qwen/Qwen2.5-7B-Instruct"

    bus = UMCCSensorBus(backbone, dtype=torch.bfloat16)
    anchor_seqs = load_unlabeled_anchors(bus.tokenizer, n_passages=256, max_len=48) if args.self_anchor_kl > 0.0 else None

    # 1. Vision plugins (Layer-0 & KV-mmproj contrast)
    c_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
    c_vis = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.bfloat16).to("cuda").eval()
    vis_tr, vis_te, vis_cf = generate_visual_benchmark(1200, 40, 20, seed=42)
    vis_tr_f = None
    vis_te_f = extract_clip_k4(c_vis, c_proc, [x["image"] for x in vis_te])

    vis_l0_dir = plug_root / "vision_clip_k4_layer0"
    if not (vis_l0_dir / "weights.pt").exists():
        print("[Train] Training vision_clip_k4_layer0...", flush=True)
        vis_tr_f = extract_clip_k4(c_vis, c_proc, [x["image"] for x in vis_tr])
        sd = _train_plugin(bus.llm, bus.tokenizer, "layer0", 1024, vis_tr, vis_tr_f, "Using the image provided, answer the question.")
        PluginSpec(
            name="vision_clip_k4_layer0", modality="vision",
            description="Optical camera (CLIP ViT-L/14 2x2 grid): identifies left/right object colors and shapes.",
            backbone_id=backbone, encoder_id="openai/clip-vit-large-patch14",
            projector_type="layer0", in_dim=1024, num_slots=4, hidden_dim=1200,
            prompt_prefix="Using the image provided, answer the question.",
            default_probes=["What color is the object on the left?", "What color is the object on the right?"],
            domain_vocab=COLOR_NAMES + SHAPES,
        ).save(vis_l0_dir, sd)

    vis_kv_name = "vision_clip_k4_kv_usak" if args.self_anchor_kl > 0.0 else "vision_clip_k4_kv"
    vis_kv_dir = plug_root / vis_kv_name
    if not (vis_kv_dir / "weights.pt").exists():
        print(f"[Train] Training {vis_kv_name} (self_anchor_kl={args.self_anchor_kl})...", flush=True)
        if vis_tr_f is None:
            vis_tr_f = extract_clip_k4(c_vis, c_proc, [x["image"] for x in vis_tr])
        sd = _train_plugin(
            bus.llm, bus.tokenizer, "kv", 1024, vis_tr, vis_tr_f,
            "Using the image provided, answer the question.",
            self_anchor_kl=args.self_anchor_kl, anchor_seqs=anchor_seqs,
        )
        PluginSpec(
            name=vis_kv_name, modality="vision",
            description=f"Optical camera (CLIP ViT-L/14 2x2 grid, KV-mmproj, U-SAK={args.self_anchor_kl}).",
            backbone_id=backbone, encoder_id="openai/clip-vit-large-patch14",
            projector_type="kv", in_dim=1024, num_slots=4, rank=64,
            prompt_prefix="Using the image provided, answer the question.",
            default_probes=["What color is the object on the left?", "What color is the object on the right?"],
            domain_vocab=COLOR_NAMES + SHAPES,
        ).save(vis_kv_dir, sd)

    # 2. Audio plugin
    w_fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    w_enc = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=torch.bfloat16).encoder.to("cuda").eval()
    aud_tr, aud_te, aud_cf = generate_audio_benchmark(1200, 40, 20, seed=77)
    aud_te_f = extract_whisper_k4(w_enc, w_fe, [x["audio"] for x in aud_te])

    aud_dir = plug_root / "audio_whisper_k4_layer0"
    if not (aud_dir / "weights.pt").exists():
        print("[Train] Training audio_whisper_k4_layer0...", flush=True)
        aud_tr_f = extract_whisper_k4(w_enc, w_fe, [x["audio"] for x in aud_tr])
        sd = _train_plugin(bus.llm, bus.tokenizer, "layer0", 768, aud_tr, aud_tr_f, "Using the audio provided, answer the question.")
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

    # 3. 1D Vibration plugin
    vib_dir = plug_root / "vibration_1d_k4_layer0"
    vib_info = {"plugin_dir": str(vib_dir), "cached": True}
    if not (vib_dir / "weights.pt").exists():
        print("[Train] Training vibration_1d_k4_layer0...", flush=True)
        vib_info = train_vibration_plugin(bus.llm, bus.tokenizer, vib_dir, backbone_id=backbone)

    # 4. Run `mmproj-audit` across ALL 4 plugins and write `results/audit_report.md`
    print("\n=== Running `mmproj-audit` across all 4 plugins ===", flush=True)
    text_qa = generate_text_audit_qa(40, seed=42)

    vis_eval = [{"feat": vis_te_f[i : i + 1], "question": vis_te[i]["question"], "answer": vis_te[i]["answer"]} for i in range(40)]
    vcfa = extract_clip_k4(c_vis, c_proc, [x["image_a"] for x in vis_cf])
    vcfb = extract_clip_k4(c_vis, c_proc, [x["image_b"] for x in vis_cf])
    vis_cf_eval = [{"feat_a": vcfa[i : i + 1], "feat_b": vcfb[i : i + 1], "question": vis_cf[i]["question"], "answer_a": vis_cf[i]["answer_a"], "answer_b": vis_cf[i]["answer_b"]} for i in range(20)]

    aud_eval = [{"feat": aud_te_f[i : i + 1], "question": aud_te[i]["question"], "answer": aud_te[i]["answer"]} for i in range(40)]
    acfa = extract_whisper_k4(w_enc, w_fe, [x["audio_a"] for x in aud_cf])
    acfb = extract_whisper_k4(w_enc, w_fe, [x["audio_b"] for x in aud_cf])
    aud_cf_eval = [{"feat_a": acfa[i : i + 1], "feat_b": acfb[i : i + 1], "question": aud_cf[i]["question"], "answer_a": aud_cf[i]["answer_a"], "answer_b": aud_cf[i]["answer_b"]} for i in range(20)]

    rng = random.Random(999)
    vib_sigs = [synth_vibration_signal(VIB_CLASSES[i % 4], rng) for i in range(40)]
    vib_f = extract_vibration_k4_features(vib_sigs)
    vib_q = "What mechanical condition is detected in the vibration sensor? (normal, bearing wear, rotor imbalance, or cavitation)"
    vib_eval = [{"feat": vib_f[i : i + 1], "question": vib_q, "answer": VIB_CLASSES[i % 4]} for i in range(40)]
    vib_pairs = [rng.sample(VIB_CLASSES, 2) for _ in range(20)]
    vib_cfa = extract_vibration_k4_features([synth_vibration_signal(a, rng) for a, _ in vib_pairs])
    vib_cfb = extract_vibration_k4_features([synth_vibration_signal(b, rng) for _, b in vib_pairs])
    vib_cf_eval = [{"feat_a": vib_cfa[i : i + 1], "feat_b": vib_cfb[i : i + 1], "question": vib_q, "answer_a": vib_pairs[i][0], "answer_b": vib_pairs[i][1]} for i in range(20)]

    audit_results = [
        run_plugin_audit(bus.llm, bus.tokenizer, vis_l0_dir, vis_eval, vis_cf_eval, text_qa),
        run_plugin_audit(bus.llm, bus.tokenizer, vis_kv_dir, vis_eval, vis_cf_eval, text_qa),
        run_plugin_audit(bus.llm, bus.tokenizer, aud_dir, aud_eval, aud_cf_eval, text_qa),
        run_plugin_audit(bus.llm, bus.tokenizer, vib_dir, vib_eval, vib_cf_eval, text_qa),
    ]
    md = format_audit_markdown(audit_results)
    (out_root / "audit_report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)

    # 5. Run `UMCC SensorBus` on BOTH Scenario A & Scenario B and write `results/sensorbus_demo_output.json`
    print("\n=== Running `UMCC SensorBus` Autonomous 3-Sensor Diagnostics (Scenarios A & B) ===", flush=True)
    bus.attach_plugin(vis_l0_dir)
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
    q_main = "Based on all attached sensors and the Maintenance SOP, what action must be taken for Turbine Unit TURB-4092?"

    diag_a = bus.diagnose(
        question=q_main, sop_context=sop, mode="autonomous",
        sensor_inputs={
            "vision": extract_clip_k4(c_vis, c_proc, [render_scene([("red", "circle", 60, 112, 34), ("blue", "square", 164, 112, 34)], 242)]),
            "audio": extract_whisper_k4(w_enc, w_fe, [make_audio_clip([("alarm", 0.1, 1.6), ("drum", 2.2, 1.6)], 4.0, random.Random(1))]),
            "vibration": extract_vibration_k4_features([synth_vibration_signal("bearing wear", random.Random(1))]),
        },
    )
    diag_b = bus.diagnose(
        question=q_main, sop_context=sop, mode="autonomous",
        sensor_inputs={
            "vision": extract_clip_k4(c_vis, c_proc, [render_scene([("green", "circle", 60, 112, 34), ("yellow", "square", 164, 112, 34)], 242)]),
            "audio": extract_whisper_k4(w_enc, w_fe, [make_audio_clip([("bell", 0.1, 1.6), ("bird", 2.2, 1.6)], 4.0, random.Random(2))]),
            "vibration": extract_vibration_k4_features([synth_vibration_signal("rotor imbalance", random.Random(2))]),
        },
    )

    demo_out = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "vibration_training": vib_info,
        "scenario_a_emergency": diag_a,
        "scenario_b_routine": diag_b,
    }
    (out_root / "sensorbus_demo_output.json").write_text(json.dumps(demo_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved results/audit_report.md and results/sensorbus_demo_output.json in {demo_out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
